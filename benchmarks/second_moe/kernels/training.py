"""Optimizer, decoder and checkpoint writers used in the registered comparison."""

import hashlib
import json
import math
import os
import random
import tempfile
import time
from contextlib import contextmanager, ExitStack
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

TEXT_TYPES = {"qwen3_5_text", "qwen3_5_moe_text"}


def read(path):
    return json.loads(Path(path).read_bytes())


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        name = f.name
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)


def save(path, data):
    atomic(path, lambda handle: handle.write(canonical(data) + b"\n"))


def bind(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Existing run inputs differ at {path.name}")
    else:
        save(path, data)


def eos_set(model, tok):
    eos = model.generation_config.eos_token_id
    values = {eos} if isinstance(eos, int) else set(eos or ())
    if tok.eos_token_id is not None:
        values.add(tok.eos_token_id)
    if not values:
        raise ValueError("Missing EOS")
    return values


def generate(model, tok, row, limit, check):
    import torch

    device = model.get_input_embeddings().weight.device
    x = torch.tensor([row["ids"]], device=device)
    eos = eos_set(model, tok)
    cache, tokens, stop = None, [], "limit"
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    first = start
    for i in range(limit):
        check()
        output = model.model(input_ids=x, past_key_values=cache, use_cache=True)
        scores = model.get_output_embeddings()(output.last_hidden_state[:, -1, :]).float()
        token = int(scores.argmax(dim=-1).item())
        if i == 0:
            first = time.perf_counter()
        if token in eos:
            stop = "eos"
            break
        tokens.append(token)
        cache = output.past_key_values
        x = torch.tensor([[token]], device=device)
    end = time.perf_counter()
    return {
        "completion": tok.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "token_ids": tokens,
        "steps": i + 1,
        "stop": stop,
        "ttft_s": first - start,
        "after_first_s": end - first,
        "elapsed_s": end - start,
    }


def require(value, message):
    if not value:
        raise ValueError(message)


def fit_ce(model, rt, rows, rank, rate, seed, folder, check, binding):
    import torch
    from torch import nn
    from torch.nn import functional as F

    identity = dict(binding=binding, rank=rank, rate=rate, seed=seed, ids=[r["id"] for r in rows])
    bind(folder / "identity.json", identity)
    final, receipt = folder / "adapter.pt", folder / "fit.json"
    if receipt.exists():
        require(digest(final) == read(receipt)["sha256"], "Adapter file changed")
        return final
    check()
    started = time.monotonic()
    sites = rt.target_modules(model)
    device = next(iter(sites.values())).weight.device
    batches = []
    for epoch in range(2):
        ordered = list(rows)
        random.Random(seed + epoch).shuffle(ordered)
        batches.extend(ordered[i : i + 4] for i in range(0, len(ordered), 4))
    continuation = folder / "continuation.pt"
    prior = (
        torch.load(continuation, map_location="cpu", weights_only=True)
        if continuation.exists()
        else None
    )
    if prior:
        require(
            prior["identity"] == identity and 0 <= prior["step"] <= len(batches),
            "Continuation does not belong to this fit",
        )
    init = torch.Generator(device="cpu").manual_seed(seed)
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    with ExitStack() as stack, torch.enable_grad(), torch.autocast(device.type, enabled=False):
        stack.enter_context(rt._fitting_mode(model, True))
        factors = {}
        for name, module in sites.items():
            a = nn.Parameter(
                (
                    (2 * torch.rand(rank, module.in_features, generator=init) - 1)
                    / math.sqrt(module.in_features)
                ).to(device)
            )
            b = nn.Parameter(torch.zeros(module.out_features, rank, device=device))
            if prior:
                with torch.no_grad():
                    b.copy_(prior["factors"][name][0])
                    a.copy_(prior["factors"][name][1])
            factors[name] = (b, a)
            stack.callback(module.register_forward_hook(rt._adapter_hook(a, b)).remove)
        params = [v for ba in factors.values() for v in ba]
        opt = torch.optim.AdamW(params, lr=rate, weight_decay=0)
        if prior:
            opt.load_state_dict(prior["optimizer"])
        offset = prior["seconds"] if prior else 0.0
        for i in range(prior["step"] if prior else 0, len(batches)):
            check()
            group = batches[i]
            opt.zero_grad(set_to_none=True)
            for row in group:
                check()
                seq = torch.tensor([row["ids"] + row["target_ids"][:-1]], device=device)
                h = model.model(input_ids=seq, use_cache=False).last_hidden_state[
                    0, len(row["ids"]) - 1 :
                ]
                logits = model.get_output_embeddings()(h).float()
                loss = F.cross_entropy(logits, torch.tensor(row["target_ids"], device=device))
                (loss / len(group)).backward()
                del logits, h, loss, seq
            require(
                all(v.grad is not None for v in params)
                and torch.stack([v.grad.isfinite().all() for v in params]).all().item(),
                "Disconnected or nonfinite LoRA gradients",
            )
            opt.step()
            snap = dict(
                identity=identity,
                step=i + 1,
                seconds=offset + time.monotonic() - started,
                factors={k: (b.detach().cpu(), a.detach().cpu()) for k, (b, a) in factors.items()},
                optimizer=rt._copy_optimizer(opt.state_dict()),
            )
            atomic(continuation, lambda f: torch.save(snap, f))
        state = {k: (b.detach().cpu(), a.detach().cpu()) for k, (b, a) in factors.items()}
        require(
            all(v.isfinite().all().item() for pair in state.values() for v in pair),
            "Nonfinite LoRA factors",
        )
        atomic(final, lambda f: torch.save(state, f))
    save(
        receipt,
        dict(
            sha256=digest(final),
            bytes=final.stat().st_size,
            steps=len(batches),
            trainable_parameters=sum(v.numel() for pair in state.values() for v in pair),
            seconds=offset + time.monotonic() - started,
            source_count=len(rows),
            epochs=2,
            reference_tokens_per_epoch=sum(len(r["target_ids"]) for r in rows),
            prefix_tokens_per_epoch=sum(len(r["ids"]) for r in rows),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device)
            if device.type == "cuda"
            else None,
        ),
    )
    return final


def _text(model):
    wrapper = getattr(model, "model", None)
    text = getattr(wrapper, "language_model", wrapper)
    if getattr(getattr(text, "config", None), "model_type", None) not in TEXT_TYPES:
        raise ValueError("Expected a Qwen3.5 dense or MoE text backbone")
    if not isinstance(getattr(text, "layers", None), nn.ModuleList):
        raise ValueError("Unsupported text layer layout")
    return text


def _restore_training(flags):
    for module, flag in flags:
        module.training = flag


def _restore_grad(parameters):
    for param, flag in parameters:
        param.requires_grad_(flag)


def _restore_checkpointing(state):
    for module, enabled, had_func, func in state:
        module.gradient_checkpointing = enabled
        if had_func:
            module._gradient_checkpointing_func = func
        elif "_gradient_checkpointing_func" in vars(module):
            del module._gradient_checkpointing_func


@contextmanager
def _fitting_mode(model, gradient_checkpointing):
    """Freeze the parent and restore its per-module and checkpointing flags."""
    if gradient_checkpointing:
        if not callable(getattr(model, "gradient_checkpointing_enable", None)):
            raise ValueError("HF non-reentrant checkpointing unavailable")
        # Training mode activates checkpointing, so exclude stochastic parents.
        if any(isinstance(m, nn.modules.dropout._DropoutNd) and m.p for m in model.modules()):
            raise ValueError("Expected a zero-dropout backbone for checkpointed fitting")
        for field in ("attention_dropout", "hidden_dropout", "router_jitter_noise"):
            if getattr(_text(model).config, field, 0):
                raise ValueError(f"Expected zero {field} for checkpointed fitting")
    with ExitStack() as stack:
        stack.callback(_restore_training, [(m, m.training) for m in model.modules()])
        stack.callback(_restore_grad, [(p, p.requires_grad) for p in model.parameters()])
        model.requires_grad_(False)
        model.train(bool(gradient_checkpointing))
        if gradient_checkpointing:
            state = [
                (
                    m,
                    m.gradient_checkpointing,
                    "_gradient_checkpointing_func" in vars(m),
                    getattr(m, "_gradient_checkpointing_func", None),
                )
                for m in model.modules()
                if hasattr(m, "gradient_checkpointing")
            ]
            if not state:
                raise ValueError("No compatible checkpointable transformer blocks")
            stack.callback(_restore_checkpointing, state)
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        yield


def _adapter_hook(a, b):
    def add_update(module, args, output):
        delta = F.linear(F.linear(args[0].float(), a), b)
        return (output.float() + delta).to(output.dtype)

    return add_update


def _copy_optimizer(state):
    """AdamW has one flat tensor dictionary per parameter and scalar options."""
    return dict(
        state={
            k: {
                name: v.detach().to(device="cpu", copy=True) if torch.is_tensor(v) else v
                for name, v in values.items()
            }
            for k, values in state["state"].items()
        },
        param_groups=[
            {**group, "params": list(group["params"])} for group in state["param_groups"]
        ],
    )
