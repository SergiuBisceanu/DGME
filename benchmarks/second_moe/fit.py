"""Rank-matched training at the routed output of Qwen3-MoE or its attention Q/V sites.

One matrix is shared across the terminal experts: its effective input is the
router-weighted sum of their intermediate activations. Each decoding arm uses
physically merged BF16 weights. Exact parent weights are restored on exit.
"""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from transformers.integrations.moe import _grouped_linear

from kernels import solver, spectral, training as w

DOSES = {"dgme16": 0.5, "attention_lora16": 1.0, "site_lora16": 1.125}
SITE = "last_mlp.experts.down_proj.tied"
RANK = 16
SEED = 188
RATE = 0.0002


def targets(model, arm):
    body = model.model
    if body.config.model_type != "qwen3_moe" or arm not in DOSES:
        raise ValueError("This protocol requires a Qwen3-MoE and one of its three registered edits")
    if arm == "attention_lora16":
        return {f"layers.{i}.self_attn.{name}": getattr(layer.self_attn, name)
                for i, layer in enumerate(body.layers) for name in ("q_proj", "v_proj")}
    mlp = body.layers[-1].mlp
    experts = mlp.experts
    if hasattr(mlp, "shared_expert") or experts.down_proj.ndim != 3:
        raise ValueError("Expected fused, routed-only final experts")
    return {SITE: experts}


def weight(module, name):
    return module.down_proj if name == SITE else module.weight


def grouped_input(experts, hidden, routed_ids, probs):
    """Effective input for one down-projection perturbation tied across experts."""
    _, slots = routed_ids.shape
    ordered_ids, order = routed_ids.flatten().sort()
    counts = torch.bincount(ordered_ids, minlength=experts.num_experts)
    offsets = counts.cumsum(0, dtype=torch.int32)
    gates = _grouped_linear(hidden[order // slots], experts.gate_up_proj, offsets)
    gate, up = gates.chunk(2, dim=-1)
    activated = experts.act_fn(gate) * up
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order), device=order.device)
    activated = activated[inverse].reshape(len(hidden), slots, -1)
    return (activated.float() * probs.float().unsqueeze(-1)).sum(1)


@torch.no_grad()
def capture_row(model, row):
    body = model.model
    site = targets(model, "dgme16")[SITE]
    head = model.get_output_embeddings()
    device = head.weight.device
    ids, labels, selected = row["ids"], row["target_ids"], row["positions"]
    if not ids or not labels or not selected or sorted(set(selected)) != selected or selected[-1] != len(labels)-1:
        raise ValueError("Expected unique donor positions including the native ending token")
    if selected[0] < 0:
        raise ValueError("Negative donor position")
    seq = torch.tensor([ids + labels[:-1]], device=device)
    start = len(ids)-1
    s = slice(start, None)
    taken = {}

    def record_skip(_, args):
        taken["skip"] = args[0][0, s]

    def record_experts(_, args, out):
        h, indices, probs = args
        taken["x"] = grouped_input(site, h[s], indices[s], probs[s])
        taken["routed"] = out[s]

    with ExitStack() as stack:
        stack.callback(body.layers[-1].post_attention_layernorm.register_forward_pre_hook(record_skip).remove)
        stack.callback(site.register_forward_hook(record_experts).remove)
        native = body(input_ids=seq, use_cache=False).last_hidden_state[0, s]
    raw = taken["skip"] + taken["routed"]
    if not torch.equal(body.norm(raw), native):
        raise ArithmeticError("Cached residual does not reproduce the native final state")
    at = torch.tensor(selected, device=device)
    gold = torch.tensor(labels, device=device)[at]
    gaps, rivals = [], []
    for pos, ref in zip(at.split(16), gold.split(16), strict=True):
        logits = head(native[pos]).float()
        score = logits.gather(1, ref[:, None])
        logits.scatter_(1, ref[:, None], -torch.inf)
        rival_score, rival = logits.max(1)
        gaps.append(score.flatten()-rival_score)
        rivals.append(rival)
    rms = (raw[at].float().square().mean(1, keepdim=True) + body.norm.variance_epsilon).sqrt()
    contrast = (head.weight[gold].float()-head.weight[torch.cat(rivals)].float()) * body.norm.weight.float()
    return {name: value.cpu() for name, value in {
        **taken, "scaled": taken["x"][at]/rms, "d": contrast, "m": torch.cat(gaps)
    }.items()}


def load_capture(model, rows, directory, identity, check):
    w.bind(directory/"identity.json", identity)
    cache = []
    seconds = 0.
    for i, row in enumerate(rows):
        check()
        file, receipt = directory/f"{i:03d}.pt", directory/f"{i:03d}.json"
        if receipt.is_file():
            rec = w.read(receipt)
            if rec["sha256"] != w.digest(file) or rec["id"] != row["id"]:
                raise ValueError("Changed capture checkpoint")
            data = torch.load(file, map_location="cpu", weights_only=True)
        else:
            started = time.monotonic()
            data = capture_row(model, row)
            if not all(torch.isfinite(v).all() for v in data.values()):
                raise ArithmeticError("Nonfinite routed capture")
            w.atomic(file, lambda f: torch.save(data, f))
            rec = dict(id=row["id"], seconds=time.monotonic()-started, sha256=w.digest(file))
            w.bind(receipt, rec)
        cache.append(data)
        seconds += rec["seconds"]
    return cache, seconds


def fit_dgme(cache, rank=RANK):
    features = {key: torch.cat([c[src] for c in cache]) for key, src in
                (("x", "scaled"), ("d", "d"), ("m", "m"))}
    features.update(example=torch.cat([torch.full_like(c["m"], i, dtype=torch.long)
                                       for i, c in enumerate(cache)]), n_examples=len(cache), norm="rms")
    rho = spectral.solve(features, margin=2., ridge=.03)["metrics"]["penalty"]
    left, right, metrics = solver.solve_ranks(*(features[k].numpy() for k in ("x", "d", "m", "example")),
                                               [rank], rho, margin=2.)[rank]
    return {SITE: (torch.from_numpy(left), torch.from_numpy(right))}, metrics


def fit_site(model, rows, cache, directory, check, rank=RANK):
    """CE on cached native prefixes; only the final additive readout needs gradients."""
    head, norm = model.get_output_embeddings(), model.model.norm
    device = head.weight.device
    width = cache[0]["x"].shape[1]
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    a = torch.nn.Parameter(((2*torch.rand(rank, width, generator=gen)-1)/math.sqrt(width)).to(device))
    b = torch.nn.Parameter(torch.zeros(head.in_features, rank, device=device))
    optimizer = torch.optim.AdamW((b, a), lr=RATE, weight_decay=0)
    checkpoint = directory/"continuation.pt"
    step, seconds = 0, 0.
    if checkpoint.exists():
        prior = torch.load(checkpoint, weights_only=True, map_location="cpu")
        step, seconds = prior["step"], prior["seconds"]
        with torch.no_grad():
            a.copy_(prior["a"]); b.copy_(prior["b"])
        optimizer.load_state_dict(prior["optimizer"])
    batches = []
    for epoch in range(2):
        order = list(range(len(rows)))
        random.Random(SEED+epoch).shuffle(order)
        batches.extend(order[i:i+4] for i in range(0, len(order), 4))
    if not 0 <= step <= len(batches):
        raise ValueError("Invalid same-site optimizer step")
    start = time.monotonic()
    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        for i in range(step, len(batches)):
            optimizer.zero_grad(set_to_none=True)
            for j in batches[i]:
                check()
                c = cache[j]
                base, skip = c["routed"].to(device), c["skip"].to(device)
                shift = F.linear(F.linear(c["x"].to(device), a), b)
                shifted = skip + (base.float()+shift).to(base.dtype)
                logits = head(norm(shifted)).float()
                loss = F.cross_entropy(logits, torch.tensor(rows[j]["target_ids"], device=device))
                (loss / len(batches[i])).backward()
            if not all(t.grad is not None and torch.isfinite(t.grad).all() for t in (a, b)):
                raise ArithmeticError("Nonfinite or disconnected same-site LoRA gradient")
            optimizer.step()
            snap = dict(step=i+1, seconds=seconds+time.monotonic()-start, b=b.detach().cpu(),
                        a=a.detach().cpu(), optimizer=w._copy_optimizer(optimizer.state_dict()))
            w.atomic(checkpoint, lambda f: torch.save(snap, f))
    return {SITE: (b.detach().cpu(), a.detach().cpu())}, dict(steps=len(batches), seconds=seconds+time.monotonic()-start)


@contextmanager
def attention_training(model, gradient_checkpointing):
    if not gradient_checkpointing or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected a frozen parent in evaluation mode")
    cfg = model.config
    if getattr(cfg, "attention_dropout", 0) or getattr(cfg, "router_jitter_noise", 0):
        raise ValueError("The study requires deterministic attention and routing")
    if model.is_gradient_checkpointing:
        raise ValueError("Unexpected pre-existing activation checkpointing")
    try:
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        yield
    finally:
        model.gradient_checkpointing_disable()
        model.eval()


def get_edit(model, tokenizer, rows, arm, draw, directory, check):
    """Return frozen CPU factors. The caller registers the input identities and pinned checkpoint."""
    directory = Path(directory)
    mods = targets(model, arm)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Call model.eval().requires_grad_(False) before fitting")
    identity = dict(schema="qwen3-routed-code-v1", draw=draw, rank=RANK, inputs=sha256(w.canonical(rows)).hexdigest(),
                    checkpoint=str(model.config._name_or_path), eos=tokenizer.eos_token_id)
    dims = {k: list(weight(m,k).shape[-2:]) for k,m in mods.items()}
    registration = dict(**identity, arm=arm, deployment_scale=DOSES[arm], dimensions=dims)
    w.bind(directory/"identity.json", registration)
    receipt, adapter = directory/"fit.json", directory/"adapter.pt"
    if receipt.exists():
        rec = w.read(receipt)
        if rec["sha256"] != w.digest(adapter) or rec["registration"] != registration:
            raise ValueError("Changed fit or registration")
        return torch.load(adapter, weights_only=True, map_location="cpu")
    check()
    started = time.monotonic()
    capture_seconds = 0.
    if arm == "attention_lora16":
        rt = SimpleNamespace(target_modules=lambda m: targets(m, arm), _fitting_mode=attention_training,
                             _adapter_hook=w._adapter_hook, _copy_optimizer=w._copy_optimizer)
        raw = w.fit_ce(model, rt, rows, RANK, RATE, SEED, directory/"optimizer", check, registration)
        state = torch.load(raw, weights_only=True, map_location="cpu")
        metrics = w.read(raw.parent/"fit.json")
    else:
        cache, capture_seconds = load_capture(model, rows, directory.parent/f"capture-{draw}", identity, check)
        check()
        fit_start = time.monotonic()
        if arm == "site_lora16":
            state, metrics = fit_site(model, rows, cache, directory, check)
        else:
            state, metrics = fit_dgme(cache)
        metrics.setdefault("seconds", time.monotonic()-fit_start)
    for name, (left,right) in state.items():
        outsize, insize = dims[name]
        if (left.shape != (outsize,RANK) or right.shape != (RANK,insize) or
                not torch.isfinite(left).all() or not torch.isfinite(right).all()):
            raise ArithmeticError("Invalid fitted factors")
    if set(state) != set(mods):
        raise ArithmeticError("Incomplete fitted sites")
    w.atomic(adapter, lambda f: torch.save(state, f))
    w.bind(receipt, dict(registration=registration, sha256=w.digest(adapter), bytes=adapter.stat().st_size,
                         tied_expert_matrices=0 if arm=="attention_lora16" else mods[SITE].num_experts,
                         factor_entries=sum(a.numel()+b.numel() for a,b in state.values()),
                         optimized_entries=sum(b.numel() for _,b in state.values()) if arm=="dgme16" else
                         sum(a.numel()+b.numel() for a,b in state.values()),
                         source_count=len(rows), source_ids=[r["id"] for r in rows], metrics=metrics,
                         capture_seconds=capture_seconds, fit_seconds=capture_seconds+metrics["seconds"],
                         incremental_wall_seconds=time.monotonic()-started))
    return state


@contextmanager
def use_edit(model, arm, state):
    if arm in ("parent", "unedited"):
        yield model
        return
    mods = targets(model, arm)
    if set(state) != set(mods):
        raise ValueError("Deployment sites differ from fit")
    originals = []
    try:
        with torch.no_grad():
            for name, mod in mods.items():
                target = weight(mod, name)
                clean = target.detach().clone()
                originals.append((target,clean))
                outsize, insize = target.shape[-2:]
                left, right = (v.to(target.device, torch.float32) for v in state[name])
                if left.shape[0] != outsize or right.shape[1] != insize or right.shape[0] != left.shape[1]:
                    raise ValueError("Adapter is incompatible with the physical site")
                delta = (left @ right) * DOSES[arm]
                if name == SITE:
                    for part, parent in zip(target.split(4), clean.split(4), strict=True):
                        part.copy_(parent.float() + delta)
                else:
                    target.copy_(clean.float()+delta)
        yield model
    finally:
        with torch.no_grad():
            for target, clean in originals:
                target.copy_(clean)
