"""One LoReFT intervention on the final prompt token at a fixed decoder block.

Implements Wu et al. (2024), Eq. 1. In row-vector notation the trainable basis
Q has orthonormal columns and the map is h + (h W^T + b - h Q) Q^T. Thin QR
keeps the basis on the Stiefel manifold without a hidden-width-square rotation.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import time

import torch
from torch import nn
from torch.nn import functional as F


class LoReFT(nn.Module):
    def __init__(self, width, rank, seed):
        super().__init__()
        if not (0 < rank <= width):
            raise ValueError("rank must be between 1 and the hidden width")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Match the source model's orthogonal/random-affine initialization and
        # zero dropout. This initialization need not implement the identity.
        sample = torch.randn(width, rank, generator=gen, dtype=torch.float32)
        self.raw_basis = nn.Parameter(self.orthonormalize(sample))
        bound = 1 / math.sqrt(width)
        self.weight = nn.Parameter(torch.empty(rank, width, dtype=torch.float32).uniform_(-bound, bound, generator=gen))
        self.bias = nn.Parameter(torch.empty(rank, dtype=torch.float32).uniform_(-bound, bound, generator=gen))

    @staticmethod
    def orthonormalize(matrix):
        q, upper = torch.linalg.qr(matrix, mode="reduced")
        # A positive diagonal makes Q reproducible at the sign ambiguity of QR.
        signs = torch.where(torch.diag(upper) < 0, -1.0, 1.0)
        return q * signs

    def forward(self, hidden, basis=None):
        q = self.orthonormalize(self.raw_basis) if basis is None else basis
        h = hidden.float()
        delta = (F.linear(h, self.weight, self.bias) - h @ q) @ q.T
        return (h + delta).to(hidden.dtype)


def _layers(model):
    # The registered 35B uses the multimodal wrapper with a text-only forward.
    body = getattr(model.model, "language_model", model.model)
    return body.layers


def _edited_output(output, position, adapter, basis=None):
    hidden = output[0] if isinstance(output, tuple) else output
    if hidden.ndim != 3 or not 0 <= position < hidden.shape[1]:
        raise ValueError("LoReFT prompt position is outside this block's sequence")
    updated = hidden.clone()
    updated[:, position] = adapter(hidden[:, position], basis)
    return (updated, *output[1:]) if isinstance(output, tuple) else updated


@contextmanager
def prompt_intervention(model, adapter, prompt_length):
    """Edit the prefill exactly once while using the original cached decoder."""
    if model.training or prompt_length < 1:
        raise ValueError("Expected an evaluation-mode model and a nonempty prompt")
    calls = 0
    with torch.no_grad():
        basis = adapter.orthonormalize(adapter.raw_basis)

    def hook(_module, _args, output):
        nonlocal calls
        hidden = output[0] if isinstance(output, tuple) else output
        calls += 1
        if calls == 1:
            if hidden.shape[1] != prompt_length:
                raise ValueError("The first forward must contain the complete prompt")
            return _edited_output(output, prompt_length - 1, adapter, basis)
        if hidden.shape[1] != 1:
            raise ValueError("Expected one cached decoding token per subsequent forward")
        return output

    handle = _layers(model)[adapter.layer_index].register_forward_hook(hook)
    try:
        yield
        if calls == 0:
            raise ValueError("Decoder never reached the registered LoReFT layer")
    finally:
        handle.remove()


@contextmanager
def _at_training_position(model, adapter, position, basis=None):
    # Checkpointed backward may call this hook again. Keep it installed until
    # backward completes, and always edit the same absolute prompt position.
    layer = _layers(model)[adapter.layer_index]
    handle = layer.register_forward_hook(lambda m, args, out: _edited_output(out, position, adapter, basis))
    try:
        yield
    finally:
        handle.remove()


def _reference_loss(model, row, device):
    if not row["ids"] or not row["target_ids"]:
        raise ValueError("A training program must have a prompt and a reference including EOS")
    ids = torch.tensor([row["ids"] + row["target_ids"][:-1]], device=device)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(row["ids"]) - 1:]
    logits = model.get_output_embeddings()(hidden).float()
    return F.cross_entropy(logits, torch.tensor(row["target_ids"], device=device))


@torch.no_grad()
def evaluate_adapter(model, adapter, rows, check, fitting_mode=None):
    """Per-program CE over the entire reference and its EOS, under teacher forcing."""
    if model.training:
        raise ValueError("Expected an evaluation-mode backbone")
    device = adapter.weight.device
    basis = adapter.orthonormalize(adapter.raw_basis)
    scores = []
    for row in rows:
        check()
        with _at_training_position(model, adapter, len(row["ids"]) - 1, basis):
            scores.append(float(_reference_loss(model, row, device)))
    if not scores or not all(math.isfinite(v) for v in scores):
        raise ValueError("Invalid LoReFT development loss")
    return scores


def _atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _save_json(path, obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False).encode() + b"\n"
    _atomic(path, lambda handle: handle.write(data))


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fit_adapter(model, rows, folder, identity, check, fitting_mode, *,
                rank=16, seed=188, rate=1e-3, epochs=2, batch_size=4, layer_index=None):
    """Fit one edit, save every optimizer step, and return a verified adapter and receipt."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    weight = model.get_input_embeddings().weight
    width, device = weight.shape[1], weight.device
    layers = _layers(model)
    layer_index = len(layers) // 2 if layer_index is None else layer_index
    if not 0 <= layer_index < len(layers) - 1:
        raise ValueError("The last-prompt-token intervention must have a downstream decoder block")
    if len({r["id"] for r in rows}) != len(rows) or not rows or batch_size < 1 or epochs < 1 or rate <= 0:
        raise ValueError("Invalid LoReFT training roster or settings")
    config = dict(identity=identity, rank=rank, width=width, seed=seed, rate=rate, epochs=epochs,
                  batch_size=batch_size, layer_index=layer_index, position="last_prompt_token",
                  row_ids=[r["id"] for r in rows])
    # The protocol in identity binds the tokenized roster's source documents.
    config = json.loads(json.dumps(config, allow_nan=False))
    ident_file = folder / "identity.json"
    if ident_file.exists():
        if json.loads(ident_file.read_bytes()) != config:
            raise ValueError("LoReFT configuration changed on restart")
    else:
        _save_json(ident_file, config)
    config_sha = _digest(ident_file)
    adapter = LoReFT(width, rank, seed).to(device)
    adapter.layer_index = layer_index
    final, receipt_path, checkpoint = (folder / f for f in ("adapter.pt", "fit.json", "continuation.pt"))
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_bytes())
        if receipt["identity_sha256"] != config_sha or receipt["sha256"] != _digest(final):
            raise ValueError("Saved LoReFT fit does not match its receipt")
        adapter.load_state_dict(torch.load(final, weights_only=True, map_location=device))
        return adapter.eval(), receipt

    groups = []
    for epoch in range(epochs):
        order = list(rows)
        random.Random(seed + epoch).shuffle(order)
        groups.extend(order[i:i + batch_size] for i in range(0, len(order), batch_size))
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=rate, weight_decay=0)
    offset = 0
    elapsed = 0.0
    loss_history = []
    if checkpoint.exists():
        prior = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if prior["identity_sha256"] != config_sha or not 0 <= prior["step"] <= len(groups):
            raise ValueError("LoReFT checkpoint belongs to a different configuration")
        adapter.load_state_dict(prior["state"])
        optimizer.load_state_dict(prior["optimizer"])
        offset, elapsed, loss_history = prior["step"], prior["seconds"], prior["losses"]
        del prior
    start = time.monotonic()
    with torch.enable_grad(), fitting_mode(model, True):
        for i in range(offset, len(groups)):
            group = groups[i]
            optimizer.zero_grad(set_to_none=True)
            group_loss = torch.zeros((), device=device)
            for row in group:
                check()
                with _at_training_position(model, adapter, len(row["ids"]) - 1):
                    loss = _reference_loss(model, row, device)
                    group_loss += loss.detach() / len(group)
                    (loss / len(group)).backward()
            if any(p.grad is None for p in adapter.parameters()) or not bool(torch.stack(
                    [p.grad.isfinite().all() for p in adapter.parameters()] + [group_loss.isfinite()]).all()):
                raise ValueError("Missing or non-finite LoReFT gradient or training loss")
            optimizer.step()
            loss_history.append(float(group_loss))
            snap = dict(identity_sha256=config_sha, step=i + 1, seconds=elapsed + time.monotonic() - start,
                        losses=loss_history, state=adapter.state_dict(), optimizer=optimizer.state_dict())
            _atomic(checkpoint, lambda h: torch.save(snap, h))
    with torch.no_grad():
        q = adapter.orthonormalize(adapter.raw_basis)
        error = float((q.T @ q - torch.eye(rank, device=device)).abs().max())
        if not all(bool(p.isfinite().all()) for p in adapter.parameters()) or not error < 1e-4:
            raise ValueError("Invalid finished LoReFT state")
    cpu_state = {k: v.detach().cpu() for k, v in adapter.state_dict().items()}
    _atomic(final, lambda h: torch.save(cpu_state, h))
    receipt = dict(identity_sha256=config_sha, file=final.name, sha256=_digest(final), bytes=final.stat().st_size,
                   seconds=elapsed + time.monotonic() - start, steps=len(groups), rate=rate, rank=rank,
                   layer_index=layer_index, position="last_prompt_token", epochs=epochs, source_count=len(rows),
                   trainable_parameters=sum(p.numel() for p in adapter.parameters()),
                   reference_tokens_per_epoch=sum(len(r["target_ids"]) for r in rows),
                   ortho_max_error=error, training_losses=loss_history)
    _save_json(receipt_path, receipt)
    return adapter.eval(), receipt
