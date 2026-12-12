"""Code-token DGME at the final MLP write, with fixed writers and convex readers.

Capture one gold vs. strongest nongold contrast at selected teacher-forced target
positions. Fit on training data only. The caller owns checkpoint identity, source
selection, split isolation, and exclusive model access. GPU weights stay frozen.
"""
from contextlib import contextmanager, ExitStack
import hashlib
import json
import math
import operator

import numpy as np
import torch
from torch import nn


def _sites(model):
    """Body, final down projection, optional sigmoid gate, final norm and logit head."""
    head = model.get_output_embeddings()
    if hasattr(model, "gpt_neox"):
        body = model.gpt_neox
        down = body.layers[-1].mlp.dense_4h_to_h
        gate, norm = None, body.final_layer_norm
        if not isinstance(norm, nn.LayerNorm):
            raise ValueError("Expected affine final LayerNorm on GPT-NeoX")
        kind = "layer"
    else:
        body = model.model
        text = getattr(body, "language_model", body)
        if getattr(getattr(text, "config", None), "model_type", None) not in {"qwen3", "qwen3_5_moe_text", "qwen3_5_text"}:
            raise ValueError("Unsupported final residual/normalization layout")
        mlp = text.layers[-1].mlp
        gate = getattr(mlp, "shared_expert_gate", None)
        if hasattr(mlp, "shared_expert"):
            if not isinstance(gate, nn.Linear) or gate.out_features != 1:
                raise ValueError("Expected sigmoid-gated shared final expert")
            mlp = mlp.shared_expert
        down, norm = mlp.down_proj, text.norm
        kind = "rms"
    if (not isinstance(down, nn.Linear) or not isinstance(head, nn.Linear)
            or down.out_features != head.in_features or norm.weight.shape != (down.out_features,)
            or not down.weight.is_floating_point() or not head.weight.is_floating_point()):
        raise ValueError("Unsupported head or final MLP projection")
    return body, down, gate, norm, head, kind


def _tokens(values):
    result = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Expected integer token IDs or positions")
        result.append(operator.index(value))
    return result


def _positions(values, length):
    pos = list(range(length)) if values is None else _tokens(values)
    if not pos or len(set(pos)) != len(pos) or min(pos) < 0 or max(pos) >= length:
        raise ValueError("Token positions must be unique and fall inside the target")
    return sorted(pos)


@contextmanager
def _eval(model):
    flags = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, flag in flags:
            module.training = flag


@torch.no_grad()
def collect(model, examples, check=None, *, fixed_rival=None, rms_tangent=False, roster_hash=None):
    """Each example is (prompt_ids, target_ids[, selected_target_positions]).

    The next-token feature for target t uses the prefix ending just before t.
    One causal body pass per program; the head is applied to only selected states.
    The returned CPU tensor dict can be saved with torch.save. A fixed rival
    compares each reference against that single vocabulary ID for binary fits.
    With rms_tangent=True, return the FP64 margin and its local derivative
    through RMS normalization, evaluated at the current model weights.
    """
    body, down, gate, norm, head, kind = _sites(model)
    if rms_tangent and (kind != "rms" or head.bias is not None or fixed_rival is not None):
        raise ValueError("a rival refresh requires a bias-free head, RMS norm and native rival search")
    if fixed_rival is not None:
        fixed_rival = _tokens([fixed_rival])[0]
        if not 0 <= fixed_rival < head.out_features:
            raise ValueError("Fixed rival is outside the output vocabulary")
    embedding = model.get_input_embeddings().weight
    eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 0)))
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Unknown normalization epsilon")
    gain = norm.weight.detach().float()
    if kind == "rms":
        # Native RMSNorm variants use either direct gains or offsets from one.
        ones = torch.ones_like(norm.weight).reshape(1, 1, -1)
        measured = norm(ones).float().reshape(-1) * math.sqrt(1 + eps)
        fits = [candidate for candidate in (gain, gain + 1)
                if torch.allclose(measured, candidate, rtol=2*torch.finfo(ones.dtype).eps, atol=3e-6)]
        if len(fits) != 1:
            raise ValueError("Could not identify RMS gain from the native normalization")
        gain = fits[0]
    gain = gain.to(head.weight.device)
    parts = {k: [] for k in ("x", "d", "m", "example", "position")}
    captured = {}
    if roster_hash is None:
        roster_hash = hashlib.sha256()

    def record(name, tensor):
        if name in captured:
            raise ValueError(f"Unexpected repeated final {name} call")
        captured[name] = tensor.detach()

    with _eval(model), ExitStack() as stack:
        stack.callback(down.register_forward_pre_hook(lambda module, args: record("down", args[0])).remove)
        stack.callback(norm.register_forward_pre_hook(lambda module, args: record("norm", args[0])).remove)
        if gate is not None:
            stack.callback(gate.register_forward_hook(lambda module, args, out: record("gate",out.sigmoid())).remove)
        for group, example in enumerate(examples):
            if check is not None:
                check()
            if len(example) not in (2,3):
                raise ValueError("Need prompt, target and optional token positions")
            prompt, target = map(_tokens, example[:2])
            if not prompt or not target or min(prompt+target) < 0 or max(prompt+target) >= len(embedding):
                raise ValueError("Empty example or token outside embedding vocabulary")
            positions = _positions(example[2] if len(example) == 3 else None, len(target))
            if max(target) >= head.out_features or head.out_features < 2:
                raise ValueError("Output vocabulary cannot represent target or rival")
            # Newline-delimited integer arrays bind both order and sequence boundaries.
            row = json.dumps((prompt, target, positions), separators=(",", ":"))
            roster_hash.update(row.encode("ascii") + b"\n")
            seq = prompt + target[:positions[-1]]
            ids = torch.tensor([seq], device=embedding.device)
            at = torch.tensor([len(prompt)-1+i for i in positions], device=embedding.device)
            captured.clear()
            hidden = body(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state

            def rows(tensor, width):
                if tensor.numel() != len(seq)*width:
                    raise ValueError("Final projection does not cover every causal token exactly once")
                return tensor.reshape(len(seq), width).index_select(0, at.to(tensor.device))

            last = rows(hidden, head.in_features).to(head.weight.device)
            gold = torch.tensor([target[i] for i in positions], device=head.weight.device)
            # The native rival-update protocol scores at most 16 marked prefixes
            # at once. A 250k-token output head would otherwise dominate memory.
            width = 16 if rms_tangent else len(positions)
            gaps, rivals = [], []
            if fixed_rival is not None and bool((gold == fixed_rival).any()):
                raise ValueError("Binary answer tokens must be distinct")
            for start in range(0, len(positions), width):
                sl = slice(start, start + width)
                logits = head(last[sl]).float()
                labels = gold[sl, None]
                reference_scores = logits.gather(1, labels)
                if fixed_rival is None:
                    logits.scatter_(1, labels, -torch.inf)
                    rival_ids = logits.argmax(dim=1, keepdim=True)
                else:
                    rival_ids = torch.full_like(labels, fixed_rival)
                gaps.append((reference_scores - logits.gather(1, rival_ids)).flatten())
                rivals.append(rival_ids.flatten())
            gap, rival = torch.cat(gaps), torch.cat(rivals)
            dtype = torch.float64 if rms_tangent else torch.float32
            contrast = (head.weight[gold].to(dtype) - head.weight[rival].to(dtype)) * gain
            raw = rows(captured["norm"], head.in_features).to(head.weight.device, dtype)
            if kind == "layer":
                contrast -= contrast.mean(dim=1, keepdim=True)
                raw -= raw.mean(dim=1, keepdim=True)
            rms = (raw.square().mean(dim=1, keepdim=True)+eps).sqrt()
            if rms_tangent:
                # With x divided by rms below, this contrast supplies the other
                # factor in the derivative of (d · h) / rms(h).
                dot = (contrast * raw).sum(dim=1, keepdim=True)
                gap = (dot / rms).flatten()
                contrast = contrast - raw * (dot / (head.in_features * rms.square()))
            x = rows(captured["down"],down.in_features).to(dtype)
            if gate is not None:
                x = x * rows(captured["gate"],1).to(x.device, dtype)
            x = x / rms.to(x.device)
            tensors = (x, contrast, gap, torch.full((len(positions),),group), torch.tensor(positions))
            for key, tensor in zip(parts, tensors):
                parts[key].append(tensor.cpu())
    if not parts["x"]:
        raise ValueError("Expected at least one training program")
    cache = {key:torch.cat(values) for key,values in parts.items()}
    if not all(torch.isfinite(cache[k]).all() for k in ("x","d","m")):
        raise ValueError("Nonfinite native margin or cached features")
    return dict(cache, n_examples=len(parts["x"]), norm=kind, token_roster_sha256=roster_hash.hexdigest())


@contextmanager
def merged(model, state, dose=1.0):
    """Apply a trained update to the native final weight, restoring its object on exit."""
    _,down,_,_,_,kind = _sites(model)
    left,right=state["left"],state["right"]
    if (state["schema"]!="code-margin-v1" or state["metrics"]["normalization"]!=kind
            or left.ndim!=2 or left.shape[0]!=down.out_features or right.shape!=(left.shape[1],down.in_features)
            or not math.isfinite(dose) or not torch.isfinite(left).all() or not torch.isfinite(right).all()):
        raise ValueError("Invalid fitted state, model layout or dose")
    base = down.weight
    with _eval(model), torch.no_grad(), ExitStack() as stack:
        if dose and left.shape[1]:
            dtype = torch.float64 if base.dtype==torch.float64 else torch.float32
            l = left.to(device=base.device,dtype=dtype)
            r = right.to(device=base.device,dtype=dtype)
            result = torch.empty_like(base)
            with torch.autocast(base.device.type,enabled=False):
                for start in range(0,len(l),128):
                    sl = slice(start,start+128)
                    result[sl] = base[sl].to(dtype) + dose*(l[sl] @ r)
            if not torch.isfinite(result).all():
                raise FloatingPointError("Nonfinite merged final projection")
            stack.callback(setattr,down,"weight",base)
            down.weight = nn.Parameter(result, requires_grad=False)
        yield model
