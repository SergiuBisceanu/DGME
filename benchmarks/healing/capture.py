"""Capture last-prefix RMS geometry for a rank-one healing fit on one Qwen task."""
from contextlib import ExitStack
import json
import math

import torch

from dgme.method.capture import site_identity
from dgme.method.native import _sites
from dgme.method.binary import write_direction


@torch.no_grad()
def logits(model, sequences):
    if model.training:
        raise ValueError("use an evaluation-mode checkpoint")
    device = model.get_input_embeddings().weight.device
    rows = []
    for sequence in sequences:
        if not sequence or any(type(i) is not int or not 0 <= i < model.get_input_embeddings().num_embeddings
                               for i in sequence):
            raise ValueError("expected nonempty native prefix IDs")
        ids = torch.tensor([sequence], device=device)
        scores = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        rows.append(scores.detach().cpu())
    if not rows:
        raise ValueError("empty prefix list")
    result = torch.stack(rows)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite model logits")
    return result


@torch.no_grad()
def capture(model, sequences, pair, labels, teacher, pruned, *, prior_pairs=()):
    """Cache one sequential fit. All logit arrays must refer to identical prefix IDs in order."""
    _, down, gate, norm, head, kind = _sites(model)
    if kind != "rms" or gate is None or head.bias is not None or len(sequences) != len(labels):
        raise ValueError("expected the gated final shared expert, RMS norm and a bias-free head")
    pairs = [pair, *prior_pairs]
    if (any(len(p) != 2 or p[0] == p[1] or any(type(t) is not int or not 0 <= t < head.out_features for t in p)
            for p in pairs) or any(t not in (0, 1) for t in labels)):
        raise ValueError("expected distinct ordered token pairs and 0/1 gold answer indices")
    eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 0)))
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("the final RMS normalization must define a positive epsilon")
    ones = torch.ones_like(norm.weight).reshape(1, 1, -1)
    measured = norm(ones).double().flatten() * math.sqrt(1 + eps)
    gains = [g for g in (norm.weight.double(), 1 + norm.weight.double())
             if torch.allclose(measured, g, rtol=2*torch.finfo(ones.dtype).eps, atol=3e-6)]
    if len(gains) != 1:
        raise ValueError("could not identify the native RMS gain")
    gain = gains[0]
    contrasts = torch.stack([(head.weight[i].double() - head.weight[j].double()) * gain for i, j in pairs])
    rows = contrasts.cpu().numpy()
    writer = torch.as_tensor(write_direction(rows[0], rows[1:]), dtype=torch.float64, device=gain.device)
    direction = torch.cat([chunk.float() @ (writer*gain).float() for chunk in head.weight.split(4096)])
    inputs, crosses, scores = [], [], []
    captured = {}
    def last(key, tensor):
        if key in captured:
            raise ValueError("duplicate final-site hook")
        captured[key] = tensor.reshape(-1, tensor.shape[-1])[-1].float()
    with ExitStack() as stack:
        stack.callback(down.register_forward_pre_hook(lambda module, args:last("x", args[0])).remove)
        stack.callback(norm.register_forward_pre_hook(lambda module, args:last("v", args[0])).remove)
        stack.callback(gate.register_forward_hook(lambda module, args, out:last("g", out.sigmoid())).remove)
        for prefix in sequences:
            captured.clear()
            scores.append(logits(model, [prefix])[0])
            v = captured["v"]
            scale = (v.square().mean() + eps).sqrt()
            inputs.append((captured["x"] * captured["g"] / scale).cpu())
            crosses.append(((v / scale) * writer.float()).mean().cpu())
    z = torch.stack(scores)
    if any(t.shape != z.shape or not torch.isfinite(t).all() for t in (teacher, pruned)):
        raise ValueError("intact and original pruned logits must match the prefix and vocabulary axes")
    return dict(a=torch.stack(inputs).numpy(), logits=z.numpy(), teacher=teacher.float().cpu().numpy(),
                pruned=pruned.float().cpu().numpy(), direction=direction.cpu().numpy(),
                cross=torch.stack(crosses).numpy(), norm_sq=writer.square().mean().float().cpu().numpy(),
                margin=(z[:, pair[0]] - z[:, pair[1]]).numpy(), signs=(1-2*torch.as_tensor(labels)).numpy(),
                writer=writer.cpu().numpy(), binding=json.dumps({"projection":site_identity(model)}))
