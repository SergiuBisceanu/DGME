"""One fixed-rank step at the actual deployment, with frozen reference prefixes."""

from contextlib import ExitStack
import hashlib
import math
import time

import numpy as np
import torch

from .step import descent_direction, projected_step


def require(ok, message):
    if not ok:
        raise ValueError(message)


def native_gain(norm):
    eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 0)))
    require(0 < eps < 1, "Missing final RMS epsilon")
    ones = torch.ones_like(norm.weight).reshape(1, 1, -1)
    measured = norm(ones).float().flatten() * math.sqrt(1 + eps)
    raw = norm.weight.detach().float()
    cc = [
        v
        for v in (raw, 1 + raw)
        if torch.allclose(measured, v, rtol=2 * torch.finfo(ones.dtype).eps, atol=3e-6)
    ]
    require(len(cc) == 1, "Ambiguous RMS normalization gain")
    return cc[0], eps


@torch.inference_mode()
def program_capture(model, fit, row, edited, parent_rivals=None):
    """Choose actual native rivals. Differentiate their continuous full-RMS margins."""
    body, down, gate, norm, head, kind = fit._sites(model)
    require(kind == "rms" and gate is not None and head.bias is None, "Unsupported site/head")
    target, pre, pos = row["target_ids"], row["ids"], row["positions"]
    require(pos == sorted(set(pos)) and pos[-1] == len(target) - 1, "Frozen mask lacks EOS")
    device = down.weight.device
    ref = torch.tensor([target[i] for i in pos], device=device)
    prefix = torch.tensor([pre + target[:-1]], device=device)
    at = torch.tensor([len(pre) - 1 + i for i in pos], device=device)
    got = {}

    def capture(name, tensor):
        require(name not in got, "Repeated site hook " + name)
        got[name] = tensor.detach()

    def rows(t, width):
        require(
            t.numel() == prefix.numel() * width, "Site activation does not span all prefix tokens"
        )
        return t.reshape(-1, width).index_select(0, at)

    with ExitStack() as stack:
        if edited:
            gain, eps = native_gain(norm)
            stack.callback(
                down.register_forward_pre_hook(lambda module, args: capture("x", args[0])).remove
            )
            stack.callback(
                norm.register_forward_pre_hook(lambda module, args: capture("h", args[0])).remove
            )
            stack.callback(
                gate.register_forward_hook(
                    lambda module, args, out: capture("gate", out.sigmoid())
                ).remove
            )
        last = body(
            input_ids=prefix, attention_mask=torch.ones_like(prefix), use_cache=False
        ).last_hidden_state
    last = rows(last, head.in_features)
    rivals = []
    gaps = []
    for i in range(0, len(pos), 16):
        sl = slice(i, i + 16)
        y = ref[sl, None]
        scores = head(last[sl]).float()
        lead = scores.gather(1, y)
        scores.scatter_(1, y, -torch.inf)
        rival = scores.argmax(dim=1, keepdim=True)
        gaps.append((lead - scores.gather(1, rival)).flatten())
        rivals.append(rival.flatten())
    riv = torch.cat(rivals)
    if not edited:
        return riv.tolist()
    require(len(parent_rivals) == len(pos), "Wrong parent rival count")
    obs = torch.cat(gaps)
    x = rows(got["x"], down.in_features).double() * rows(got["gate"], 1).double()
    h = rows(got["h"], head.in_features).double()
    d = (head.weight[ref].double() - head.weight[riv].double()) * gain.double()
    rms = torch.sqrt(h.square().mean(dim=1) + eps)
    margin = (h * d).sum(dim=1) / rms
    err = margin - obs.double()
    pp = np.full(len(pos), 1.0 / len(pos))
    to_numpy = lambda v: v.detach().cpu().numpy()
    grad = descent_direction(
        to_numpy(x), to_numpy(h), to_numpy(d), to_numpy(margin), pp, target=2.0, epsilon=eps
    )
    with torch.inference_mode(False), torch.enable_grad():
        hi = h[0].detach().cpu().clone().requires_grad_()
        di = d[0].detach().cpu().clone()
        gap = (hi * di).sum() / (hi.square().mean() + eps).sqrt()
        (deriv,) = torch.autograd.grad(gap, hi)
        expected = (
            di / rms[0].item() - (margin[0].item() / (len(hi) * rms[0].item() ** 2)) * hi.detach()
        )
        require(
            torch.allclose(deriv, expected, rtol=2e-10, atol=1e-10),
            "Actual RMS input VJP check failed",
        )
    short = (2.0 - margin).clamp(min=0)
    return grad, dict(
        positions=len(pos),
        changed_rivals=sum(int(a != b) for a, b in zip(parent_rivals, riv.tolist())),
        positive_shortfalls=int((short > 0).sum().item()),
        mean_shortfall=float(short.mean().item()),
        mean_half_squared_shortfall=float(0.5 * short.square().mean().item()),
        max_abs_native_fp64_gap_difference=float(err.abs().max().item()),
        mean_abs_native_fp64_gap_difference=float(err.abs().mean().item()),
    )


def candidate_state(base, gradient, fraction):
    change = projected_step(base, gradient, rank=16, fraction=fraction)
    l, s, r = np.linalg.svd(change, full_matrices=False)
    u, c = l[:, :16].astype("f4"), (s[:16, None] * r[:16]).astype("f4")
    reconstructed = u.astype("f8") @ c.astype("f8")
    radius = float(np.linalg.norm(base))
    relative_error = float(np.linalg.norm(reconstructed - change) / max(radius, 1e-30))
    require(
        relative_error < 1e-6 and np.linalg.norm(reconstructed) <= radius * (1 + 1e-6),
        "Saved candidate violates rank/norm constraints",
    )
    state = dict(
        schema="code-margin-v1",
        metrics={"normalization": "rms"},
        left=torch.from_numpy(u.copy()),
        right=torch.from_numpy(c.copy()),
    )
    physical_rank = (
        int(np.sum(s[:16] > np.finfo("f4").eps * max(base.shape) * s[0])) if s[0] > 0 else 0
    )
    return state, dict(
        norm=float(np.linalg.norm(reconstructed)),
        base_norm=radius,
        stored_delta_relative_error=relative_error,
        alpha=fraction,
        rank=physical_rank,
    )


def build(model, fit, w, out, key, draw, rows, baseline, check):
    """Checkpoint program-level capture and share immutable parent rivals between draws."""
    scratch = out / ".refresh-cache"
    cache = scratch / draw / "progress.pt"
    root = out / "refresh" / draw
    manifest = root / "complete.json"
    if manifest.exists():
        rec = w.read(manifest)
        require(
            rec["protocol"] == key
            and all(w.digest(root / n) == h for n, h in rec["files"].items()),
            "Changed refresh manifest",
        )
        return rec
    require(
        len(rows) == 64 and len(set(r["id"] for r in rows)) == 64, "Expected 64 distinct programs"
    )
    parent = {}
    shared_s = 0.0
    for row in rows:
        path = scratch / "parent" / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if not path.exists():
            check()
            t = time.monotonic()
            rivals = program_capture(model, fit, row, False)
            w.bind(
                path, dict(protocol=key, id=row["id"], rivals=rivals, seconds=time.monotonic() - t)
            )
        r = w.read(path)
        require(
            r["id"] == row["id"]
            and r["protocol"] == key
            and len(r["rivals"]) == len(row["positions"]),
            "Changed parent capture",
        )
        parent[row["id"]] = r["rivals"]
        shared_s += r["seconds"]
    if cache.exists():
        snap = torch.load(cache, map_location="cpu", weights_only=True)
        require(
            snap["protocol"] == key
            and snap["source_ids"] == [r["id"] for r in rows[: len(snap["records"])]],
            "Invalid saved gradient",
        )
        gradient = snap["gradient"].numpy()
        records = snap["records"]
        increment = snap["seconds"]
    else:
        gradient = np.zeros((2048, 512))
        records = []
        increment = 0.0
    with fit.merged(model, baseline, dose=0.5):
        for row in rows[len(records) :]:
            check()
            clock = time.monotonic()
            part, stats = program_capture(model, fit, row, True, parent[row["id"]])
            gradient += part
            increment += time.monotonic() - clock
            records.append(dict(source_id=row["id"], **stats))
            snap = dict(
                protocol=key,
                source_ids=[v["source_id"] for v in records],
                gradient=torch.from_numpy(gradient),
                records=records,
                seconds=increment,
            )
            w.atomic(cache, lambda f: torch.save(snap, f))
    check()
    started = time.monotonic()
    base = 0.5 * (baseline["left"].double().numpy() @ baseline["right"].double().numpy())
    files = {}
    stats = {}
    for arm, alpha in (("dgme_a125", 0.125),):
        path = root / (arm + ".pt")
        if not np.any(gradient) or not np.any(base):
            # Preserve the physical baseline exactly. Scaling a BF16 weight before a matmul can round differently.
            state = baseline
            info = dict(
                dose=0.5,
                norm=float(np.linalg.norm(base)),
                base_norm=float(np.linalg.norm(base)),
                alpha=alpha,
                rank=baseline["metrics"]["numerical_factor_rank"],
                zero_step=True,
            )
        else:
            state, info = candidate_state(base, gradient, alpha)
            info["dose"] = 1.0
        if not path.exists():
            w.atomic(path, lambda f: torch.save(state, f))
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require(
            all(torch.equal(saved[k], state[k]) for k in ("left", "right")),
            "Nonreproducible candidate factors",
        )
        files[path.name] = w.digest(path)
        stats[arm] = info
    receipt = dict(
        protocol=key,
        draw=draw,
        source_ids=[r["id"] for r in rows],
        programs=records,
        candidates=stats,
        parent_capture_seconds_charged=shared_s,
        rival_gradient_capture_seconds=increment,
        projection_seconds=time.monotonic() - started,
        gradient_frobenius=float(np.linalg.norm(gradient)),
        direction_derivative="FP64 analytic RMS at native BF16 hidden and fixed native rival",
        files=files,
    )
    w.bind(manifest, receipt)
    return receipt
