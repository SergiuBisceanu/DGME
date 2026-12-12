"""Fit the label, distillation and joint rank-one readers to a table-D1 capture."""
import argparse
from pathlib import Path

import numpy as np
import torch

from dgme.method.binary import fit_reader
from dgme.method.fit import save_npz

TARGET = 12.
RIDGE = .03
TEMP = 2.


def shifted_logits(base, direction, u, cross, norm_sq):
    """Update all logits at a fixed prefix, including the final RMS denominator."""
    scale_sq = 1 + 2 * cross * u + norm_sq * u.square()
    return (base + u[:, None] * direction) / scale_sq.sqrt()[:, None]


def temperature_kl(student, teacher_logp):
    return TEMP**2 * (teacher_logp.exp() * (teacher_logp - (student/TEMP).log_softmax(-1))).sum(-1)


def calibration(pruned, teacher_logp):
    """Calibrate once per task, before any sequential edits."""
    mean = float(temperature_kl(pruned, teacher_logp).mean())
    return .5 * TARGET**2 / max(.01, mean)


@torch.enable_grad()
def fit(a, z, refs, pruned, direction, cross, norm_sq, margin, signs, arm):
    """Return one FP32 reader; refs and pruned are always the untouched task-prefix logits."""
    if arm not in {"dgme", "distill", "joint"}:
        raise ValueError("unknown fitting objective")
    if (a.ndim != 2 or not a.numel() or z.ndim != 2 or len(z) != len(a) or z.shape[1] < 2
            or pruned.shape != z.shape or refs.shape != z.shape or direction.shape != z.shape[1:]
            or norm_sq.ndim != 0 or norm_sq <= 0 or any(v.shape != (len(a),) for v in (cross, margin, signs))
            or not torch.all((signs == 1) | (signs == -1))
            or not all(v.is_floating_point() and v.device == a.device and torch.isfinite(v).all()
                       for v in (a, z, refs, pruned, direction, cross, norm_sq, margin))):
        raise ValueError("invalid fitting rows, labels or normalization geometry")
    if arm == "dgme":
        w = fit_reader(a.detach().cpu().double().numpy(), margin.detach().cpu().numpy(),
                       signs.detach().cpu().numpy(), target=TARGET, multiplier=RIDGE)
        return torch.as_tensor(w).float(), {"target_margin": TARGET, "ridge_multiplier": RIDGE}
    scale = a.square().sum(-1).mean().sqrt()
    if scale <= 0 or not torch.isfinite(scale):
        raise ValueError("the training-feature span is empty or nonfinite")
    _, singular, vh = torch.linalg.svd(a.double()/scale.double(), full_matrices=False)
    basis = vh[singular > 1e-10 * singular.max()].T.to(a)
    coords = (a/scale) @ basis
    teacher_logp = (refs/TEMP).log_softmax(-1).detach()
    weight = calibration(pruned, teacher_logp)
    alpha = .5 if arm == "joint" else 0.
    theta = a.new_zeros(basis.shape[1], requires_grad=True)
    optimizer = torch.optim.LBFGS([theta], lr=1., max_iter=32, max_eval=48, line_search_fn="strong_wolfe",
                                 tolerance_grad=1e-6, tolerance_change=1e-9)

    def loss():
        u = coords @ theta
        kl = temperature_kl(shifted_logits(z, direction, u, cross, norm_sq), teacher_logp).sum()
        hinge = .5 * torch.relu(TARGET - signs * (margin + u)).square().sum() if alpha else 0.
        return alpha * hinge + (1 - alpha) * weight * kl + .5 * RIDGE * theta.square().sum()

    initial = float(loss().detach())

    def closure():
        optimizer.zero_grad()
        value = loss()
        if not torch.isfinite(value):
            raise FloatingPointError("nonfinite reader objective")
        value.backward()
        return value

    optimizer.step(closure)
    final = float(closure().detach())
    if not torch.isfinite(theta).all() or final > initial + 1e-4*(1+abs(initial)):
        raise ArithmeticError("fitted objective increased")
    return (basis @ theta.detach()/scale).cpu(), dict(initial=initial, final=final,
        gradient_inf=float(theta.grad.abs().max()), calibration=weight, read_dimension=len(theta))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("features", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--arm", required=True, choices=["dgme", "distill", "joint"])
    args = cli.parse_args()
    if args.features.resolve() == args.output.resolve():
        cli.error("choose separate input and output files")
    with np.load(args.features, allow_pickle=False) as data:
        keys = ("a", "logits", "teacher", "pruned", "direction", "cross", "norm_sq", "margin", "signs")
        values = [torch.as_tensor(data[k], dtype=torch.float32) for k in keys]
        reader, metrics = fit(*values, args.arm)
        q = np.asarray(data["writer"], dtype=np.float64)
        if q.ndim != 1 or not np.isfinite(q).all() or not np.isclose(q @ q / len(q), float(values[6]), rtol=1e-5):
            raise ValueError("writer does not match the captured normalization geometry")
        import json
        save_npz(args.output, left=q[:, None], right=reader.numpy()[None, :], deployment_dose=1.0,
                 binding=str(data["binding"].item()), metrics=json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
