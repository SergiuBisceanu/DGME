"""Fit a token-level DGME update in a fixed spectral writer subspace."""

import argparse
import json
import operator
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import linalg, optimize


def _writer_basis(x, d, weights, rank, backend):
    """Leading left singular vectors of d.T @ diag(weights) @ x and retained energy."""
    if backend not in ("blas", "tinygrad-cpu"):
        raise ValueError("gradient_backend must be blas or tinygrad-cpu")

    # A satisfied margin contributes zero to the initial gradient. Compact rows
    # only when few are active, so dense fits keep their original BLAS layout.
    active = np.flatnonzero(weights)
    if not active.size:
        return np.empty((d.shape[1], 0)), 0.0
    if 4 * active.size <= len(weights):
        d = d[active]
        weighted_input = weights[active, None] * x[active]
    else:
        weighted_input = weights[:, None] * x
    if backend == "blas":
        gradient = d.T @ weighted_input
    else:
        from .products import tinygrad_cpu
        gradient = tinygrad_cpu(d.T, weighted_input)
    del weighted_input, d

    # The smaller Gram matrix has the same nonzero spectrum as the larger one.
    left_gram = gradient.shape[0] < gradient.shape[1]
    gram = gradient @ gradient.T if left_gram else gradient.T @ gradient
    # Even a rank-one request needs the runner-up to detect a leading tie.
    # In a tied eigenspace a subset solve can pick a different first writer at
    # each rank, changing the ridge that is supposed to be common to all ranks.
    count = min(len(gram), max(rank, 2))
    eigen, vec = linalg.eigh(gram, subset_by_index=[len(gram) - count, len(gram) - 1])
    eigen, vec = eigen[::-1], vec[:, ::-1]
    tolerance = np.finfo(float).eps * max(gradient.shape)
    # A clustered spectrum can also yield an incomplete subset on LAPACK.
    separation = np.sqrt(np.finfo(float).eps)
    if len(eigen) == count and (count == 1 or eigen[0] - eigen[1] > eigen[0] * separation):
        n = min(rank, int(np.sum(eigen > max(0.0, eigen[0]) * tolerance)))
        if not n:
            return np.empty((gradient.shape[0], 0)), 0.0
        u = vec[:, :n] if left_gram else gradient @ vec[:, :n] / np.sqrt(eigen[:n])
        if np.allclose(u.T @ u, np.eye(n), atol=1e-8, rtol=1e-8):
            return u, float(eigen[:n].sum() / np.trace(gram))

    # Use one rank-independent decomposition for ties and for weak writers
    # whose orthogonality the squared spectrum cannot resolve.
    if not np.any(gradient):
        return np.empty((gradient.shape[0], 0)), 0.0
    u, singular, _ = linalg.svd(gradient, full_matrices=False)
    relative = singular / singular[0]
    n = min(rank, np.count_nonzero(relative**2 > tolerance))
    return u[:, :n], float(np.dot(relative[:n], relative[:n]) / np.dot(relative, relative))


def _certified_reader(value_grad, starting_point, rho, initial):
    """Solve a rho-strongly convex reader objective and bound its remaining gap."""
    options = dict(maxiter=600, maxcor=12, ftol=1e-15, gtol=1e-7)
    fit = optimize.minimize(
        value_grad,
        starting_point,
        method="L-BFGS-B",
        jac=True,
        options=options,
    )
    reader = fit.x
    value, g = value_grad(reader)
    gap = float(np.dot(g, g) / (2 * rho))
    bound = 1e-8 * (1 + initial)
    if not np.isfinite(gap) or gap > bound:
        # The optimizer uses an absolute gradient tolerance in its coordinates.
        # Calibrating rho to small features can make that tolerance too loose.
        # Retry in sqrt(rho) * C, where the strong-convexity constant is one.
        scale = np.sqrt(rho)

        def scaled_value_grad(theta):
            loss, gradient = value_grad(theta / scale)
            return loss, gradient / scale

        fit = optimize.minimize(scaled_value_grad, starting_point * scale,
                                method="L-BFGS-B", jac=True, options=options)
        reader = fit.x / scale
        value, g = value_grad(reader)
        gap = float(np.linalg.norm(g / scale)**2 / 2)
    if not np.isfinite([value, gap]).all() or gap > bound:
        raise ArithmeticError(f"reader did not pass the objective certificate: gap {gap}")
    return reader, value, gap


def fit_token_edit(
    x,
    d,
    m,
    example,
    rank=1,
    *,
    margin=2.0,
    relative_ridge=0.03,
    physical_ridge=None,
    position_weights=None,
    objective="ridge",
    gradient_backend="blas",
    lp_seconds=600,
):
    """Return FP32 writers U, readers C and a fit certificate. Delta W = dose * U @ C.

    The cache key x stores the paper's a_i: effective projection input x_i
    (including the expert gate) divided by the parent normalization s_i.
    d contains gain-weighted reference-minus-rival output rows; m contains the
    corresponding parent gaps. Positions with the same example ID share unit mass.
    The physical ridge is calibrated once on the rank-one restricted features.
    """
    if objective not in ("ridge", "lp", "lp_norm"):
        raise ValueError("objective must be ridge, lp, or lp_norm")
    if objective != "ridge" and (not np.isfinite(lp_seconds) or lp_seconds <= 0):
        raise ValueError("LP time allowance must be finite and positive")
    if physical_ridge is not None and (not np.isfinite(physical_ridge) or physical_ridge <= 0):
        raise ValueError("physical ridge must be finite and positive")
    if isinstance(rank, (bool, np.bool_)) or operator.index(rank) <= 0:
        raise ValueError("rank must be a positive integer")
    rank = operator.index(rank)
    x, d, m = (np.asarray(z, dtype=np.float64) for z in (x, d, m))
    example = np.asarray(example)
    if x.ndim != 2 or d.ndim != 2 or m.ndim != 1 or example.ndim != 1:
        raise ValueError("expected two feature matrices and two vectors")
    if not len(m) or not (len(x) == len(d) == len(example) == len(m)):
        raise ValueError("features, margins and example IDs must have the same nonzero row count")
    if rank > min(x.shape[1], d.shape[1]) or example.dtype.kind not in "iu":
        raise ValueError("rank exceeds the projection dimensions or example IDs are not integers")
    if (
        not all(np.isfinite(a).all() for a in (x, d, m, margin, relative_ridge))
        or min(margin, relative_ridge) <= 0
    ):
        raise ValueError("data must be finite and margin and relative ridge must be positive")

    _, group, counts = np.unique(example, return_inverse=True, return_counts=True)
    p = 1.0 / counts[group]
    if position_weights is not None:
        p = np.asarray(position_weights, dtype=np.float64)
        if (
            p.shape != m.shape
            or not np.isfinite(p).all()
            or np.any(p < 0)
            or not np.allclose(np.bincount(group, weights=p), np.ones(len(counts)), rtol=1e-8, atol=1e-10)
        ):
            raise ValueError("position weights must be nonnegative and total one per program")
    deficit = margin - m
    short = np.maximum(deficit, 0.0)
    initial = float(0.5 * np.dot(p, short**2))
    u, retained_fraction = _writer_basis(x, d, p * short, rank, gradient_backend)
    n = u.shape[1]
    stats = dict(
        requested_rank=rank,
        writer_rank=n,
        programs=len(counts),
        positions=len(m),
        target_margin=margin,
        relative_ridge=relative_ridge,
        initial_objective=initial,
        reader_objective=objective,
        position_weighting="uniform" if position_weights is None else "explicit",
        gradient_backend=gradient_backend,
    )
    if n == 0:
        stats.update(
            physical_ridge=float(physical_ridge or 0.0),
            numerical_rank=0,
            objective=initial,
            gap_bound=0.0,
            retained_gradient_fraction=0.0,
            singular_values=[],
        )
        if objective != "ridge":
            value = float(p @ np.maximum(deficit, 0.0))
            stats.pop("gap_bound")
            stats.update(
                ordinary_reference=dict(objective=initial, gap_bound=0.0, numerical_rank=0, frobenius_norm=0.0),
                objective=value,
                raw_lp_certificate=dict(
                    radius=0.0,
                    l1=0.0,
                    loss=value,
                    minimum_hinge=value,
                    seconds=0.0,
                    support=0,
                    active_columns=0,
                    max_reduced_cost_excess=[0.0, 0.0],
                ),
                raw_lp_frobenius_norm=0.0,
                norm_scale=1.0,
            )
        stats["frobenius_norm"] = 0.0
        return np.empty((d.shape[1], 0), dtype="f4"), np.empty((0, x.shape[1]), dtype="f4"), stats

    c = d @ u
    if physical_ridge is None:
        squared_norm = np.einsum("ij,ij->i", x, x) * np.square(c[:, 0])
        rho = float(relative_ridge * np.average(squared_norm, weights=p))
    else:
        rho = float(physical_ridge)
    if rho <= 0 or not np.isfinite(rho):
        raise ArithmeticError("rank-one ridge is not positive and finite")

    def value_grad(flat):
        reader = flat.reshape(n, x.shape[1])
        change = np.einsum("ij,ij->i", c, x @ reader.T)
        residual = np.maximum(deficit - change, 0.0)
        value = 0.5 * (np.dot(p, residual**2) + rho * np.dot(flat, flat))
        g = rho * reader - (c.T * (p * residual)) @ x
        return value, g.ravel()

    reader, value, gap = _certified_reader(value_grad, np.zeros(n * x.shape[1]), rho, initial)
    left = u.astype("f4")
    right = reader.reshape(n, x.shape[1]).astype("f4")
    left_tri = np.linalg.qr(left.astype("f8"), mode="r")

    def spectrum(reader):
        right_tri = np.linalg.qr(reader.T.astype("f8"), mode="r")
        return linalg.svdvals(left_tri @ right_tri.T)

    singular = spectrum(right)
    threshold = np.finfo("f4").eps * max(left.shape[0], right.shape[1]) * singular[0]
    stats.update(
        physical_ridge=rho,
        numerical_rank=int(np.sum(singular > threshold)),
        objective=float(value),
        gap_bound=gap,
        singular_values=singular.tolist(),
        retained_gradient_fraction=retained_fraction,
    )
    stats["frobenius_norm"] = float(np.linalg.norm(singular))
    if objective != "ridge":
        from .lp import linear_reader

        ordinary_norm = stats["frobenius_norm"]
        stats["ordinary_reference"] = {
            k: stats[k] for k in ("objective", "gap_bound", "numerical_rank", "frobenius_norm")
        }
        # The physical worker uses the same stored FP32 writers for both readouts.
        projected = d @ left.astype("f8")
        right, certificate = linear_reader(x, projected, deficit, p, right, seconds=lp_seconds)
        singular = spectrum(right)
        raw_norm = float(np.linalg.norm(singular))
        scale = 1.0
        if objective == "lp_norm" and ordinary_norm > 0:
            if raw_norm == 0:
                raise ArithmeticError("the zero LP update cannot be scaled to a positive norm")
            scale = ordinary_norm / raw_norm
            right = (right.astype("f8") * scale).astype("f4")
            singular = spectrum(right)
        threshold = np.finfo("f4").eps * max(left.shape[0], right.shape[1]) * singular[0]
        short = np.maximum(0.0, deficit - np.sum(projected * (x @ right.astype("f8").T), axis=1))
        stats.pop("gap_bound")  # the squared-hinge certificate belongs to the ordinary reference
        stats.update(
            raw_lp_certificate=certificate,
            norm_scale=scale,
            raw_lp_frobenius_norm=raw_norm,
            numerical_rank=int(np.sum(singular > threshold)),
            singular_values=singular.tolist(),
            frobenius_norm=float(np.linalg.norm(singular)),
            objective=float(p @ short),
        )
    return left, right, stats


def save_npz(path, **arrays):
    """Finish writing an archive before replacing its destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        name = handle.name
    try:
        with open(name, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("features", type=Path)
    cli.add_argument("edit", type=Path)
    cli.add_argument("--rank", type=int, required=True)
    cli.add_argument("--margin", type=float, default=2.0)
    cli.add_argument("--relative-ridge", type=float, default=0.03)
    cli.add_argument("--objective", choices=["ridge", "lp", "lp_norm"], default="ridge")
    cli.add_argument("--gradient-backend", choices=["blas", "tinygrad-cpu"], default="blas",
                     help="backend for the initial FP64 matrix product")
    cli.add_argument("--physical-ridge", type=float, help="fixed coefficient replacing rank-one calibration")
    cli.add_argument("--lp-seconds", type=float, default=600, help="time allowance for both LP stages")
    args = cli.parse_args()
    if args.features.resolve() == args.edit.resolve():
        cli.error("choose distinct feature and edit paths")
    with np.load(args.features, allow_pickle=False) as cache:
        weights = cache["weights"] if "weights" in cache else None
        left, right, stats = fit_token_edit(
            cache["x"],
            cache["d"],
            cache["m"],
            cache["example"],
            args.rank,
            margin=args.margin,
            relative_ridge=args.relative_ridge,
            physical_ridge=args.physical_ridge,
            position_weights=weights,
            objective=args.objective,
            gradient_backend=args.gradient_backend,
            lp_seconds=args.lp_seconds,
        )
        binding = str(cache["binding"].item()) if "binding" in cache else "{}"
        if "token_roster_sha256" in cache:
            stats["token_roster_sha256"] = str(cache["token_roster_sha256"].item())
        extra = {"weights": weights} if weights is not None else {}
    save_npz(args.edit, left=left, right=right, metrics=json.dumps(stats, allow_nan=False), binding=binding, **extra)
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
