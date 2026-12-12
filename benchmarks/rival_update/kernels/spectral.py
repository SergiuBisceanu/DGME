"""Rank-one calibration of the physical ridge strength."""

import numpy as np
import torch
from scipy import linalg


def solve(cache, margin=2.0, ridge=0.03, *, weight_counts=None, physical_ridge=None):
    x, d, m = (cache[k].numpy().astype(np.float64, copy=False) for k in ("x", "d", "m"))
    group = cache["example"].numpy()
    if np.unique(group).tolist() != list(range(cache["n_examples"])) or min(margin, ridge) <= 0:
        raise ValueError("Missing source or nonpositive fit setting")
    counts = np.bincount(group) if weight_counts is None else np.asarray(weight_counts)
    if (
        counts.shape != (cache["n_examples"],)
        or np.any(counts <= 0)
        or not np.isfinite(counts).all()
    ):
        raise ValueError("Invalid per-program weight denominators")
    p = 1.0 / counts[group]
    deficit = margin - m
    weights = p * np.maximum(deficit, 0.0)
    active = weights > 0
    before = float(0.5 * np.dot(weights, np.maximum(deficit, 0.0)))
    left, right = np.empty((d.shape[1], 0)), np.empty((0, x.shape[1]))
    gap, rho, fraction, iterations = 0.0, 0.0, 0.0, 0
    after, delta = before, np.zeros_like(m)
    if active.any():
        grad = d[active].T @ (weights[active, None] * x[active])
        cov = grad.T @ grad
        mass = np.trace(cov)
        if mass > 0:
            eigen, vec = linalg.eigh(cov, subset_by_index=(len(cov) - 1, len(cov) - 1))
            left = grad @ vec / np.sqrt(eigen[-1])
            left /= linalg.norm(left)
            fraction = float(eigen[-1] / mass)
            h = x * (d @ left)
            rho = float(ridge * np.average(np.einsum("ij,ij->i", h, h), weights=p))
            if physical_ridge is not None:
                rho = float(physical_ridge)
            if not np.isfinite(rho) or rho <= 0:
                raise FloatingPointError("Nonpositive restricted ridge")
            w = np.zeros(x.shape[1])

            def objective(v):
                short = np.maximum(deficit - h @ v, 0.0)
                return float(0.5 * (np.dot(p, short**2) + rho * np.dot(v, v)))

            for iterations in range(101):
                residual = deficit - h @ w
                positive = residual > 0
                dual = p * np.maximum(residual, 0.0)
                g = rho * w - h.T @ dual
                # The feasible dual uses the positive native shortfall. Its
                # residual Fenchel gap equals ||g||²/(2 rho) at any reader.
                gap = float(np.dot(g, g) / (2 * rho))
                if gap <= 1e-10 * (1 + before):
                    break
                obs = h[positive]
                hess = obs.T @ (p[positive, None] * obs)
                hess.flat[:: len(w) + 1] += rho
                step = linalg.solve(hess, g, assume_a="pos")
                value, decrease = objective(w), np.dot(step, g)
                length = 1.0
                while length >= 2.0**-40:
                    candidate = w - length * step
                    if objective(candidate) <= value - 1e-4 * length * decrease:
                        break
                    length *= 0.5
                else:
                    raise FloatingPointError("No descending reader step")
                w = candidate
            else:
                raise FloatingPointError("Convex reader failed its primal-dual gap")
            after, delta, right = objective(w), h @ w, w[None, :]
    if not np.isfinite([after, before, gap]).all() or after > before + 1e-8 * (1 + before):
        raise FloatingPointError("Nonfinite or increasing fitted objective")
    metrics = dict(
        rank_requested=1,
        rank_writer=left.shape[1],
        tokens=len(m),
        programs=cache["n_examples"],
        target_margin=margin,
        ridge=ridge,
        penalty=rho,
        initial_loss=before,
        final_objective=after,
        primal_dual_gap=gap,
        iterations=iterations,
        initial_gradient_squared_fraction=fraction,
        parent_pair_positive=int(np.sum(m > 0)),
        fit_pair_positive_surrogate=int(np.sum(m + delta > 0)),
        normalization=cache["norm"],
    )
    return dict(
        schema="code-margin-v1",
        left=torch.from_numpy(left.copy()).float(),
        right=torch.from_numpy(right.copy()).float(),
        metrics=metrics,
    )
