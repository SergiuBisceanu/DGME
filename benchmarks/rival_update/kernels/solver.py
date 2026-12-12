"""Fit nested DGME writer spaces at one fixed physical ridge."""

import numpy as np
from scipy import linalg, optimize


def solve_ranks(x, d, m, groups, ranks, rho, margin=2.0):
    x, d, m = (np.asarray(z, dtype=np.float64) for z in (x, d, m))
    p = 1.0 / np.bincount(groups)[groups]
    deficit = margin - m
    shortfall = np.maximum(deficit, 0)
    initial = 0.5 * (p @ np.square(shortfall))
    gradient = d.T @ ((p * shortfall)[:, None] * x)
    cov = gradient.T @ gradient
    top = max(ranks)
    eig, vec = linalg.eigh(cov, subset_by_index=[len(cov) - top, len(cov) - 1])
    eig, vec = eig[::-1], vec[:, ::-1]
    if eig[-1] <= eig[0] * np.finfo(float).eps * max(gradient.shape):
        raise ValueError(
            "Training contrasts support fewer independent writer directions than requested"
        )
    writers = gradient @ vec / np.sqrt(eig)
    if not np.allclose(writers.T @ writers, np.eye(top), atol=1e-8):
        raise ValueError("Writer basis lost orthogonality")
    result = {}
    for rank in sorted(ranks):
        u = writers[:, :rank].copy()
        c = d @ u

        def value_grad(v):
            reader = v.reshape(rank, x.shape[1])
            delta = np.sum(c * (x @ reader.T), axis=1)
            residual = np.maximum(deficit - delta, 0.0)
            value = 0.5 * ((p * residual) @ residual + rho * (v @ v))
            grad = rho * reader - (c.T * (p * residual)) @ x
            return value, grad.ravel()

        fit = optimize.minimize(
            value_grad,
            np.zeros(rank * x.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 600, "maxcor": 12, "ftol": 1e-15, "gtol": 1e-7},
        )
        value, g = value_grad(fit.x)
        gap = g @ g / (2 * rho)
        r = fit.x.reshape(rank, x.shape[1])
        u32, r32 = u.astype("f4"), r.astype("f4")
        # The nonzero singular values of U R equal those of the small product
        # of its QR factors, including after casting both factors to float32.
        _, a = np.linalg.qr(u32.astype("f8"), mode="reduced")
        _, b = np.linalg.qr(r32.T.astype("f8"), mode="reduced")
        ss = linalg.svdvals(a @ b.T)
        tol = np.finfo("f4").eps * max(u.shape[0], r.shape[1]) * ss[0]
        if (
            gap > 1e-8 * (1 + initial)
            or np.count_nonzero(ss > tol) != rank
            or not np.isfinite(value)
        ):
            raise ArithmeticError(
                f"Uncertified or numerically deficient rank {rank}: gap={gap}, spectrum={ss}"
            )
        result[rank] = (
            u32,
            r32,
            dict(
                rank_requested=rank,
                rank_writer=rank,
                numerical_factor_rank=int(np.sum(ss > tol)),
                singular_values=ss.tolist(),
                tolerance=tol.item(),
                final_objective=float(value),
                initial_loss=float(initial),
                physical_ridge=float(rho),
                primal_dual_gap=float(gap),
                initial_gradient_squared_fraction=float(eig[:rank].sum() / np.trace(cov)),
            ),
        )
    return result
