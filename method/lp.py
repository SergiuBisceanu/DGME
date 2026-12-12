"""L1-budgeted linear hinge fit, followed by deterministic minimum-L1 refinement."""

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def _column_correlations(c, x, alpha):
    """Multiply the implicit design transpose by the LP's row duals."""
    return ((c.T * alpha) @ x).ravel()


def linear_reader(x, c, b, p, ordinary, seconds=600):
    """Minimize weighted linear hinge under the ordinary reader's entrywise L1 radius.

    Among tied hinge minima, select the smallest coefficient sum. The row at i is
    the flattened outer product of c[i] and x[i]. Coordinates are priced over
    this entire design in both stages. The returned reader is stored in float32.
    """
    import time

    start = time.monotonic()
    n, r = len(x), c.shape[1]
    if not r:
        return ordinary.copy(), dict(radius=0.0, seconds=0.0, loss=float(p @ np.maximum(b, 0)), support=0)
    width = x.shape[1]
    d = r * width
    radius = float(np.abs(ordinary).sum(dtype=np.float64))
    negative_slack = -sparse.eye(n, format="csr")
    # Add read coordinates only when a missing column violates a dual inequality.
    # This solves the full LP, and its optimality check covers every candidate column.
    cols = np.array([], dtype=int)

    def stage(loss_bound=None):
        nonlocal cols
        for _ in range(120):
            k = len(cols)
            # Coordinate (j, k) contributes c[i, j] * x[i, k] on row i.
            # Expand only the columns that actually enter the restricted LP.
            writers, inputs = np.divmod(cols, width)
            active = sparse.csr_matrix(c[:, writers] * x[:, inputs])
            A = sparse.hstack((-active, active, negative_slack), format="csr")
            if loss_bound is None:
                obj = np.r_[np.zeros(2 * k), p]
                last = np.r_[np.ones(2 * k), np.zeros(n)]
                rhs = radius
            else:
                obj = np.r_[np.ones(2 * k), np.zeros(n)]
                last = np.r_[np.zeros(2 * k), p]
                rhs = loss_bound
            A = sparse.vstack((A, sparse.csr_matrix(last[None, :])), format="csr")
            budget = seconds - (time.monotonic() - start)
            if budget <= 0:
                raise TimeoutError("LP exceeded its fixed per-fit time allowance")
            sol = linprog(
                obj,
                A_ub=A,
                b_ub=np.r_[-b, rhs],
                method="highs",
                options={
                    "time_limit": budget,
                    "dual_feasibility_tolerance": 1e-8,
                    "primal_feasibility_tolerance": 1e-8,
                },
            )
            if not sol.success:
                raise RuntimeError(sol.message)
            alpha = -sol.ineqlin.marginals[:-1]
            price = -sol.ineqlin.marginals[-1] if loss_bound is None else 1.0
            # Price every coordinate, including omitted ones, in one rank-by-width
            # product. This avoids storing the full n-by-(rank * width) design.
            excess = np.abs(_column_correlations(c, x, alpha)) - price
            excess[cols] = -np.inf
            add = np.flatnonzero(excess > 1e-8)
            if not len(add):
                fitted = np.zeros(d)
                fitted[cols] = sol.x[:k] - sol.x[k : 2 * k]
                return fitted, sol.fun, float(max(0, excess.max()))
            add = add[np.argsort(-excess[add], kind="stable")[: max(32, n)]]
            cols = np.unique(np.r_[cols, add])
        raise RuntimeError("LP pricing failed to close")

    _, minimum, price1 = stage()
    result, norm, price2 = stage(minimum + 1e-7)
    reader = result.reshape(r, width)
    change = np.einsum("ij,ij->i", c, x @ reader.T)
    loss = float(p @ np.maximum(b - change, 0))
    if norm > radius + 1e-5 * (1 + radius) or loss > minimum + 2e-6:
        raise ArithmeticError("LP fit failed its objective or radius certificate")
    return reader.astype("float32"), dict(
        radius=radius,
        l1=norm,
        loss=loss,
        minimum_hinge=minimum,
        seconds=time.monotonic() - start,
        active_columns=len(cols),
        support=int((np.abs(result) > 1e-8).sum()),
        max_reduced_cost_excess=[price1, price2],
    )
