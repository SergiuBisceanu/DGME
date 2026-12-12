"""One fixed-rank margin step using rivals recomputed under an ordinary DGME edit."""

import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy import linalg

from .fit import save_npz


def _leading_svd(matrix, rank):
    """Return the leading singular triplets, using the smaller Gram matrix for low ranks."""
    rows, cols = matrix.shape
    width = min(rows, cols)
    if 2 * rank < width:
        tall = rows >= cols
        gram = matrix.T @ matrix if tall else matrix @ matrix.T
        # One extra eigenvalue measures separation at the truncation boundary.
        values, vectors = linalg.eigh(gram, subset_by_index=[width - rank - 1, width - 1])
        # A partial LAPACK result on a spectral tie cannot establish the cutoff.
        if len(values) == rank + 1:
            eps = np.finfo(matrix.dtype).eps
            noise = values[-1] * eps * max(rows, cols)
            separation = values[-1] * np.sqrt(eps)
            if values[1] > noise and values[1] - values[0] > max(noise, separation):
                basis = vectors[:, :0:-1]
                weighted = matrix @ basis if tall else matrix.T @ basis
                singular = np.linalg.norm(weighted, axis=0)
                opposite = weighted / singular
                if np.allclose(opposite.T @ opposite, np.eye(rank), rtol=0, atol=1e-8):
                    return (opposite, singular, basis.T) if tall else (basis, singular, opposite.T)

    # Use a direct decomposition for high ranks or an unresolved Gram spectrum.
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    return u[:, :rank], s[:rank], vt[:rank]


def project_factors(left, right, direction, *, base_dose, fraction, rank):
    """Project a normalized step into a rank/Frobenius ball. Return factors and dose.

    At zero, preserve the original factors and dose verbatim. This matters when
    the two factors are multiplied on a device with lower precision.
    """
    left, right = np.asarray(left), np.asarray(right)
    direction = np.asarray(direction, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError("incompatible ordinary factors")
    if direction.shape != (left.shape[0], right.shape[1]):
        raise ValueError("the gradient must have the shape of the edited matrix")
    if (
        isinstance(rank, (bool, np.bool_))
        or not isinstance(rank, (int, np.integer))
        or not 1 <= rank <= min(direction.shape)
    ):
        raise ValueError(
            "rank must be a positive integer within the projection dimensions"
        )
    if (
        left.shape[1] > rank
        or not all(
            np.isfinite(x).all() for x in (left, right, direction, base_dose, fraction)
        )
        or fraction < 0
    ):
        raise ValueError(
            "expected finite values, a nonnegative step and an ordinary edit within the rank bound"
        )
    if not fraction or not base_dose:
        return left.copy(), right.copy(), base_dose
    trial = left.astype("f8") @ right.astype("f8")
    trial *= base_dose
    radius = np.linalg.norm(trial)
    if not radius:
        return left.copy(), right.copy(), base_dose
    rows_per_block = max(1, (1024 * 1024) // (trial.shape[1] * trial.itemsize))
    blocks = range(0, len(trial), rows_per_block)
    grad_norm = np.linalg.norm(direction)
    scale = 1.0
    if not np.isfinite(grad_norm) or grad_norm < np.sqrt(np.finfo(float).tiny):
        # Direct sums of squares underflow or overflow at extreme scales.
        # Scale only in this case to preserve the published arithmetic otherwise.
        scale = max(abs(direction.min()), abs(direction.max()))
        if not scale:
            return left.copy(), right.copy(), base_dose
        squared_norm = 0.0
        for start in blocks:
            part = direction[start:start + rows_per_block] / scale
            squared_norm += np.einsum("ij,ij->", part, part)
        grad_norm = np.sqrt(squared_norm)

    step = fraction * radius / grad_norm
    for start in blocks:
        rows = slice(start, start + rows_per_block)
        part = direction[rows] if scale == 1.0 else direction[rows] / scale
        trial[rows] += step * part
    u, s, vt = _leading_svd(trial, rank)
    if s[0]:
        s = s * min(1.0, radius / np.linalg.norm(s))
    return u.astype("f4"), (s[:, None] * vt).astype("f4"), 1.0


def refresh_edit(
    model,
    examples,
    base_edit,
    output,
    binding,
    *,
    fraction=0.125,
    base_dose=0.5,
    margin=None,
    sidecar=None,
):
    """Score native rivals at the deployed edit and save a projection-bound replacement NPZ.

    Examples use the same donor-selected (prefix, reference, positions) triples
    as the ordinary fit. Each program has unit total weight. The returned edit
    replaces the ordinary edit and carries its own deployment scale. The ordinary
    edit's binding selects the NF4 output-sidecar or the physical weight merge.
    An explicit sidecar flag must agree with that binding.
    """
    from . import native
    from .capture import edited_model

    base_edit, output = Path(base_edit), Path(output)
    if base_edit.resolve() == output.resolve():
        raise ValueError("the refreshed edit needs its own output path")
    if not np.isfinite([fraction, base_dose]).all() or fraction < 0:
        raise ValueError("the step must be nonnegative and both step and dose must be finite")
    bound_sidecar = binding.get("base_precision") == "nf4-group64-bf16-resident"
    if sidecar is not None and (type(sidecar) is not bool or sidecar != bound_sidecar):
        raise ValueError("the sidecar flag differs from the ordinary edit's precision binding")
    # Deploy and identify the same snapshot if another process replaces the file.
    base_bytes = base_edit.read_bytes()
    with np.load(BytesIO(base_bytes), allow_pickle=False) as data:
        source = json.loads(str(data["binding"].item()))
        if not source or binding != source or "deployment_dose" in data:
            raise ValueError(
                "use the original fit and its matching model, training, selector and roster"
            )
        info = json.loads(str(data["metrics"].item()))
        if info.get("reader_objective") != "ridge":
            raise ValueError(
                "rival refresh requires an ordinary squared-shortfall DGME fit"
            )
        left, right = data["left"], data["right"]
        weights = np.asarray(data["weights"], dtype=np.float64) if "weights" in data else None
        if info.get("position_weighting") == "explicit" and weights is None:
            raise ValueError("the ordinary fit is missing its explicit position weights")
        if weights is not None and (weights.ndim != 1 or not np.isfinite(weights).all() or (weights < 0).any()):
            raise ValueError("invalid explicit position weights in the ordinary fit")
    margin = info["target_margin"] if margin is None else margin
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError("the target margin must be finite and positive")
    # BLAS accumulates each program directly into this Fortran-order buffer.
    gradient = np.zeros((left.shape[0], right.shape[1]), dtype=np.float64, order="F")
    n_programs = n_positions = 0
    roster_hash = hashlib.sha256()
    with edited_model(model, BytesIO(base_bytes), dose=base_dose):
        for item in examples:
            batch = native.collect(model, [item], rms_tangent=True, roster_hash=roster_hash)
            x, d, gap = (batch[k].numpy() for k in ("x", "d", "m"))
            shortfall = np.maximum(margin - gap, 0)
            if weights is None:
                weighted = shortfall / len(gap)
            else:
                mass = weights[n_positions:n_positions + len(gap)]
                if len(mass) != len(gap) or not np.isclose(mass.sum(), 1., rtol=1e-8, atol=1e-10):
                    raise ValueError("stored position weights do not match the refresh program")
                weighted = shortfall * mass
            weighted_x = x * weighted[:, None]
            gradient = linalg.blas.dgemm(1.0, d.T, weighted_x, beta=1.0, c=gradient, overwrite_c=True)
            n_programs += 1
            n_positions += len(gap)
    if not n_programs:
        raise ValueError("the donor-selected roster is empty")
    if n_programs != info.get("programs", n_programs) or n_positions != info.get("positions", n_positions):
        raise ValueError("the refresh program or marked-position count differs from the ordinary fit")
    if weights is not None and len(weights) != n_positions:
        raise ValueError("stored position weights cover a different number of rows")
    token_digest = roster_hash.hexdigest()
    if "token_roster_sha256" in info and info["token_roster_sha256"] != token_digest:
        raise ValueError("refresh token sequences or selected positions differ from the ordinary fit")
    u, c, dose = project_factors(
        left,
        right,
        gradient,
        base_dose=base_dose,
        fraction=fraction,
        rank=info["requested_rank"],
    )
    stats = {
        "method": "rival-update",
        "requested_rank": info["requested_rank"],
        "step_fraction": fraction,
        "base_dose": base_dose,
        "deployment_dose": dose,
        "target_margin": margin,
        "application": "output-sidecar" if bound_sidecar else "weight-merge",
        "programs": n_programs,
        "marked_positions": n_positions,
        "token_roster_sha256": token_digest,
        "position_weighting": "uniform" if weights is None else "explicit",
        "initial_edit_sha256": hashlib.sha256(base_bytes).hexdigest(),
    }
    save_npz(
        output,
        left=u,
        right=c,
        deployment_dose=dose,
        binding=json.dumps(binding, allow_nan=False),
        metrics=json.dumps(stats, allow_nan=False),
    )
    return stats
