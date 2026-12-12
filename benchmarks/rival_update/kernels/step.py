"""One fixed-rank DGME update after re-scoring the training prefixes.

The frozen output head has no token bias. hidden contains the final residuals
under the deployed DGME edit, before RMS normalization. inputs contains the
raw site inputs including any expert gate. For each training position, score
the whole vocabulary at this same edit, exclude the reference token and take
the highest remaining token. contrasts gives the reference minus rival rows
of the output head, multiplied coordinatewise by the RMS gain. margins gives
their post-RMS score differences. Within each program, weights sum to one.
"""

import numpy as np


def descent_direction(inputs, hidden, contrasts, margins, weights, *, target, epsilon):
    """Negative derivative of weighted half squared shortfall at the fitted edit."""
    inputs = np.asarray(inputs, dtype=np.float64)
    hidden = np.asarray(hidden, dtype=np.float64)
    contrasts = np.asarray(contrasts, dtype=np.float64)
    margins = np.asarray(margins, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if inputs.ndim != 2 or hidden.ndim != 2 or hidden.shape != contrasts.shape:
        raise ValueError("Expected one site input, residual, and output contrast per position")
    n, width = hidden.shape
    if (
        n == 0
        or width == 0
        or inputs.shape[0] != n
        or margins.shape != (n,)
        or weights.shape != (n,)
    ):
        raise ValueError("Training arrays have incompatible dimensions")
    if not all(np.isfinite(a).all() for a in (inputs, hidden, contrasts, margins, weights)):
        raise ValueError("Training arrays must be finite")
    if epsilon <= 0 or not np.isfinite(epsilon) or not np.isfinite(target) or np.any(weights < 0):
        raise ValueError("Expected a finite target, positive RMS epsilon and nonnegative weights")

    rms_squared = (hidden * hidden).mean(axis=1) + epsilon
    # m = d.h/s. The second term differentiates the input-dependent RMS denominator.
    gap_derivative = contrasts / np.sqrt(rms_squared)[:, None]
    gap_derivative -= (margins / (width * rms_squared))[:, None] * hidden
    shortfall = np.maximum(0.0, target - margins)
    return gap_derivative.T @ ((weights * shortfall)[:, None] * inputs)


def projected_step(deployed, direction, *, rank, fraction):
    """Form one candidate in the same rank and Frobenius-norm budget as the baseline.

    deployed is the delta after the original dose and must already have rank at most rank.
    With a zero step the caller should reuse the original factors for deployment.
    """
    base = np.asarray(deployed, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    if base.ndim != 2 or base.shape != direction.shape or not 1 <= rank <= min(base.shape):
        raise ValueError("Invalid rank or matrix shapes")
    if (
        not np.isfinite(base).all()
        or not np.isfinite(direction).all()
        or not np.isfinite(fraction)
        or fraction < 0
    ):
        raise ValueError("Step inputs must be finite and the fraction nonnegative")
    radius = np.linalg.norm(base)
    gradient_norm = np.linalg.norm(direction)
    if fraction == 0 or radius == 0 or gradient_norm == 0:
        return base.copy()
    trial = base + (fraction * radius / gradient_norm) * direction
    left, singular, right = np.linalg.svd(trial, full_matrices=False)
    singular = singular[:rank]
    scale = radius / max(radius, np.linalg.norm(singular))
    return (left[:, :rank] * (scale * singular)) @ right[:rank]
