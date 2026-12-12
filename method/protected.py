"""Fit a fixed-writer reader while limiting movement on correct parent programs."""
import numpy as np

from .fit import _certified_reader


def _program_weights(ids, n):
    ids = np.asarray(ids)
    if ids.shape != (n,) or not n or ids.dtype.kind not in "iu":
        raise ValueError("one integer program ID is required for every row")
    _, groups, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return 1.0 / counts[groups]


def anchor_covariance(inputs, programs):
    """Trace-normalized second moment, with equal total weight per program."""
    x = np.asarray(inputs, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite, normalized effective inputs at anchor positions")
    weights = _program_weights(programs, len(x))
    moment = x.T @ (weights[:, None] * x)
    scale = np.trace(moment) / x.shape[1]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("anchor inputs have zero or nonfinite mean squared norm")
    return moment / scale


def protected_reader(x, d, margins, programs, left, ordinary, rho, anchor_x, anchor_programs):
    """Choose the strongest registered penalty retaining 95% of the half-dose training gain.

    x and anchor_x contain gate-adjusted inputs divided by the parent RMS scale.
    left and ordinary are the saved ordinary writer and reader. Return the selected
    FP32 reader and diagnostics. All grid choices use training prefixes alone.
    """
    x, d, margins, left, ordinary = (np.asarray(v, dtype=np.float64)
                                     for v in (x, d, margins, left, ordinary))
    if (x.ndim != 2 or d.ndim != 2 or len(d) != len(x) or margins.shape != (len(x),)
            or left.ndim != 2 or left.shape[0] != d.shape[1] or left.shape[1] < 1
            or ordinary.shape != (left.shape[1], x.shape[1]) or not np.isfinite(rho) or rho <= 0
            or not all(np.isfinite(v).all() for v in (x, d, margins, left, ordinary))):
        raise ValueError("incompatible feature rows, ordinary factors, margins, or ridge")
    gram = anchor_covariance(anchor_x, anchor_programs)
    if gram.shape[0] != x.shape[1]:
        raise ValueError("anchor and training inputs must have the same width")
    writer_gram = left.T @ left
    if not np.allclose(writer_gram, np.eye(left.shape[1]), rtol=0, atol=1e-6):
        raise ValueError("the fixed writers must be orthonormal")
    weights = _program_weights(programs, len(x))
    projected = d @ left
    deficit = 2.0 - margins

    def residual(reader, dose):
        shift = np.sum(projected * (x @ reader.T), axis=1)
        return np.maximum(deficit - dose * shift, 0.0)

    def objective(flat, strength):
        reader = flat.reshape(ordinary.shape)
        errors = residual(reader, 1.0)
        drift = (writer_gram @ reader) @ gram
        quadratic = np.sum(reader * (reader + strength * drift))
        value = 0.5 * (weights @ errors**2 + rho * quadratic)
        gradient = rho * (reader + strength * drift) - (projected.T * (weights * errors)) @ x
        return float(value), gradient.ravel()

    def energy(reader):
        return float(np.sum(reader * ((writer_gram @ reader) @ gram)))

    parent_loss = 0.5 * (weights @ np.maximum(deficit, 0.0)**2)
    ordinary_gain = parent_loss - 0.5 * (weights @ residual(ordinary, 0.5)**2)
    _, ordinary_gradient = objective(ordinary.ravel(), 0.0)
    bound = float(ordinary_gradient @ ordinary_gradient / (2 * rho))
    if not np.isfinite(bound) or bound > 1e-5 * (1 + parent_loss):
        raise ValueError("the supplied ordinary reader does not fit this training objective")
    trials = []
    for strength in ((1.0, 0.25, 0.0625, 0.015625, 0.00390625, 0.0) if ordinary_gain > 0 else (0.0,)):
        if strength:
            fitted, _, bound = _certified_reader(
                lambda flat: objective(flat, strength), ordinary.ravel(), rho, parent_loss
            )
            reader = fitted.reshape(ordinary.shape).astype("float32")
        else:
            reader = ordinary.astype("float32")
            bound = float(ordinary_gradient @ ordinary_gradient / (2 * rho))
        applied = reader.astype("float64")
        loss = float(0.5 * (weights @ residual(applied, 0.5)**2))
        retained = float((parent_loss - loss) / ordinary_gain) if ordinary_gain > 0 else None
        trials.append(dict(strength=strength, retained_gain_fraction=retained, training_loss=loss))
        if not strength or retained >= 0.95:
            return reader, dict(selected_strength=strength, trials=trials, gap_bound=bound,
                                ordinary_energy=energy(ordinary), selected_energy=energy(applied))
    raise RuntimeError("registered zero-penalty fallback missing")
