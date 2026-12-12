"""Optional tinygrad CPU implementation of the initial margin-gradient product."""

import numpy as np


def fused_contraction(left, right):
    """Express an M-by-K times K-by-N product as a lazy multiply and reduction."""
    m, k = left.shape
    k2, n = right.shape
    if k != k2:
        raise ValueError("Incompatible contraction dimensions")
    return (left.reshape(m, 1, k) * right.T.reshape(1, n, k)).sum(axis=-1)


def tinygrad_cpu(left, right):
    try:
        from tinygrad import Tensor
    except ImportError as error:
        raise ImportError(
            "Install the kernels extra to select the tinygrad CPU product"
        ) from error
    a = Tensor(np.ascontiguousarray(left, dtype=np.float64), device="CPU")
    b = Tensor(np.ascontiguousarray(right, dtype=np.float64), device="CPU")
    result = fused_contraction(a, b).numpy()
    if result.dtype != np.float64 or not np.isfinite(result).all():
        raise ArithmeticError("Invalid FP64 initial gradient")
    return result
