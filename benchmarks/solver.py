"""Time two DGME solver operations on synthetic arrays of the paper's 35B dimensions.

From the companion root: python benchmarks/solver.py --threads 1 --repeats 9
The model, data loading, model forwards and LP optimizer are outside these timings.
"""

import argparse
import os
from pathlib import Path
import sys

from linear_algebra import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.repeats < 3 or args.threads < 1:
        parser.error("use at least three repeats and a positive thread count")
    for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(args.threads)

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from method.lp import _column_correlations
    from method.rival import _leading_svd

    rng = np.random.default_rng(864)
    outputs, inputs, positions, rank = 2048, 512, 2205, 16
    # Each trial is a rank-16 base edit plus a full-rank gradient step.
    base = rng.normal(size=(outputs, rank)) @ rng.normal(size=(rank, inputs))
    trials = []
    for _ in range(2):
        direction = rng.normal(size=base.shape)
        trials.append(base + 0.125 * (np.linalg.norm(base) / np.linalg.norm(direction)) * direction)

    def full_svd(i):
        u, s, vt = np.linalg.svd(trials[i], full_matrices=False)
        return u[:, :rank], s[:rank], vt[:rank]

    def leading_svd(i):
        return _leading_svd(trials[i], rank)

    for i in range(2):
        u, s, vt = full_svd(i)
        left, singular, right = leading_svd(i)
        np.testing.assert_allclose((left * singular) @ right, (u * s) @ vt, rtol=1e-10, atol=1e-10)
    projections = measure(args.repeats, {"direct SVD": full_svd, "leading triplets": leading_svd})

    c, x = rng.normal(size=(positions, rank)), rng.normal(size=(positions, inputs))
    duals = rng.uniform(size=(2, positions))
    dense = (c[:, :, None] * x[:, None, :]).reshape(positions, rank * inputs)
    # The dense baseline has already paid for its design. Both timings measure
    # a single complete scan for violated dual constraints.
    functions = {"dense design": lambda i: dense.T @ duals[i],
                 "factored design": lambda i: _column_correlations(c, x, duals[i])}
    for i in range(2):
        np.testing.assert_allclose(functions["dense design"](i), functions["factored design"](i),
                                   rtol=1e-10, atol=1e-10)
    pricing = measure(args.repeats, functions)
    print(f"FP64 synthetic inputs, seed 864, {args.repeats} paired repetitions, {args.threads} thread(s) requested")
    print(f"Rival projection: {outputs} by {inputs}, rank {rank}")
    print(f"LP pricing: {positions} positions, rank {rank}, width {inputs}, dense design {dense.nbytes / 2**20:.1f} MiB")
    for name, result in (*projections.items(), *pricing.items()):
        print(f"{name:18s} {result['median_ms']:9.3f} ms")


if __name__ == "__main__":
    main()
