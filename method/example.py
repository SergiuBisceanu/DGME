"""Fit three ranks and two LP variants on the same small synthetic feature cache."""

import argparse
from pathlib import Path

import numpy as np

from .binary import fit_binary_edit
from .fit import fit_token_edit, save_npz


def example_cache():
    """Each of eight synthetic examples has eight target-token positions."""
    rng = np.random.default_rng(42)
    return dict(
        x=rng.normal(size=(64, 18)),
        d=rng.normal(size=(64, 20)),
        m=rng.normal(size=64),
        example=np.repeat(np.arange(8), 8),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-cache", type=Path, help="save the numerical example as a fit-ready NPZ")
    args = parser.parse_args()
    cache = example_cache()
    if args.save_cache:
        save_npz(args.save_cache, **cache)

    left, right, _ = fit_binary_edit(
        [[1.0]], [-1.0], [1.0], [1.0, 1.0], target=2.0, multiplier=1.0, protected=[[1.0, 0.0]]
    )
    print(
        f"Binary example: a unit input moves the chosen gap by {(np.array([1.0, 1.0]) @ left @ right).item():.2f}."
    )
    print("Synthetic coding cache, 8 examples and 64 positions, unit dose")
    print(f"{'Objective':10} {'Rank':>4} {'Actual':>6} {'Mean hinge':>12} {'Update norm':>12}")
    x, d, m, ids = (cache[k] for k in ("x", "d", "m", "example"))
    for rank, objective in [(1, "ridge"), (8, "ridge"), (16, "ridge"), (8, "lp"), (8, "lp_norm")]:
        u, reader, metrics = fit_token_edit(x, d, m, ids, rank, objective=objective)
        gains = np.sum((d @ u) * (x @ reader.T), axis=1)
        mean_hinge = np.mean(np.maximum(2.0 - m - gains, 0.0))
        print(
            f"{objective:10} {rank:4} {metrics['numerical_rank']:6} {mean_hinge:12.6f} {metrics['frobenius_norm']:12.6f}"
        )


if __name__ == "__main__":
    main()
