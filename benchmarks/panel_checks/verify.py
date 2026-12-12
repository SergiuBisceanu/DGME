"""Recompute paired effects and intervals from anonymous, archived held-out verdicts."""

import csv
import gzip
import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPLICATES = 20_000
PYTHON_BOOTSTRAP = {"donor24", "direct24", "placement24"}


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def matched_differences(rows, first, second):
    """Average over fixed training draws within each function before resampling."""
    order = {row["item"]: int(row["order"]) for row in rows}
    items = sorted(order, key=order.get)
    outcomes = {(r["item"], r["method"], r["draw"]): int(r["pass"]) for r in rows}
    draws = sorted({row["draw"] for row in rows} - {"shared"})
    strata = {row["item"]: row["stratum"] for row in rows}

    def passed(item, method, draw):
        if (item, method, draw) in outcomes:
            return outcomes[item, method, draw]
        return outcomes[item, method, "shared"]

    groups = {}
    gains = losses = 0
    for item in items:
        difference = 0
        for draw in draws:
            change = passed(item, first, draw) - passed(item, second, draw)
            gains += change == 1
            losses += change == -1
            difference += change
        groups.setdefault(strata[item], []).append(difference / len(draws))
    return groups, gains, losses


@lru_cache(maxsize=1)
def python_resamples(sizes):
    """Replay the registered choices() calls; contrasts reuse the same sampled functions."""
    rng = random.Random(135719)
    n_items = sum(sizes)
    count = REPLICATES * n_items
    uniform = np.fromiter((rng.random() for _ in range(count)), float, count=count)
    uniform = uniform.reshape(REPLICATES, n_items)
    samples = []
    start = 0
    for size in sizes:
        # Within each replicate the original loop sampled one stratum at a time.
        end = start + size
        indices = (uniform[:, start:end] * size).astype(np.intp)
        indices.setflags(write=False)
        samples.append(indices)
        start = end
    return tuple(samples)


def registered_interval(groups, study, confidence):
    n_items = sum(map(len, groups.values()))
    sample = np.zeros(REPLICATES)
    if study in PYTHON_BOOTSTRAP:
        resamples = python_resamples(tuple(map(len, groups.values())))
        for group, indices in zip(groups.values(), resamples, strict=True):
            sample += np.asarray(group)[indices].sum(axis=1)
        require(confidence == 95, "The original coding interval has 95% coverage")
        bounds = [499, 19499]  # One-based order statistics 500 and 19,500.
        return 100 * np.partition(sample, bounds)[bounds] / n_items

    # The four-bit experiments used NumPy's RNG and processed each stratum in turn.
    binary = study.startswith("quant70m")
    rng = np.random.default_rng(20261210 if binary else 135719)
    for label in sorted(groups) if binary else groups:
        group = np.asarray(groups[label])
        indices = rng.integers(len(group), size=(REPLICATES, len(group)))
        sampled = group[indices]
        if binary:
            sample += sampled.sum(axis=1) / n_items
        else:
            sample += sampled.mean(axis=1) / len(groups)
    tail = (100 - confidence) / 200
    return 100 * np.quantile(sample, [tail, 1 - tail])


def estimate(rows, first, second, study, confidence):
    groups, gains, losses = matched_differences(rows, first, second)
    values = [value for group in groups.values() for value in group]
    effect = 100 * sum(values) / len(values)
    return effect, registered_interval(groups, study, confidence), gains, losses


def main():
    manifest = json.loads((HERE / "manifest.json").read_text())
    for study, spec in manifest["studies"].items():
        path = HERE / spec["file"]
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"],
            f"{study}: file digest changed",
        )
        with gzip.open(path, "rt", newline="") as stream:
            rows = list(csv.DictReader(stream))
        require(
            len(rows) == spec["decisions"]
            and len({r["item"] for r in rows}) == spec["items"],
            f"{study}: incomplete study",
        )
        keys = {(r["item"], r["method"], r["draw"], r["cap"]) for r in rows}
        require(
            len(keys) == len(rows) and all(r["pass"] in ("0", "1") for r in rows),
            f"{study}: duplicate or invalid decision",
        )
        for cap, contrasts in spec["contrasts"].items():
            subset = [r for r in rows if r["cap"] == cap]
            counts = {}
            for arm in sorted({r["method"] for r in subset}):
                cells = [int(r["pass"]) for r in subset if r["method"] == arm]
                counts[arm] = f"{sum(cells)}/{len(cells)}"
            print(f"{study} {cap}", counts)
            for contrast in contrasts:
                first, second = contrast["a"], contrast["b"]
                pp, interval, gains, losses = estimate(
                    subset, first, second, study, contrast["confidence"]
                )
                require(
                    np.isclose(pp, contrast["pp"], rtol=0, atol=1e-8)
                    and np.allclose(interval, contrast["interval"], rtol=0, atol=1e-8),
                    f"{study}/{cap} {first}-{second}: {pp}, {interval}, expected {contrast}",
                )
                print(
                    f"  {first} - {second}: {pp:+.2f} pp [{interval[0]:.2f}, {interval[1]:.2f}]; "
                    f"{gains} gains, {losses} losses"
                )
    print("All six panel ledgers and their registered paired contrasts verified.")


if __name__ == "__main__":
    main()
