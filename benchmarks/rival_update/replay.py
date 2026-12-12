"""Recompute the paired pass counts and registered function-cluster intervals."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("dgme16", "rival_dgme16", "site_lora16")
CONTRASTS = (("rival_dgme16", "dgme16"), ("rival_dgme16", "site_lora16"), ("dgme16", "site_lora16"))


def require(value, message):
    if not value:
        raise ValueError(message)


def summarize(rows, study):
    tasks = study["tasks"]
    draws = study["draws"]
    expected = {
        (task["id"], draw, arm, budget)
        for task in tasks
        for draw in draws
        for arm in ARMS
        for budget in (512, 2048)
    }
    data = {}
    for r in rows:
        k = (r["task"], r["draw"], r["arm"], int(r["cap"]))
        require(k not in data and r["passed"] in ("0", "1"), "Duplicate or invalid grade")
        data[k] = int(r["passed"])
    require(set(data) == expected, "Expected a complete matched study at both budgets")
    rng = np.random.Generator(np.random.PCG64(study["bootstrap_seed"]))
    samples = []
    for stratum in study["stratum_order"]:
        ids = [i for i, t in enumerate(tasks) if t["stratum"] == stratum]
        require(ids, "Empty stratum")
        samples.append(rng.choice(ids, size=(20000, len(ids)), replace=True))
    indices = np.concatenate(samples, axis=1)
    require(indices.shape == (20000, len(tasks)), "Unregistered task stratum")
    result = {}
    for cap in (512, 2048):
        totals = {}
        contrasts = {}
        for arm in ARMS:
            pairs = {draw: sum(data[t["id"], draw, arm, cap] for t in tasks) for draw in draws}
            totals[arm] = {
                "passed": sum(pairs.values()),
                "denominator": len(tasks) * len(draws),
                "per_draw": pairs,
            }
        for first, second in CONTRASTS:
            delta = np.array(
                [
                    [data[t["id"], d, first, cap] - data[t["id"], d, second, cap] for d in draws]
                    for t in tasks
                ]
            )
            adjusted = first == "rival_dgme16" and cap == 2048
            limits = (1.25, 98.75) if adjusted else (2.5, 97.5)
            replicates = 100.0 * delta.mean(axis=1)[indices].mean(axis=1)
            contrasts[first + "-minus-" + second] = {
                "first_only": int((delta > 0).sum()),
                "second_only": int((delta < 0).sum()),
                "delta_pp": float(100 * delta.mean()),
                "interval_pp": np.percentile(replicates, limits).tolist(),
                "confidence_percent": 97.5 if adjusted else 95.0,
            }
        result[str(cap)] = {"arms": totals, "contrasts": contrasts}
    return result


def check(observed, expected):
    for cap, score in observed.items():
        require(expected[cap]["arms"] == score["arms"], "Arm count or draw total differs")
        for pair, x in score["contrasts"].items():
            other = expected[cap]["contrasts"][pair]
            for k, v in x.items():
                require(
                    np.allclose(v, other[k], rtol=0, atol=1e-10),
                    f"Paired result differs for {cap}/{pair}/{k}",
                )


def replay(study):
    spec = json.loads((HERE / (study + ".json")).read_bytes())
    ledger = HERE / (study + "-grades.csv.gz")
    require(
        hashlib.sha256(ledger.read_bytes()).hexdigest() == spec["ledger_sha256"],
        "Ledger checksum changed",
    )
    with gzip.open(ledger, "rt", encoding="utf-8", newline="") as stream:
        result = summarize(csv.DictReader(stream), spec)
    check(result, spec["expected"])
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("studies", nargs="*", metavar="STUDY")
    args = cli.parse_args()
    choices = args.studies or [
        s for s in ("private", "external") if (HERE / (s + ".json")).exists()
    ]
    require(all(s in ("private", "external") for s in choices), "Expected private or external")
    for s in choices:
        print(s, json.dumps(replay(s), sort_keys=True, indent=2))
