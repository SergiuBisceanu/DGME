"""Recompute paired DGME results from the anonymous task outcomes bundled with this release."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

EVIDENCE = Path(__file__).resolve().parents[1] / "benchmarks/evidence"
PARENT = "parent"
BASELINES = {
    "private-code": [("dgme16", "lora16"), ("dgme16", PARENT)],
    "private-short": [("dgme8", "lora8"), ("dgme16", "lora16")],
    "rank-budget": [
        ("dgme8", "lora8"),
        ("dgme16", "lora16"),
        ("dgme8", PARENT),
        ("dgme16", PARENT),
    ],
    "public-code": [
        ("dgme8", "lora8"),
        ("dgme16", "lora16"),
        ("dgme8", PARENT),
        ("dgme16", PARENT),
    ],
    "contest": [("dgme16", m) for m in (PARENT, "lora8", "lora16", "site_lora16")],
    "lp-choice-r1": [("lp", "ordinary")],
    "lp-choice-r3": [("lp", "ordinary")],
    "lp-size-r3": [("lp", "ordinary"), ("lp_norm", "ordinary"), ("lp_norm", "lp")],
    "lp-code": [("lp8", "ordinary8"), ("lp8", PARENT), ("ordinary8", PARENT)],
}


def require(test, error):
    if not test:
        raise ValueError(error)


def exact_interval(values):
    """Integer bootstrap distribution for one draw with differences in {-1,0,1}."""
    frequencies = Counter(map(int, values))
    n = len(values)
    dist = {0: 1}
    for _ in range(n):
        expanded = Counter()
        for a, w in dist.items():
            for b, f in frequencies.items():
                expanded[a + b] += w * f
        dist = expanded
    total = sum(dist.values())
    mass = 0
    limits = []
    for pts, m in sorted(dist.items()):
        mass += m
        for quantile in (25, 975)[len(limits) :]:
            if 1000 * mass >= quantile * total:
                limits.append(100 * pts / n)
    return limits


def interval(study, difference, strata, *, family_adjusted=False):
    n = len(difference)
    if study in {"lp-code", "rank-budget"}:
        return None
    if study == "public-code":
        return exact_interval(difference)
    if study == "private-short":
        groups = [
            [float(v) for v, s in zip(difference, strata) if s == label]
            for label in dict.fromkeys(strata)
        ]
        rng = random.Random(652133)
        values = sorted(
            100 * sum(sum(rng.choices(g, k=len(g))) for g in groups) / n
            for _ in range(20000)
        )
        return [values[499], values[19499]]
    seed = {"contest": 390177, "private-code": 202612092048}.get(study, 865187)
    rng = np.random.default_rng(seed)
    labels = ["Medium", "Hard"] if study == "contest" else sorted(set(strata))
    samples = []
    for label in labels:
        group = difference[np.array(strata) == label]
        samples.append(rng.choice(group, size=(20000, len(group))).sum(axis=1))
    tails = [1.25, 98.75] if family_adjusted else [2.5, 97.5]
    return np.percentile(100 * sum(samples) / n, tails).tolist()


def analyze(study, record, directory):
    path = directory / record["file"]
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"],
        "Grade ledger checksum differs",
    )
    with path.open(newline="") as f:
        raw = list(csv.DictReader(f))
    require(len(raw) == record["records"], "Grade ledger row count differs")
    rows = {}
    strata = {}
    for r in raw:
        t, d, a, b = (r[k] for k in ("task", "draw", "method", "budget"))
        key = t, d, a, b
        require(
            key not in rows
            and r["passed"] in ("0", "1")
            and (a == PARENT) == (d == "shared")
            and strata.setdefault(t, r["stratum"]) == r["stratum"],
            "Invalid task, arm or draw",
        )
        if b == "choice":
            require(
                not r["stop"] and not r["steps"],
                "Choice record contains a generation length",
            )
        else:
            require(
                r["stop"] in ("eos", "limit")
                and 0 < int(r["steps"]) <= int(b)
                and (r["stop"] != "limit" or int(r["steps"]) == int(b)),
                "Invalid generated length or stop",
            )
        rows[key] = r
    tasks = sorted(strata)
    draws = sorted({r["draw"] for r in raw} - {"shared"})
    arms = sorted({r["method"] for r in raw} - {PARENT})
    budgets = sorted(
        {r["budget"] for r in raw}, key=lambda b: 0 if b == "choice" else int(b)
    )
    require(len(tasks) == record["tasks"] and arms and draws, "Invalid panel")
    expected = {
        (t, d, a, b)
        for t in tasks
        for a in [PARENT, *arms]
        for d in (["shared"] if a == PARENT else draws)
        for b in budgets
    }
    require(rows.keys() == expected, "Missing or unexpected paired study cell")

    def passed(task, draw, arm, budget):
        key = (task, "shared" if arm == PARENT else draw, arm, budget)
        return int(rows[key]["passed"])

    out = {}
    for b in budgets:
        counts = {}
        paired = {}

        for a in [PARENT, *arms]:
            for d in ["shared"] if a == PARENT else draws:
                vals = [rows[t, d, a, b] for t in tasks]
                z = {
                    "passed": sum(int(v["passed"]) for v in vals),
                    "tested": len(tasks),
                }
                if b != "choice":
                    z.update(
                        natural_passes=sum(
                            v["passed"] == "1" and v["stop"] == "eos" for v in vals
                        ),
                        capped=sum(v["stop"] == "limit" for v in vals),
                        mean_steps=sum(int(v["steps"]) for v in vals) / len(vals),
                    )
                counts[d + "/" + a] = z
        for a, c in BASELINES[study]:
            diffs = np.array(
                [
                    [passed(t, d, a, b) - passed(t, d, c, b) for d in draws]
                    for t in tasks
                ]
            )
            gain = int((diffs == 1).sum())
            loss = int((diffs == -1).sum())
            paired[a + "_minus_" + c] = {
                "gains": gain,
                "losses": loss,
                "ties": diffs.size - gain - loss,
                "paired_tasks": len(tasks),
                "draws": len(draws),
                "difference_pp": 100 * float(diffs.mean()),
                "ci95_pp": interval(
                    study, diffs.mean(axis=1), [strata[t] for t in tasks]
                ),
            }
            if study == "contest" and c in ("parent", "site_lora16"):
                paired[a + "_minus_" + c]["ci97_5_pp"] = interval(
                    study,
                    diffs.mean(axis=1),
                    [strata[t] for t in tasks],
                    family_adjusted=True,
                )
        out[b] = {"by_draw": counts, "paired": paired}
    return {
        "description": record["description"],
        "tasks": len(tasks),
        "draws": draws,
        "budgets": out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=sorted(BASELINES))
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.evidence / "manifest.json").read_text())
    studies = [args.study] if args.study else list(BASELINES)
    result = {k: analyze(k, manifest[k], args.evidence) for k in studies}
    if args.json:
        args.json.write_text(
            json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
    for obj in result.values():
        print(f"\n{obj['description']}")
        for budget, data in obj["budgets"].items():
            print(
                budget,
                " ".join(
                    f"{key}={v['passed']}/{v['tested']}"
                    for key, v in data["by_draw"].items()
                ),
            )
            for name, p in data["paired"].items():
                ci = p.get("ci97_5_pp", p["ci95_pp"])
                coverage = 97.5 if "ci97_5_pp" in p else 95
                band = (
                    ""
                    if ci is None
                    else f", {coverage}% interval [{ci[0]:.2f}, {ci[1]:.2f}]"
                )
                print(
                    f"  {name}: {p['difference_pp']:+.2f} pp{band}; {p['gains']} gains, {p['losses']} losses"
                )


if __name__ == "__main__":
    main()
