"""Recompute the four-way ARC study's native-choice counts and paired intervals."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("parent", "frozen1", "all1", "frozen3", "all3")
COMPARISONS = (
    ("all3", "parent"),
    ("all3", "frozen1"),
    ("all3", "frozen3"),
    ("all3", "all1"),
    ("all1", "frozen1"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(run):
    ledger = run / "choices.csv"
    with ledger.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {}
    parent_choices = {}
    labels = {}
    ids = {}
    for row in rows:
        source, draw, rotation = (int(row[k]) for k in ("source", "draw", "rotation"))
        key = (source, draw, rotation, row["arm"])
        y, pred = int(row["correct"]), int(row["predicted"])
        if key in data or y not in range(4) or pred not in range(4):
            raise ValueError("Malformed or duplicate choice")
        data[key] = int(y == pred)
        if row["arm"] == "parent":
            require(
                parent_choices.setdefault((source, rotation), pred) == pred,
                "Unedited prediction differs across training draws",
            )
        require(labels.setdefault(source, (y + rotation) % 4) == (y + rotation) % 4,
                "The correct answer changed across rotations or fits")
        require(ids.setdefault(source, row["arc_id"]) == row["arc_id"], "Source IDs differ across fits")
    require(len(set(ids.values())) == 192, "Expected 192 distinct ARC questions")
    expected = {
        (s, d, r, a)
        for s in range(192)
        for d in range(3)
        for r in range(2)
        for a in ARMS
    }
    require(set(data) == expected, "A question, training draw, rotation or arm is missing or unexpected")
    rng = np.random.default_rng(6079)
    strata = [[s for s in range(192) if labels[s] == label] for label in range(4)]
    require([len(g) for g in strata] == [48] * 4, "Expected 48 questions in each answer stratum")
    idx = np.concatenate(
        [rng.choice(g, size=(10000, len(g)), replace=True) for g in strata], axis=1
    )
    results = {"families": 192, "draws": 3, "per_draw_examples": 32, "by_view": {}}
    for r in (0, 1):
        split = {}
        preds = {
            a: np.array([[data[s, d, r, a] for d in range(3)] for s in range(192)])
            for a in ARMS
        }
        for a, pred in preds.items():
            diff = pred - preds["parent"]
            split[a] = {
                "correct": pred.sum(axis=0).tolist(),
                "mean_percent": float(100 * pred.mean()),
                "gains_vs_parent": (diff > 0).sum(axis=0).tolist(),
                "losses_vs_parent": (diff < 0).sum(axis=0).tolist(),
            }
        comparisons = {}
        for a, b in COMPARISONS:
            diff = (preds[a] - preds[b]).mean(axis=1) * 100
            low, high = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
            comparisons[a + "-" + b] = {
                "difference_pp": float(diff.mean()),
                "paired95_pp": [float(low), float(high)],
            }
        results["by_view"][str(r)] = {"arms": split, "contrasts": comparisons}
    results["score_sha256"] = hashlib.sha256(ledger.read_bytes()).hexdigest()
    receipt = json.loads((run / "fit-receipt.json").read_bytes())
    pins = json.loads((HERE / "inputs.json").read_bytes())
    for name in ("model_revisions", "model_files", "arc_sha"):
        require(pins[name] == receipt[name], "Fit provenance differs for " + name)
    require(receipt["protocol_sha256"] == hashlib.sha256((HERE / "protocol.txt").read_bytes()).hexdigest(),
            "Fit protocol checksum differs")
    excluded = set(pins["excluded_ids"])
    require(not excluded.intersection(ids.values()), "Held-out set contains an excluded question")
    checks = receipt["merged_checks"]
    expected_checks = {(d, a) for d in range(3) for a in ARMS if a != "parent"}
    require(len(checks) == 12 and {(r["draw"], r["arm"]) for r in checks} == expected_checks,
            "Each fitted draw and arm needs one native merge check")
    require(all(r["native_rows"] == 8 and 0 <= r["max_logit_error"] < 0.001
                and r["realized_rank"] == int(r["arm"][-1]) for r in checks),
            "Native prediction or realized-rank check failed")
    sel = receipt["selected_ids"]
    require(len(sel) == 3 and all(len(group) == 32 for group in sel), "Expected three 32-question draws")
    train = {s for group in sel for s in group}
    require(len(train) == 96 and not (set(ids.values()) | excluded).intersection(train),
            "Training draws overlap, reuse a held-out question, or include an excluded question")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="directory written by run.py"
    )
    parser.add_argument(
        "--exact",
        action="store_true",
        help="also require the reference choices, aggregate results and factor archive",
    )
    args = parser.parse_args()
    result = summarize(args.run)
    if args.exact and result != json.loads((HERE / "results.json").read_bytes()):
        raise ValueError(
            "Fresh choices or reported results differ from the historical numerical build"
        )
    if args.exact:
        expected = json.loads((HERE / "environment.json").read_bytes())[
            "factors_sha256"
        ]
        if (
            hashlib.sha256((args.run / "factors.npz").read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(
                "Fresh fitted factors differ from the historical numerical build"
            )
    print(json.dumps(result, indent=2))
