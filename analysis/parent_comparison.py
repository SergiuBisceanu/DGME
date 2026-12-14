"""Reproduce the two parent comparisons and the stopping evidence for Tables 3 and A8."""

import csv
import json
from collections import Counter
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def recount(rows, tasks):
    parents = {}
    fitted = {}
    for row in rows:
        arm = row["method"]
        if arm not in {"parent", "dgme16"} or int(row.get("budget", 2048)) != 2048:
            continue
        task = row["task"]
        key = (task, row["draw"])
        passed = int(row["passed"])
        if passed not in {0, 1} or row["stop"] not in {"eos", "limit"}:
            raise ValueError("Invalid pass indicator or stop reason")
        if arm == "parent":
            if task in parents:
                raise ValueError("Repeated parent verdict")
            parents[task] = passed
        elif key in fitted:
            raise ValueError("Repeated problem and draw")
        else:
            fitted[key] = (passed, row["stop"])
    draws = {d for _, d in fitted}
    if len(parents) != tasks or len(draws) != 3 or set(fitted) != {(t, d) for t in parents for d in draws}:
        raise ValueError("Incomplete panel")
    gains = sum(ok > parents[t] for (t, _), (ok, _) in fitted.items())
    losses = Counter(stop for (t, _), (ok, stop) in fitted.items() if ok < parents[t])
    return gains, losses["eos"], losses["limit"]


def main():
    with (BENCH / "evidence/private-code.csv").open(newline="") as stream:
        private = recount(csv.DictReader(stream), 128)
    routed = recount(json.loads((BENCH / "second_moe/outcomes.json").read_bytes()), 48)
    if private != (20, 22, 0) or routed != (6, 11, 0):
        raise ValueError("Parent comparison disagrees with the audited data")
    print("DGME 16 vs. parent at 2,048 tokens     Gains    Losses at EOS    Losses at cap")
    for label, (gains, eos, cap) in (("35B, private", private), ("30B, LeetCode", routed)):
        print(f"{label:<35} {gains:>7} {eos:>16} {cap:>16}")


if __name__ == "__main__":
    main()
