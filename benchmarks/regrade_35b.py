"""Check 576 archived Qwen 35B answers. Supply all three paths to execute them in WASI."""

import argparse
from collections import Counter
import csv
import gzip
import io
import json
from pathlib import Path

from loreft.registration import SHARED, registered, require, sha, shared_metadata
from rival_update.trace_checks import CAPS, score, trace_index

ARMS = ("dgme16", "rival_dgme16", "site_lora16", "loreft16")
PINS = {
    "external-traces.json.gz": "d37424b9ffa7d514750c046d56cd9233d5009208c9c549c6f68105cfde50e1e0",
    "external.json": "c30e02636ac683b737d89f965d83721ec15e167f6bd7a13dad9405e3097888db",
}


def pinned(name, digest):
    data = (SHARED / name).read_bytes()
    require(sha(data) == digest, f"Changed file: {name}")
    return data


def archived_answers():
    study = json.loads(pinned("external.json", PINS["external.json"]))
    protocol = registered("protocol.json")
    outcomes = registered("outcomes.json")
    tasks = shared_metadata("external-inputs.json")["tasks"]
    names = [t["id"] for t in tasks]
    draws = study["draws"]
    require(
        len(set(names)) == len(names) == 48 and len(set(draws)) == len(draws) == 3
        and [t["id"] for t in study["tasks"]] == names == outcomes["problems"]
        and draws == protocol["draws"] == outcomes["training_draws"]
        and protocol["original_protocol"] == study["evidence_sha256"]["inference_protocol"],
        "Different problem set, training draws or generation protocol",
    )
    name = "external-traces.json.gz"
    additions = json.loads(gzip.decompress(pinned(name, PINS[name])))
    traces = registered("traces.json") + additions
    records = trace_index(traces, names, draws, ARMS)
    raw = gzip.decompress(pinned("external-grades.csv.gz", study["ledger_sha256"]))
    grades = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        key = row["task"], row["draw"], row["arm"]
        cap = int(row["cap"])
        require(
            key in records and key[2] in ARMS[:3] and cap in CAPS
            and (*key, cap) not in grades and row["passed"] in ("0", "1"),
            "Unexpected or duplicate grade",
        )
        trace = records[key]
        require(
            int(row["steps_at_cap"]) == min(cap, trace["steps"])
            and row["endpoint_stop"] == (trace["stop"] if trace["steps"] <= cap else "limit")
            and float(row["full_elapsed_s"]) == trace["elapsed_s"],
            f"Different stopping record for {key} at {cap}",
        )
        grades[*key, cap] = int(row["passed"])
    require(len(grades) == 864, "Incomplete three-method grade ledger")

    # The LoReFT study reused the same 144 DGME answers. Check them once.
    for arm in ("dgme16", "loreft16"):
        for cap in CAPS:
            matrix = outcomes["pass_indicators"][f"{arm}_{cap}"]
            for task, line in zip(names, matrix, strict=True):
                for draw, value in zip(draws, line, strict=True):
                    key = task, draw, arm, cap
                    require(value in (0, 1) and grades.setdefault(key, value) == value,
                            f"Inconsistent shared grade: {key}")
    require(len(grades) == len(records) * len(CAPS), "Incomplete grade coverage")
    return records, tasks, grades


def compare(actual, expected):
    require(actual.keys() == expected.keys(), "Different set of verdicts")
    errors = [k for k, v in expected.items() if actual[k] != v]
    if errors:
        raise ValueError(f"{len(errors)} changed verdicts, first difference at {errors[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "tokenizer", "wasi-dir"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    paths = args.fixtures, args.tokenizer, args.wasi_dir
    if any(paths) and not all(paths):
        parser.error("Provide --fixtures, --tokenizer and --wasi-dir together")
    records, tasks, expected = archived_answers()
    if all(paths):
        digest = shared_metadata("training.json")["model_sha256"]["tokenizer.json"]
        compare(score(records, tasks, *paths, digest), expected)
        print(f"All {len(expected):,} WASI verdicts match the recorded grades.")
    else:
        print(f"Checked {len(records)} traces and {len(expected):,} grade records. No answers executed.")
    totals = Counter((arm, cap) for (_, _, arm, cap), passed in expected.items() if passed)
    print("Passes per 144 evaluations at 512 and 2,048 tokens")
    for arm in ARMS:
        print(f"{arm:16s} {totals[arm, 512]:3d} {totals[arm, 2048]:3d}")


if __name__ == "__main__":
    main()
