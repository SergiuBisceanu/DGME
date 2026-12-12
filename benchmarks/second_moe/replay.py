"""Reproduce the routed-MoE table, or grade native programs in a pinned WASI guest."""

import argparse
from functools import lru_cache
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from records import (
    ARMS,
    DRAWS,
    HERE,
    SHARED,
    from_native,
    key,
    panel,
    read,
    require,
    sha,
    verify_registration,
)

CONTROLS = ("parent", "attention_lora16", "site_lora16")


def verify_rows(rows):
    tasks = panel()
    keys = {(t["id"], "parent", None) for t in tasks}
    keys.update((t["id"], a, d) for t in tasks for a in ARMS[1:] for d in DRAWS)
    require(
        len(rows) == len(keys) and {key(r) for r in rows} == keys,
        "Incomplete or repeated rows",
    )
    tags = {t["id"]: t["stratum"] for t in tasks}
    for r in rows:
        require(
            r["stratum"] == tags[r["task"]] and type(r["passed"]) is bool,
            "Invalid outcome or difficulty",
        )
        require(
            r["stop"] in ("eos", "limit")
            and type(r["steps"]) is int
            and 1 <= r["steps"] <= 2048
            and (r["stop"] != "limit" or r["steps"] == 2048),
            "Invalid termination",
        )
        clocks = (r["ttft_s"], r["after_first_s"], r["elapsed_s"])
        require(
            all(type(t) in (float, int) and isfinite(t) and t >= 0 for t in clocks)
            and r["elapsed_s"] > 0
            and isclose(r["ttft_s"] + r["after_first_s"], r["elapsed_s"], rel_tol=1e-12),
            "Invalid decode timing",
        )
    return tasks


def arm_totals(rows):
    by_arm = {}
    for arm in ARMS:
        cells = [r for r in rows if r["method"] == arm]
        by_arm[arm] = dict(
            passing=sum(r["passed"] for r in cells),
            evaluations=len(cells),
            unique_problems=len({r["task"] for r in cells}),
            cap_hits=sum(r["stop"] == "limit" for r in cells),
            passing_at_cap=sum(r["stop"] == "limit" and r["passed"] for r in cells),
            eos_failures=sum(r["stop"] == "eos" and not r["passed"] for r in cells),
            total_decode_s=sum(r["elapsed_s"] for r in cells),
            total_decode_steps=sum(r["steps"] for r in cells),
        )
    return by_arm


def summarize(rows):
    """Average over fixed training draws within each problem before resampling problems."""
    tasks = verify_rows(rows)
    ledger = {key(r): r["passed"] for r in rows}
    by_arm = arm_totals(rows)
    diff = np.array(
        [
            [
                [
                    int(ledger[t["id"], "dgme16", d])
                    - int(ledger[t["id"], c, None if c == "parent" else d])
                    for c in CONTROLS
                ]
                for d in DRAWS
            ]
            for t in tasks
        ]
    )
    task_effect = diff.mean(axis=1)
    levels = np.array([t["stratum"] for t in tasks])
    reg = read(HERE / "protocol-data.json")
    rng = np.random.default_rng(reg["stratum_bootstrap_seed"])
    boot = np.zeros((reg["bootstrap_replicates"], len(CONTROLS)))
    for level in ("Easy", "Medium", "Hard"):
        group = task_effect[levels == level]
        boot += group[rng.integers(len(group), size=(len(boot), len(group)))].sum(
            axis=1
        )
    boot *= 100 / len(tasks)
    comparisons = {}
    for j, c in enumerate(CONTROLS):
        x = diff[:, :, j]
        stat = dict(
            gains=int((x == 1).sum()),
            losses=int((x == -1).sum()),
            pairs=int(x.size),
            gain_pp=100 * int(x.sum()) / x.size,
        )
        for k, conf in (
            ("ci95_pp", 0.95),
            ("ci_bonferroni_pp", 1 - 0.05 / len(CONTROLS)),
        ):
            tail = (1 - conf) / 2
            stat[k] = np.quantile(
                boot[:, j], (tail, 1 - tail), method="linear"
            ).tolist()
        comparisons[c] = stat
    return dict(
        by_arm=by_arm,
        dgme_minus=comparisons,
        complete_problems=len(tasks),
        matched_problem_draws=len(tasks) * len(DRAWS),
        status="full",
    )


def table_rows(rows, fits):
    expected = {(d, a) for d in DRAWS for a in ARMS[1:]}
    require(
        len(fits) == len(expected)
        and {(f["draw"], f["method"]) for f in fits} == expected,
        "Incomplete fit costs",
    )
    for fit in fits:
        seconds, capture = fit["fit_seconds"], fit["capture_seconds"]
        require(
            all(type(t) in (float, int) and isfinite(t) for t in (seconds, capture))
            and 0 <= capture < seconds
            and (fit["method"] != "attention_lora16" or capture == 0),
            "Invalid fit or capture time",
        )
    for draw in DRAWS:
        shared = [f["capture_seconds"] for f in fits if f["draw"] == draw and f["method"] != "attention_lora16"]
        require(shared[0] == shared[1] > 0, "Inconsistent shared capture time")

    verify_rows(rows)
    by_arm = arm_totals(rows)
    output = {}
    for arm in ARMS:
        a = by_arm[arm]
        output[arm] = dict(
            passes=a["passing"],
            evaluations=a["evaluations"],
            rate_pct=100 * a["passing"] / a["evaluations"],
            capped=a["cap_hits"],
            mean_answer_seconds=a["total_decode_s"] / a["evaluations"],
            mean_fit_seconds=None
            if arm == "parent"
            else mean(f["fit_seconds"] for f in fits if f["method"] == arm),
        )
    return output


def regrade(rows, tokens, fixtures_path, tokenizer_path, wasi_dir, compare):
    sys.path.insert(0, str(SHARED))
    import guest
    from grading import source_check
    from inputs import canonical
    from tokenizers import Tokenizer

    require(
        sha(tokenizer_path)
        == read(HERE / "model-pins.json")["files"]["tokenizer.json"],
        "Use the registered tokenizer",
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    fixtures = read(fixtures_path)
    tasks = panel()
    require(set(fixtures) == {t["id"] for t in tasks}, "Missing test fixtures")
    for t in tasks:
        f = fixtures[t["id"]]
        require(
            f["method"] == t["entry_point"]
            and hashlib.sha256(canonical(f["cases"])).hexdigest() == t["cases_sha256"],
            "Unexpected test cases for " + t["id"],
        )
    guest.RUNTIME = wasi_dir.resolve()
    guest.machine.cache_clear()
    guest.machine()

    @lru_cache(maxsize=480)
    def grade(task, text):
        f = fixtures[task]
        return source_check(text, f["method"], f["cases"])["passed"]

    traces = {key(t): t["token_ids"] for t in tokens}
    require(
        len(traces) == len(tokens) == len(rows)
        and set(traces) == {key(r) for r in rows},
        "Incomplete generated traces",
    )
    result = []
    eos = set(read(HERE / "protocol.json")["eos_ids"])
    vocab_size = tokenizer.get_vocab_size()
    for r in rows:
        ids = traces[key(r)]
        require(
            len(ids) + (r["stop"] == "eos") == r["steps"]
            and all(
                type(v) is int and 0 <= v < vocab_size and v not in eos for v in ids
            ),
            "Invalid native token trace",
        )
        verdict = grade(r["task"], tokenizer.decode(ids, skip_special_tokens=False))
        if compare:
            require(verdict == r["passed"], f"Different grade for {key(r)}")
        result.append(dict(r, passed=verdict))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="Registered tokenizer.json")
    parser.add_argument("--wasi-dir", type=Path)
    parser.add_argument(
        "--new-fit", type=Path, help="A complete new run.py output directory"
    )
    args = parser.parse_args()
    grade_inputs = args.fixtures, args.tokenizer, args.wasi_dir
    if (args.new_fit or any(grade_inputs)) and not all(grade_inputs):
        parser.error("Supply --fixtures, --tokenizer and --wasi-dir together")
    verify_registration()
    if args.new_fit:
        outcomes, fits = from_native(args.new_fit)
        tokens = outcomes
    else:
        outcomes, fits = read(HERE / "outcomes.json"), read(HERE / "fits.json")
        tokens = read(HERE / "traces.json") if all(grade_inputs) else None
    if all(grade_inputs):
        outcomes = regrade(outcomes, tokens, *grade_inputs, compare=not args.new_fit)
    metrics = summarize(outcomes)
    if not args.new_fit:
        saved = read(HERE / "receipts.json")["summary"].copy()
        saved.pop("protocol")
        # Collection order of the native grader differs by draw on alternate problems.
        for arm in ARMS:
            require(
                isclose(
                    metrics["by_arm"][arm]["total_decode_s"],
                    saved["by_arm"][arm]["total_decode_s"],
                    rel_tol=1e-14,
                ),
                "Decode clock disagrees",
            )
            saved["by_arm"][arm]["total_decode_s"] = metrics["by_arm"][arm][
                "total_decode_s"
            ]
        require(
            saved == metrics,
            "Counts or paired intervals disagree with the original scorer",
        )
    print(json.dumps(dict(**metrics, table=table_rows(outcomes, fits)), indent=2))


if __name__ == "__main__":
    main()
