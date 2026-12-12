"""Reproduce Table A6 from paired grades, or execute the archived Python answers in WASI."""

import argparse
import json
import math
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from registration import ARMS, registered, require, sha, shared_metadata


def summarize(tables, evidence):
    """Treat the problem as the resampling unit and keep all three fits together."""
    require(
        evidence["axes"] == ["problem", "training_draw"], "Unexpected evidence axes"
    )
    tasks = shared_metadata("external-inputs.json")["tasks"]
    require(
        evidence["problems"] == [t["id"] for t in tasks]
        and evidence["difficulties"] == [t["stratum"] for t in tasks]
        and evidence["training_draws"] == registered("protocol.json")["draws"],
        "Different problem, difficulty or draw order",
    )
    difficulty = np.asarray(evidence["difficulties"])
    result = {}
    for cap in (512, 2048):
        left, right = (np.asarray(tables[f"{arm}_{cap}"]) for arm in ARMS)
        for grades in (left, right):
            require(
                grades.shape == (48, 3) and np.isin(grades, [0, 1]).all(),
                "Invalid grade matrix",
            )
        diff = left.astype(int) - right.astype(int)
        rng = np.random.default_rng(20261211)
        boot = np.zeros(20000, dtype=int)
        for label in ("Easy", "Medium", "Hard"):
            group = diff[difficulty == label].sum(axis=1)
            boot += rng.choice(group, size=(len(boot), len(group))).sum(axis=1)
        result[str(cap)] = {
            "evaluations": int(diff.size),
            "passes": dict(zip(ARMS, (int(left.sum()), int(right.sum())))),
            "exclusive_passes": dict(
                zip(ARMS, (int((diff == 1).sum()), int((diff == -1).sum())))
            ),
            "difference_pp": 100 * int(diff.sum()) / diff.size,
            "paired_95_interval_pp": np.percentile(
                100 * boot / diff.size, [2.5, 97.5]
            ).tolist(),
        }
    return result


def regrade(fixtures_path, tokenizer_file, wasi_dir, traces, replacement=None):
    """Run pinned decoded traces against every registered case in the original grader."""
    import guest
    from grading import source_check
    from inputs import canonical
    from tokenizers import Tokenizer

    stored = registered("outcomes.json")
    spec = registered("protocol.json")
    tasks, draws = stored["problems"], stored["training_draws"]
    expected = shared_metadata("external-inputs.json")["tasks"]
    require(
        [t["id"] for t in expected] == tasks and draws == spec["draws"],
        "Different registered roster",
    )
    training = shared_metadata("training.json")
    require(
        sha(tokenizer_file.read_bytes()) == training["model_sha256"]["tokenizer.json"],
        "Tokenizer changed",
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    vocab = tokenizer.get_vocab_size()
    fixtures = json.loads(fixtures_path.read_bytes())
    require(set(fixtures) == set(tasks), "Incomplete task fixtures")
    for t in expected:
        fix = fixtures[t["id"]]
        require(
            fix["method"] == t["entry_point"]
            and sha(canonical(fix["cases"])) == t["cases_sha256"],
            "Different tests for " + t["id"],
        )
    guest.RUNTIME = wasi_dir.resolve()
    guest.machine.cache_clear()
    guest.machine()
    index = {(r["task"], r["draw"], r["arm"]): r for r in traces}
    require(
        len(index) == len(traces) and set(index) == set(product(tasks, draws, ARMS)),
        "Incomplete traces",
    )

    @lru_cache(maxsize=576)
    def grade(task, source):
        f = fixtures[task]
        return int(source_check(source, f["method"], f["cases"])["passed"])

    grades = {}
    for arm, cap in product(ARMS, (512, 2048)):
        matrix = []
        for task in tasks:
            line = []
            for draw in draws:
                r = index[task, draw, arm]
                ids, steps = r["token_ids"], r["steps"]
                valid_end = (r["stop"] == "eos" and len(ids) + 1 == steps) or (
                    r["stop"] == "limit" and len(ids) == steps == 2048
                )
                require(
                    type(steps) is int
                    and 1 <= steps <= 2048
                    and valid_end
                    and all(
                        type(t) is int and 0 <= t < vocab and t not in (248044, 248046)
                        for t in ids
                    ),
                    "Malformed decoding trace",
                )
                line.append(
                    grade(task, tokenizer.decode(ids[:cap], skip_special_tokens=False))
                )
            matrix.append(line)
        grades[f"{arm}_{cap}"] = matrix
    for arm in ARMS:
        if replacement and arm == "loreft16":
            continue
        for cap in (512, 2048):
            field = f"{arm}_{cap}"
            require(
                grades[field] == stored["pass_indicators"][field],
                "Changed outcome for " + field,
            )
    return grades


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--wasi-dir", type=Path)
    parser.add_argument(
        "--new-fit",
        type=Path,
        help="Grade a complete refit in place of the archived LoReFT traces",
    )
    args = parser.parse_args()
    paths = (args.fixtures, args.tokenizer, args.wasi_dir)
    if (any(paths) or args.new_fit) and not all(paths):
        parser.error("Provide --fixtures, --tokenizer and --wasi-dir together")
    evidence = registered("outcomes.json")
    traces = registered("traces.json")
    if args.new_fit:
        from refit import read_completed

        traces = [r for r in traces if r["arm"] == "dgme16"] + read_completed(
            args.new_fit
        )
    grades = (
        regrade(*paths, traces, args.new_fit)
        if all(paths)
        else evidence["pass_indicators"]
    )
    metrics = summarize(grades, evidence)
    if not args.new_fit:
        for cap, row in metrics.items():
            published = evidence["endpoints"][cap]
            require(
                all(
                    row[k] == published[k]
                    for k in ("evaluations", "passes", "exclusive_passes")
                )
                and math.isclose(row["difference_pp"], published["difference_pp"])
                and np.allclose(
                    row["paired_95_interval_pp"], published["paired_95_interval_pp"]
                ),
                "Table does not match the paired grades",
            )
    timings = {}
    for arm in ARMS:
        rows = [r for r in traces if r["arm"] == arm]
        timings[arm] = {
            "mean_decoding_steps": math.fsum(r["steps"] for r in rows) / len(rows),
            "mean_answer_seconds": math.fsum(r["elapsed_s"] for r in rows) / len(rows),
        }
    if args.new_fit:
        rate = json.loads((args.new_fit / "selection.json").read_bytes())["rate"]
    else:
        selection = registered("validation.json")
        spec = registered("protocol.json")
        means = {}
        for rate in spec["rates"]:
            losses = selection["per_program_log_loss"][f"{rate:g}"]
            require(
                len(losses) == len(spec["validation_ids"])
                and all(math.isfinite(x) and x >= 0 for x in losses),
                "Invalid validation losses",
            )
            means[rate] = math.fsum(losses) / len(losses)
        rate = min(means, key=lambda lr: (means[lr], lr))
        require(
            selection["validation_ids"] == spec["validation_ids"]
            and rate == selection["selected_rate"]
            and selection["draw"] == spec["draws"][0]
            and all(means[r] == selection["mean_log_loss"][f"{r:g}"] for r in means),
            "Different validation selection",
        )
    print(
        json.dumps(
            {"caps": metrics, "at_2048": timings, "selected_learning_rate": rate},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
