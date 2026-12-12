"""Replay the eight binary tasks from public counts or frozen logit margins."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


REPS = 100_000
COUNTS_SHA256 = "c16c024fd6b77069b09db29f8c77120f328bdc446ce76684be93a49ff9303e52"
ARMS = ("unedited", "fixed_hinge", "same_site_lora_1", "dgme_1")
PANELS = ("panel-a", "panel-b")
MODELS = {
    "Arete-27B": ("", "matched-lora/", "hinge32", "matched32/eight-tasks/forward/hinge32 vs native-lora32"),
    "Qwen3.6-35B-A3B": ("moe-transfer/runs/", "moe-transfer/runs/", "qwen-hinge32", "moe35/forward/native-lora32"),
    "Qwen3-30B-A3B-Instruct-2507": ("moe-routed-only/runs/", "moe-routed-only/runs/", "qwen-hinge32", "moe30/forward/native-lora32"),
}


def read_frozen(archive):
    checksums = json.loads(Path(__file__).with_name("binary-inputs.json").read_text())

    def checked(read):
        out = {}
        for rel, expected in checksums.items():
            data = read(rel)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Incorrect frozen input: {rel}")
            out[rel] = json.loads(data)
        return out

    if archive.is_dir():
        return checked(lambda rel: (archive / rel).read_bytes())
    with ZipFile(archive) as source:
        names = source.namelist()
        if sorted(names) != sorted([*checksums, "binary-inputs.json"]):
            raise ValueError("Unexpected binary replay archive inventory")
        if sum(item.file_size for item in source.infolist()) > 10_000_000:
            raise ValueError("Archive exceeds the frozen input size")
        if json.loads(source.read("binary-inputs.json")) != checksums:
            raise ValueError("Archive input manifest differs from the checked-in manifest")
        return checked(source.read)


def task_counts(rows, correct):
    """Collapse exchangeable sources to their label sizes and paired score sums."""
    delta = correct["dgme_1"] - correct["same_site_lora_1"]
    groups = {}
    for y in (0, 1):
        for i, row in enumerate(rows):
            if row["y"] == y:
                v = groups.setdefault(row["group"], [0, 0, 0, 0])
                v[y] += 1
                v[y + 2] += int(delta[i])

    # The grouped multinomial needs the original category order for exact replay.
    # Single-question sources use sorted differences within each label instead.
    patterns = Counter(tuple(v) for v in groups.values())
    order = sorted(patterns) if len(groups) == len(rows) else patterns
    return {
        "correct": {arm: int(correct[arm].sum()) for arm in ARMS},
        "dgme_only": int(np.count_nonzero(delta == 1)),
        "lora_only": int(np.count_nonzero(delta == -1)),
        "patterns": [[*v, patterns[v]] for v in order],
    }


def aggregate(archive):
    """Reconstruct the public statistics from the optional checked archive."""
    source = read_frozen(archive)
    by_model = {}
    for model, (prefix, lora_prefix, dgme, _) in MODELS.items():
        tasks = []
        seen = set()
        for panel in PANELS:
            test = source[f"{panel}/panel.json"]["test"]
            gold = np.array([row["y"] for row in test])
            ids = {row["id"] for row in test}
            if len(ids) != len(test) or ids & seen:
                raise ValueError("A binary test question appears twice")
            seen.update(ids)
            expected = [{k: row[k] for k in ("id", "g", "y")} for row in test]
            primary = source[f"{prefix}{panel}/run/predictions.json"]
            control = source[f"{lora_prefix}{panel}/run/predictions.json"]
            if primary["test"] != expected or control["test"] != expected:
                raise ValueError("Model arms are scored on different problems or labels")
            margins = primary["margins"]
            arms = {
                "unedited": margins["base"],
                "fixed_hinge": margins["forward"]["native-hinge32"],
                "same_site_lora_1": control["margins"]["forward"]["native-lora32"],
                "dgme_1": margins["forward"][dgme],
            }
            correct = {}
            for name, logits in arms.items():
                values = np.asarray(logits)
                if values.shape != gold.shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid signed margins for {model} {name}")
                correct[name] = ((values < 0) == gold).astype(np.int8)
            for g in range(4):
                indices = [i for i, row in enumerate(test) if row["g"] == g]
                tasks.append(task_counts(
                    [test[i] for i in indices],
                    {arm: hits[indices] for arm, hits in correct.items()},
                ))
        if len(seen) != 2560:
            raise ValueError("Missing test questions")
        by_model[model] = tasks
    return by_model


def draw_task(task, rng):
    """Sample source groups within one task, with equal weight per label."""
    rows = np.asarray(task["patterns"], dtype=np.int64)
    values, counts = rows[:, :4], rows[:, 4]
    sizes = values[:, :2]
    sums = values[:, 2:]
    if (np.any(sizes < 0) or np.any(sizes.sum(axis=1) == 0)
            or np.any(np.abs(sums) > sizes) or np.any(counts <= 0)
            or (counts @ sizes).tolist() != [160, 160]):
        raise ValueError("Invalid source histogram or label totals")
    wins, losses = task["dgme_only"], task["lora_only"]
    correct = task["correct"]
    if (set(correct) != set(ARMS) or not all(0 <= n <= 320 for n in correct.values())
            or not 0 <= wins <= correct["dgme_1"] or not 0 <= losses <= 320 - correct["dgme_1"]
            or wins - losses != correct["dgme_1"] - correct["same_site_lora_1"]
            or wins - losses != (counts @ sums).sum()):
        raise ValueError("Inconsistent paired task counts")

    n_groups = int(counts.sum())
    if n_groups == 320:
        # Keep the original label-stratified binomial/multinomial random stream.
        total = np.zeros(REPS)
        for y in (0, 1):
            pairs = sorted((v[y + 2], c) for v, c in zip(values, counts) if v[y])
            diff, freq = np.array(pairs).T
            n = int(freq.sum())
            if len(diff) == 1:
                total += diff[0]
            elif len(diff) == 2:
                success = rng.binomial(n, freq[1] / n, size=REPS)
                total += diff[0] + (int(diff[1]) - int(diff[0])) * success / n
            else:
                total += (rng.multinomial(n, freq / n, size=REPS) @ diff) / n
        return 50 * total

    probabilities = counts / n_groups
    parts = []
    remaining = REPS
    while remaining:
        totals = rng.multinomial(n_groups, probabilities, size=remaining) @ values
        valid = totals[(totals[:, :2] > 0).all(axis=1)]
        parts.append(50 * (valid[:, 2] / valid[:, 0] + valid[:, 3] / valid[:, 1]))
        remaining -= len(valid)
    return np.concatenate(parts)


def recount(archive=None):
    data = Path(__file__).with_name("binary-counts.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != COUNTS_SHA256:
        raise ValueError("Changed binary counts")
    counts = json.loads(data)
    if archive is not None and aggregate(archive) != counts:
        raise ValueError("The archived margins disagree with the published counts")

    by_model = {}
    for model, (_, _, _, stream) in MODELS.items():
        tasks = counts[model]
        if len(tasks) != 8:
            raise ValueError("Expected eight tasks")
        seed = hashlib.sha256(f"2026112908/{stream}".encode()).digest()[:16]
        rng = np.random.default_rng(int.from_bytes(seed, "big"))
        interval_draws = np.zeros(REPS)
        for task in tasks:
            interval_draws += draw_task(task, rng)
        interval = np.quantile(interval_draws / 8, [.025, .975], method="inverted_cdf")
        wins = sum(t["dgme_only"] for t in tasks)
        losses = sum(t["lora_only"] for t in tasks)
        questions = 320 * len(tasks)
        by_model[model] = dict(
            questions=questions,
            correct={arm: sum(t["correct"][arm] for t in tasks) for arm in ARMS},
            dgme_only=wins,
            lora_only=losses,
            difference_pp=100 * ((wins - losses) / questions),
            paired_interval_95_pp=interval.tolist(),
        )
    return by_model


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "archive", type=Path, nargs="?",
        help="Also check the counts against the private replay ZIP or original directory",
    )
    args = cli.parse_args()
    print(json.dumps(recount(args.archive), indent=2, allow_nan=False))
