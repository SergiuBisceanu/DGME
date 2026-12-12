"""Recompute the original eight-task binary comparison from signed native logits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


REPS = 100_000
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


def draw_task(rows, differences, rng):
    """Fixed label weights, sampling repeated source groups jointly within each task."""
    labels = [[i for i, row in enumerate(rows) if row["y"] == y] for y in (0, 1)]
    if [len(ids) for ids in labels] != [160, 160]:
        raise ValueError("Expected 160 questions with each reference label")
    groups = {}
    for y, indices in enumerate(labels):
        for i in indices:
            v = groups.setdefault(rows[i]["group"], [0, 0, 0, 0])
            v[y] += 1
            v[y + 2] += int(differences[i])
    if len(groups) == len(rows):
        total = np.zeros(REPS)
        for indices in labels:
            values, counts = np.unique(differences[indices], return_counts=True)
            n = len(indices)
            if len(values) == 1:
                total += values[0]
            elif len(values) == 2:
                success = rng.binomial(n, counts[1] / n, size=REPS)
                total += values[0] + (int(values[1]) - int(values[0])) * success / n
            else:
                total += (rng.multinomial(n, counts / n, size=REPS) @ values) / n
        return 50 * total

    patterns = Counter(tuple(v) for v in groups.values())
    probabilities = np.array(list(patterns.values())) / len(groups)
    values = np.array(list(patterns))
    parts = []
    remaining = REPS
    while remaining:
        totals = rng.multinomial(len(groups), probabilities, size=remaining) @ values
        valid = totals[(totals[:, :2] > 0).all(axis=1)]
        parts.append(50 * (valid[:, 2] / valid[:, 0] + valid[:, 3] / valid[:, 1]))
        remaining -= len(valid)
    return np.concatenate(parts)


def recount(archive):
    source = read_frozen(archive)
    by_model = {}
    for model, (prefix, lora_prefix, dgme, stream) in MODELS.items():
        seed = hashlib.sha256(f"2026112908/{stream}".encode()).digest()[:16]
        rng = np.random.default_rng(int.from_bytes(seed, "big"))
        scores = Counter()
        interval_draws = np.zeros(REPS)
        paired = []
        seen = set()
        for panel in PANELS:
            bank = source[f"{panel}/panel.json"]
            test = bank["test"]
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
            arms = {"unedited": margins["base"], "fixed_hinge": margins["forward"]["native-hinge32"],
                    "same_site_lora_1": control["margins"]["forward"]["native-lora32"],
                    "dgme_1": margins["forward"][dgme]}
            correct = {}
            for name, logits in arms.items():
                values = np.asarray(logits)
                if values.shape != gold.shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid signed margins for {model} {name}")
                correct[name] = ((values < 0) == gold).astype(np.int8)
                scores[name] += int(correct[name].sum())
            delta = correct["dgme_1"] - correct["same_site_lora_1"]
            paired.extend(delta.tolist())
            for g in range(4):
                indices = [i for i, row in enumerate(test) if row["g"] == g]
                interval_draws += draw_task([test[i] for i in indices], delta[indices], rng)
        if len(seen) != 2560:
            raise ValueError("Missing test questions")
        interval = np.quantile(interval_draws / 8, [.025, .975], method="inverted_cdf")
        by_model[model] = dict(questions=len(seen), correct=dict(scores), dgme_only=paired.count(1),
                               lora_only=paired.count(-1), difference_pp=float(100*np.mean(paired)),
                               paired_interval_95_pp=interval.tolist())
    return by_model


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="private binary replay ZIP or a directory with the two panels and predictions")
    args = cli.parse_args()
    print(json.dumps(recount(args.archive), indent=2, allow_nan=False))
