"""Detect exact token repetition and check when it coincided with a token limit."""
import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import io
import json
from operator import index
from pathlib import Path


@dataclass(frozen=True)
class Repetition:
    """Zero-based start, exclusive end, and block length in emitted tokens."""

    start: int
    end: int
    period: int


def first_repetition(token_ids):
    """Return the earliest qualifying repeat, or None.

    At least three whole copies of a block of at least 32 tokens must span
    192 or more tokens. On a tie at the same end, take the shortest period.
    Supply emitted token IDs in order, without EOS or prompt tokens.
    """
    tokens = [index(token) for token in token_ids]
    runs = [0] * (len(tokens) // 3 + 1)
    needed = [
        p * (max(3, (192 + p - 1) // p) - 1) if p else 0
        for p in range(len(runs))
    ]
    for i, token in enumerate(tokens):
        for p in range(32, min(i, len(runs) - 1) + 1):
            if token != tokens[i - p]:
                runs[p] = 0
            else:
                runs[p] += 1
                if runs[p] == needed[p]:
                    end = i + 1
                    return Repetition(end - p - runs[p], end, p)
    return None


def paired_stopping_summary():
    """Recount the rank-one 35B comparison from the published paired observations."""
    source = Path(__file__).with_name("repetition-pairs.csv")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "17adeea9d07c2386b38d10807b2acb69b0917a316295f8a12f6398ff3e48ebca":
        raise ValueError("The paired stopping ledger differs from this edition")
    rows = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    keys = {(r["task"], r["draw"]) for r in rows}
    draws = {d for _, d in keys}
    if len(rows) != len(keys) or len(draws) != 2 or any(sum(d == draw for _, d in keys) != 24 for draw in draws):
        raise ValueError("Expected 24 matched tasks in each of two training draws")
    if len({task for task, _ in keys}) != 24:
        raise ValueError("Training draws use different task populations")

    summary = {"pairs": len(rows)}
    for arm in ("ordinary", "live"):
        summary[arm] = {
            "seconds": sum(Decimal(r[arm + "_seconds"]) for r in rows),
            "steps": sum(int(r[arm + "_steps"]) for r in rows),
            "passes": sum(r[arm + "_passed"] == "True" for r in rows),
        }
    summary["early_stops"] = sum(r["live_stop"] == "period" for r in rows)
    summary["pass_changes"] = sum(r["ordinary_passed"] != r["live_passed"] for r in rows)
    return summary


def contest_summary(export):
    """Recheck the sealed 2,048-decision contest traces, before any continuation."""
    manifest = Path(__file__).resolve().parents[1] / "benchmarks/evidence/manifest.json"
    study = json.loads(manifest.read_bytes())["contest"]

    def verified_record(path, expected):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Contest record differs from the original export: {path.name}")
        return json.loads(raw)

    root_hash = study["evidence_sha256"]["work/external35b/export/complete.json"]
    closed = verified_record(export / "complete.json", root_hash)
    seen = set()
    capped = 0
    repeated = 0
    for block, checksum in closed["blocks"].items():
        folder = export / "blocks" / block
        receipt = verified_record(folder / "complete.json", checksum)
        for name, digest in receipt["files"].items():
            answer = verified_record(folder / name, digest)
            key = (answer["task"], answer["arm"], answer["draw"])
            if key in seen or answer["protocol"] != study["reference"]:
                raise ValueError("Duplicate contest answer or different study protocol")
            seen.add(key)
            if answer["stop"] == "limit":
                if answer["steps"] != 2048 or len(answer["token_ids"]) != 2048:
                    raise ValueError("Incomplete capped contest trace")
                capped += 1
                repeated += first_repetition(answer["token_ids"]) is not None
    if len(seen) != study["records"]:
        raise ValueError("Incomplete contest export")
    return {"answers": len(seen), "capped": capped, "capped_repeats": repeated}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contest-export", type=Path, help="Original 35B contest export directory")
    args = parser.parse_args()
    result = paired_stopping_summary()
    for arm in ("ordinary", "live"):
        cell = result[arm]
        print(f"{arm:8s} {cell['seconds']:,.1f} seconds, {cell['steps']:,} decisions, "
              f"{cell['passes']}/{result['pairs']} passed")
    print(f"{result['early_stops']} early stops, {result['pass_changes']} changed pass outcomes")
    if args.contest_export:
        contest = contest_summary(args.contest_export)
        print(f"Contest: {contest['capped']}/{contest['answers']} answers reached the limit, "
              f"{contest['capped_repeats']} of them triggered the repeat rule")
