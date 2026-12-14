"""Project completed author ledgers into anonymous, fixture-free paired outcomes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

FIELDS = ("task", "stratum", "draw", "method", "budget", "passed", "stop", "steps")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def dump(path, values):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        w.writerows(sorted(set(values)))


def rank_budget_panel(source):
    """Join the two longer budgets to the original 16-function screen in task order."""
    run = source / "work/a2-budget-followup"
    original = source / "research/dgme-rank-sweep-35b/generation-scores.csv"
    plan = run / "manifest.json"
    ledger = run / "scored/rows.json"
    summary = run / "scored/summary.json"
    closure = run / "export/complete.json"
    spec, grades = read(plan), read(summary)
    if not (
        grades["complete"] is True
        and grades["native_closure_sha256"] == sha(closure)
        and grades["rows_sha256"] == sha(ledger)
        and grades["manifest_sha256"] == sha(plan)
        and spec["source_sha256"][original.relative_to(source).as_posix()]
        == sha(original)
    ):
        raise ValueError("Unverified Table A3 sources")

    tasks = spec["task_order"]
    arms = {"parent", "dgme8", "dgme16", "lora8", "lora16"}
    observations = []
    strata = {}
    for row in rows(original):
        arm = row["arm"]
        if arm not in arms:
            continue
        task = tasks[int(row["function"]) - 1]
        strata[task] = row["stratum"]
        observations.append(
            (
                task,
                row["cap"],
                arm,
                int(row["passed"]),
                "limit" if row["at_limit"] == "1" else "eos",
                int(row["steps"]),
            )
        )
    for row in read(ledger):
        observations.append(
            (
                row["task"],
                str(row["cap"]),
                row["arm"],
                int(row["passed"]),
                row["stop"],
                row["steps"],
            )
        )
    expected = {
        (t, str(b), a) for t in tasks for b in (256, 512, 1024, 2048) for a in arms
    }
    if len(observations) != len(expected) or {r[:3] for r in observations} != expected:
        raise ValueError("Missing or repeated task, budget or method in Table A3")
    data = [
        (t, strata[t], "shared" if a == "parent" else "fixed", a, b, p, stop, steps)
        for t, b, a, p, stop, steps in observations
    ]
    return data, [plan, original, ledger, summary, closure], sha(plan), tasks


def export(source, output):
    output.mkdir(parents=True, exist_ok=True)
    records = {}

    def write(name, items, paths, reference, description, order):
        aliases = {task: f"T{i:03}" for i, task in enumerate(order, 1)}
        mapped = [(aliases[t], *rest) for t, *rest in items]
        path = output / (name + ".csv")
        dump(path, mapped)
        records[name] = {
            "description": description,
            "file": path.name,
            "sha256": sha(path),
            "tasks": len(aliases),
            "records": len(set(mapped)),
            "reference": reference,
            "evidence_sha256": {str(p.relative_to(source)): sha(p) for p in paths},
        }

    profiles = (
        (
            "private-code",
            "work/matched-original/private-2048",
            "private",
            "35B, 128 private Python functions, three training draws",
        ),
        (
            "public-code",
            "work/matched-original/public-budget",
            "public",
            "35B, 64 public Python functions, one training draw",
        ),
        (
            "contest",
            "work/external35b",
            "contest",
            "35B, 24 public programming contest problems, two training draws",
        ),
    )
    for name, folder, kind, desc in profiles:
        w = source / folder
        ledger = (
            w / "scored" / ("tasks.csv" if kind == "contest" else "paired-tasks.csv")
        )
        summary = w / "scored/summary.json"
        closed = w / "export/complete.json"
        protocol = w / "kit/protocol.json"
        spec = read(summary)
        expected = {"private": 4608, "public": 960, "contest": 216}[kind]
        if not (spec.get("closed") or spec.get("complete")) or read(closed)[
            "protocol"
        ] != sha(protocol):
            raise ValueError(f"Full verified study required for {name}")
        raw = rows(ledger)
        if len(raw) != expected:
            raise ValueError(f"Wrong number of graded observations in {name}")
        data = []
        for r in raw:
            method = r.get("method", r.get("arm"))
            draw = r.get("draw", "public")
            data.append(
                (
                    r["task"],
                    r.get("stratum") or r["difficulty"],
                    "shared" if method == "parent" else draw,
                    method,
                    r.get("cap", "2048"),
                    int(r["passed"] == "True"),
                    r["stop"],
                    int(r["steps"]),
                )
            )
        write(
            name,
            data,
            [ledger, summary, protocol, closed],
            sha(protocol),
            desc,
            sorted({r[0] for r in data}),
        )
    w = source / "work/matched-original/short"
    ledger = w / "scored/paired-tasks.csv"
    summary = w / "scored/summary.json"
    closed = w / "export/complete.json"
    protocol = w / "kit/protocol.json"
    spec = read(summary)
    if (
        not spec["complete"]
        or spec["ledger_sha256"] != sha(ledger)
        or read(closed)["protocol"] != sha(protocol)
    ):
        raise ValueError("Unverified matched-rank short comparison")
    data = []
    for r in rows(ledger):
        if r["draw"] == "public":
            continue
        for label in ("parent", "dgme", "lora"):
            data.append(
                (
                    r["task"],
                    r["stratum"],
                    "shared" if label == "parent" else r["draw"],
                    label if label == "parent" else label + r["rank"],
                    r["cap"],
                    int(r[label + "_pass"]),
                    r[label + "_stop"],
                    int(r[label + "_steps"]),
                )
            )
    write(
        "private-short",
        data,
        [ledger, summary, protocol, closed],
        sha(protocol),
        "35B, the same 128 private programs and three draws at 256 steps, rank eight and sixteen",
        list(dict.fromkeys(r[0] for r in data)),
    )
    data, sources, reference, tasks = rank_budget_panel(source)
    write(
        "rank-budget",
        data,
        sources,
        reference,
        "35B, the 16 functions from Table A3, fixed weights at four decoding limits",
        tasks,
    )
    lp = source / "research/lp-dgme-pilot"
    arc = lp / "arc-choices.csv"
    scale = lp / "scale-choices.csv"
    for name, ledger, rank, panel, protocol, result in (
        ("lp-choice-r1", arc, 1, "fresh", "protocol.txt", "arc-results.json"),
        ("lp-choice-r3", arc, 3, "fresh", "protocol.txt", "arc-results.json"),
        ("lp-size-r3", scale, 3, "fresh", "scale-protocol.txt", "scale-results.json"),
    ):
        src = rows(ledger)
        data = []
        for r in src:
            if r.get("panel", "fresh") != panel or int(r.get("rank", rank)) != rank:
                continue
            t = r["id"]
            d = r["draw"]
            arm = r.get("arm", r.get("method"))
            g = r["gold"]
            arms = {"ordinary": "ordinary", "lp": "lp", "scaled": "lp_norm"}
            if arm not in arms:
                raise ValueError("Unexpected LP fit")
            data.append(
                (
                    t,
                    "class-" + g,
                    d,
                    arms[arm],
                    "choice",
                    int(g == r["predicted"]),
                    "",
                    "",
                )
            )
            data.append(
                (
                    t,
                    "class-" + g,
                    "shared",
                    "parent",
                    "choice",
                    int(g == r["parent"]),
                    "",
                    "",
                )
            )
        order = list(dict.fromkeys(r[0] for r in data))
        write(
            name,
            data,
            [ledger, lp / protocol, lp / result],
            sha(lp / protocol),
            "Qwen3-0.6B-Base, 96 fresh four-choice ARC-Challenge questions, three training draws, rank "
            + str(rank),
            order,
        )
    lp = source / "research/lp-dgme-generation"
    doc = read(lp / "results.json")
    data = []
    for arm, stats in doc["states"].items():
        for r in stats["rows"]:
            data.append(
                (
                    r["task"],
                    "program",
                    "shared" if arm == "parent" else "pilot",
                    arm,
                    str(doc["cap"]),
                    int(r["passed"]),
                    r["stop"],
                    r["steps"],
                )
            )
    write(
        "lp-code",
        data,
        [lp / "protocol.json", lp / "results.json"],
        sha(lp / "protocol.json"),
        "Qwen3-0.6B-Base, eight held-out Python functions, single training draw, rank ceiling eight",
        sorted({r[0] for r in data}),
    )
    (output / "manifest.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    export(a.source_root, a.output)
