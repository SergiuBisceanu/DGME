"""Verify the donor comparison and early stopping tables added after v0.5.3."""

from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "analysis"))
from repetition import paired_stopping_summary


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Evidence changed: {path.name}")
    return data


def check_table(tex, label, header, expected):
    """Compare the complete headings and ordered cells, ignoring whitespace."""
    caption = r"\tabcaption{tab:" + label + "}"
    if tex.count(caption) != 1:
        raise ValueError(f"Expected one caption for {label}")
    block = tex.split(caption)[1].split(r"\end{minipage}", 1)[0]
    if any(block.count(cmd) != 1 for cmd in (r"\toprule", r"\midrule", r"\bottomrule")):
        raise ValueError(f"Incomplete table in {label}")
    head, body = block.split(r"\toprule")[1].split(r"\midrule")
    if head.split() != header.split():
        raise ValueError(f"Column headings differ in {label}")
    rows = body.split(r"\bottomrule", 1)[0].split(r"\\")
    actual = [[cell.strip() for cell in row.split("&")] for row in rows if row.strip()]
    if actual != expected:
        raise ValueError(f"Row labels or results differ in {label}")
    return block


def check_pairs(grades, middle, paths):
    """Reconcile the aggregate trajectories with the two paired public endpoints."""
    verdicts = {
        (g["item"], g["draw"], int(g["cap"]), g["method"]): int(g["pass"])
        for g in grades
    }
    labels = {(0, 0): "neither", (1, 0): "donor", (0, 1): "random", (1, 1): "both"}

    def outcome(item, draw, cap):
        return labels[verdicts[item, draw, cap, "donor"], verdicts[item, draw, cap, "random"]]

    pairs = {(g["item"], g["draw"]) for g in grades}
    if len(pairs) != 72 or len(grades) != len(verdicts) or len(verdicts) != 4 * len(pairs):
        raise ValueError("Expected 72 complete donor/random pairs at each of two token limits")
    endpoints = Counter((outcome(*key, 512), outcome(*key, 2048)) for key in pairs)
    observed = Counter()
    at_1024 = Counter()
    for row in paths:
        n = int(row["pairs"])
        observed[row["passed_at_512"], row["passed_at_2048"]] += n
        at_1024[row["passed_at_1024"]] += n
        if row["passed_at_512"] == "donor" and row["passed_at_1024"] != "both":
            raise ValueError("An early donor win was still unresolved at 1,024 tokens")
    wins = sum(n for (first, _), n in endpoints.items() if first == "donor")
    if observed != endpoints or wins != 7:
        raise ValueError("Paired results differ at 512 or 2,048 tokens")
    for arm in ("donor", "random"):
        if at_1024[arm] + at_1024["both"] != sum(middle[arm]):
            raise ValueError("Paired results differ at 1,024 tokens")


def check_marks(tex, extra):
    folder = HERE.parent / "panel_checks"
    study = json.loads((folder / "manifest.json").read_bytes())["studies"]["donor24"]
    if extra["ledger_sha256"] != study["native_ledger_sha256"]:
        raise ValueError("The four token limits must come from the same donor study")
    data = checked_bytes(folder / "donor24.csv.gz", study["sha256"])
    grades = list(csv.DictReader(gzip.decompress(data).decode("ascii").splitlines()))
    paths = checked_bytes(
        HERE / "donor-pairs.csv",
        "fa12c81bb7f22800909b50804e9edbd788c0ee2a419ba921f7a18ac17439c564",
    )
    trajectories = csv.DictReader(paths.decode("ascii").splitlines())
    check_pairs(grades, extra["passes_by_draw"]["1024"], trajectories)
    draws = extra["draws"]
    if draws != sorted({g["draw"] for g in grades}):
        raise ValueError("Incorrect donor draw order")
    passes = Counter((int(g["cap"]), g["method"], g["draw"]) for g in grades if g["pass"] == "1")
    expected = []
    for cap in (256, 512, 1024, 2048):
        if cap in (512, 2048):
            counts = {arm: [passes[cap, arm, draw] for draw in draws] for arm in ("donor", "random")}
        else:
            # Use the actual prefix grades. A partial program can pass before EOS.
            counts = extra["passes_by_draw"][str(cap)]
        donor, random = counts["donor"], counts["random"]
        differences = [a - b for a, b in zip(donor, random, strict=True)]
        expected.append([f"{cap:,}", str(sum(donor)), str(sum(random)),
                         *(f"${d:+d}$" if d else "$0$" for d in differences)])
    block = check_table(tex, "marks", r"""
        & \multicolumn{2}{c}{Passes out of 72} & \multicolumn{3}{c}{Pythia minus random, in passes}\\
        \cmidrule(lr){2-3}\cmidrule(l){4-6}
        Tokens & Pythia marks & Matched random & Draw A & Draw B & Draw C\\
    """, expected)
    for cap in (512, 2048):
        low, high = study["contrasts"][str(cap)][0]["interval"]
        if f"$[{low:.2f},{high:.2f}]$ at {cap:,}" not in block:
            raise ValueError(f"Wrong donor interval at {cap}")


def check_stopping(tex, groups):
    def total(key):
        return sum(group[key] for group in groups.values())

    live = paired_stopping_summary()
    replay_row = [total("answers"), total("early_stops"), total("original_steps"),
                  total("original_steps") - total("stop_steps"), total("grades_changed")]
    live_row = [live["pairs"], live["early_stops"], live["ordinary"]["steps"],
                live["ordinary"]["steps"] - live["live"]["steps"], live["pass_changes"]]
    block = check_table(tex, "repeat-stopping", r"""
        & Answers & Early stops & Steps without rule & Steps saved & Grades changed\\
    """, [
        ["Replay", *(f"{n:,}" for n in replay_row)],
        ["During generation", *(f"{n:,}" for n in live_row)],
    ])
    split = f"{groups['public']['answers']} public and {groups['private']['answers']} private"
    if split not in block:
        raise ValueError("Wrong replay sample sizes")


def verify_supplement(tex):
    extra = json.loads(checked_bytes(
        HERE / "supplement.json",
        "00b1e850984c0fe5e4de912856dd9f33b4552e6103c48fa4e99c2f04bb0382fc",
    ))
    check_marks(tex, extra["donor24"])
    check_stopping(tex, extra["dgme_replay"]["groups"])
