"""Repeat the six-state 128-family coding experiment and execute its four registered token budgets."""

import argparse
import ast
import fcntl
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

from external import (
    audit_kernel,
    audit_reference,
    link_or_verify,
    read,
    sha,
    supervised_run,
    unpack,
)

ARCHIVE_SHA = "5bbf63498269c731eb8720995ae817e1bcd57e4056ee2d40631293e993d616ef"
LEDGER_SHA = "7b94b7fbb30159d44a202daea976077f79c8304e9d563bb896c6605304d950e2"
TOKENIZER_SHA = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
INPUTS = (
    "donor.json",
    "grader-receipt.json",
    "panel.json",
    "train.json",
    "weights.json",
)
SCORER = "study24/final_batch/data/score_block.py"
PUBLIC = "study24/final_batch/data/public_tasks.py"
STRESS = "study24/scale_coding/stress.py"
ISOLATE = "study24/confirmation/grading/isolate.py"


def audit_saved(root):
    ledger = root / "SHA256SUMS.json"
    if sha(ledger) != LEDGER_SHA:
        raise ValueError("Different 128-family export manifest")
    for name, digest in read(ledger).items():
        path = root / name
        if path.is_symlink() or sha(path) != digest:
            raise ValueError(f"Changed 128-family evidence: {name}")


def prepare(workspace, archive, tokenizer):
    audit_reference(workspace / "reference")
    audit_kernel(workspace / "reference", workspace / "kernel")
    if sha(archive) != ARCHIVE_SHA or sha(tokenizer) != TOKENIZER_SHA:
        raise ValueError("Different 128-family archive or native tokenizer")
    target = workspace / "primary128"
    if target.exists():
        raise ValueError(
            "The 128-family experiment is already prepared in this workspace"
        )
    with tempfile.TemporaryDirectory(dir=workspace) as temp:
        stage = Path(temp) / "stage"
        saved = stage / "reference"
        unpack(archive, saved)
        audit_saved(saved)
        analysis = stage / "analysis"
        tokenizer_path = analysis / "work/table3/tokenizer.json"
        tokenizer_path.parent.mkdir(parents=True)
        shutil.copyfile(tokenizer, tokenizer_path)
        (analysis / "work/confirmation64").symlink_to(
            workspace / "reference/work/confirmation64", target_is_directory=True
        )
        frozen = Path(__file__).parent / "frozen"
        sources = {
            SCORER: saved / "source/data/score_block.py",
            ISOLATE: workspace / "reference" / ISOLATE,
            PUBLIC: frozen / "public_tasks.source",
            STRESS: frozen / "stress.source",
        }
        receipt = read(saved / "coding/inputs/grader-receipt.json")
        if set(sources) != set(receipt["scoring_code_sha256"]):
            raise ValueError("Different grading dependencies")
        for name, source in sources.items():
            if sha(source) != receipt["scoring_code_sha256"][name]:
                raise ValueError(f"Changed scoring source: {name}")
            path = analysis / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)
        stage.rename(target)
    print(f"Prepared 128 coding families and the frozen evaluator under {target}")


def train(workspace, checkpoint):
    reference, kernel = workspace / "reference", workspace / "kernel"
    audit_reference(reference)
    audit_kernel(reference, kernel)
    if not (workspace / "primary128/analysis" / SCORER).is_file():
        raise ValueError("Prepare the 128-family grading material first")
    spec = read(kernel / "protocol.json")
    out = workspace / "primary128/fresh/export"

    def command(device, local_checkpoint):
        return [
            sys.executable,
            "-B",
            str(kernel / "run.py"),
            "--gpu",
            device,
            "--checkpoint",
            str(local_checkpoint),
            "--out",
            str(out),
        ]

    bindings = {"kit_manifest": sha(kernel / "SHA256SUMS")}
    supervised_run(
        out,
        checkpoint,
        spec["elapsed_seconds"],
        spec["reserved_scoring_export_seconds"],
        bindings,
        command,
    )


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grader(analysis, receipt):
    # The original scorer imports a data-preparation module for its comparator,
    # isolated guest and timeout fallback. Load these exact registered routines
    # without invoking unrelated panel-preparation machinery or exposing any key to the model.
    for name, h in receipt["scoring_code_sha256"].items():
        if sha(analysis / name) != h:
            raise ValueError(f"Changed original grading dependency: {name}")
    source = analysis / PUBLIC
    (match_function,) = [
        node
        for node in ast.parse(source.read_bytes()).body
        if isinstance(node, ast.FunctionDef) and node.name == "match"
    ]
    namespace = {"math": math}
    exec(
        compile(
            ast.Module(body=[match_function], type_ignores=[]), str(source), "exec"
        ),
        namespace,
    )
    isolate = load_module("isolate", analysis / ISOLATE)
    sys.modules["isolate"] = isolate
    stress = load_module("primary128_stress", analysis / STRESS)
    sys.modules["public_tasks"] = SimpleNamespace(
        ROOT=analysis, match=namespace["match"], isolate=isolate, stress=stress
    )
    return load_module("primary128_score", analysis / SCORER)


def score(workspace, replay, block=None):
    sys.dont_write_bytecode = True
    study = workspace / "primary128"
    saved, layout = study / "reference", study / "analysis"
    audit_saved(saved)
    if sha(layout / "work/table3/tokenizer.json") != TOKENIZER_SHA:
        raise ValueError("Different evaluation tokenizer")
    run = saved / "coding/evidence" if replay else study / "fresh/export"
    dest = study / ("replay" if replay else "fresh") / "grading"
    private = dest / "analysis-only"
    private.mkdir(parents=True, exist_ok=True)
    with (dest / "score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in INPUTS:
            link_or_verify(dest / name, saved / "coding/inputs" / name)
        link_or_verify(
            private / "grading-key.json",
            saved / "coding/private-grade-material/grading-key.json",
        )
        scorer = grader(layout, read(dest / "grader-receipt.json"))
        blocks = sorted((run / "blocks").glob("*/complete.json"))
        if not blocks:
            raise ValueError("No closed four-family block in this run")
        if block is not None:
            blocks = [b for b in blocks if int(b.parent.name) == block]
            if not blocks:
                raise ValueError("Requested block is incomplete or absent")
        if (run / "complete.json").exists():
            top = read(run / "complete.json")
            seals = {
                b.parent.name: sha(b) for b in (run / "blocks").glob("*/complete.json")
            }
            if (
                len(seals) != 32
                or top["registered_families"] != 128
                or top["blocks"] != seals
                or top["binding_sha256"] != sha(run / "binding.json")
            ):
                raise ValueError("Run closure and blocks disagree")
        counts = {arm: [0, 0] for arm in scorer.ARMS}
        for marker in blocks:
            index = int(marker.parent.name)
            scorer.score(run, dest, index)
            for line in (
                (dest / "grades" / f"block-{index:03d}.jsonl").read_text().splitlines()
            ):
                row = json.loads(line)
                if row["cap"] == 2048:
                    cell = counts[row["state"]]
                    cell[0] += int(row["passed"])
                    cell[1] += 1
            if replay:
                for suffix in (".jsonl", ".receipt.json"):
                    name = f"block-{index:03d}" + suffix
                    if sha(dest / "grades" / name) != sha(
                        saved / "coding/grades" / name
                    ):
                        raise ValueError(f"128-family guest regrade differs in {name}")
    print(
        f"Graded {len(blocks)} matched block(s); rows and case counts in {dest / 'grades'}"
    )
    for arm, (passes, n) in counts.items():
        print(f"{arm:12} {passes}/{n} families at 2,048 decisions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "score", "regrade"):
        sub = commands.add_parser(name)
        sub.add_argument(
            "--workspace",
            type=Path,
            required=True,
            help="The prepared external reproduction workspace",
        )
        if name == "prepare":
            sub.add_argument("--archive", type=Path, required=True)
            sub.add_argument(
                "--tokenizer",
                type=Path,
                required=True,
                help="Pinned model tokenizer.json",
            )
        elif name == "run":
            sub.add_argument("--checkpoint", type=Path, required=True)
        else:
            sub.add_argument(
                "--block",
                type=int,
                choices=range(32),
                help="Grade one closed four-family block; default: all closed blocks",
            )
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    if args.command == "prepare":
        prepare(workspace, args.archive, args.tokenizer)
    elif args.command == "run":
        train(workspace, args.checkpoint)
    else:
        score(workspace, args.command == "regrade", args.block)


if __name__ == "__main__":
    main()
