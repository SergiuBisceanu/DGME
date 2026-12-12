"""Prepare, replay, rerun and independently grade the registered 35B contest benchmark."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

ARCHIVE_SHA = "465a63ef72ebc58cdd1d63a5b94d36f8e2138972f73b2a366d48a5e6d0d6baf7"
LEDGER_SHA = "46503744b4c1afde5140b887877aeacb9ec601f5fa8be194d2aace1a8e221706"
PANEL_ROOT = Path("work/external35b")
STATIC_INPUTS = (
    "kit",
    "panel.json",
    "benchmark-registration.json",
    "task-difficulty.json",
    "external_data",
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def unpack(archive, target):
    """Only called on archives authenticated by their frozen digest."""
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            name = Path(entry.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or (entry.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError(f"Unsupported archive member {name}")
        source.extractall(target)


def audit_import_dirs(root, files):
    """Only registered files may share a directory with imported Python code.

    Checking the listed sources alone misses extra modules and cached bytecode.
    Keep the frozen code tree read-only from Python's point of view.
    """
    root = root.resolve(strict=True)
    paths = {Path(name) for name in files}
    for folder in {p.parent for p in paths if p.suffix == ".py"}:
        directory = root / folder
        expected = {p.name for p in paths if p.parent == folder}
        if (
            directory.resolve(strict=True) != directory
            or {p.name for p in directory.iterdir()} != expected
        ):
            raise ValueError(
                f"Unexpected import directory contents: {folder}. Prepare a clean workspace."
            )


def audit_reference(root):
    ledger = (root / "ARCHIVE-SHA256.json").read_bytes()
    if hashlib.sha256(ledger).hexdigest() != LEDGER_SHA:
        raise ValueError("Different evidence manifest")
    files = json.loads(ledger)
    audit_import_dirs(root, files)
    for name, digest in files.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Changed evidence member: {name}")


def kernel_archive(root):
    spec = read(root / PANEL_ROOT / "kit/protocol.json")
    return (
        root
        / "work/final-batch/release"
        / ("dgme-final-" + spec["native_zip"] + ".zip")
    )


def audit_kernel(root, kernel):
    with zipfile.ZipFile(kernel_archive(root)) as source:
        expected = set(source.namelist())
        observed = set()
        for path in kernel.rglob("*"):
            if path.is_symlink():
                raise ValueError("Unexpected symbolic link in kernel")
            if path.is_file():
                observed.add(str(path.relative_to(kernel)))
        if observed != expected:
            raise ValueError(
                "Different kernel files; use a clean reproduction workspace"
            )
        for name in expected:
            path = kernel / name
            if (
                path.is_symlink()
                or sha(path) != hashlib.sha256(source.read(name)).hexdigest()
            ):
                raise ValueError(f"Changed frozen kernel: {name}")


def prepare(workspace, archive):
    if workspace.exists():
        raise ValueError("Preparation needs a new workspace directory")
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("Supply the complete verified external coding archive")
    workspace.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workspace.parent) as tmp:
        stage = Path(tmp) / "prepared"
        root = stage / "reference"
        unpack(archive, root)
        audit_reference(root)
        unpack(kernel_archive(root), stage / "kernel")
        audit_kernel(root, stage / "kernel")
        guest = root / "work/confirmation64"
        unpack(guest / "grader-python-3.13.15.zip", guest / "wasi")
        stage.rename(workspace)
    print(f"Verified and prepared {workspace}")


def compute_child(workspace, checkpoint):
    # This entry point can also be called directly. Check before adding any
    # workspace paths to the worker's import search path.
    sys.dont_write_bytecode = True
    root = workspace / "reference"
    audit_reference(root)
    audit_kernel(root, workspace / "kernel")
    from _worker import run

    run(
        root / PANEL_ROOT / "kit",
        workspace / "kernel",
        workspace / "fresh/export",
        checkpoint,
    )


def train(workspace, checkpoint):
    root = workspace / "reference"
    audit_reference(root)
    audit_kernel(root, workspace / "kernel")
    spec = read(root / PANEL_ROOT / "kit/protocol.json")
    out = workspace / "fresh/export"

    def command(device, local_checkpoint):
        return [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "_compute",
            "--workspace",
            str(workspace),
            "--checkpoint",
            str(local_checkpoint),
        ]

    supervised_run(
        out,
        checkpoint,
        spec["max_seconds"],
        spec["scoring_export_reserve_seconds"],
        {},
        command,
    )


def supervised_run(out, checkpoint, elapsed, reserve, bindings, build_command):
    """Use one visible device, reuse the original wall deadline and forward interruption."""
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device or "," in device or device == "-1":
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one allocated device")
    checkpoint = checkpoint.resolve(strict=True)
    if not (checkpoint / "config.json").is_file():
        raise ValueError("Expected a local Hugging Face model snapshot")
    out.mkdir(parents=True, exist_ok=True)
    with (out.parent / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "complete.json").exists():
            print(
                "All blocks already closed. Use score or start a separate workspace for a new fit."
            )
            return
        path = out / "window.json"
        if not path.exists():
            now = time.time()
            end = now + elapsed
            window = dict(
                start=now,
                end=end,
                compute_end=end - reserve,
                gpu=device,
                **bindings,
            )
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(window) + "\n")
            temp.replace(path)
        window = read(path)
        if window["gpu"] != device or window["compute_end"] <= time.time():
            raise ValueError("Device changed or original compute window ended")
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
            TOKENIZERS_PARALLELISM="false",
            OPENBLAS_NUM_THREADS="3",
            OMP_NUM_THREADS="3",
        )
        command = build_command(device, checkpoint)
        child = subprocess.Popen(command, env=env, start_new_session=True)

        def interrupt(signum, frame):
            raise SystemExit(128 + signum)

        original = signal.signal(signal.SIGTERM, interrupt)
        try:
            rc = child.wait(timeout=max(0, window["compute_end"] - time.time()))
            if rc:
                raise SystemExit(rc)
        finally:
            signal.signal(signal.SIGTERM, original)
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def link_or_verify(target, source):
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    target.symlink_to(source, target_is_directory=source.is_dir())


def score_or_replay(workspace, replay, regrade=False):
    sys.dont_write_bytecode = True
    root = workspace / "reference"
    audit_reference(root)
    recorded = root / PANEL_ROOT
    sys.path.insert(0, str(root / "study24/external35b"))
    from score_blocks import score

    out = workspace / ("replay" if replay else "fresh")
    out.mkdir(exist_ok=True)
    with (out / "score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not replay and not (out / "export/blocks").is_dir():
            raise ValueError("No fresh model predictions are available to score")
        if replay:
            scores = out / ("regraded" if regrade else "recomputed")
            scores.mkdir(exist_ok=True)
            # Keep immutable recorded predictions and verdicts separate from replay outputs.
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                staging = Path(tmp)
                for name in (*STATIC_INPUTS, "export"):
                    link_or_verify(staging / name, recorded / name)
                if not regrade:
                    shutil.copytree(recorded / "grade-cache", staging / "grade-cache")
                result = score(staging)
                if result is None or not result["closed"]:
                    raise ValueError("Recorded study is incomplete")
                for name in ("tasks.csv", "summary.json"):
                    source = staging / "scored" / name
                    if sha(source) != sha(recorded / "scored" / name):
                        raise ValueError(f"Replay differs from recorded {name}")
                    source.replace(scores / name)
        else:
            for name in STATIC_INPUTS:
                link_or_verify(out / name, recorded / name)
            result = score(out)
            scores = out / "scored"
        if result is None:
            print("No completed matched block yet")
            return
        print(
            f"Scored {result['problems']} of {result['registered']} problems. Results in {scores}"
        )
        for key, counts in result["methods"].items():
            print(f"{key:18} {counts['all']['passes']:2}/{counts['all']['n']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "replay", "run", "score", "_compute"):
        sub = commands.add_parser(name)
        sub.add_argument("--workspace", type=Path, required=True)
        if name == "prepare":
            sub.add_argument("--archive", type=Path, required=True)
        if name in ("run", "_compute"):
            sub.add_argument("--checkpoint", type=Path, required=True)
        if name == "replay":
            sub.add_argument(
                "--regrade",
                action="store_true",
                help="Execute all saved answers in WASI with a fresh grade cache",
            )
    args = parser.parse_args()
    root = args.workspace.resolve()
    if args.command == "prepare":
        prepare(root, args.archive)
    elif args.command == "run":
        train(root, args.checkpoint)
    elif args.command == "_compute":
        compute_child(root, args.checkpoint)
    else:
        score_or_replay(root, args.command == "replay", getattr(args, "regrade", False))


if __name__ == "__main__":
    main()
