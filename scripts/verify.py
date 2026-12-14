"""Run CPU checks from a clean checkout after installing the DGME package."""

import argparse
from importlib.metadata import distribution
import tomllib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT, report=True):
    print("+ python", *args, flush=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(
        [sys.executable, *args], cwd=cwd, env=env, check=True,
        stdout=None if report else subprocess.DEVNULL,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="Include the optional PyTorch tests")
    args = parser.parse_args()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    installed = distribution(project["name"])
    commands = {entry.name: entry.value for entry in installed.entry_points
                if entry.group == "console_scripts"}
    if project["version"] != installed.version or project["scripts"] != commands:
        raise RuntimeError("Reinstall the package from this checkout with python -m pip install .")
    for path in (ROOT / "method").glob("*.py"):
        copy = installed.locate_file(f"dgme/method/{path.name}")
        if not copy.is_file() or path.read_bytes() != copy.read_bytes():
            raise RuntimeError(f"Different installed source for {path.name}. Reinstall with pip.")

    with tempfile.TemporaryDirectory() as tmp:
        # Exercise the installed package outside the checkout.
        run("-m", "dgme.method.example", "--save-cache", "features.npz", cwd=tmp, report=False)
        run("-m", "dgme.method.fit", "features.npz", "edit.npz", "--rank", "16",
            cwd=tmp, report=False)
        if not (Path(tmp) / "edit.npz").is_file():
            raise RuntimeError("The example did not produce the rank-16 edit")

    if args.native:
        run("-m", "unittest", "dgme.method.test_method", "dgme.method.test_rival",
            "dgme.method.test_extensions")
        for test in ("second_moe/test_fit", "second_moe/test_worker", "healing/test_healing",
                     "loreft/test_loreft"):
            run(f"benchmarks/{test}.py")
    else:
        run("-m", "unittest", "dgme.method.test_method.SolverTests")

    for test in ("analysis/test_repetition.py", "benchmarks/paper_evidence/test_verify.py",
                 "benchmarks/paper_evidence/test_supplement.py", "benchmarks/second_moe/test_replay.py"):
        run(test)
    run("benchmarks/test_public_replay.py")
    if os.name == "posix":  # Historical runners use fcntl for process locking.
        run("benchmarks/test_archive_integrity.py")
    run("benchmarks/binary.py", report=False)
    run("benchmarks/paper_evidence/verify.py", "--tex", "paper/DGME-paper.tex")
    run("benchmarks/panel_checks/verify.py", report=False)
    for replay in ("analysis/paired.py", "analysis/parent_comparison.py", "benchmarks/rival_update/replay.py",
                   "benchmarks/loreft/replay.py", "benchmarks/second_moe/replay.py",
                   "analysis/repetition.py"):
        run(replay, report=False)
    print("DGME package, tests, manuscript and evidence checks passed.")


if __name__ == "__main__":
    main()
