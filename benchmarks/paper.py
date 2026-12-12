"""Replay the historical paper analyses on their repository evidence."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


EXPERIMENTS = Path("experiments")
PRIMARY = EXPERIMENTS / "dgme-final35-20261208"
CONFIRM64 = EXPERIMENTS / "dgme-confirm64-20261207"
BINARY = EXPERIMENTS / "moe-mixed-answer-cues-20261130"
LOOPS = EXPERIMENTS / "dgme-loop-audit-20261208"


def verifier(study):
    return (EXPERIMENTS / study / "verify.py",)


PROFILES = {
    "binary": [
        (BINARY / "replay.py",),
        (BINARY / "replay_continuation.py",),
        (BINARY / "replay_historical_support.py",),
        (BINARY / "dense/replay.py",),
        (EXPERIMENTS / "dgme-confirmation/fit-evidence/replay_fit_plans.py",),
    ],
    "coding": [
        (CONFIRM64 / "verify_anonymous.py",),
        (
            EXPERIMENTS / "dgme-private-length-20261207/verify.py",
            "--primary",
            CONFIRM64,
        ),
        verifier("dgme-35b-scale128-20261207"),
        (PRIMARY / "verify.py",),
        verifier("dgme-rank-sweep-20261208"),
        verifier("dgme-draw-replication-20261208"),
        (EXPERIMENTS / "dgme-draw-replication-20261208/paired_replay.py",),
        verifier("dgme-dose-interval-20261208"),
    ],
    "transfer": [
        verifier("dgme-four-choice-20261208"),
        verifier("dgme-humaneval-transfer-20261208"),
        verifier("dgme-ifeval-20261208"),
        verifier("dgme-compressed-healing-20261207"),
        (EXPERIMENTS / "dgme-compressed-healing-20261207/paired_top1.py", "--verify"),
    ],
    "decoding": [
        (LOOPS / "verify.py", PRIMARY),
        (LOOPS / "first_fork.py",),
        verifier("dgme-early-stop-20261208"),
        (
            EXPERIMENTS / "dgme-serving-deadlines-20261208/replay.py",
            PRIMARY,
            "--verify",
        ),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, required=True, help="trusted original study checkout with the author-held evidence"
    )
    parser.add_argument(
        "--study",
        action="append",
        choices=PROFILES,
        help="Repeat for multiple profiles. Default: all.",
    )
    args = parser.parse_args()
    root = args.repo.resolve(strict=True)
    scripts = [
        cmd
        for study in dict.fromkeys(args.study or PROFILES)
        for cmd in PROFILES[study]
    ]
    for script, *_ in scripts:
        if not (root / script).is_file():
            parser.error(
                f"Missing {script}. Supply the original study checkout with the historical analyses."
            )
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for cmd in scripts:
        print(f"\n{cmd[0]}", flush=True)
        subprocess.run(
            [sys.executable, "-B", *map(str, cmd)], cwd=root, env=env, check=True
        )
    print(f"Completed {len(scripts)} analysis replays.")


if __name__ == "__main__":
    main()
