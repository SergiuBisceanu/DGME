"""Exercise the registered grader, portable admission and checkpoint handling without model weights."""

import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import external
import _worker


def same_fitting_kernel(path):
    def routines(file):
        return {
            f.name: ast.dump(f)
            for f in ast.parse(file.read_text()).body
            if isinstance(f, ast.FunctionDef)
        }

    frozen, current = routines(path), routines(Path(_worker.__file__))
    for key in ("fit_dgme", "site_training"):
        if current[key] != frozen[key]:
            raise AssertionError(f"Frozen registered function changed: {key}")


def checks(workspace, optimizer):
    sys.dont_write_bytecode = True
    root = workspace / "reference"
    kernel = workspace / "kernel"
    external.audit_reference(root)
    external.audit_kernel(root, kernel)
    kit = root / external.PANEL_ROOT / "kit"
    sys.path[:0] = [str(kernel), str(kit), str(root / "study24/external35b")]
    import run as frozen
    import worker64
    from bench_grade import BenchGrader

    frozen.verify_release(kernel)
    same_fitting_kernel(kit / "native.py")
    spec = external.read(kit / "protocol.json")
    assert worker64.digest(kernel / "inputs/train.json") == spec["training_sha256"]
    assert worker64.digest(kit / "donor-full.json") == spec["donor_sha256"]
    assert worker64.digest(kit / "panel.json") == spec["panel_sha256"]
    print(
        "Verified the frozen fit functions, input rosters and kernel manifest.",
        flush=True,
    )

    check = unittest.TestCase()
    with tempfile.TemporaryDirectory() as temp:
        trial = Path(temp)
        (trial / "reference").symlink_to(root, target_is_directory=True)
        (trial / "kernel").symlink_to(kernel, target_is_directory=True)
        checkpoint = trial / "model"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}")
        # Stop just before spawning the 35B child, retaining real locking and deadline checks.
        with patch.object(external.subprocess, "Popen") as launch:
            launch.return_value.wait.return_value = 0
            for device in ("", "-1", "0,1"):
                with patch.dict(external.os.environ, CUDA_VISIBLE_DEVICES=device):
                    with check.assertRaisesRegex(ValueError, "one allocated device"):
                        external.train(trial, checkpoint)
            launch.assert_not_called()
            with patch.dict(external.os.environ, CUDA_VISIBLE_DEVICES="0"):
                external.train(trial, checkpoint)
                window_file = trial / "fresh/export/window.json"
                saved_window = window_file.read_bytes()
                bound = external.read(window_file)
                assert bound["end"] - bound["start"] == spec["max_seconds"]
                assert (
                    bound["end"] - bound["compute_end"]
                    == spec["scoring_export_reserve_seconds"]
                )
                external.train(trial, checkpoint)
                assert (
                    window_file.read_bytes() == saved_window and launch.call_count == 2
                )
                assert launch.call_args.args[0][-1] == str(checkpoint.resolve())
                assert launch.call_args.kwargs["env"]["HF_HUB_OFFLINE"] == "1"
                with patch("external.time.time", return_value=bound["end"] + 1):
                    with check.assertRaisesRegex(ValueError, "window ended"):
                        external.train(trial, checkpoint)
                with patch.dict(external.os.environ, CUDA_VISIBLE_DEVICES="1"):
                    with check.assertRaisesRegex(ValueError, "Device changed"):
                        external.train(trial, checkpoint)
                (trial / "fresh/export/complete.json").write_text("{}")
                external.train(trial, checkpoint)
                assert launch.call_count == 2
    print(
        "Verified one-device admission, original deadline across restarts and completed-run handling.",
        flush=True,
    )

    from _check_generation import check_blocks

    check_blocks(kit, kernel, worker64)

    grader = BenchGrader(root / external.PANEL_ROOT)
    task = next(iter(grader.rows))
    sources = root / external.PANEL_ROOT / "source/LeetCodeDataset-test.jsonl"
    reference = next(
        row["completion"]
        for row in map(json.loads, sources.read_text().splitlines())
        if "lc-" + row["task_id"] == task
    )
    correct = grader.score(task, reference)
    wrong = grader.score(
        task,
        "class Solution:\n    def "
        + grader.rows[task]["method"]
        + "(self, **kwargs):\n        return None",
    )
    assert (
        correct["passed"]
        and correct["checks"] == correct["total"]
        and not wrong["passed"]
    )
    print(
        f"Guest grader accepted the reference on all {correct['checks']} fixtures and rejected the wrong return for {task}.",
        flush=True,
    )
    if optimizer:
        if (workspace / "primary128/analysis").is_dir():
            from _check_primary import check as check_primary

            check_primary(workspace, frozen, worker64)
        sys.modules["native"] = _worker
        source = root / "study24/external35b/test_site_lora.py"
        module_spec = importlib.util.spec_from_file_location(
            "frozen_site_optimizer_regression", source
        )
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        if not unittest.TextTestRunner().run(suite).wasSuccessful():
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument(
        "--optimizer",
        action="store_true",
        help="Also exercise exact interrupted optimizer restart/merge on a tiny CPU PyTorch model.",
    )
    args = parser.parse_args()
    checks(args.workspace.resolve(), args.optimizer)
