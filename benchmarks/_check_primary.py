"""Exercise the unmodified six-state worker up to the model-load boundary on CPU."""

import argparse
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import external
import primary128


def check(workspace, frozen, worker):
    import torch

    class ReachedModelLoad(Exception):
        pass

    with tempfile.TemporaryDirectory() as temp:
        trial = Path(temp).resolve()
        for name in ("reference", "kernel"):
            (trial / name).symlink_to(workspace / name, target_is_directory=True)
        (trial / "primary128").mkdir()
        (trial / "primary128/analysis").symlink_to(
            workspace / "primary128/analysis", target_is_directory=True
        )
        checkpoint = trial / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}")
        out = trial / "primary128/fresh/export"
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
            patch.object(external.subprocess, "Popen") as launch,
        ):
            launch.return_value.wait.return_value = 0
            primary128.train(trial, checkpoint)
            window = (out / "window.json").read_bytes()
            primary128.train(trial, checkpoint)
            assert (
                out / "window.json"
            ).read_bytes() == window and launch.call_count == 2
            command = launch.call_args.args[0]
            assert command[2:] == [
                str(trial / "kernel/run.py"),
                "--gpu",
                "0",
                "--checkpoint",
                str(checkpoint),
                "--out",
                str(out),
            ]
            args = argparse.Namespace(gpu="0", checkpoint=checkpoint, out=out)
            with (
                patch.object(torch.cuda, "device_count", return_value=1),
                patch.object(
                    worker.old, "load35", side_effect=ReachedModelLoad
                ) as load,
            ):
                try:
                    frozen.run(args)
                except ReachedModelLoad:
                    pass
                else:
                    raise AssertionError(
                        "Did not reach the 128-family checkpoint loader"
                    )
                assert load.call_count == 1 and load.call_args.args[0] == checkpoint
                assert external.read(out / "binding.json")[
                    "window_sha256"
                ] == external.sha(out / "window.json")
            with patch.object(torch.cuda, "device_count", return_value=2):
                try:
                    frozen.run(args)
                except ValueError as exc:
                    assert "One admitted physical GPU" in str(exc)
                else:
                    raise AssertionError("Six-state worker admitted two devices")
    print(
        "The original six-state GPU worker verified its native release and deadline, reached the checkpoint loader on one emulated device, and rejected two.",
        flush=True,
    )
