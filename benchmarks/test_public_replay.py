"""Exercise the public data checks without running any generated code."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import regrade_35b as replay
from rival_update import prepare_wasi


class PublicReplayTests(unittest.TestCase):
    def test_paired_results(self):
        records, _, expected = replay.archived_answers()
        self.assertEqual(len(records), 576)
        self.assertEqual(len(expected), 1152)
        for arm, totals in zip(replay.ARMS, ((59, 83), (60, 78), (56, 72), (43, 43)), strict=True):
            for cap, total in zip(replay.CAPS, totals, strict=True):
                values = [v for (_, _, a, n), v in expected.items() if (a, n) == (arm, cap)]
                self.assertEqual((len(values), sum(values)), (144, total))

    def test_individual_verdict_changes_cancel_in_total(self):
        with self.assertRaisesRegex(ValueError, "changed verdicts"):
            replay.compare({"a": 0, "b": 1}, {"a": 1, "b": 0})

    def test_trace_identity_and_eos(self):
        row = dict(task="p", draw="d", arm="m", steps=2, stop="eos", elapsed_s=0.1, token_ids=[0])

        def index(*records):
            return replay.trace_index(records, ["p"], ["d"], ["m"])

        self.assertEqual(index(row)[("p", "d", "m")], row)
        for rows in ((), (row, row), (dict(row, draw="x"),), (dict(row, steps=1),),
                     (dict(row, token_ids=[248044]),), (dict(row, stop="limit"),)):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                index(*rows)

    def test_corrupt_runtime_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "grader-python-3.13.15.zip").write_bytes(b"invalid")
            with patch.object(prepare_wasi.zipfile, "ZipFile") as reader:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    prepare_wasi.prepare(root / "wasi")
                reader.assert_not_called()
            self.assertFalse((root / "wasi").exists())

    def test_runtime_directory_never_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                prepare_wasi.prepare(Path(tmp))


if __name__ == "__main__":
    unittest.main()
