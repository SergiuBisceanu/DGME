"""Check archived code boundaries without the private archives or model weights."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import external
import primary128


class ArchiveIntegrityTests(unittest.TestCase):
    def setUp(self):
        trial = tempfile.TemporaryDirectory()
        self.addCleanup(trial.cleanup)
        self.workspace = Path(trial.name)
        self.root = self.workspace / "reference"
        self.folder = self.root / "grader"
        self.folder.mkdir(parents=True)
        source = self.folder / "registered.py"
        source.write_bytes(b"# registered source\n")
        ledger = json.dumps({"grader/registered.py": external.sha(source)}).encode()
        (self.root / "ARCHIVE-SHA256.json").write_bytes(ledger)
        pin = patch.object(external, "LEDGER_SHA", hashlib.sha256(ledger).hexdigest())
        pin.start()
        self.addCleanup(pin.stop)

    def test_import_only_registered_files(self):
        external.audit_reference(self.root)
        (self.folder / "unregistered.py").touch()
        with self.assertRaisesRegex(ValueError, "import directory"):
            external.audit_reference(self.root)

    def test_reject_bytecode_cache(self):
        (self.folder / "__pycache__").mkdir()
        with self.assertRaisesRegex(ValueError, "import directory"):
            external.audit_reference(self.root)

    def test_reject_redirected_import_directory(self):
        moved = self.folder.rename(self.workspace / "moved")
        self.folder.symlink_to(moved, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "import directory"):
            external.audit_reference(self.root)

    def test_worker_checks_source_before_loading(self):
        (self.folder / "registered.py").write_bytes(b"# changed source\n")
        with patch.object(external.sys, "dont_write_bytecode", True):
            with self.assertRaisesRegex(ValueError, "Changed evidence member"):
                external.compute_child(self.workspace, self.workspace / "model")

    def test_local_comparator_implements_original_rule(self):
        primary128.verify_comparator(Path(__file__).parent / "frozen/public_tasks.source")
        self.assertTrue(primary128.match([{"x": 1.0}], [{"x": 1.0000001}]))
        self.assertFalse(primary128.match([True], [1]))
        self.assertFalse(primary128.match([1], (1,)))

    def test_reject_changed_scoring_rule(self):
        other = self.workspace / "different.source"
        other.write_text("def match(a, b): return a == b")
        with self.assertRaisesRegex(ValueError, "comparator"):
            primary128.verify_comparator(other)

    def test_primary_grader_requires_all_four_sources(self):
        with self.assertRaisesRegex(ValueError, "Different grading dependencies"):
            primary128.grader(self.root, {"scoring_code_sha256": {}})


if __name__ == "__main__":
    unittest.main()
