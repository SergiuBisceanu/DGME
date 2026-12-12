"""Regression cases for one shared parent answer and the three clustered contrasts."""

import sys
import unittest
from unittest.mock import patch

from records import HERE, SHARED, read
from replay import summarize, table_rows


class RoutedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(HERE / "outcomes.json")
        cls.fits = read(HERE / "fits.json")

    def test_registered_comparison(self):
        actual = summarize(self.rows)
        self.assertEqual(actual["matched_problem_draws"], 144)
        self.assertEqual(actual["by_arm"]["parent"]["evaluations"], 48)
        pairs = actual["dgme_minus"]["attention_lora16"]
        self.assertEqual((pairs["gains"], pairs["losses"]), (24, 2))
        for a, b in zip(
            pairs["ci_bonferroni_pp"],
            (5.555555555555555, 27.083333333333336),
            strict=True,
        ):
            self.assertAlmostEqual(a, b)
        timing = table_rows(self.rows, self.fits)
        self.assertAlmostEqual(timing["dgme16"]["mean_fit_seconds"], 6.097696541129456)
        self.assertIsNone(timing["parent"]["mean_fit_seconds"])

    def test_invalid_times_are_rejected(self):
        for invalid in (-1, float("nan"), float("inf")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "fit or capture"):
                table_rows(self.rows, [dict(self.fits[0], fit_seconds=invalid), *self.fits[1:]])
        with self.assertRaisesRegex(ValueError, "shared capture"):
            table_rows(self.rows, [dict(self.fits[0], capture_seconds=0), *self.fits[1:]])
        for change in (dict(elapsed_s=0, ttft_s=0), dict(after_first_s=-1), dict(after_first_s=0)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "decode timing"):
                table_rows([dict(self.rows[0], **change), *self.rows[1:]], self.fits)
        for change in (dict(fit_seconds=0), dict(capture_seconds=1), dict(fit_seconds=True)):
            fits = [dict(f, **change) if f["method"] == "attention_lora16" else f for f in self.fits]
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "fit or capture"):
                table_rows(self.rows, fits)

    def test_empty_fixtures_never_pass(self):
        with patch.object(sys, "path", [str(SHARED), *sys.path]):
            import guest
            from grading import source_check
        for grader in (source_check, guest.fixtures):
            with self.subTest(grader=grader.__name__), self.assertRaisesRegex(ValueError, "one test case"):
                grader("", "solve", [])

    def test_parent_once_and_fit_count(self):
        duplicate = [*self.rows, next(r for r in self.rows if r["method"] == "parent")]
        with self.assertRaisesRegex(ValueError, "Incomplete or repeated"):
            summarize(duplicate)
        with self.assertRaisesRegex(ValueError, "Incomplete fit costs"):
            table_rows(self.rows, self.fits[:-1])


if __name__ == "__main__":
    unittest.main()
