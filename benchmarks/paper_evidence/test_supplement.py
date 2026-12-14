"""Regression tests for the two tables outside the archived layout."""

import csv
import gzip
import json
import unittest

from supplement import HERE, check_pairs, verify_supplement


class SupplementTests(unittest.TestCase):
    tex = (HERE.parents[1] / "paper/DGME-paper.tex").read_text()

    def test_published_tables(self):
        verify_supplement(self.tex)

    def test_same_totals_but_wrong_pairs(self):
        with gzip.open(HERE.parent / "panel_checks/donor24.csv.gz", "rt") as stream:
            grades = list(csv.DictReader(stream))
        with (HERE / "donor-pairs.csv").open() as stream:
            paths = list(csv.DictReader(stream))
        middle = json.loads((HERE / "supplement.json").read_bytes())["donor24"]["passes_by_draw"]["1024"]
        # Exchange one 1,024-token verdict between two groups, holding every total fixed.
        early = next(row for row in paths if row["passed_at_512"] == "donor")
        later = next(row for row in paths if row["passed_at_1024"] == "donor" and row["pairs"] == "1")
        early["pairs"] = str(int(early["pairs"]) - 1)
        paths.append(dict(early, pairs="1", passed_at_1024="donor"))
        later["passed_at_1024"] = "both"
        with self.assertRaisesRegex(ValueError, "early donor win"):
            check_pairs(grades, middle, paths)

    def check_rejected(self, old, new):
        self.assertEqual(self.tex.count(old), 1)
        with self.assertRaises(ValueError):
            verify_supplement(self.tex.replace(old, new))

    def test_donor_counts_and_draws(self):
        for old, new in (
            ("19 & 17 & $+2$", "18 & 16 & $+2$"),
            ("56 & 51 & $+3$", "51 & 56 & $+3$"),
            ("62 & 60 & $+1$", "62 & 60 & $-1$"),
            ("$+1$ & $-2$ & $0$", "$0$ & $-2$ & $+1$"),
            ("Matched random & Draw A & Draw B", "Matched random & Draw B & Draw A"),
            ("$[0.00,15.28]$ at 512", "$[0.00,15.29]$ at 512"),
        ):
            with self.subTest(old=old):
                self.check_rejected(old, new)

    def test_replay_and_live_grades(self):
        for old, new in (
            ("59 public and 69 private", "69 public and 59 private"),
            ("Replay & 128 & 20", "Replay & 128 & 21"),
            ("80,127 & 31,137", "80,127 & 48,990"),
            ("6,954 & 0", "6,954 & 1"),
            ("During generation & 48", "Replay & 48"),
        ):
            with self.subTest(old=old):
                self.check_rejected(old, new)


if __name__ == "__main__":
    unittest.main()
