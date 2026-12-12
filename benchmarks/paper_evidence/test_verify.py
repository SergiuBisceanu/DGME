"""Regression cases for table identities, shared baselines, and highlighted results."""

from pathlib import Path
import unittest

from verify import read, table_layout

HERE = Path(__file__).resolve().parent


class TablePresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tex = (HERE.parents[1] / "paper/DGME-paper.tex").read_text()
        start = tex.index(r"\tabcaption{tab:ranks}")
        cls.block = r"\begin{tabblock}" + tex[start:tex.index(r"\end{tabblock}", start)] + r"\end{tabblock}"
        cls.expected = read(HERE / "reference.json")["layout"]["ranks"]

    def test_registered_comparison(self):
        self.assertEqual(table_layout(self.block)["ranks"], self.expected)

    def test_duplicate_table_label_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate evidence table"):
            table_layout(self.block + self.block)

    def test_emphasis_belongs_to_the_correct_draw(self):
        revised = self.block.replace(r"(\textbf{23}, 23)", r"(23, \textbf{23})")
        self.assertNotEqual(table_layout(revised)["ranks"], self.expected)

    def test_unedited_results_stay_plain(self):
        revised = self.block.replace("& 79.12 &", r"& \textbf{79.12} &")
        with self.assertRaisesRegex(ValueError, "Unfitted reference"):
            table_layout(revised)


if __name__ == "__main__":
    unittest.main()
