"""Regression cases for diagram labels, table identities, and highlighted results."""

from pathlib import Path
import unittest

from verify import read, table_layout, verify_pipeline

HERE = Path(__file__).resolve().parent


class PipelineTests(unittest.TestCase):
    diagram = r"""
    \foreach \x/\i/\v in {1/1/A, 2/2/B, 3/3/B, 4/4/A}{
        \node at (\x,4) {$q_{\i}$};
        \node at (\x,3) {$\v$};
    }
    \foreach \x in {2,4}{\draw[selectedmark] (\x-.2,2.8) -- (\x+.2,2.8);}
    \foreach \x/\i in {5/1, 6/2, 7/3}{
        \node at (\x,2) {$t_{\i}$};
    }
    \foreach \x in {6,7}{\draw[selectedmark] (\x-.2,1.8) -- (\x+.2,1.8);}
    """

    def test_move_labels_with_marks(self):
        verify_pipeline(self.diagram)
        moved = self.diagram.replace("2/2/B", "2.5/2/B").replace("{2,4}", "{4,2.50}")
        verify_pipeline(moved.replace("7/3", "8/3").replace("{6,7}", "{6,8}"))

    def test_wrong_labels(self):
        for src, dst in (
            ("3/3/B", "3/3/A"),
            ("5/1", "5/2"),
            ("4/4/A", "3/4/A"),
            (r"$\v$", "$A$"),
            (r"$t_{\i}$", "$t_1$"),
        ):
            with self.subTest(src=src), self.assertRaisesRegex(ValueError, "labels"):
                verify_pipeline(self.diagram.replace(src, dst))

    def test_wrong_or_missing_marks(self):
        for src, dst in (("{2,4}", "{3,4}"), ("{6,7}", "{5,7}"), ("selectedmark", "plain")):
            with self.subTest(src=src), self.assertRaisesRegex(ValueError, "underlines"):
                verify_pipeline(self.diagram.replace(src, dst))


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
