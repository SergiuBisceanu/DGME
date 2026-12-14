"""Regression cases for diagram labels, table identities, and highlighted results."""

from pathlib import Path
import unittest

from verify import read, table_layout, verify_figures, verify_pipeline, verify_tables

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


class ConsolidatedManuscriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tex = (HERE.parents[1] / "paper/DGME-paper.tex").read_text()
        cls.reference = read(HERE / "reference.json")
        cls.summary_hash = read(HERE / "receipts.json")["sources"][
            "work/second-moe-python/graded/summary.json"
        ]

    def verify(self, tex):
        verify_tables(tex, self.reference, self.reference["statistics"], self.summary_hash)

    def test_published_tables(self):
        self.verify(self.tex)

    def test_acknowledgment(self):
        acknowledgment = (
            "Astra 6.2 and Fable 5.2 helped with the companion code for this paper "
            "and with the illustrations."
        )
        self.assertEqual(self.tex.count(acknowledgment), 1)

    def test_changed_cells_and_layout(self):
        for old, new, message in (
            (r"+15.28\ [5.56,27.08]", r"-15.28\ [5.56,27.08]", "contrast"),
            ("[-13.19,5.56]", "[-12.50,4.86]", "contrast"),
            ("[-13.19,5.56]", "(-13.19,5.56)", "interval"),
            ("Two-step DGME & 2,308", "Two-step DGME & 2,307", "Numeric cells"),
            ("[2.70,5.74]", "[2.70,5.75]", "Numeric cells"),
            ("QDGME 16 & 14/24", "QDGME 16 & 14/25", "Numeric cells"),
            ("97.5 & 2/3", "97.5 & 3/3", "Numeric cells"),
            ("BF16 checkpoint", "NF4 checkpoint", "Header"),
            ("Two-step QDGME & 97.5", "QDGME & 97.5", "row identity"),
            (r"QDGME & \textbf{48.7}", "QDGME & 48.7", "highlighted result"),
            (r"\tabcaption{tab:repeat-stopping}", r"\tabcaption{tab:marks}", "table caption"),
        ):
            with self.subTest(old=old):
                self.assertEqual(self.tex.count(old), 1)
                with self.assertRaisesRegex(ValueError, message):
                    self.verify(self.tex.replace(old, new))

    def test_routed_analysis_is_pinned(self):
        with self.assertRaisesRegex(ValueError, "scorecard changed"):
            verify_tables(self.tex, self.reference, self.reference["statistics"], "0" * 64)

    def test_figure_identity(self):
        data = read(HERE / "summaries.json")
        verify_figures(self.tex, data)
        with self.assertRaisesRegex(ValueError, "figure labels"):
            verify_figures(self.tex.replace(r"\label{fig:budget}", r"\label{fig:rank}"), data)


if __name__ == "__main__":
    unittest.main()
