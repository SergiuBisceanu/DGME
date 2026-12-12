import unittest

from repetition import Repetition, first_repetition, paired_stopping_summary


class RepeatRuleTests(unittest.TestCase):
    def test_observed_stopping_pairs(self):
        study = paired_stopping_summary()
        self.assertEqual((study["pairs"], study["early_stops"], study["pass_changes"]), (48, 6, 0))
        for arm, decisions, seconds in (("ordinary", 23310, "1358.6"), ("live", 16356, "955.2")):
            self.assertEqual((study[arm]["steps"], study[arm]["passes"]), (decisions, 37))
            self.assertEqual(format(study[arm]["seconds"], ".1f"), seconds)

    def test_exact_thresholds_and_start(self):
        for period, copies in ((32, 6), (50, 4), (64, 3), (65, 3)):
            sequence = [-1] + list(range(period)) * copies
            self.assertIsNone(first_repetition(sequence[:-1]))
            self.assertEqual(first_repetition(sequence), Repetition(1, len(sequence), period))

    def test_first_endpoint_and_tie(self):
        self.assertEqual(first_repetition([7] * 256), Repetition(0, 192, 32))
        self.assertIsNone(first_repetition(range(256)))


if __name__ == '__main__':
    unittest.main()
