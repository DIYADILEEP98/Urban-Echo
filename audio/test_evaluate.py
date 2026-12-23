"""Tiny invented cases for scorer correctness only."""
import unittest
from evaluate import evaluate


class TestMetrics(unittest.TestCase):
    def test_counts_and_orientation(self):
        report = evaluate([
            dict(clip_id="a", actual="Park", predicted="Park"),
            dict(clip_id="b", actual="Park", predicted="Construction"),
            dict(clip_id="c", actual="Busy street", predicted="Busy street"),
        ])
        self.assertEqual(report["accuracy"], 2 / 3)
        self.assertEqual(report["actual_by_predicted"]["Park"]["Construction"], 1)
        self.assertEqual(report["per_class"]["Park"]["recall"], 0.5)
        self.assertIsNone(report["per_class"]["Construction"]["recall"])

    def test_bad_data(self):
        row = dict(clip_id="x", actual="Park", predicted="Park")
        for rows in ([], [row, row], [{}], [dict(row, predicted="Traffic")]):
            with self.assertRaises(ValueError):
                evaluate(rows)
