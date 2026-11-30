"""The screening summary must preserve the whole cross-partner matrix."""

import unittest

from experiments.partner_selection.screening import summarize_screening


class ScreeningSummaryTests(unittest.TestCase):
    def test_reports_own_gain_and_cross_partner_returns(self):
        names = ["A", "B"]
        before = {name: {"mean_return": 2.0} for name in names}
        rows = [
            {"trained_with": "A", "after": {
                "A": {"mean_return": 8.0, "mean_soups": 2.0},
                "B": {"mean_return": 1.0, "mean_soups": 0.0}}},
            {"trained_with": "B", "after": {
                "A": {"mean_return": 2.0, "mean_soups": 0.0},
                "B": {"mean_return": 9.0, "mean_soups": 3.0}}},
        ]
        report = summarize_screening(names, before, rows)
        self.assertEqual(report["returns_by_trained_ego_and_test_partner"]["A"]["B"], 1.0)
        self.assertEqual(report["own_partner_results"]["A"]["return_gain"], 6.0)
        self.assertEqual(report["own_partner_results"]["B"]["soups_after"], 3.0)


if __name__ == "__main__":
    unittest.main()
