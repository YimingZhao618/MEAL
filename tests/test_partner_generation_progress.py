"""Checks for the host-side BRDiv progress report without JAX dependencies."""

import json
from pathlib import Path
import tempfile
import unittest

from experiments.partner_adaptation.partner_generation.progress import ProgressReporter


class ProgressReporterTests(unittest.TestCase):
    def test_estimates_hours_after_two_reports_and_ignores_duplicate_seeds(self):
        now = [0.0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.jsonl"
            reporter = ProgressReporter(
                total_updates=100, interval_updates=20, output_path=path,
                clock=lambda: now[0], memory_probe=lambda: ("2", 40000, 49140),
            )
            now[0] = 30.0
            reporter(1)
            reporter(1)
            now[0] = 90.0
            reporter(20)
            reporter(20)
            now[0] = 300.0
            reporter(100)
            rows = [json.loads(line) for line in path.read_text().splitlines()]

        self.assertEqual([row["update"] for row in rows], [1, 20, 100])
        self.assertIsNone(rows[0]["remaining_hours_estimate"])
        self.assertAlmostEqual(rows[1]["remaining_hours_estimate"],
                               round((100 - 20) / (19 / 60) / 3600, 4))
        self.assertEqual(rows[2]["remaining_hours_estimate"], 0.0)
        self.assertEqual(rows[1]["gpu_memory_used_mib"], 40000)


if __name__ == "__main__":
    unittest.main()
