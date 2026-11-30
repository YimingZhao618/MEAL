"""Checks for suite progress across multiple training stages without JAX."""

import json
from pathlib import Path
import tempfile
import unittest

from experiments.partner_selection.progress import SuiteProgress


class SuiteProgressTests(unittest.TestCase):
    def test_counts_updates_across_stages_and_reports_gpu_memory(self):
        now = [0.0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.jsonl"
            reporter = SuiteProgress(
                total_updates=5, num_envs=8, num_steps=50,
                interval_updates=2, output_path=path,
                clock=lambda: now[0],
                memory_probe=lambda: ("2", 58, 582, 49140),
            )
            first = reporter.stage_callback("old A", 2)
            now[0] = 10.0
            first(1)
            first(1)
            now[0] = 20.0
            first(2)
            second = reporter.stage_callback("single D", 3)
            now[0] = 30.0
            second(1)
            now[0] = 40.0
            second(2)
            now[0] = 50.0
            second(3)
            rows = [json.loads(line) for line in path.read_text().splitlines()]

        self.assertEqual([row["completed_updates"] for row in rows],
                         [1, 2, 3, 4, 5])
        self.assertEqual(rows[-1]["completed_environment_steps"], 2000)
        self.assertEqual(rows[-1]["remaining_hours_estimate"], 0.0)
        self.assertEqual(rows[2]["stage"], "single D")
        self.assertEqual(rows[0]["gpu_memory_used_mib"], 582)
        self.assertEqual(rows[0]["gpu_utilization_percent"], 58)


if __name__ == "__main__":
    unittest.main()
