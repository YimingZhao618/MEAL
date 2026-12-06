"""Environment-free checks for branch budgets and decision bookkeeping."""

import json
from pathlib import Path
import tempfile
import unittest

from experiments.partner_selection.analysis import (
    analyse_suite, analyse_results, analyse_sequences, _rank_correlation,
    summarize_old_partner_retention,
)
from experiments.partner_selection.bank import load_bank, make_bank
from experiments.partner_selection.planning import diagnostic_branches, exposure_counts, update_schedule


class PlanningTests(unittest.TestCase):
    def test_four_candidates_have_eleven_equal_budget_branches(self):
        candidates = ["D1", "D2", "D3", "D4"]
        branches = diagnostic_branches(candidates)
        self.assertEqual(len(branches), 11)
        for branch in branches:
            schedule = update_schedule(branch, candidates, 24, block_updates=2)
            counts = exposure_counts(schedule, candidates)
            self.assertEqual(sum(counts.values()), 24)
            self.assertEqual({counts[name] for name in branch.partner_ids},
                             {24 // len(branch.partner_ids)})

    def test_budget_that_cannot_be_split_is_rejected(self):
        branch = diagnostic_branches(["D1", "D2", "D3", "D4"])[-1]
        with self.assertRaises(ValueError):
            update_schedule(branch, ["D1", "D2", "D3", "D4"], 14)


class BankTests(unittest.TestCase):
    def test_disjoint_bank_and_missing_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "config.pckl").write_bytes(b"placeholder")
            for index in range(5):
                (source / f"params_seed0_agent{index}.pt").write_bytes(b"placeholder")
            bank = make_bank([str(source)], str(root / "bank.json"), "cramped_room",
                             old_count=1, candidate_count=2, eval_count=1,
                             future_count=1, seed=3)
            self.assertEqual(len(bank.partners), 5)
            self.assertEqual(len(set(bank.old) | set(bank.candidate_pools["pool0"])
                                 | set(bank.evaluation) | set(bank.future)), 5)
            raw = json.loads((root / "bank.json").read_text(encoding="utf-8"))
            raw["evaluation"] = raw["old"]
            (root / "bank.json").write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bank(root / "bank.json")

            raw["evaluation"] = [bank.evaluation[0], bank.evaluation[0]]
            (root / "bank.json").write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bank(root / "bank.json")

    def test_candidate_pools_cannot_reuse_the_same_partner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "config.pckl").write_bytes(b"placeholder")
            for index in range(6):
                (source / f"params_seed0_agent{index}.pt").write_bytes(b"placeholder")
            bank = make_bank([str(source)], str(root / "bank.json"), "cramped_room",
                             old_count=1, candidate_count=2, eval_count=1,
                             pool_count=2, seed=3)
            raw = json.loads(bank.manifest_path.read_text(encoding="utf-8"))
            raw["candidate_pools"]["pool1"][0] = raw["candidate_pools"]["pool0"][0]
            bank.manifest_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bank(bank.manifest_path)


def record(branch, partners, e_score, old_scores, probe):
    before = {name: {"mean_return": 80.0} for name in ("A", "B", "C")}
    before["E"] = {"mean_return": 50.0}
    after = {name: {"mean_return": float(old_scores[name])} for name in old_scores}
    after["E"] = {"mean_return": float(e_score)}
    return {
        "branch": branch, "partners": partners, "before": before,
        "after": after, "probe": probe,
        "layout": "cramped_room", "pool": "pool0",
        "history": ["A", "B", "C"], "method": "ft", "seed": 0,
    }


class AnalysisTests(unittest.TestCase):
    def test_retention_tracks_first_warning_and_terminal_recovery_per_partner(self):
        def scores(a, b, c):
            return {name: {"mean_soups": score} for name, score in zip("ABC", (a, b, c))}

        report = summarize_old_partner_retention(
            scores(6, 6, 6), [{"at_update": 800, "evaluation": scores(5.5, 6, 6)},
                              {"at_update": 1600, "evaluation": scores(5, 6, 6.5)}],
            scores(5.75, 5, 6.5), list("ABC"), 3904,
        )["old_partners"]
        self.assertEqual(report["A"]["first_warning_update"], 800)
        self.assertEqual(report["A"]["first_substantial_drop_update"], 1600)
        self.assertEqual(report["A"]["recovery_since_first_warning"], 0.25)
        self.assertFalse(report["A"]["substantial_drop_at_end"])
        self.assertEqual(report["B"]["first_warning_update"], 3904)
        self.assertTrue(report["B"]["substantial_drop_at_end"])
        self.assertIsNone(report["C"]["first_warning_update"])
        self.assertEqual(report["C"]["final_drop_from_baseline"], -0.5)

    def test_rank_correlation_handles_ties(self):
        self.assertAlmostEqual(_rank_correlation([1, 1, 3], [1, 1, 3]), 1.0)

    def make_branches(self):
        candidates = ["D1", "D2", "D3", "D4"]
        probe = {name: {"mean_return": 10.0 - index,
                        "variance_return": 5.0 - index}
                 for index, name in enumerate(candidates)}
        branches = {}
        for branch in diagnostic_branches(candidates):
            if branch.name == "single_D1":
                e, old_a = 90.0, 70.0
            elif branch.name == "single_D2":
                e, old_a = 82.0, 78.0
            elif branch.name == "uniform":
                e, old_a = 70.0, 78.0
            else:
                e, old_a = 73.0, 78.0
            branches[branch.name] = record(
                branch.name, list(branch.partner_ids), e,
                {"A": old_a, "B": 78.0, "C": 78.0}, probe)
        return branches

    def test_retention_changes_choice_and_probe_can_violate_it(self):
        result = analyse_suite(self.make_branches(), ["A", "B", "C"], ["E"],
                               {"A": 5, "B": 5, "C": 5}, min_gain=8)
        self.assertEqual(result["unconstrained_best"], "single_D1")
        self.assertEqual(result["retention_constrained_best"], "single_D2")
        self.assertTrue(result["retention_changes_choice"])
        self.assertEqual(result["oracle_gain_over_uniform"], 12.0)
        self.assertFalse(result["probe_selectors"]["variance_return_top1"]["feasible"])

    def test_cross_seed_confirmation_needs_independent_repeats(self):
        records = []
        for seed in range(6):
            for branch in self.make_branches().values():
                copy = dict(branch)
                copy["seed"] = seed
                records.append(copy)
        result = analyse_results(records, ["A", "B", "C"], ["E"],
                                 {"A": 5, "B": 5, "C": 5}, min_gain=8)
        confirmation = next(iter(result["cross_seed_confirmation"].values()))
        self.assertEqual(confirmation["usable_seed_count"], 3)
        self.assertEqual(confirmation["development_seeds"], [0, 1, 2])
        self.assertEqual(confirmation["decision"], "selection potential confirmed")

    def test_different_budgets_do_not_merge_at_the_same_seed(self):
        records = []
        for experiment_id in ("budget_short", "budget_long"):
            for branch in self.make_branches().values():
                copy = dict(branch)
                copy["experiment_id"] = experiment_id
                records.append(copy)
        result = analyse_results(records, ["A", "B", "C"], ["E"],
                                 {"A": 5, "B": 5, "C": 5}, min_gain=8)
        self.assertEqual(len(result["suite_summaries"]), 2)

    def test_confirmation_cannot_discard_retention_failures(self):
        records = []
        for seed in range(6):
            for branch in self.make_branches().values():
                copy = dict(branch)
                copy["seed"] = seed
                copy["after"] = {name: dict(value)
                                 for name, value in branch["after"].items()}
                if seed == 5 and branch["branch"] == "single_D2":
                    copy["after"]["A"]["mean_return"] = 60.0
                records.append(copy)
        result = analyse_results(records, ["A", "B", "C"], ["E"],
                                 {"A": 5, "B": 5, "C": 5}, min_gain=8)
        confirmation = next(iter(result["cross_seed_confirmation"].values()))
        self.assertEqual(confirmation["decision"],
                         "selected retention failed in confirmation")
        self.assertEqual(confirmation["usable_seed_count"], 0)

    def test_sequence_summary_counts_retention_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in range(3):
                for selector in ("uniform", "variance_top2"):
                    after = {name: {"mean_return": 78.0}
                             for name in ("A", "B", "C")}
                    after["E"] = {"mean_return": 70.0 if selector == "uniform" else 82.0}
                    if seed == 2 and selector == "variance_top2":
                        after["A"]["mean_return"] = 60.0
                    record = {
                        "schema": 2, "layout": "cramped_room", "pool": "pool0",
                        "pool_order": ["pool0"], "round": 0,
                        "history": ["A", "B", "C"], "selector": selector,
                        "method": "ft", "experiment_id": "fixed_config", "seed": seed,
                        "initial_old": {name: {"mean_return": 80.0}
                                        for name in ("A", "B", "C")},
                        "after": after, "probe_environment_steps": 100,
                    }
                    folder = root / f"{selector}_seed{seed}"
                    folder.mkdir()
                    (folder / "round_00_pool0.json").write_text(json.dumps(record), encoding="utf-8")
            result = analyse_sequences(root, ["A", "B", "C"], ["E"],
                                       {"A": 5, "B": 5, "C": 5}, min_gain=8)
            summary = result["by_selector"]["variance_top2"]
            self.assertEqual(summary["decision"], "selected retention failed")
            self.assertAlmostEqual(summary["selected_retention_rate"], 2 / 3)


if __name__ == "__main__":
    unittest.main()

