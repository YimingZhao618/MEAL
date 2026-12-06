"""Offline analysis of selection necessity, retention, and probe ranking."""

from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean


def summarize_old_partner_retention(before: dict, curve: list[dict], after: dict,
                                    old: list[str], final_update: int) -> dict:
    warning_drop, substantial_drop = 0.5, 1.0
    evaluations = {point["at_update"]: point["evaluation"] for point in curve}
    evaluations[final_update] = after
    partners = {}
    for name in old:
        baseline = before[name]["mean_soups"]
        checkpoints = []
        for update, evaluation in sorted(evaluations.items()):
            score = evaluation[name]["mean_soups"]
            checkpoints.append({"at_update": update, "mean_soups": score,
                                "drop_from_baseline": baseline - score})
        first_warning = next((p for p in checkpoints if p["drop_from_baseline"] >= warning_drop), None)
        first_substantial = next((p for p in checkpoints
                                  if p["drop_from_baseline"] >= substantial_drop), None)
        final = checkpoints[-1]
        partners[name] = {
            "baseline_mean_soups": baseline,
            "checkpoints": checkpoints,
            "first_warning_update": first_warning["at_update"] if first_warning else None,
            "first_substantial_drop_update": first_substantial["at_update"] if first_substantial else None,
            "final_drop_from_baseline": final["drop_from_baseline"],
            "substantial_drop_at_end": final["drop_from_baseline"] >= substantial_drop,
            "recovery_since_first_warning": (
                final["mean_soups"] - first_warning["mean_soups"] if first_warning else None),
        }
    return {"unit": "soups_per_episode", "warning_drop": warning_drop,
            "substantial_drop": substantial_drop, "old_partners": partners}


def _ranks(values: list[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    position = 0
    while position < len(ordered):
        index = ordered[position]
        start = position
        end = position
        while end + 1 < len(values) and values[ordered[end + 1]] == values[index]:
            end += 1
        rank = (start + end) / 2 + 1
        for tied in ordered[start:end + 1]:
            result[tied] = rank
        position = end + 1
    return result


def _rank_correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3 or len(right) != len(left):
        return None
    a, b = _ranks(left), _ranks(right)
    avg_a, avg_b = mean(a), mean(b)
    numerator = sum((x - avg_a) * (y - avg_b) for x, y in zip(a, b))
    denominator = (sum((x - avg_a) ** 2 for x in a)
                   * sum((y - avg_b) ** 2 for y in b)) ** 0.5
    return numerator / denominator if denominator else None


def load_results(root: str | Path) -> list[dict]:
    records = []
    for path in sorted(Path(root).rglob("*.json")):
        if path.name == "history.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") == 1 and "branch" in data:
            data["result_file"] = str(path)
            records.append(data)
    if not records:
        raise ValueError(f"No branch results found under {root}")
    return records


def analyse_sequences(
    root: str | Path, old: list[str], evaluation: list[str],
    max_old_drop: dict[str, float], min_gain: float,
) -> dict:
    """Compare equal-budget sequential selectors at matched seeds and rounds."""
    records = []
    for path in sorted(Path(root).rglob("round_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") == 2:
            records.append(data)
    if not records:
        raise ValueError("No sequence rounds found")
    groups = defaultdict(dict)
    for record in records:
        key = (record["layout"], tuple(record["pool_order"]), record["pool"],
               record["round"], tuple(record["history"]),
               record["method"], record.get("experiment_id", "legacy"),
               record["seed"])
        if record["selector"] in groups[key]:
            raise ValueError(f"Duplicate sequence selector: {key}, {record['selector']}")
        groups[key][record["selector"]] = record
    rows = []
    for key, selectors in groups.items():
        uniform = selectors.get("uniform")
        for name, record in selectors.items():
            if name == "uniform":
                continue
            new_score = mean(record["after"][p]["mean_return"] for p in evaluation)
            old_drop = {p: record["initial_old"][p]["mean_return"]
                           - record["after"][p]["mean_return"] for p in old}
            row = {
                "layout": key[0], "pool_order": list(key[1]),
                "pool": key[2], "round": key[3],
                "history": list(key[4]), "method": key[5],
                "experiment_id": key[6], "seed": key[7],
                "selector": name, "new_score": new_score,
                "old_drop": old_drop,
                "feasible": all(old_drop[p] <= max_old_drop[p] for p in old),
                "probe_environment_steps": record["probe_environment_steps"],
            }
            if uniform is not None:
                uniform_new = mean(uniform["after"][p]["mean_return"] for p in evaluation)
                row["gain_over_uniform"] = new_score - uniform_new
                row["uniform_old_drop"] = {
                    p: uniform["initial_old"][p]["mean_return"]
                       - uniform["after"][p]["mean_return"] for p in old
                }
                row["uniform_feasible"] = all(
                    row["uniform_old_drop"][p] <= max_old_drop[p] for p in old)
            rows.append(row)
    final_round_by_trajectory = {}
    for row in rows:
        trajectory = (row["layout"], tuple(row["pool_order"]),
                      tuple(row["history"]), row["method"], row["experiment_id"],
                      row["seed"], row["selector"])
        previous = final_round_by_trajectory.get(trajectory)
        if previous is None or row["round"] > previous["round"]:
            final_round_by_trajectory[trajectory] = row
    by_selector = defaultdict(list)
    for row in final_round_by_trajectory.values():
        if "gain_over_uniform" in row:
            by_selector[row["selector"]].append(row)
    summary = {}
    for name, matched in by_selector.items():
        fully_feasible = all(row["feasible"] and row["uniform_feasible"]
                             for row in matched)
        gains = [row["gain_over_uniform"] for row in matched]
        interval = bootstrap_mean_interval(gains) if fully_feasible else None
        if not all(row["uniform_feasible"] for row in matched):
            decision = "uniform retention failed"
        elif not all(row["feasible"] for row in matched):
            decision = "selected retention failed"
        elif interval and interval[0] > min_gain:
            decision = "selection benefit confirmed"
        elif interval and interval[1] < min_gain:
            decision = "no confirmed selection benefit"
        else:
            decision = "insufficient evidence"
        summary[name] = {
            "matched_round_count": len(matched),
            "selected_retention_rate": sum(row["feasible"] for row in matched) / len(matched),
            "uniform_retention_rate": sum(row["uniform_feasible"] for row in matched) / len(matched),
            "mean_gain_over_uniform": mean(gains),
            "bootstrap_95_interval": interval,
            "decision": decision,
        }
    return {"matched_rounds": rows,
            "final_rounds_used_for_summary": list(final_round_by_trajectory.values()),
            "by_selector": summary}


def scores(record: dict, old: list[str], evaluation: list[str], max_old_drop: dict[str, float]) -> dict:
    before, after = record["before"], record["after"]
    old_drop = {
        name: before[name]["mean_return"] - after[name]["mean_return"]
        for name in old
    }
    return {
        "new_score": mean(after[name]["mean_return"] for name in evaluation),
        "old_drop": old_drop,
        "feasible": all(old_drop[name] <= max_old_drop[name] for name in old),
    }


def choose_from_probe(branches: dict[str, dict], criterion: str, count: int) -> str:
    first = next(iter(branches.values()))
    probe = first["probe"]
    if criterion not in ("mean_return", "variance_return"):
        raise ValueError("Unknown probe criterion")
    selected = sorted(probe, key=lambda name: probe[name][criterion], reverse=True)[:count]
    if count == 1:
        label = f"single_{selected[0]}"
    else:
        label = next(
            (name for name, record in branches.items()
             if name.startswith("pair_") and set(record["partners"]) == set(selected)),
            "",
        )
    if label not in branches:
        raise ValueError(f"Probe selected absent branch: {label}")
    return label


def analyse_suite(
    branches: dict[str, dict], old: list[str], evaluation: list[str],
    max_old_drop: dict[str, float], min_gain: float,
) -> dict:
    if "uniform" not in branches:
        raise ValueError("Missing uniform baseline")
    available = {
        name: record for name, record in branches.items()
        if name.startswith("single_") or name.startswith("pair_")
    }
    if not available:
        raise ValueError("Missing selected branches")
    measured = {name: scores(record, old, evaluation, max_old_drop)
                for name, record in branches.items()}
    unconstrained = max(available, key=lambda name: measured[name]["new_score"])
    feasible = [name for name in available if measured[name]["feasible"]]
    constrained = max(feasible, key=lambda name: measured[name]["new_score"]) if feasible else None
    uniform = measured["uniform"]
    gap = (measured[constrained]["new_score"] - uniform["new_score"]
           if constrained is not None and uniform["feasible"] else None)
    selectors = {}
    for criterion in ("mean_return", "variance_return"):
        for count in (1, 2):
            label = choose_from_probe(available, criterion, count)
            selectors[f"{criterion}_top{count}"] = {
                "branch": label,
                "new_score": measured[label]["new_score"],
                "old_drop": measured[label]["old_drop"],
                "feasible": measured[label]["feasible"],
                "gain_over_uniform": measured[label]["new_score"] - uniform["new_score"],
            }
    cost_aware = {}
    for name, record in branches.items():
        if name.startswith("cost_aware_"):
            cost_aware[name] = {
                "new_score": measured[name]["new_score"],
                "old_drop": measured[name]["old_drop"],
                "feasible": measured[name]["feasible"],
                "gain_over_uniform": measured[name]["new_score"] - uniform["new_score"],
                "total_environment_steps": record["total_environment_steps"],
                "uniform_training_step_budget": record["uniform_training_step_budget"],
            }
    probe = next(iter(available.values()))["probe"]
    micro = next(iter(available.values())).get("micro_probe_after", {})
    candidate_rows = []
    for name in probe:
        branch_name = f"single_{name}"
        if branch_name not in available:
            continue
        row = {
            "candidate": name,
            "short_mean": probe[name]["mean_return"],
            "short_variance": probe[name]["variance_return"],
            "new_score_after_training": measured[branch_name]["new_score"],
            "largest_old_drop_after_training": max(measured[branch_name]["old_drop"].values()),
        }
        if name in micro:
            baseline = available[branch_name]["before"]
            row["micro_new_gain"] = mean(
                micro[name][partner]["mean_return"] - baseline[partner]["mean_return"]
                for partner in evaluation)
            row["micro_largest_old_drop"] = max(
                baseline[partner]["mean_return"] - micro[name][partner]["mean_return"]
                for partner in old)
        candidate_rows.append(row)
    diagnostics = {"candidate_rows": candidate_rows}
    if len(candidate_rows) >= 3:
        target_new = [row["new_score_after_training"] for row in candidate_rows]
        target_old = [row["largest_old_drop_after_training"] for row in candidate_rows]
        for field in ("short_mean", "short_variance", "micro_new_gain",
                      "micro_largest_old_drop"):
            if all(field in row for row in candidate_rows):
                values = [row[field] for row in candidate_rows]
                diagnostics[field + "_vs_new_score_rank_correlation"] = _rank_correlation(values, target_new)
                diagnostics[field + "_vs_old_drop_rank_correlation"] = _rank_correlation(values, target_old)
    return {
        "unconstrained_best": unconstrained,
        "retention_constrained_best": constrained,
        "retention_changes_choice": constrained is not None and unconstrained != constrained,
        "uniform": uniform,
        "best_feasible": measured.get(constrained) if constrained else None,
        "oracle_gain_over_uniform": gap,
        "meets_min_gain_descriptively": gap is not None and gap >= min_gain,
        "probe_selectors": selectors,
        "cost_aware_selectors": cost_aware,
        "probe_diagnostics": diagnostics,
        "all_branch_scores": measured,
    }


def _percentile(sorted_values: list[float], fraction: float) -> float:
    index = (len(sorted_values) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] * (high - index) + sorted_values[high] * (index - low)


def bootstrap_mean_interval(values: list[float], replicates: int = 2000, seed: int = 0):
    if len(values) < 3:
        return None
    rng = random.Random(seed)
    draws = sorted(mean(rng.choice(values) for _ in values) for _ in range(replicates))
    return [_percentile(draws, 0.025), _percentile(draws, 0.975)]


def analyse_results(
    records: list[dict], old: list[str], evaluation: list[str],
    max_old_drop: dict[str, float], min_gain: float,
) -> dict:
    groups = defaultdict(dict)
    for record in records:
        key = (record["layout"], record["pool"], tuple(record["history"]),
               record["method"], record.get("experiment_id", "legacy"),
               record["seed"])
        if record["branch"] in groups[key]:
            raise ValueError(f"Duplicate branch result: {key}, {record['branch']}")
        groups[key][record["branch"]] = record
    summaries = {}
    by_condition = defaultdict(list)
    for key, branches in groups.items():
        outcome = analyse_suite(branches, old, evaluation, max_old_drop, min_gain)
        label = "|".join(map(str, key))
        summaries[label] = outcome
        by_condition[key[:-1]].append((key[-1], branches, outcome))

    # Fix one winner on development seeds, then assess it on disjoint seeds.
    # The noisy best branch from the same data is only a diagnostic upper bound.
    confirmations = {}
    for condition, runs in by_condition.items():
        runs = sorted(runs, key=lambda item: item[0])
        holdouts = []
        development, confirmation = runs[:len(runs) // 2], runs[len(runs) // 2:]
        chosen = None
        if len(development) >= 2 and len(confirmation) >= 2:
            candidate_names = sorted(name for name in development[0][1]
                                     if name.startswith("single_") or name.startswith("pair_"))
            averages = {}
            for name in candidate_names:
                observations = [scores(branches[name], old, evaluation, max_old_drop)
                                for _, branches, _ in development if name in branches]
                if len(observations) != len(development):
                    continue
                if all(value["feasible"] for value in observations):
                    averages[name] = mean(value["new_score"] for value in observations)
            if averages:
                chosen = max(averages, key=averages.get)
                for heldout_seed, heldout_branches, _ in confirmation:
                    chosen_result = scores(heldout_branches[chosen], old, evaluation, max_old_drop)
                    uniform_result = scores(heldout_branches["uniform"], old, evaluation, max_old_drop)
                    holdouts.append({
                        "heldout_seed": heldout_seed,
                        "selected_on_development_seeds": chosen,
                        "chosen_feasible": chosen_result["feasible"],
                        "uniform_feasible": uniform_result["feasible"],
                        "confirmed_gain": chosen_result["new_score"] - uniform_result["new_score"],
                    })
        fully_feasible = bool(holdouts) and all(
            item["chosen_feasible"] and item["uniform_feasible"]
            for item in holdouts)
        usable = [item["confirmed_gain"] for item in holdouts] if fully_feasible else []
        interval = bootstrap_mean_interval(usable)
        if holdouts and not all(item["uniform_feasible"] for item in holdouts):
            decision = "uniform retention failed in confirmation"
        elif holdouts and not all(item["chosen_feasible"] for item in holdouts):
            decision = "selected retention failed in confirmation"
        elif interval is None:
            decision = "insufficient evidence"
        elif interval[0] > min_gain:
            decision = "selection potential confirmed"
        elif interval[1] < min_gain:
            decision = "no-go for this selection family"
        else:
            decision = "insufficient evidence"
        confirmations["|".join(map(str, condition))] = {
            "development_seeds": [seed for seed, _, _ in development],
            "confirmation_seeds": [seed for seed, _, _ in confirmation],
            "choice_fixed_before_confirmation": chosen,
            "holdouts": holdouts,
            "selected_retention_rate": (
                sum(item["chosen_feasible"] for item in holdouts) / len(holdouts)
                if holdouts else None),
            "uniform_retention_rate": (
                sum(item["uniform_feasible"] for item in holdouts) / len(holdouts)
                if holdouts else None),
            "usable_seed_count": len(usable),
            "confirmed_mean_gain": mean(usable) if usable else None,
            "bootstrap_95_interval": interval,
            "min_gain": min_gain,
            "decision": decision,
        }
    return {"suite_summaries": summaries, "cross_seed_confirmation": confirmations}

