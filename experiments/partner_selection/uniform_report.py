"""Pair uniform runs and fill missing candidate baselines from saved history."""

import hashlib
import json
from pathlib import Path

from .bank import load_bank
from .planning import Branch, exposure_counts, update_schedule


def _read_run(folder: Path):
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    result = json.loads((folder / "uniform.json").read_text(encoding="utf-8"))
    bank = load_bank(config["bank"])
    manifest_hash = hashlib.sha256(bank.manifest_path.read_bytes()).hexdigest()
    if manifest_hash != config["bank_sha256"]:
        raise ValueError(f"Partner manifest changed after the run in {folder}")
    for name in ("seed", "pool", "history", "experiment_id"):
        if result[name] != config[name]:
            raise ValueError(f"Result and run configuration disagree on {name} in {folder}")
    candidates = list(bank.candidate_pools[config["pool"]])
    settings = config["settings"]
    budget, block = settings["budget_updates"], settings["block_updates"]
    schedule = update_schedule(Branch("uniform", tuple(candidates)), candidates, budget,
                               block, rotation=config["seed"])
    if (result["branch"] != "uniform" or result["partners"] != candidates
            or result["training_updates"] != budget
            or result["partner_update_counts"] != exposure_counts(schedule, candidates)):
        raise ValueError(f"Expected the configured uniform training run in {folder}")
    return config, result, bank, schedule


def _candidate_before(config, result, bank, checkpoint: Path):
    if "candidate_before" in result:
        return result["candidate_before"]

    from .runtime import Runtime, Settings, _restore_history

    print(f"补测 seed {config['seed']} 的 {config['pool']} 候选队友训练前成绩", flush=True)
    settings = Settings(**config["settings"])
    runtime = Runtime(bank, settings, config["seed"])
    state, _, _ = _restore_history(runtime, config["history"], checkpoint)
    return runtime.evaluate(state.params, result["partners"], settings.eval_episodes,
                            seed=config["seed"] * 100000 + 951)


def _compare_seed(old_folder: Path, new_folder: Path) -> list[str]:
    old, old_result, old_bank, old_schedule = _read_run(old_folder)
    new, new_result, new_bank, new_schedule = _read_run(new_folder)
    if (old["seed"] != new["seed"] or old["history"] != new["history"]
            or old_bank.layout != new_bank.layout):
        raise ValueError("Pair runs with the same seed, old history, and layout")
    for name in ("method", "num_envs", "num_steps", "old_stage_updates", "budget_updates",
                 "block_updates", "reg_coef", "reward_shaping_horizon", "eval_episodes",
                 "eval_interval_updates"):
        if old["settings"][name] != new["settings"][name]:
            raise ValueError(f"Uniform runs used different {name}")
    if old_schedule != new_schedule:
        raise ValueError("Uniform runs used different rotation schedules")
    if (old_bank.evaluation != new_bank.evaluation
            or any(old_bank.resolve(p).resolve() != new_bank.resolve(p).resolve()
                   for p in [*old["history"], *old_bank.evaluation])):
        raise ValueError("Uniform runs used different old or evaluation partners")
    old_candidates, new_candidates = old_result["partners"], new_result["partners"]
    if {old_bank.resolve(p).resolve() for p in old_candidates}.intersection(
            new_bank.resolve(p).resolve() for p in new_candidates):
        raise ValueError("Expected two disjoint candidate pools")
    checkpoint = old_folder / "history_state.pkl"
    if not new.get("history_checkpoint") or Path(new["history_checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError("The new run must have resumed the original run's history checkpoint")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    old_curve, new_curve = old_result["learning_curve"], new_result["learning_curve"]
    if [p["at_update"] for p in old_curve] != [p["at_update"] for p in new_curve]:
        raise ValueError("Uniform runs used different evaluation checkpoints")
    old_before = _candidate_before(old, old_result, old_bank, checkpoint)
    new_before = _candidate_before(new, new_result, new_bank, checkpoint)

    def score(evaluation, partner):
        return evaluation[partner]["mean_soups"]

    lines = [f"## Seed {old['seed']} · {old['pool']} 与 {new['pool']}", "",
             "### 旧队友逐次回测", "",
             "| 更新次数 | 旧队友 | 旧池成绩 | 新池成绩 | 旧池相对起点 | 新池相对起点 |",
             "| ---: | --- | ---: | ---: | ---: | ---: |"]
    old_points = [(0, old_result["before"])] + [(p["at_update"], p["evaluation"]) for p in old_curve]
    new_points = [new_result["before"]] + [p["evaluation"] for p in new_curve]
    if old_points[-1][0] != len(old_schedule):
        old_points.append((len(old_schedule), old_result["after"]))
        new_points.append(new_result["after"])
    for (update, old_eval), new_eval in zip(old_points, new_points):
        for label, partner in zip("ABC", old["history"]):
            a, b = score(old_eval, partner), score(new_eval, partner)
            d0 = a - score(old_result["before"], partner)
            d1 = b - score(new_result["before"], partner)
            lines.append(f"| {update} | {label} ({partner}) | {a:.3f} | {b:.3f} | {d0:+.3f} | {d1:+.3f} |")

    lines.extend(["", "### 候选队友训练前后成绩", "",
                  "同一行表示同一个轮换位置，两列对应不同队友。", "",
                  "| 轮换位置 | 旧池队友 | 训练前 → 终点（变化） | 新池队友 | 训练前 → 终点（变化） |",
                  "| ---: | --- | ---: | --- | ---: |"])
    order = list(dict.fromkeys(old_schedule))
    for position, index in enumerate(order, start=1):
        a, b = old_candidates[index], new_candidates[index]
        aa, ab = score(old_before, a), score(old_result["candidate_after"], a)
        ba, bb = score(new_before, b), score(new_result["candidate_after"], b)
        lines.append(f"| {position} | {a} | {aa:.3f} → {ab:.3f} ({ab-aa:+.3f}) | "
                     f"{b} | {ba:.3f} → {bb:.3f} ({bb-ba:+.3f}) |")

    lines.extend(["", "### 陌生队友终点评测", "", "| 队友 | 旧池成绩 | 新池成绩 | 新池比旧池多送 |",
                  "| --- | ---: | ---: | ---: |"])
    for index, p in enumerate(old_bank.evaluation, start=1):
        a, b = score(old_result["after"], p), score(new_result["after"], p)
        lines.append(f"| E{index} ({p}) | {a:.3f} | {b:.3f} | {b-a:+.3f} |")
    lines.extend(["", "### 候选队友权重来源", "", "| 训练池 | 队友 | 权重所属训练 / 文件 |",
                  "| --- | --- | --- |"])
    for config, bank, candidates in ((old, old_bank, old_candidates), (new, new_bank, new_candidates)):
        for p in candidates:
            path = bank.resolve(p)
            lines.append(f"| {config['pool']} | {p} | `{path.parent.name}/{path.name}` |")
    return lines


def compare_uniform_runs(pairs: list[list[str]], output: Path) -> None:
    lines = ["# 均匀轮练的新旧候选池对照", "",
             "所有成绩以汤／局为单位。每个种子的新旧池从同一个 A→B→C 检查点出发。", ""]
    for old, new in pairs:
        lines.extend(_compare_seed(Path(old).resolve(), Path(new).resolve()))
        lines.append("")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
