"""Cross-partner response screening before the selection experiment."""

import hashlib
import json
from pathlib import Path
import time


def summarize_screening(names: list[str], before: dict, rows: list[dict]) -> dict:
    """Keep the full return matrix; do not declare diversity from one score."""
    by_partner = {row["trained_with"]: row for row in rows}
    matrix = {
        trained: {tested: by_partner[trained]["after"][tested]["mean_return"]
                  for tested in names}
        for trained in names if trained in by_partner
    }
    own_results = {
        name: {
            "return_before": before[name]["mean_return"],
            "return_after": matrix[name][name],
            "return_gain": matrix[name][name] - before[name]["mean_return"],
            "soups_after": by_partner[name]["after"][name]["mean_soups"],
        }
        for name in names if name in by_partner
    }
    return {"names": names, "returns_by_trained_ego_and_test_partner": matrix,
            "own_partner_results": own_results}


def run_screening(bank, names: list[str], train_updates: int, num_envs: int,
                  num_steps: int, eval_episodes: int, seed: int, output_dir: str) -> Path:
    """From one random ego initialization, independently train one response per partner."""
    import wandb

    from .runtime import Runtime, Settings, _save_snapshot, _write_json

    if train_updates <= 0 or eval_episodes <= 0:
        raise ValueError("train_updates and eval_episodes must be positive")
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Screen at least two distinct partners")
    if any(name not in bank.partners for name in names):
        raise ValueError("Unknown partner in screening list")

    settings = Settings(num_envs=num_envs, num_steps=num_steps,
                        old_stage_updates=train_updates,
                        budget_updates=train_updates,
                        eval_episodes=eval_episodes, method="ft")
    tag_source = json.dumps({"bank": hashlib.sha256(bank.manifest_path.read_bytes()).hexdigest(),
                             "names": names, "updates": train_updates, "envs": num_envs,
                             "steps": num_steps, "episodes": eval_episodes, "seed": seed},
                            sort_keys=True)
    tag = hashlib.sha256(tag_source.encode()).hexdigest()[:10]
    folder = Path(output_dir).resolve() / f"{bank.layout}_seed{seed}_screen_{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "screening.json"
    runtime = Runtime(bank, settings, seed)
    with wandb.init(project="partner_screening", mode="disabled"):
        if output.exists():
            previous = json.loads(output.read_text(encoding="utf-8"))
            if (previous["names"] != names or previous["train_updates"] != train_updates
                    or previous["seed"] != seed):
                raise ValueError("Existing screening output uses different settings")
            before, rows = previous["before"], previous["rows"]
            print(f"[Screen] Resuming with {len(rows)}/{len(names)} responses complete",
                  flush=True)
        else:
            before = runtime.evaluate(runtime.initial_params, names, eval_episodes,
                                      seed=seed * 100000 + 901)
            rows = []
        completed = {row["trained_with"] for row in rows}
        started = time.monotonic()
        for index, name in enumerate(names):
            if name in completed:
                continue
            print(f"[Screen] Training response {index + 1}/{len(names)} for {name}",
                  flush=True)
            state, cl_state, metrics = runtime.train_stage(
                names, [index] * train_updates, None, None, 0,
                rng_seed=seed * 100000 + 11, stage_id=0,
            )
            after = runtime.evaluate(state.params, names, eval_episodes,
                                     seed=seed * 100000 + 901)
            _save_snapshot(folder / f"ego_for_{name}.pkl", state, cl_state,
                           train_updates, {"trained_with": name, "seed": seed})
            rows.append({"trained_with": name, "after": after,
                         "training": metrics})
            result = {"schema": 1, "bank": str(bank.manifest_path),
                      "layout": bank.layout, "seed": seed,
                      "train_updates": train_updates,
                      "training_environment_steps_per_response":
                      train_updates * num_envs * num_steps,
                      "eval_episodes": eval_episodes, "names": names,
                      "before": before, "rows": rows,
                      "summary": summarize_screening(names, before, rows)}
            _write_json(output, result)
            elapsed_hours = (time.monotonic() - started) / 3600
            finished_this_run = len(rows) - len(completed)
            remaining_hours = ((len(names) - len(rows)) * elapsed_hours
                               / finished_this_run)
            own = result["summary"]["own_partner_results"][name]
            print(f"[Screen] {name}: own return {own['return_after']:.2f}, "
                  f"gain {own['return_gain']:+.2f}, soups {own['soups_after']:.2f}; "
                  f"elapsed {elapsed_hours:.2f} h, ETA {remaining_hours:.2f} h",
                  flush=True)
    summary = json.loads(output.read_text(encoding="utf-8"))["summary"]
    matrix = summary["returns_by_trained_ego_and_test_partner"]
    print("[Screen] Rows = ego trained with; columns = partner tested with", flush=True)
    print("[Screen] " + " ".join(f"{name:>9}" for name in names), flush=True)
    for name in names:
        print(f"[Screen] {name:>5} " + " ".join(
            f"{matrix[name][tested]:9.2f}" for tested in names), flush=True)
    print(f"[Screen] Saved {output}", flush=True)
    return output
