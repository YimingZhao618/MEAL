"""Server-facing commands: bank, plan, suite, analyse."""

import argparse
import json
from pathlib import Path

from .analysis import analyse_results, analyse_sequences, load_results
from .bank import load_bank, make_bank
from .planning import diagnostic_branches, exposure_counts, update_schedule


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Continual training-partner selection on MEAL")
    sub = parser.add_subparsers(dest="command", required=True)

    bank = sub.add_parser("make-bank", help="Split generated frozen BRDiv checkpoints")
    bank.add_argument("--sources", nargs="+", required=True)
    bank.add_argument("--out", required=True)
    bank.add_argument("--layout", required=True)
    bank.add_argument("--old-count", type=int, default=3)
    bank.add_argument("--candidate-count", type=int, default=4)
    bank.add_argument("--eval-count", type=int, default=2)
    bank.add_argument("--future-count", type=int, default=0)
    bank.add_argument("--pool-count", type=int, default=1)
    bank.add_argument("--seed", type=int, default=0)

    plan = sub.add_parser("plan", help="Validate bank and print the 11 diagnostic branches")
    plan.add_argument("--bank", required=True)
    plan.add_argument("--pool", required=True)
    plan.add_argument("--budget-updates", type=int, default=16)
    plan.add_argument("--block-updates", type=int, default=1)

    screen = sub.add_parser("screen-bank", help="Train one response per partner and cross-evaluate")
    screen.add_argument("--bank", required=True)
    screen.add_argument("--seed", type=int, required=True)
    screen.add_argument("--train-updates", type=int, default=80)
    screen.add_argument("--num-envs", type=int, default=32)
    screen.add_argument("--num-steps", type=int, default=400)
    screen.add_argument("--eval-episodes", type=int, default=32)
    screen.add_argument("--out", default="results/partner_screening")

    suite = sub.add_parser("suite", help="Run the full diagnostic or just uniform training")
    suite.add_argument("--bank", required=True)
    suite.add_argument("--pool", required=True)
    suite.add_argument("--history", help="Comma-separated permutation of old partner IDs")
    suite.add_argument("--uniform-only", action="store_true", help="Run only the uniform branch")
    suite.add_argument("--history-checkpoint", type=Path,
                       help="Reuse a trusted history_state.pkl and its companion run_config.json")
    suite.add_argument("--seed", type=int, required=True)
    suite.add_argument("--out", default="results/partner_selection")
    suite.add_argument("--method", choices=("ft", "ewc", "er_ace"), default="ft")
    suite.add_argument("--num-envs", type=int, default=32)
    suite.add_argument("--num-steps", type=int, default=200)
    suite.add_argument("--old-stage-updates", type=int, default=8)
    suite.add_argument("--budget-updates", type=int, default=16)
    suite.add_argument("--block-updates", type=int, default=1)
    suite.add_argument("--eval-episodes", type=int, default=16)
    suite.add_argument("--probe-episodes", type=int, default=10)
    suite.add_argument("--reg-coef", type=float)
    suite.add_argument("--future-updates", type=int, default=0)
    suite.add_argument("--dynamic-refresh-updates", type=int, default=0)
    suite.add_argument("--eval-interval-updates", type=int, default=4)
    suite.add_argument("--reward-shaping-horizon", type=float, default=2.5e7)
    suite.add_argument("--cost-aware-selectors", action="store_true")
    suite.add_argument("--micro-probe-updates", type=int, default=0)
    suite.add_argument("--progress-every-updates", type=int, default=10)

    compare = sub.add_parser("compare-uniform", help="Compare original and new pools at matched seeds")
    compare.add_argument("--pair", nargs=2, action="append", required=True,
                         metavar=("OLD_RUN", "NEW_RUN"), help="Repeat once for each matched seed")
    compare.add_argument("--out", type=Path, required=True)

    sequence = sub.add_parser("sequence", help="Continue selection over multiple disjoint pools")
    sequence.add_argument("--bank", required=True)
    sequence.add_argument("--pools", required=True, help="Comma-separated ordered pool names")
    sequence.add_argument("--history", help="Comma-separated permutation of old partner IDs")
    sequence.add_argument("--selector", choices=("uniform", "mean_top1", "variance_top1",
                                               "variance_top2", "dynamic_variance_top2"), required=True)
    sequence.add_argument("--seed", type=int, required=True)
    sequence.add_argument("--out", default="results/partner_selection")
    sequence.add_argument("--method", choices=("ft", "ewc", "er_ace"), default="ft")
    sequence.add_argument("--num-envs", type=int, default=32)
    sequence.add_argument("--num-steps", type=int, default=200)
    sequence.add_argument("--old-stage-updates", type=int, default=8)
    sequence.add_argument("--budget-updates", type=int, default=16)
    sequence.add_argument("--block-updates", type=int, default=1)
    sequence.add_argument("--eval-episodes", type=int, default=16)
    sequence.add_argument("--probe-episodes", type=int, default=10)
    sequence.add_argument("--reg-coef", type=float)
    sequence.add_argument("--dynamic-refresh-updates", type=int, default=0)
    sequence.add_argument("--reward-shaping-horizon", type=float, default=2.5e7)

    analyse = sub.add_parser("analyse", help="Apply preregistered retention and gain thresholds")
    analyse.add_argument("--bank", required=True)
    analyse.add_argument("--results", required=True)
    analyse.add_argument("--thresholds", required=True)
    analyse.add_argument("--out", required=True)

    analyse_sequence = sub.add_parser("analyse-sequence", help="Compare matched continual selectors")
    analyse_sequence.add_argument("--bank", required=True)
    analyse_sequence.add_argument("--results", required=True)
    analyse_sequence.add_argument("--thresholds", required=True)
    analyse_sequence.add_argument("--out", required=True)

    plot = sub.add_parser("plot", help="Draw the three main figures for one suite folder")
    plot.add_argument("--bank", required=True)
    plot.add_argument("--suite-folder", required=True)
    plot.add_argument("--thresholds", required=True)
    plot.add_argument("--out-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "compare-uniform":
        from .uniform_report import compare_uniform_runs

        compare_uniform_runs(args.pair, args.out)
        print(f"Saved comparison to {args.out}")
        return
    if args.command == "make-bank":
        bank = make_bank(
            args.sources, args.out, args.layout, args.old_count,
            args.candidate_count, args.eval_count, args.future_count,
            args.pool_count, args.seed,
        )
        print(f"Created {bank.manifest_path}; review partner viability and freeze the split")
        return
    bank = load_bank(args.bank)
    if args.command == "plan":
        candidates = list(bank.candidate_pools[args.pool])
        for branch in diagnostic_branches(candidates):
            schedule = update_schedule(branch, candidates, args.budget_updates,
                                       args.block_updates)
            print(f"{branch.name:30s} {exposure_counts(schedule, candidates)}")
        return
    if args.command == "screen-bank":
        from .screening import run_screening
        names = list(bank.old)
        for pool in bank.candidate_pools.values():
            names.extend(pool)
        # Keep E genuinely held out while screening the training pool.
        run_screening(bank, names, args.train_updates, args.num_envs,
                      args.num_steps, args.eval_episodes, args.seed, args.out)
        return
    if args.command in ("suite", "sequence"):
        from .runtime import Settings, run_sequence, run_suite

        settings = Settings(
            num_envs=args.num_envs, num_steps=args.num_steps,
            old_stage_updates=args.old_stage_updates,
            budget_updates=args.budget_updates, block_updates=args.block_updates,
            eval_episodes=args.eval_episodes,
            probe_episodes=args.probe_episodes,
            method=args.method, reg_coef=args.reg_coef,
            future_updates=getattr(args, "future_updates", 0),
            dynamic_refresh_updates=args.dynamic_refresh_updates,
            eval_interval_updates=getattr(args, "eval_interval_updates", 0),
            reward_shaping_horizon=args.reward_shaping_horizon,
            cost_aware_selectors=getattr(args, "cost_aware_selectors", False),
            micro_probe_updates=getattr(args, "micro_probe_updates", 0),
            progress_every_updates=getattr(args, "progress_every_updates", 10),
        )
        history = args.history.split(",") if args.history else list(bank.old)
        if args.command == "suite":
            folder = run_suite(bank, args.pool, history, settings, args.seed, args.out,
                               uniform_only=args.uniform_only,
                               history_checkpoint=args.history_checkpoint)
        else:
            folder = run_sequence(bank, args.pools.split(","), history, settings,
                                  args.seed, args.selector, args.out)
        print(f"Saved results under {folder}")
        return
    thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    old_max_drop = thresholds["old_max_drop"]
    if set(old_max_drop) != set(bank.old):
        raise ValueError("old_max_drop must name every old partner in the bank")
    if any(float(value) < 0 for value in old_max_drop.values()):
        raise ValueError("Old-partner drop limits must be nonnegative")
    min_gain = float(thresholds["min_gain_over_uniform"])
    if min_gain <= 0:
        raise ValueError("min_gain_over_uniform must be positive")
    drop = {name: float(limit) for name, limit in old_max_drop.items()}
    if args.command == "plot":
        from .plots import plot_main_figures
        paths = plot_main_figures(args.suite_folder, list(bank.old),
                                  list(bank.evaluation), drop, min_gain,
                                  args.out_dir)
        for path in paths:
            print(path)
        return
    if args.command == "analyse":
        report = analyse_results(
            load_results(args.results), list(bank.old), list(bank.evaluation),
            drop, min_gain,
        )
    else:
        report = analyse_sequences(args.results, list(bank.old),
                                   list(bank.evaluation), drop, min_gain)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved analysis to {output}")


if __name__ == "__main__":
    main()

