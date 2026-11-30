"""Three main figures for one preregistered 11-branch experiment suite."""

import json
from pathlib import Path

from .analysis import analyse_suite


def _load_suite(folder: Path) -> dict[str, dict]:
    branches = {}
    for path in sorted(folder.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        name = record.get("branch", "")
        if name == "uniform" or name.startswith(("single_", "pair_")):
            branches[name] = record
    if "uniform" not in branches or len(branches) < 3:
        raise ValueError("Expected one suite folder with the uniform and selected branches")
    return branches


def plot_main_figures(
    suite_folder: str | Path, old: list[str], evaluation: list[str],
    old_max_drop: dict[str, float], min_gain: float, output_dir: str | Path,
) -> list[Path]:
    """Write experiment-level figures; no plotting dependency at CLI import time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    suite_folder = Path(suite_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    branches = _load_suite(suite_folder)
    summary = analyse_suite(branches, old, evaluation, old_max_drop, min_gain)
    measured = summary["all_branch_scores"]
    constrained = summary["retention_constrained_best"]
    unconstrained = summary["unconstrained_best"]
    produced = []

    # Figure 1: the preregistered per-partner retention constraints form x <= 0.
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, values in measured.items():
        if name.startswith(("cost_aware_", "dynamic_")):
            continue
        margin = max(values["old_drop"][p] - old_max_drop[p] for p in old)
        score = values["new_score"]
        color = ("black" if name == "uniform" else
                 "tab:green" if name == constrained else
                 "tab:orange" if name == unconstrained else "tab:blue")
        ax.scatter(margin, score, color=color, s=95 if name in
                   ("uniform", constrained, unconstrained) else 48)
        ax.annotate(name, (margin, score), xytext=(4, 4),
                    textcoords="offset points", fontsize=8)
    ax.axvline(0, color="tab:red", linestyle="--", label="retention boundary")
    ax.axhline(measured["uniform"]["new_score"] + min_gain,
               color="gray", linestyle=":", label="uniform + minimum useful gain")
    ax.set(xlabel="Largest old-partner drop beyond its allowed limit (<= 0 is feasible)",
           ylabel="Mean return with held-out evaluation partners",
           title="Selection versus uniform training at equal training budget")
    ax.legend()
    fig.tight_layout()
    path = output_dir / "01_selection_vs_uniform.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    produced.append(path)

    # Figure 2: what changes when old skills become hard constraints.
    labels = ["uniform", unconstrained]
    if constrained is not None and constrained not in labels:
        labels.append(constrained)
    fig, (ax_score, ax_old) = plt.subplots(1, 2, figsize=(12, 5))
    positions = list(range(len(labels)))
    ax_score.bar(positions, [measured[name]["new_score"] for name in labels],
                 color=["gray", "tab:orange", "tab:green"][:len(labels)])
    ax_score.set(ylabel="Mean held-out return", title="New-partner performance")
    width = 0.75 / len(old)
    for index, partner in enumerate(old):
        ax_old.bar([x - .375 + (index + .5) * width for x in positions],
                   [measured[name]["old_drop"][partner] for name in labels],
                   width=width, label=partner)
    ax_old.set(ylabel="Return lost from pre-branch checkpoint",
               title="Old-partner losses (check each limit)")
    ax_old.legend()
    for ax in (ax_score, ax_old):
        ax.set_xticks(positions, labels, rotation=20, ha="right")
    fig.suptitle("Unconstrained versus retention-constrained choice")
    fig.tight_layout()
    path = output_dir / "02_retention_changes_choice.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    produced.append(path)

    # Figure 3: short probes versus the two later outcomes; no fitted line is
    # implied by a four-candidate scatter plot.
    rows = summary["probe_diagnostics"]["candidate_rows"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    y_fields = ("new_score_after_training", "largest_old_drop_after_training")
    for col, x_field in enumerate(("short_mean", "short_variance")):
        for row_index, y_field in enumerate(y_fields):
            ax = axes[row_index, col]
            for row in rows:
                x, y = row[x_field], row[y_field]
                ax.scatter(x, y, color="tab:blue")
                ax.annotate(row["candidate"], (x, y), xytext=(4, 4),
                            textcoords="offset points", fontsize=9)
            ax.set(xlabel=x_field, ylabel=y_field)
    fig.suptitle("Can a short probe predict later gains and forgetting?")
    fig.tight_layout()
    path = output_dir / "03_short_probe_vs_outcomes.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    produced.append(path)
    return produced
