"""Pure experiment planning; safe to inspect without installing JAX."""

from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Branch:
    name: str
    partner_ids: tuple[str, ...]


def diagnostic_branches(candidates: list[str]) -> list[Branch]:
    if len(candidates) < 2 or len(set(candidates)) != len(candidates):
        raise ValueError("Provide at least two distinct candidate partners")
    singles = [Branch(f"single_{name}", (name,)) for name in candidates]
    pairs = [
        Branch(f"pair_{left}_{right}", (left, right))
        for left, right in combinations(candidates, 2)
    ]
    return singles + pairs + [Branch("uniform", tuple(candidates))]


def update_schedule(
    branch: Branch, all_candidates: list[str], num_updates: int,
    block_updates: int = 1, rotation: int = 0,
) -> list[int]:
    """Exactly equal PPO-update exposure within a selected subset."""
    if num_updates <= 0 or block_updates <= 0:
        raise ValueError("num_updates and block_updates must be positive")
    selected = list(branch.partner_ids)
    if any(name not in all_candidates for name in selected):
        raise ValueError("Branch contains a partner outside this candidate pool")
    cycle = len(selected) * block_updates
    if num_updates % cycle:
        raise ValueError(
            f"{num_updates} updates cannot be divided equally among {len(selected)} "
            f"partners in blocks of {block_updates}; choose a multiple of {cycle}"
        )
    shift = rotation % len(selected)
    order = selected[shift:] + selected[:shift]
    one_cycle = [all_candidates.index(name) for name in order for _ in range(block_updates)]
    return one_cycle * (num_updates // cycle)


def exposure_counts(schedule: list[int], candidates: list[str]) -> dict[str, int]:
    return {name: schedule.count(index) for index, name in enumerate(candidates)}

