"""Portable frozen-partner manifests and MEAL BRDiv checkpoint loading."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import pickle
import random


@dataclass(frozen=True)
class Bank:
    manifest_path: Path
    layout: str
    partners: dict[str, str]
    old: tuple[str, ...]
    candidate_pools: dict[str, tuple[str, ...]]
    evaluation: tuple[str, ...]
    future: tuple[str, ...]

    def resolve(self, name: str) -> Path:
        ref = Path(self.partners[name])
        return ref if ref.is_absolute() else (self.manifest_path.parent / ref).resolve()

    def validate(self) -> None:
        if not self.old or not self.evaluation or not self.candidate_pools:
            raise ValueError("Bank needs old, candidate_pools, and evaluation groups")
        for group_name, members in (("old", self.old), ("evaluation", self.evaluation),
                                    ("future", self.future)):
            if len(set(members)) != len(members):
                raise ValueError(f"{group_name} partner IDs must be distinct")
        all_candidates: set[str] = set()
        for pool_name, candidates in self.candidate_pools.items():
            if len(candidates) < 2 or len(set(candidates)) != len(candidates):
                raise ValueError(f"Pool {pool_name} needs distinct candidates")
            if all_candidates.intersection(candidates):
                raise ValueError(f"Candidate pool {pool_name} reuses a partner from another pool")
            all_candidates.update(candidates)
            groups = [set(self.old), set(candidates), set(self.evaluation), set(self.future)]
            if any(groups[i] & groups[j] for i in range(len(groups)) for j in range(i + 1, len(groups))):
                raise ValueError(f"Old, candidate, evaluation, and future IDs overlap in {pool_name}")
        used = set(self.old) | set(self.evaluation) | set(self.future) | all_candidates
        missing = used - set(self.partners)
        if missing:
            raise ValueError(f"Missing partner paths: {sorted(missing)}")
        resolved = [self.resolve(name) for name in used]
        if len(set(resolved)) != len(resolved):
            raise ValueError("Different partner IDs refer to the same checkpoint")
        for name in used:
            path = self.resolve(name)
            if not path.is_file():
                raise FileNotFoundError(f"Partner {name}: {path}")
            if not (path.parent / "config.pckl").is_file():
                raise FileNotFoundError(f"Missing config.pckl beside partner {name}: {path}")


def load_bank(path: str | Path) -> Bank:
    file = Path(path).resolve()
    raw = json.loads(file.read_text(encoding="utf-8"))
    bank = Bank(
        manifest_path=file,
        layout=raw["layout"],
        partners=dict(raw["partners"]),
        old=tuple(raw["old"]),
        candidate_pools={key: tuple(value) for key, value in raw["candidate_pools"].items()},
        evaluation=tuple(raw["evaluation"]),
        future=tuple(raw.get("future", [])),
    )
    bank.validate()
    return bank


def make_bank(
    source_dirs: list[str], output: str, layout: str,
    old_count: int = 3, candidate_count: int = 4, eval_count: int = 2,
    future_count: int = 0, pool_count: int = 1, seed: int = 0,
) -> Bank:
    """Create a preregisterable split; review partner viability before using it."""
    files: list[Path] = []
    for directory in source_dirs:
        files.extend(sorted(Path(directory).resolve().glob("params_seed*_agent*.pt")))
    files = sorted(set(files))
    needed = old_count + pool_count * candidate_count + eval_count + future_count
    if len(files) < needed:
        raise ValueError(f"Need {needed} distinct learned policies, found {len(files)}")
    rng = random.Random(seed)
    rng.shuffle(files)
    files = files[:needed]
    labels = [f"P{i:02d}" for i in range(len(files))]
    destination = Path(output).resolve()
    start = old_count
    pools = {}
    for index in range(pool_count):
        pools[f"pool{index}"] = labels[start:start + candidate_count]
        start += candidate_count
    evaluation = labels[start:start + eval_count]
    start += eval_count
    future = labels[start:start + future_count]
    def portable_ref(path: Path) -> str:
        try:
            return os.path.relpath(path, destination.parent)
        except ValueError:
            return str(path)

    raw = {
        "layout": layout,
        "partners": {name: portable_ref(path) for name, path in zip(labels, files)},
        "old": labels[:old_count],
        "candidate_pools": pools,
        "evaluation": evaluation,
        "future": future,
        "split_seed": seed,
        "note": "Screen partner viability and freeze this manifest before the main experiment.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
    return load_bank(destination)


def load_policy_tree(bank: Bank, names: list[str]):
    """Load same-architecture frozen policies as one JAX population."""
    import jax
    import jax.numpy as jnp

    config_pop_sizes = set()
    trees = []
    for name in names:
        path = bank.resolve(name)
        with (path.parent / "config.pckl").open("rb") as handle:
            source_config = pickle.load(handle)
        source_layout = source_config.get("layout_name", "")
        if source_layout and source_layout != bank.layout:
            raise ValueError(
                f"Partner {name} was generated on {source_layout}, not {bank.layout}")
        config_pop_sizes.add(int(source_config["partner_pop_size"]))
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        trees.append(payload["actor_params"])
    if len(config_pop_sizes) != 1:
        raise ValueError("Partner checkpoints use different BRDiv population sizes/architectures")
    try:
        stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves, axis=0), *trees)
    except (TypeError, ValueError) as exc:
        raise ValueError("Partner parameter trees cannot be stacked; use one architecture") from exc
    return stacked, config_pop_sizes.pop()

