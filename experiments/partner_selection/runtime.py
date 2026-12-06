"""MEAL-backed PPO execution for frozen-partner allocation experiments.

Training is one continuous optimizer trajectory within each stage. Every
branch starts from the same post-history parameters, optimizer and CL state.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import pickle
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import wandb
from flax.training.train_state import TrainState

from experiments.continual.agem import init_agem_memory
from experiments.continual.er_ace import ERACE
from experiments.continual.ewc import EWC
from experiments.model.mlp import ActorCritic as EgoActorCritic
from experiments.partner_adaptation.partner_agents.agent_interface import (
    ActorWithConditionalCriticPolicy, MLPActorCriticPolicyCL,
)
from experiments.partner_adaptation.partner_agents.population_interface import AgentPopulation
from experiments.partner_adaptation.partner_generation.run_episodes import run_episodes
from experiments.partner_adaptation.train_ego import make_ego_optimizer, train_ppo_ego_agent
from experiments.utils import init_cl_state
from meal import make_env
from meal.env.overcooked.layouts.presets import overcooked_layouts
from meal.wrappers.logging import LogWrapper

from .analysis import summarize_old_partner_retention
from .bank import Bank, load_policy_tree
from .planning import Branch, diagnostic_branches, exposure_counts, update_schedule
from .progress import SuiteProgress


@dataclass(frozen=True)
class Settings:
    num_envs: int = 32
    num_steps: int = 200
    old_stage_updates: int = 8
    budget_updates: int = 16
    block_updates: int = 1
    eval_episodes: int = 16
    probe_episodes: int = 10
    method: str = "ft"
    reg_coef: float | None = None
    future_updates: int = 0
    dynamic_refresh_updates: int = 0
    eval_interval_updates: int = 4
    reward_shaping_horizon: float = 2.5e7
    cost_aware_selectors: bool = False
    micro_probe_updates: int = 0
    progress_every_updates: int = 10

    def validate(self) -> None:
        for name in ("num_envs", "num_steps", "old_stage_updates", "budget_updates",
                     "block_updates", "eval_episodes", "probe_episodes",
                     "progress_every_updates"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.method not in ("ft", "ewc", "er_ace"):
            raise ValueError("method must be ft, ewc, or er_ace")
        if (self.future_updates < 0 or self.dynamic_refresh_updates < 0
                or self.eval_interval_updates < 0 or self.micro_probe_updates < 0):
            raise ValueError("optional update counts cannot be negative")
        if self.reward_shaping_horizon < 0:
            raise ValueError("reward_shaping_horizon cannot be negative")


@dataclass
class PPOConfig:
    """The fields used by MEAL's ego trainer, without its visualization imports."""
    layout_name: str
    num_envs: int
    num_steps: int
    total_timesteps: int
    cl_method: str | None = None
    num_eval_episodes: int = 2
    eval_every: int = 1
    lr: float = 1e-3
    anneal_lr: bool = False
    update_epochs: int = 8
    num_minibatches: int = 16
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    activation: str = "relu"
    use_layer_norm: bool = True
    hidden_size: int = 128
    num_layers: int = 2
    shared_backbone: bool = False
    regularize_critic: bool = False
    importance_decay: float = 0.9
    importance_episodes: int = 5
    importance_steps: int = 500
    importance_stride: int = 5
    normalize_importance: bool = False
    agem_memory_size: int = 100_000
    agem_sample_size: int = 1024
    er_ace_coef: float = 1.0
    reg_coef: float | None = None
    reward_shaping_horizon: float = 2.5e7
    layout: Any = None
    num_checkpoints: int = 1

    def __post_init__(self):
        self.num_controlled_actors = self.num_envs
        self.num_uncontrolled_actors = self.num_envs
        self.num_updates = self.total_timesteps // (self.num_envs * self.num_steps)
        self.minibatch_size = (self.num_envs * self.num_steps) // self.num_minibatches
        if self.num_envs * self.num_steps % self.num_minibatches:
            raise ValueError("num_envs * num_steps must divide evenly into PPO minibatches")


class Runtime:
    def __init__(self, bank: Bank, settings: Settings, seed: int):
        settings.validate()
        if bank.layout not in overcooked_layouts:
            raise ValueError(f"Unknown MEAL Overcooked layout: {bank.layout}")
        self.bank, self.settings, self.seed = bank, settings, seed
        self.cfg = PPOConfig(
            layout_name=bank.layout,
            num_envs=settings.num_envs,
            num_steps=settings.num_steps,
            total_timesteps=settings.old_stage_updates * settings.num_envs * settings.num_steps,
            cl_method=settings.method if settings.method != "ft" else None,
            num_eval_episodes=2,
            eval_every=settings.old_stage_updates,
            reward_shaping_horizon=settings.reward_shaping_horizon,
            reg_coef=settings.reg_coef if settings.reg_coef is not None else (
                1e11 if settings.method == "ewc" else None),
        )
        self.cfg.layout = {"layout": overcooked_layouts[bank.layout]}
        self.env = LogWrapper(make_env("overcooked", **self.cfg.layout, max_steps=settings.num_steps))
        obs_dim = int(np.prod(self.env.observation_space().shape))
        network = EgoActorCritic(
            len(self.env.action_set), self.cfg.activation, 1, False,
            self.cfg.shared_backbone, self.cfg.hidden_size, self.cfg.num_layers,
            False, self.cfg.use_layer_norm,
        )
        self.ego_policy = MLPActorCriticPolicyCL(network, obs_dim)
        self.initial_params = self.ego_policy.init_params(jax.random.PRNGKey(seed))
        self.cl, self.initial_cl_state = self._make_cl(obs_dim)

    def _make_cl(self, obs_dim: int):
        if self.settings.method == "ft":
            return None, None
        if self.settings.method == "er_ace":
            cl = ERACE(memory_size=self.cfg.agem_memory_size,
                       sample_size=self.cfg.agem_sample_size)
            memory = init_agem_memory(self.cfg.agem_memory_size, (obs_dim,))
            return cl, memory
        cl = EWC(mode="online", decay=self.cfg.importance_decay)
        cl_state = init_cl_state(self.initial_params, self.cfg.regularize_critic,
                                 True, cl, self.cfg)

        return cl, cl_state

    def _population(self, names: list[str]):
        params, pop_size = load_policy_tree(self.bank, names)
        policy = ActorWithConditionalCriticPolicy(
            6, int(np.prod(self.env.observation_space().shape)), pop_size=pop_size)
        return AgentPopulation(len(names), policy), params, policy

    def _partner_importance(self, names: list[str], schedule: list[int], ego_params,
                            rng_seed: int):
        """Estimate EWC Fisher along trajectories with the actual frozen partners."""
        _, partner_params, partner_policy = self._population(names)
        sampled_schedule = jnp.asarray(schedule, dtype=jnp.int32)

        def reset_switch(key, _task_idx):
            env_key, partner_key = jax.random.split(key)
            obs, env_state = self.env.reset(env_key)
            partner_index = sampled_schedule[
                jax.random.randint(partner_key, (), 0, len(schedule))]
            return obs, (obs, env_state, partner_index)

        def step_switch(key, state, actions, _task_idx):
            obs, env_state, partner_index = state
            policy_key, env_key = jax.random.split(key)
            params = jax.tree.map(lambda leaf: leaf[partner_index], partner_params)
            available = self.env._env.get_avail_actions(env_state.env_state)
            partner_action, _ = partner_policy.get_action(
                params=params,
                obs=obs[self.env.agents[1]].reshape(1, -1),
                done=jnp.zeros((1,), dtype=bool),
                avail_actions=available[self.env.agents[1]].astype(jnp.float32),
                hstate=partner_policy.init_hstate(1),
                rng=policy_key,
            )
            full_actions = {**actions, self.env.agents[1]:
                            jnp.reshape(partner_action, actions[self.env.agents[0]].shape)}
            next_obs, next_env_state, reward, done, info = self.env.step(
                env_key, env_state, full_actions)
            return (next_obs, (next_obs, next_env_state, partner_index),
                    reward, done, info)

        fisher_fn = self.cl.make_importance_fn(
            reset_switch, step_switch, self.ego_policy.network,
            [self.env.agents[0]], False, self.cfg.importance_episodes,
            min(self.cfg.importance_steps, self.settings.num_steps),
            self.cfg.normalize_importance, self.cfg.importance_stride,
        )
        return fisher_fn(ego_params, 0, jax.random.PRNGKey(rng_seed))

    def train_stage(
        self, names: list[str], schedule: list[int], train_state: Any,
        cl_state: Any, start_update: int, rng_seed: int,
        close_stage: bool = True, stage_id: int = 0,
        progress: SuiteProgress | None = None, progress_label: str | None = None,
    ):
        if len(schedule) == 0 or min(schedule) < 0 or max(schedule) >= len(names):
            raise ValueError("Schedule refers to a missing partner")
        if self.settings.method == "er_ace" and stage_id >= 20:
            raise ValueError("MEAL's ER-ACE memory supports at most 20 task stages")
        population, partner_params, _ = self._population(names)
        self.cfg.num_updates = len(schedule)
        self.cfg.total_timesteps = len(schedule) * self.cfg.num_envs * self.cfg.num_steps
        self.cfg.eval_every = len(schedule)
        out = train_ppo_ego_agent(
            config=self.cfg, env=self.env,
            train_rng=jax.random.PRNGKey(rng_seed),
            ego_policy=self.ego_policy,
            init_ego_params=self.initial_params if train_state is None else train_state.params,
            n_ego_train_seeds=1,
            partner_population=population,
            partner_params=partner_params,
            env_id_idx=stage_id,
            eval_partner=[],
            cl=self.cl,
            cl_state=cl_state,
            partner_schedule=jnp.asarray(schedule, dtype=jnp.int32),
            init_train_state=train_state,
            start_update_steps=start_update,
            progress_callback=(progress.stage_callback(
                progress_label or f"stage_{stage_id}", len(schedule))
                if progress is not None else None),
        )
        next_state = out["final_train_state"]
        if self.settings.method == "er_ace":
            cl_state = out["final_cl_state"]
        elif self.settings.method == "ewc" and close_stage:
            importance = self._partner_importance(
                names, schedule, next_state.params, rng_seed + 97)
            cl_state = self.cl.update_state(cl_state, next_state.params, importance)
        metrics = self._training_metrics(out["metrics"])
        return next_state, cl_state, metrics

    @staticmethod
    def _training_metrics(metrics) -> dict[str, Any]:
        completed = np.asarray(jax.device_get(metrics["returned_episode"]), dtype=bool)
        returns = np.asarray(jax.device_get(metrics["returned_episode_returns"]), dtype=float)
        values = []
        for mask, episode_returns in zip(completed, returns):
            chosen = episode_returns[mask]
            values.append(float(chosen.mean()) if chosen.size else None)
        return {"mean_episode_return_by_update": values}

    def evaluate(self, ego_params, names: list[str], episodes: int, seed: int) -> dict:
        partner_params, pop_size = load_policy_tree(self.bank, names)
        policy = ActorWithConditionalCriticPolicy(
            6, int(np.prod(self.env.observation_space().shape)), pop_size=pop_size)
        def play(ego, partner, rng):
            info = run_episodes(
                rng, self.env, ego, self.ego_policy, partner, policy,
                max_episode_steps=self.settings.num_steps, num_eps=episodes,
                env_id_idx=0,
            )
            return info["returned_episode_returns"], info["returned_episode_soups"]

        play_compiled = jax.jit(play)
        result = {}
        for index, name in enumerate(names):
            params = jax.tree.map(lambda leaf: leaf[index], partner_params)
            rewards, soups = play_compiled(ego_params, params, jax.random.PRNGKey(seed))
            rewards_np = np.asarray(jax.device_get(rewards)).sum(axis=-1)
            soups_np = np.asarray(jax.device_get(soups)).sum(axis=-1)
            result[name] = {
                "returns": rewards_np.astype(float).tolist(),
                "mean_return": float(rewards_np.mean()),
                "variance_return": float(rewards_np.var()),
                "mean_soups": float(soups_np.mean()),
            }
        return result


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _run_tag(bank: Bank, settings: Settings) -> str:
    payload = {"settings": asdict(settings),
               "bank_sha256": hashlib.sha256(bank.manifest_path.read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def _save_snapshot(path: Path, train_state, cl_state, global_update: int, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "params": jax.device_get(train_state.params),
        "opt_state": jax.device_get(train_state.opt_state),
        "step": int(jax.device_get(train_state.step)),
        "cl_state": jax.device_get(cl_state),
        "global_update": global_update,
        "metadata": metadata,
    }
    temporary = path.with_suffix(".pkl.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(state, handle)
    temporary.replace(path)


def _restore_history(runtime: Runtime, history: list[str], checkpoint: Path):
    source_run = json.loads(checkpoint.with_name("run_config.json").read_text(encoding="utf-8"))
    settings = runtime.settings
    source_settings = source_run["settings"]
    for name in ("num_envs", "num_steps", "old_stage_updates", "method", "reg_coef",
                 "reward_shaping_horizon"):
        if source_settings.get(name) != getattr(settings, name):
            raise ValueError(f"History checkpoint used a different {name}")
    if source_run["seed"] != runtime.seed or source_run["history"] != history:
        raise ValueError("History checkpoint used a different seed or old partner order")

    source_bank = Path(source_run["bank"])
    source_manifest_bytes = source_bank.read_bytes()
    if hashlib.sha256(source_manifest_bytes).hexdigest() != source_run["bank_sha256"]:
        raise ValueError("The original partner manifest changed; restore the original file")
    manifest = json.loads(source_manifest_bytes)
    if manifest["layout"] != runtime.bank.layout:
        raise ValueError("History checkpoint is from a different layout")
    for name in history:
        source_policy = (source_bank.parent / manifest["partners"][name]).resolve()
        current_policy = runtime.bank.resolve(name).resolve()
        if source_policy != current_policy and (
            source_policy.read_bytes() != current_policy.read_bytes()
            or (source_policy.parent / "config.pckl").read_bytes()
            != (current_policy.parent / "config.pckl").read_bytes()
        ):
            raise ValueError(f"History checkpoint used a different policy for {name}")

    with checkpoint.open("rb") as handle:
        snapshot = pickle.load(handle)
    metadata = snapshot["metadata"]
    if (metadata["history"] != history or metadata["seed"] != runtime.seed
            or metadata["method"] != settings.method or metadata.get("candidate_updates", 0)
            or snapshot["global_update"] != len(history) * settings.old_stage_updates):
        raise ValueError("Expected a checkpoint immediately after the specified old partner history")
    state = TrainState(
        step=jnp.asarray(snapshot["step"]),
        apply_fn=runtime.ego_policy.network.apply,
        params=jax.device_put(snapshot["params"]),
        tx=make_ego_optimizer(runtime.cfg),
        opt_state=jax.device_put(snapshot["opt_state"]),
    )
    return state, jax.device_put(snapshot["cl_state"]), snapshot["global_update"]


def run_suite(
    bank: Bank, pool_name: str, history: list[str], settings: Settings,
    seed: int, output_dir: str | Path, *, uniform_only: bool = False,
    history_checkpoint: Path | None = None,
) -> Path:
    """Run the diagnostic or its uniform branch from one post-history state."""
    settings.validate()
    if pool_name not in bank.candidate_pools:
        raise ValueError(f"Unknown pool {pool_name}")
    if set(history) != set(bank.old) or len(history) != len(bank.old):
        raise ValueError("History must be a permutation of the bank's old partners")
    candidates = list(bank.candidate_pools[pool_name])
    if uniform_only and (settings.future_updates or settings.micro_probe_updates
                         or settings.dynamic_refresh_updates or settings.cost_aware_selectors):
        raise ValueError("--uniform-only runs one candidate stage without selection or future stages")
    branches = ([Branch("uniform", tuple(candidates))] if uniform_only
                else diagnostic_branches(candidates))
    schedules = {
        branch.name: update_schedule(
            branch, candidates, settings.budget_updates,
            settings.block_updates, rotation=seed)
        for branch in branches
    }
    if settings.future_updates and not bank.future:
        raise ValueError("future_updates requires a future partner in the bank")
    if settings.method == "er_ace" and len(history) + bool(settings.future_updates) > 20:
        raise ValueError("MEAL's ER-ACE memory supports at most 20 task stages")
    if settings.dynamic_refresh_updates:
        refresh = settings.dynamic_refresh_updates
        if settings.budget_updates % refresh or refresh % (2 * settings.block_updates):
            raise ValueError("Dynamic refresh must divide B and split equally across two partners")
    if settings.cost_aware_selectors:
        probe_updates = math.ceil(len(candidates) * settings.probe_episodes / settings.num_envs)
        if settings.budget_updates - probe_updates < 2 * settings.block_updates:
            raise ValueError("Probe cost leaves too little training budget for two-partner selection")
    experiment_id = _run_tag(bank, settings)
    if uniform_only:
        experiment_id += "_uniform"
    folder = Path(output_dir).resolve() / (
        f"{bank.layout}_{pool_name}_{'-'.join(history)}_{settings.method}_seed{seed}_"
        f"{experiment_id}")
    runtime = Runtime(bank, settings, seed)
    if history_checkpoint is not None:
        history_checkpoint = history_checkpoint.resolve()
        state, cl_state, global_update = _restore_history(runtime, history, history_checkpoint)
    else:
        state, cl_state, global_update = None, runtime.initial_cl_state, 0
    snapshot_metadata = {"history": history, "seed": seed, "method": settings.method,
                         "bank": str(bank.manifest_path)}
    _write_json(folder / "run_config.json", {
        "bank": str(bank.manifest_path), "bank_sha256":
        hashlib.sha256(bank.manifest_path.read_bytes()).hexdigest(),
        "settings": asdict(settings), "pool": pool_name,
        "history": history, "seed": seed, "experiment_id": experiment_id,
        "uniform_only": uniform_only,
        "history_checkpoint": str(history_checkpoint) if history_checkpoint else None,
        "candidate_sources": {name: bank.partners[name] for name in candidates},
        "uniform_rotation_order": [candidates[i] for i in dict.fromkeys(schedules["uniform"])],
    })
    pending_history = [] if history_checkpoint else history
    total_updates = (len(pending_history) * settings.old_stage_updates
                     + len(branches) * settings.budget_updates
                     + len(candidates) * settings.micro_probe_updates
                     + len(branches) * settings.future_updates)
    if settings.cost_aware_selectors:
        probe_updates = math.ceil(len(candidates) * settings.probe_episodes / settings.num_envs)
        for count in (1, 2):
            divisor = count * settings.block_updates
            usable = settings.budget_updates - probe_updates
            total_updates += 2 * (usable - usable % divisor)
    if settings.dynamic_refresh_updates:
        total_updates += settings.budget_updates
    progress = SuiteProgress(
        total_updates, settings.num_envs, settings.num_steps,
        settings.progress_every_updates, folder / "progress.jsonl")
    print(f"[Suite] 启动：旧队友待训练 {len(pending_history)} 位，主对照 {len(branches)} 条，"
          f"计划训练 {total_updates} 次更新；进度写入 {folder / 'progress.jsonl'}",
          flush=True)
    with wandb.init(project="partner_selection", mode="disabled"):
        history_metrics = []
        if history_checkpoint:
            print(f"[Suite] 已恢复旧经历检查点：{history_checkpoint}", flush=True)
        for index, name in enumerate(pending_history):
            print(f"[Suite] 旧经历 {index + 1}/{len(history)}：与 {name} 训练",
                  flush=True)
            schedule = [index] * settings.old_stage_updates
            state, cl_state, train_metrics = runtime.train_stage(
                history, schedule, state, cl_state, global_update,
                rng_seed=seed * 100000 + index * 1000 + 11,
                stage_id=index,
                progress=progress, progress_label=f"旧经历 {index + 1}/{len(history)} {name}",
            )
            global_update += len(schedule)
            history_metrics.append({"partner": name, "training": train_metrics})
        before = runtime.evaluate(
            state.params, list(bank.old) + list(bank.evaluation),
            settings.eval_episodes, seed=seed * 100000 + 601)
        candidate_before = (runtime.evaluate(
            state.params, candidates, settings.eval_episodes, seed=seed * 100000 + 951)
            if uniform_only else None)
        probe = {} if uniform_only else runtime.evaluate(
            state.params, candidates, settings.probe_episodes, seed=seed * 100000 + 701)
        micro_probe = {}
        if settings.micro_probe_updates:
            for candidate_index, name in enumerate(candidates):
                print(f"[Suite] 短训探测 {candidate_index + 1}/{len(candidates)}：{name}",
                      flush=True)
                trial_state, _, _ = runtime.train_stage(
                    candidates, [candidate_index] * settings.micro_probe_updates,
                    state, cl_state, global_update,
                    rng_seed=seed * 100000 + 751,
                    close_stage=False,
                    stage_id=len(history),
                    progress=progress, progress_label=f"短训探测 {name}",
                )
                micro_probe[name] = runtime.evaluate(
                    trial_state.params, list(bank.old) + list(bank.evaluation),
                    settings.eval_episodes, seed=seed * 100000 + 901)
        _save_snapshot(folder / "history_state.pkl", state, cl_state, global_update,
                       snapshot_metadata)
        _write_json(folder / "history.json", {
            "history": history, "before": before, "probe": probe,
            "candidate_before": candidate_before,
            "micro_probe_after": micro_probe,
            "history_training": history_metrics,
        })

        for branch_index, branch in enumerate(branches, start=1):
            print(f"[Suite] 主对照 {branch_index}/{len(branches)}：{branch.name}",
                  flush=True)
            schedule = schedules[branch.name]
            # State is immutable and shared. Chunks preserve optimizer state.
            final_state, branch_cl_state = state, cl_state
            training_values = []
            learning_curve = []
            interval = settings.eval_interval_updates or len(schedule)
            for offset in range(0, len(schedule), interval):
                chunk = schedule[offset:offset + interval]
                final_state, branch_cl_state, part_metrics = runtime.train_stage(
                    candidates, chunk, final_state, branch_cl_state,
                    global_update + offset, seed * 100000 + 801 + offset,
                    close_stage=(offset + len(chunk) == len(schedule)),
                    stage_id=len(history),
                    progress=progress,
                    progress_label=(f"主对照 {branch_index}/{len(branches)} "
                                    f"{branch.name} [{offset + 1}-{offset + len(chunk)}]"),
                )
                training_values.extend(part_metrics["mean_episode_return_by_update"])
                if settings.eval_interval_updates:
                    checkpoint_eval = runtime.evaluate(
                        final_state.params, list(bank.old) + list(bank.evaluation),
                        settings.eval_episodes, seed=seed * 100000 + 901)
                    learning_curve.append({"at_update": offset + len(chunk),
                                           "evaluation": checkpoint_eval})
                    if uniform_only:
                        update = offset + len(chunk)
                        _save_snapshot(folder / "uniform_checkpoints" / f"update_{update}.pkl",
                                       final_state, branch_cl_state, global_update + update,
                                       {**snapshot_metadata, "pool": pool_name,
                                        "candidate_updates": update})
            train_metrics = {"mean_episode_return_by_update": training_values}
            after = runtime.evaluate(
                final_state.params, list(bank.old) + list(bank.evaluation),
                settings.eval_episodes, seed=seed * 100000 + 901)
            candidate_after = runtime.evaluate(
                final_state.params, candidates, settings.eval_episodes,
                seed=seed * 100000 + 951)
            payload = {
                "schema": 1,
                "layout": bank.layout,
                "pool": pool_name,
                "history": history,
                "method": settings.method,
                "seed": seed,
                "experiment_id": experiment_id,
                "branch": branch.name,
                "partners": list(branch.partner_ids),
                "training_updates": len(schedule),
                "training_environment_steps": len(schedule) * settings.num_envs * settings.num_steps,
                "partner_update_counts": exposure_counts(schedule, candidates),
                "probe_environment_steps": len(probe) * settings.probe_episodes * settings.num_steps,
                "before": before,
                "after": after,
                "candidate_after": candidate_after,
                "probe": probe,
                "micro_probe_after": micro_probe,
                "micro_probe_environment_steps": len(candidates) * settings.micro_probe_updates
                                                 * settings.num_envs * settings.num_steps,
                "training": train_metrics,
                "learning_curve": learning_curve,
            }
            if candidate_before is not None:
                payload["candidate_before"] = candidate_before
            if settings.future_updates:
                future_name = bank.future[0]
                future_eval_names = list(bank.old) + list(bank.evaluation) + [future_name]
                future_before = runtime.evaluate(
                    final_state.params, future_eval_names,
                    settings.eval_episodes, seed=seed * 100000 + 1101)
                future_state, _, future_metrics = runtime.train_stage(
                    [future_name], [0] * settings.future_updates,
                    final_state, branch_cl_state, global_update + len(schedule),
                    rng_seed=seed * 100000 + 1001,
                    stage_id=len(history) + 1,
                    progress=progress,
                    progress_label=f"后续队友 {branch.name} {future_name}",
                )
                payload["future"] = {
                    "partner": future_name,
                    "before": future_before,
                    "after": runtime.evaluate(
                        future_state.params, future_eval_names,
                        settings.eval_episodes, seed=seed * 100000 + 1101),
                    "training_environment_steps": settings.future_updates
                                                  * settings.num_envs * settings.num_steps,
                    "training": future_metrics,
                }
            _write_json(folder / f"{branch.name}.json", payload)
            if uniform_only:
                retention = summarize_old_partner_retention(
                    before, learning_curve, after, history, len(schedule))
                _write_json(folder / "old_partner_retention.json", {
                    "seed": seed, "pool": pool_name, **retention,
                })
            print(f"[Suite] 已完成主对照 {branch_index}/{len(branches)}：{branch.name}",
                  flush=True)
        if settings.cost_aware_selectors:
            probe_updates = math.ceil(len(candidates) * settings.probe_episodes / settings.num_envs)
            for field in ("mean_return", "variance_return"):
                for count in (1, 2):
                    selected = sorted(candidates, key=lambda name: probe[name][field],
                                      reverse=True)[:count]
                    divisor = count * settings.block_updates
                    usable = settings.budget_updates - probe_updates
                    usable -= usable % divisor
                    if usable <= 0:
                        raise ValueError("Probe cost leaves no updates for cost-aware training")
                    schedule = update_schedule(
                        Branch("cost_aware", tuple(selected)), candidates,
                        usable, settings.block_updates, rotation=seed)
                    selected_state, _, selected_metrics = runtime.train_stage(
                        candidates, schedule, state, cl_state, global_update,
                        rng_seed=seed * 100000 + 801,
                        stage_id=len(history), progress=progress,
                        progress_label=f"探测计成本 {field} top{count}")
                    label = f"cost_aware_{field}_top{count}"
                    _write_json(folder / f"{label}.json", {
                        "schema": 1, "layout": bank.layout, "pool": pool_name,
                        "history": history, "method": settings.method, "seed": seed,
                        "experiment_id": experiment_id,
                        "branch": label, "partners": selected,
                        "training_updates": usable,
                        "training_environment_steps": usable * settings.num_envs * settings.num_steps,
                        "probe_environment_steps": len(candidates) * settings.probe_episodes * settings.num_steps,
                        "total_environment_steps": usable * settings.num_envs * settings.num_steps
                                                   + len(candidates) * settings.probe_episodes * settings.num_steps,
                        "uniform_training_step_budget": settings.budget_updates * settings.num_envs * settings.num_steps,
                        "partner_update_counts": exposure_counts(schedule, candidates),
                        "before": before,
                        "after": runtime.evaluate(
                            selected_state.params, list(bank.old) + list(bank.evaluation),
                            settings.eval_episodes, seed=seed * 100000 + 901),
                        "probe": probe, "training": selected_metrics,
                    })
        if settings.dynamic_refresh_updates:
            refresh = settings.dynamic_refresh_updates
            if settings.budget_updates % refresh:
                raise ValueError("dynamic_refresh_updates must divide budget_updates")
            dynamic_state, dynamic_cl = state, cl_state
            dynamic_schedule: list[int] = []
            dynamic_probes = []
            dynamic_training = []
            for offset in range(0, settings.budget_updates, refresh):
                scores = runtime.evaluate(
                    dynamic_state.params, candidates, settings.probe_episodes,
                    seed=seed * 100000 + 1201 + offset)
                selected = sorted(candidates,
                                  key=lambda name: scores[name]["variance_return"],
                                  reverse=True)[:2]
                block = update_schedule(
                    Branch("dynamic_top2", tuple(selected)), candidates,
                    refresh, settings.block_updates, rotation=seed + offset)
                dynamic_schedule.extend(block)
                dynamic_probes.append({"at_update": offset, "scores": scores,
                                       "selected": selected})
                dynamic_state, dynamic_cl, metrics = runtime.train_stage(
                    candidates, block, dynamic_state, dynamic_cl,
                    global_update + offset, seed * 100000 + 1301 + offset,
                    close_stage=(offset + refresh == settings.budget_updates),
                    stage_id=len(history),
                    progress=progress,
                    progress_label=f"动态选择 [{offset + 1}-{offset + refresh}]",
                )
                dynamic_training.extend(metrics["mean_episode_return_by_update"])
            dynamic_after = runtime.evaluate(
                dynamic_state.params, list(bank.old) + list(bank.evaluation),
                settings.eval_episodes, seed=seed * 100000 + 901)
            _write_json(folder / "dynamic_variance_top2.json", {
                "schema": 1, "layout": bank.layout, "pool": pool_name,
                "history": history, "method": settings.method, "seed": seed,
                "experiment_id": experiment_id,
                "branch": "dynamic_variance_top2", "partners": candidates,
                "training_updates": settings.budget_updates,
                "training_environment_steps": settings.budget_updates * settings.num_envs * settings.num_steps,
                "partner_update_counts": exposure_counts(dynamic_schedule, candidates),
                "probe_environment_steps": len(candidates) * settings.probe_episodes
                                           * settings.num_steps * len(dynamic_probes),
                "before": before, "after": dynamic_after, "probe": probe,
                "dynamic_probes": dynamic_probes,
                "training": {"mean_episode_return_by_update": dynamic_training},
            })
    print(f"[Suite] 完成；结果保存在 {folder}", flush=True)
    return folder


def run_sequence(
    bank: Bank, pool_names: list[str], history: list[str], settings: Settings,
    seed: int, selector: str, output_dir: str | Path,
) -> Path:
    """Continue one ego through multiple new candidate pools and revisit old partners."""
    settings.validate()
    allowed = {"uniform", "mean_top1", "variance_top1", "variance_top2",
               "dynamic_variance_top2"}
    if selector not in allowed:
        raise ValueError(f"selector must be one of {sorted(allowed)}")
    if not pool_names or any(name not in bank.candidate_pools for name in pool_names):
        raise ValueError("Specify existing candidate pools in visit order")
    if set(history) != set(bank.old) or len(history) != len(bank.old):
        raise ValueError("History must permute all old partner IDs")
    flat = [name for pool in pool_names for name in bank.candidate_pools[pool]]
    if len(flat) != len(set(flat)):
        raise ValueError("Sequential candidate pools must be disjoint")
    if settings.method == "er_ace" and len(history) + len(pool_names) > 20:
        raise ValueError("MEAL's ER-ACE memory supports at most 20 task stages")
    if selector == "dynamic_variance_top2":
        refresh = settings.dynamic_refresh_updates
        if refresh <= 0 or settings.budget_updates % refresh or refresh % (2 * settings.block_updates):
            raise ValueError("Dynamic refresh must divide B and split equally across two partners")
    else:
        for pool_name in pool_names:
            candidates = list(bank.candidate_pools[pool_name])
            selected_count = (len(candidates) if selector == "uniform" else
                              2 if selector == "variance_top2" else 1)
            update_schedule(
                Branch("preflight", tuple(candidates[:selected_count])),
                candidates, settings.budget_updates, settings.block_updates)
    experiment_id = _run_tag(bank, settings)
    folder = Path(output_dir).resolve() / (
        f"sequence_{bank.layout}_{'-'.join(pool_names)}_{'-'.join(history)}_"
        f"{settings.method}_{selector}_seed{seed}_{experiment_id}")
    folder.mkdir(parents=True, exist_ok=True)
    _write_json(folder / "run_config.json", {
        "bank": str(bank.manifest_path), "bank_sha256":
        hashlib.sha256(bank.manifest_path.read_bytes()).hexdigest(),
        "settings": asdict(settings), "pool_order": pool_names,
        "history": history, "seed": seed, "selector": selector,
        "experiment_id": experiment_id,
    })
    runtime = Runtime(bank, settings, seed)
    with wandb.init(project="partner_selection", mode="disabled"):
        state, cl_state = None, runtime.initial_cl_state
        global_update = 0
        for index, _name in enumerate(history):
            state, cl_state, _ = runtime.train_stage(
                history, [index] * settings.old_stage_updates,
                state, cl_state, global_update,
                rng_seed=seed * 100000 + index * 1000 + 11,
                stage_id=index,
            )
            global_update += settings.old_stage_updates
        initial_old = runtime.evaluate(
            state.params, list(bank.old), settings.eval_episodes,
            seed=seed * 100000 + 1999)
        past_candidates: list[str] = []
        for round_index, pool_name in enumerate(pool_names):
            candidates = list(bank.candidate_pools[pool_name])
            old_reference = list(bank.old) + past_candidates
            eval_names = old_reference + list(bank.evaluation)
            before = runtime.evaluate(
                state.params, eval_names, settings.eval_episodes,
                seed=seed * 100000 + 2000 + round_index)
            all_schedule: list[int] = []
            probe_records = []
            training_values = []
            if selector == "dynamic_variance_top2":
                refresh = settings.dynamic_refresh_updates
                if refresh <= 0 or settings.budget_updates % refresh:
                    raise ValueError("Dynamic selection needs a positive refresh divisor")
                for offset in range(0, settings.budget_updates, refresh):
                    probe = runtime.evaluate(
                        state.params, candidates, settings.probe_episodes,
                        seed=seed * 100000 + 3000 + round_index * 100 + offset)
                    chosen = sorted(candidates,
                                    key=lambda name: probe[name]["variance_return"],
                                    reverse=True)[:2]
                    chunk = update_schedule(
                        Branch("dynamic_top2", tuple(chosen)), candidates, refresh,
                        settings.block_updates, rotation=seed + offset)
                    probe_records.append({"at_update": offset, "scores": probe,
                                          "selected": chosen})
                    state, cl_state, part_metrics = runtime.train_stage(
                        candidates, chunk, state, cl_state, global_update + offset,
                        seed * 100000 + 4000 + round_index * 100 + offset,
                        close_stage=(offset + refresh == settings.budget_updates),
                        stage_id=len(history) + round_index,
                    )
                    all_schedule.extend(chunk)
                    training_values.extend(part_metrics["mean_episode_return_by_update"])
            else:
                probe = runtime.evaluate(
                    state.params, candidates, settings.probe_episodes,
                    seed=seed * 100000 + 3000 + round_index * 100)
                probe_records.append({"at_update": 0, "scores": probe})
                if selector == "uniform":
                    chosen = candidates
                else:
                    field = "mean_return" if selector == "mean_top1" else "variance_return"
                    count = 2 if selector.endswith("top2") else 1
                    chosen = sorted(candidates, key=lambda name: probe[name][field],
                                    reverse=True)[:count]
                all_schedule = update_schedule(
                    Branch(selector, tuple(chosen)), candidates,
                    settings.budget_updates, settings.block_updates, rotation=seed)
                state, cl_state, part_metrics = runtime.train_stage(
                    candidates, all_schedule, state, cl_state, global_update,
                    seed * 100000 + 4000 + round_index * 100,
                    stage_id=len(history) + round_index)
                training_values = part_metrics["mean_episode_return_by_update"]
            global_update += settings.budget_updates
            after = runtime.evaluate(
                state.params, eval_names, settings.eval_episodes,
                seed=seed * 100000 + 2000 + round_index)
            _write_json(folder / f"round_{round_index:02d}_{pool_name}.json", {
                "schema": 2, "layout": bank.layout, "pool": pool_name,
                "pool_order": pool_names,
                "round": round_index, "history": history, "selector": selector,
                "method": settings.method, "seed": seed,
                "experiment_id": experiment_id,
                "old_reference": old_reference, "evaluation": list(bank.evaluation),
                "initial_old": initial_old,
                "before": before, "after": after,
                "probes": probe_records,
                "training_updates": settings.budget_updates,
                "partner_update_counts": exposure_counts(all_schedule, candidates),
                "probe_environment_steps": len(candidates) * settings.probe_episodes
                                           * settings.num_steps * len(probe_records),
                "training": {"mean_episode_return_by_update": training_values},
            })
            past_candidates.extend(candidates)
    return folder

