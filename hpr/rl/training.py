"""Training the driving agent with PPO (Stable-Baselines3), and the runs of the other methods.

``train`` runs a number of simulators in parallel processes, saves the agent
as it goes and can pick up an interrupted run. A run's folder holds::

    policy.npz         the policy, all that is needed to drive (``hpr.rl.policy``)
    memory.npz         prediction errors the margins are made of
    agent.zip          the full state of the training, to go on with it
    settings.json      method, seed, hyperparameters and the scale of the rewards
    episodes.jsonl     one line per finished training episode (the learning curve)

Every hyperparameter is in ``PPOSettings``. Methods that learn with TD3 (``hpr.rl.baselines.td3``)
or not at all go through ``train`` as well and leave the same files, as far as they apply; those
with motion predictors of their own have them in ``networks.npz``.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium
import numpy as np

from hpr.prediction import TrafficMemory

from .methods import NO_LEARNING, RL_METHODS, TD3
from .policy import Policy
from .rollouts import RewardScale, Simulators, full_speed


@dataclass
class PPOSettings:
    """PPO as in Schulman et al. (2017), with the usual settings for continuous control."""

    total_steps: int = 600_000       # decisions of 0.2 s, all simulators together
    simulators: int = 8              # parallel processes
    rollout: int = 256               # decisions per simulator between updates
    batch: int = 256
    epochs: int = 10
    learning_rate: float = 3e-4      # falls linearly ...
    final_learning_rate: float = 5e-5    # ... to this
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy: float = 0.0
    value: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03          # an update stops early beyond this change of the policy
    layers: tuple = (256, 256)       # of the policy and of the value network
    log_std: float = -0.5            # starting spread of the actions (log of the standard deviation)
    stuck_after: float = 25.0        # s without moving on after which a training episode is cut off


class make_env:
    """Builds one training environment inside a worker process (a picklable factory)."""

    def __init__(self, scenarios, method: str, seed: int, rank: int, stuck_after: float, memory: str | None = None,
                 folder: str | None = None):
        self.args = scenarios, method, seed, rank, stuck_after, memory, folder

    def __call__(self):
        scenarios, method, seed, rank, stuck_after, memory, folder = self.args
        env = RL_METHODS[method].env(scenarios, TrafficMemory.load(memory) if memory else None, folder,
                                     stuck_after=stuck_after)
        env.reset(seed=10_000 * seed + rank)
        return env


def train(scenarios, out, method: str = "hybrid", seed: int = 0, settings=None, resume: bool = True,
          max_minutes: float | None = None, save_every: int = 20_000, verbose: bool = True,
          tracks: str = "outputs/tracks.npz") -> Path:
    """Train one agent into the folder ``out``, which is returned.

    ``settings`` are ``PPOSettings``, or ``TD3Settings`` for a method that learns with TD3. An
    unfinished run in ``out`` is continued when ``resume`` is set. ``max_minutes`` stops (and saves)
    a run early, to be continued by the next call. ``tracks`` is the recorded traffic that methods
    with motion predictors of their own train them on; it is recorded first if it is missing.
    """
    kind = RL_METHODS[method]
    if kind.networks:
        from .baselines.pretrain import prepare
        prepare(scenarios, out, kind.networks, seed, tracks, resume, verbose)
    if kind.algorithm == NO_LEARNING:
        return Path(out)
    if kind.algorithm == TD3:
        from .baselines.td3 import train_td3
        return train_td3(scenarios, out, method, seed, settings, resume, max_minutes, save_every, verbose)
    return _train_ppo(scenarios, out, method, seed, settings, resume, max_minutes, save_every, verbose)


def _train_ppo(scenarios, out, method: str, seed: int, settings: PPOSettings | None, resume: bool,
               max_minutes: float | None, save_every: int, verbose: bool) -> Path:
    import torch

    full_speed()
    torch.set_num_threads(1)                     # the networks are small: more threads only get in each other's way
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = settings or PPOSettings()
    agent, memory, info = out / "agent.zip", out / "memory.npz", out / "settings.json"
    going_on = resume and agent.exists() and info.exists()
    saved = json.loads(info.read_text()) if going_on else {}
    steps = int(saved.get("steps", 0))
    if steps >= cfg.total_steps:
        return out
    if not going_on:
        (out / "episodes.jsonl").unlink(missing_ok=True)
    notes = {"method": method, "seed": seed, "ppo": asdict(cfg)}

    makers = [make_env(scenarios, method, seed, i + cfg.simulators * (steps // cfg.rollout), cfg.stuck_after,
                       str(memory) if going_on and memory.exists() else None, str(out)) for i in range(cfg.simulators)]
    simulators = Simulators(makers, seed + steps)
    try:
        model = _make_model(cfg, simulators, seed)
        if going_on:
            model.set_parameters(str(agent), device="cpu")
            model.num_timesteps = steps
            model.scale.load(saved["reward_scale"])
        model.learn(cfg.total_steps - steps, reset_num_timesteps=False,
                    callback=_Progress(out, notes, save_every, max_minutes, verbose))
        _save(model, out, notes)
    finally:
        simulators.close()
    return out


def _make_model(cfg: PPOSettings, simulators: Simulators, seed: int):
    """Stable-Baselines3's PPO, with the experience coming from ``simulators``."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecEnv

    class Spaces(VecEnv):
        """What PPO asks of its environments apart from stepping them, which it does not do here."""

        def reset(self):
            return np.zeros((self.num_envs, *self.observation_space.shape), dtype=np.float32)

        def close(self):
            pass

        def env_is_wrapped(self, wrapper_class, indices=None):
            return [False] * self.num_envs

        def get_attr(self, attr_name, indices=None):
            return [None] * self.num_envs

        def step_async(self, actions):
            raise NotImplementedError

        step_wait = set_attr = env_method = step_async

    class ParallelPPO(PPO):
        def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
            data = simulators.drive(Policy.from_model(self), n_rollout_steps)
            ends = np.concatenate([data["episode_starts"][1:], data["last_dones"][None]]) > 0.5
            rewards = self.scale(data["rewards"], ends) + self.gamma * data["cut_off_values"]
            rollout_buffer.reset()
            for name in ("observations", "actions", "values", "log_probs", "episode_starts"):
                getattr(rollout_buffer, name)[:] = data[name]
            rollout_buffer.rewards[:] = rewards
            rollout_buffer.pos, rollout_buffer.full = n_rollout_steps, True
            rollout_buffer.compute_returns_and_advantage(torch.as_tensor(data["last_values"]), data["last_dones"])
            first = self.num_timesteps
            self.num_timesteps += n_rollout_steps * len(simulators)
            callback.finished([(first + (i + 1) * len(simulators), row) for i, _, row in data["episodes"]])
            callback.update_locals(locals())
            going = callback.on_step()
            callback.on_rollout_end()
            return going

        def _excluded_save_params(self):
            return [*super()._excluded_save_params(), "scale", "simulators_"]

    obs = gymnasium.spaces.Box(-2.0, 2.0, (simulators.observation_size,), np.float32)
    act = gymnasium.spaces.Box(-1.0, 1.0, (simulators.action_size,), np.float32)
    lr0, lr1 = cfg.learning_rate, cfg.final_learning_rate
    model = ParallelPPO(
        "MlpPolicy", Spaces(len(simulators), obs, act), learning_rate=lambda left: lr1 + (lr0 - lr1) * max(0.0, left),
        n_steps=cfg.rollout, batch_size=cfg.batch, n_epochs=cfg.epochs, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range, ent_coef=cfg.entropy, vf_coef=cfg.value, max_grad_norm=cfg.max_grad_norm,
        target_kl=cfg.target_kl, seed=seed, device="cpu",
        policy_kwargs={"net_arch": {"pi": list(cfg.layers), "vf": list(cfg.layers)}, "log_std_init": cfg.log_std})
    model.scale = RewardScale(len(simulators), cfg.gamma)
    model.simulators_ = simulators
    return model


def _save(model, out: Path, notes: dict) -> None:
    """Save everything, each file complete before it replaces the last one."""
    model.save(str(out / "agent.new.zip"))
    Policy.from_model(model).save(out / "policy.new.npz")
    model.simulators_.save_memory(out / "memory.new.npz")
    (out / "settings.new.json").write_text(
        json.dumps({**notes, "steps": model.num_timesteps, "reward_scale": model.scale.state()}, indent=2))
    for name in ("agent{}.zip", "policy{}.npz", "memory{}.npz", "settings{}.json"):
        os.replace(out / name.format(".new"), out / name.format(""))


class EpisodeLog:
    """Writes finished training episodes down and prints how it is going."""

    def __init__(self, out: Path, steps: int, verbose: bool):
        self.path, self.verbose = out / "episodes.jsonl", verbose
        self.t0, self.n0 = time.time(), steps
        self.recent: list[dict] = []

    @property
    def minutes(self) -> float:
        return (time.time() - self.t0) / 60.0

    def add(self, episodes) -> None:
        """``episodes``: (training step, summary) of each."""
        with open(self.path, "a", encoding="utf-8") as f:
            for step, row in episodes:
                row = {"step": step, **_rounded(row)}
                f.write(json.dumps(row) + "\n")
                self.recent.append(row)

    def report(self, now: int, least: int = 40) -> None:
        if self.verbose and len(self.recent) >= least:
            rows, self.recent = self.recent, []
            share = {k: sum(r["outcome"] == k for r in rows) / len(rows) for k in ("goal", "collision", "off_road")}
            print(f"{now:>9} steps  {(now - self.n0) / (time.time() - self.t0):4.0f}/s"
                  f"  reward {np.mean([r['reward'] for r in rows]):6.1f}  goal {share['goal']:.0%}"
                  f"  collision {share['collision']:.0%}  off road {share['off_road']:.0%}"
                  f"  shield {np.mean([r['interventions'] for r in rows]):.0%}", flush=True)


def _Progress(out: Path, notes: dict, save_every: int, max_minutes: float | None, verbose: bool):
    from stable_baselines3.common.callbacks import BaseCallback

    class Progress(BaseCallback):
        """Writes finished episodes down, saves now and then, and stops when time is up."""

        def _on_training_start(self) -> None:
            self.saved = self.num_timesteps
            self.log = EpisodeLog(out, self.num_timesteps, verbose)

        def finished(self, episodes) -> None:
            self.log.add(episodes)

        def _on_step(self) -> bool:
            return max_minutes is None or self.log.minutes < max_minutes

        def _on_rollout_end(self) -> None:
            now = self.model.num_timesteps
            if now - self.saved >= save_every:
                _save(self.model, out, notes)
                self.saved = now
            self.log.report(now)

    return Progress()


def _rounded(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, dict):
            v = _rounded(v)
        elif isinstance(v, (float, np.floating)):
            v = round(float(v), 4) if np.isfinite(v) else None
        out[k] = v
    return out


__all__ = ["PPOSettings", "train", "make_env", "EpisodeLog"]
