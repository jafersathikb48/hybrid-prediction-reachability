"""TD3 (Fujimoto et al., 2018) for the compared methods, with composite prioritised replay as an option.

TD3 learns from a memory of past decisions: two critics estimate the value of an action, the more
careful of the two is believed, and the policy follows them at half the pace. While the simulators
drive with the latest policy, the networks are updated here, one update per decision.

* ``cls_td3`` (Wang et al., 2026) draws the decisions it learns from by a mix of how wrong the
  critics were about them and how large their reward was, ``CompositeReplay``.
* ``td3_zonotope`` (Raeesi et al., 2025) remembers the action its shield let through, not the one
  the policy asked for.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..methods import RL_METHODS
from ..policy import Actor
from ..rollouts import Simulators, full_speed


@dataclass
class TD3Settings:
    """Values the two papers give are used where they do; the rest are TD3's usual ones."""

    total_steps: int = 600_000       # decisions of 0.2 s, all simulators together
    simulators: int = 8              # parallel processes
    rollout: int = 32                # decisions per simulator between two copies of the policy
    random_steps: int = 10_000       # drawn evenly from all actions before learning starts
    batch: int = 256
    learning_rate: float = 1e-3      # falls linearly ...
    final_learning_rate: float = 1e-4    # ... to this
    gamma: float = 0.99
    tau: float = 0.005               # pace of the target networks
    policy_delay: int = 2            # critic updates per policy update
    exploration: float = 0.1         # spread of the noise on the actions
    target_noise: float = 0.2        # ... and on the target policy's, ...
    target_clip: float = 0.5         # ... clipped here
    layers: tuple = (256, 256, 256)
    max_grad_norm: float = 10.0
    action_penalty: float = 0.01     # on the squared policy outputs before tanh: keeps actions off their limits,
                                     # where the policy would stop learning
    replay_alpha: float = 0.6        # composite prioritised replay: how strongly priorities count, ...
    replay_mix: float = 0.5          # ... the share of the reward in them (the rest is the critics' error), ...
    replay_weight: float = 0.4       # ... and the correction for drawing unevenly, which grows to 1
    stuck_after: float = 25.0        # s without moving on after which a training episode is cut off


class Replay:
    """Past decisions, drawn evenly."""

    FIELDS = ("obs", "action", "reward", "next_obs", "end")

    def __init__(self, size: int, obs: int, act: int):
        self.obs, self.next_obs = np.zeros((size, obs), np.float16), np.zeros((size, obs), np.float16)
        self.action, self.reward = np.zeros((size, act), np.float32), np.zeros(size, np.float32)
        self.end = np.zeros(size, np.float32)
        self.count = 0

    def add(self, data) -> None:
        """One ``Rollout``. Decisions after which an episode was only cut off are left out, since what
        would have come next is not known."""
        obs = data["observations"]
        after = np.concatenate([obs[1:], data["last_observations"][None]])
        ends = np.concatenate([data["episode_starts"][1:], data["last_dones"][None].astype(np.float32)])
        keep = np.ones(ends.shape, dtype=bool)
        for step, i, row in data["episodes"]:
            keep[step, i] = row["outcome"] != "timeout"
        n = min(int(keep.sum()), len(self.obs) - self.count)
        rows = slice(self.count, self.count + n)
        for name, values in zip(self.FIELDS, (obs, data["taken"], data["rewards"], after, ends)):
            getattr(self, name)[rows] = values[keep][:n]
        self.count += n

    def draw(self, updates: int, batch: int, rng, progress: float) -> tuple[np.ndarray, np.ndarray]:
        """Rows (updates, batch) to learn from, and their weights."""
        return rng.integers(0, self.count, (updates, batch)), np.ones((updates, batch), np.float32)

    def learned(self, rows: np.ndarray, error: np.ndarray) -> None:
        """How wrong the critics were about these rows."""

    def save(self, path) -> None:
        np.savez(path, **{k: getattr(self, k)[:self.count] for k in self.FIELDS})

    def load(self, path) -> None:
        with np.load(path) as f:
            n = self.count = min(len(f["reward"]), len(self.reward))
            for k in self.FIELDS:
                getattr(self, k)[:n] = f[k][:n]


class CompositeReplay(Replay):
    """Priority of a decision: ``(1 - mix) * |error| / largest + mix * |reward| / largest``. New ones get
    the largest error known. Priorities are brought up to date once per rollout."""

    def __init__(self, size, obs, act, alpha: float = 0.6, mix: float = 0.5, weight: float = 0.4):
        super().__init__(size, obs, act)
        self.alpha, self.mix, self.weight = alpha, mix, weight
        self.error = np.zeros(size, np.float32)

    def add(self, data) -> None:
        first = self.count
        super().add(data)
        self.error[first:self.count] = max(float(self.error[:first].max(initial=0.0)), 1e-3)

    def draw(self, updates, batch, rng, progress):
        n = self.count
        error, size = self.error[:n], np.abs(self.reward[:n]) + 1e-6
        priority = (1.0 - self.mix) * error / max(float(error.max()), 1e-9) + self.mix * size / float(size.max())
        p = np.asarray(priority, dtype=np.float64) ** self.alpha
        total = np.cumsum(p)
        rows = np.minimum(np.searchsorted(total, rng.random((updates, batch)) * total[-1]), n - 1)
        w = (n * p[rows] / total[-1]) ** -(self.weight + (1.0 - self.weight) * progress)
        return rows, (w / w.max(axis=1, keepdims=True)).astype(np.float32)

    def learned(self, rows, error) -> None:
        self.error[rows.ravel()] = error.ravel()

    def load(self, path) -> None:
        super().load(path)
        self.error[:self.count] = 1.0                    # not stored: all count alike until drawn again


class TD3:
    """The networks and their updates."""

    def __init__(self, obs: int, act: int, cfg: TD3Settings, seed: int):
        import torch
        torch.manual_seed(seed)
        self.cfg, self.torch, self.updates = cfg, torch, 0
        self.actor = _network(obs, cfg.layers, act)
        self.critics = torch.nn.ModuleList(_network(obs + act, cfg.layers, 1) for _ in range(2))
        self.slow_actor, self.slow_critics = copy.deepcopy(self.actor), copy.deepcopy(self.critics)
        self.actor_step = torch.optim.Adam(self.actor.parameters(), lr=cfg.learning_rate)
        self.critic_step = torch.optim.Adam(self.critics.parameters(), lr=cfg.learning_rate)

    def set_progress(self, done: float) -> None:
        cfg = self.cfg
        rate = cfg.final_learning_rate + (cfg.learning_rate - cfg.final_learning_rate) * max(0.0, 1.0 - done)
        for optimiser in (self.actor_step, self.critic_step):
            for group in optimiser.param_groups:
                group["lr"] = rate

    def update(self, replay: Replay, rows: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Learn from one batch; returns how far off the critics were."""
        torch, cfg = self.torch, self.cfg
        obs, action, reward, after, end = (torch.as_tensor(getattr(replay, k)[rows].astype(np.float32))
                                           for k in Replay.FIELDS)
        with torch.no_grad():
            noise = (torch.randn_like(action) * cfg.target_noise).clamp(-cfg.target_clip, cfg.target_clip)
            then = (torch.tanh(self.slow_actor(after)) + noise).clamp(-1.0, 1.0)
            seen = torch.cat([after, then], dim=1)
            value = torch.minimum(*(q(seen) for q in self.slow_critics))[:, 0]
            wanted = reward + cfg.gamma * (1.0 - end) * value
        seen = torch.cat([obs, action], dim=1)
        off = [q(seen)[:, 0] - wanted for q in self.critics]
        w = torch.as_tensor(weights)
        loss = sum((w * d * d).mean() for d in off)
        self.critic_step.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critics.parameters(), cfg.max_grad_norm)
        self.critic_step.step()
        self.updates += 1
        if self.updates % cfg.policy_delay == 0:
            free = self.actor(obs)
            score = self.critics[0](torch.cat([obs, torch.tanh(free)], dim=1)).mean()
            self.actor_step.zero_grad()
            (cfg.action_penalty * (free ** 2).mean() - score).backward()
            self.actor_step.step()
            with torch.no_grad():
                for slow, fast in ((self.slow_actor, self.actor), (self.slow_critics, self.critics)):
                    for a, b in zip(slow.parameters(), fast.parameters()):
                        a.lerp_(b, cfg.tau)
        return 0.5 * (off[0].detach().abs() + off[1].detach().abs()).numpy()

    def policy(self, noise: float) -> Actor:
        """A copy of the policy for driving."""
        layers = [m for m in self.actor if hasattr(m, "weight")]
        out = {"noise": np.array(noise)}
        for i, m in enumerate(layers):
            out[f"relu.w{i}"], out[f"relu.b{i}"] = m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()
        return Actor(out)

    PARTS = ("actor", "critics", "slow_actor", "slow_critics", "actor_step", "critic_step")

    def save(self, path) -> None:
        self.torch.save({"updates": self.updates, **{k: getattr(self, k).state_dict() for k in self.PARTS}}, path)

    def load(self, path) -> None:
        state = self.torch.load(path, weights_only=True)
        self.updates = state["updates"]
        for k in self.PARTS:
            getattr(self, k).load_state_dict(state[k])


def _network(inputs: int, layers: tuple, outputs: int):
    from torch import nn
    sizes, parts = (inputs, *layers), []
    for a, b in zip(sizes, sizes[1:]):
        parts += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*parts, nn.Linear(sizes[-1], outputs))


def train_td3(scenarios, out, method: str, seed: int, settings: TD3Settings | None = None, resume: bool = True,
              max_minutes: float | None = None, save_every: int = 20_000, verbose: bool = True) -> Path:
    """Train one agent into ``out``, as ``hpr.rl.training.train`` does with PPO. ``replay.npz`` holds the
    past decisions while the run is unfinished."""
    import torch

    from ..training import EpisodeLog, make_env
    full_speed()
    torch.set_num_threads(1)
    cfg, out = settings or TD3Settings(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    agent, memory, past, info = (out / n for n in ("agent.pt", "memory.npz", "replay.npz", "settings.json"))
    going_on = resume and agent.exists() and info.exists()
    steps = int(json.loads(info.read_text())["steps"]) if going_on else 0
    if steps >= cfg.total_steps:
        return out
    if not going_on:
        (out / "episodes.jsonl").unlink(missing_ok=True)
    makers = [make_env(scenarios, method, seed, i + cfg.simulators * (steps // cfg.rollout), cfg.stuck_after,
                       str(memory) if going_on and memory.exists() else None, str(out)) for i in range(cfg.simulators)]
    simulators = Simulators(makers, seed + steps)
    rng = np.random.default_rng([seed, steps])
    try:
        sizes = cfg.total_steps + cfg.rollout * cfg.simulators, simulators.observation_size, simulators.action_size
        replay = CompositeReplay(*sizes, cfg.replay_alpha, cfg.replay_mix, cfg.replay_weight) \
            if RL_METHODS[method].prioritised else Replay(*sizes)
        model = TD3(simulators.observation_size, simulators.action_size, cfg, seed)
        if going_on:
            model.load(agent)
            replay.load(past)
        notes = {"method": method, "seed": seed, "td3": asdict(cfg)}

        def save() -> None:
            model.save(out / "agent.new.pt")
            model.policy(0.0).save(out / "policy.new.npz")
            replay.save(out / "replay.new.npz")
            simulators.save_memory(out / "memory.new.npz")
            (out / "settings.new.json").write_text(json.dumps({**notes, "steps": steps}, indent=2))
            for name in ("agent{}.pt", "policy{}.npz", "replay{}.npz", "memory{}.npz", "settings{}.json"):
                os.replace(out / name.format(".new"), out / name.format(""))

        log, saved = EpisodeLog(out, steps, verbose), steps
        chunk = cfg.rollout * cfg.simulators
        while steps < cfg.total_steps and (max_minutes is None or log.minutes < max_minutes):
            simulators.start(model.policy(-1.0 if steps < cfg.random_steps else cfg.exploration), cfg.rollout)
            if steps >= cfg.random_steps:                # learn while they drive
                progress = steps / cfg.total_steps
                model.set_progress(progress)
                rows, weights = replay.draw(chunk, cfg.batch, rng, progress)
                replay.learned(rows, np.array([model.update(replay, r, w) for r, w in zip(rows, weights)]))
            data = simulators.finish()
            replay.add(data)
            log.add([(steps + (i + 1) * cfg.simulators, row) for i, _, row in data["episodes"]])
            steps += chunk
            log.report(steps)
            if steps - saved >= save_every:
                save()
                saved = steps
        save()
        if steps >= cfg.total_steps:
            past.unlink(missing_ok=True)
    finally:
        simulators.close()
    return out


__all__ = ["TD3Settings", "TD3", "Replay", "CompositeReplay", "train_td3"]
