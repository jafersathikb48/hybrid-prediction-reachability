"""Simulators that drive with their own copy of the policy, in parallel processes.

Stepping all simulators together would have every step wait for the slowest
one, and a crowded junction takes ten times as long as an empty road. Here
each process gets the policy once per update, drives a whole rollout with it
and hands back everything the update needs.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import sys

import numpy as np

from .policy import policy_from

FIELDS = ("observations", "actions", "rewards", "values", "log_probs", "episode_starts", "cut_off_values", "taken")


class Rollout(dict):
    """Arrays (steps, simulators, ...) named as in ``FIELDS``, plus ``last_values``, ``last_dones`` and
    ``last_observations`` (per simulator) and ``episodes``: ``(step, simulator, summary)`` of every
    finished episode. ``taken`` is the action really driven, where the environment tells."""


def _drive(env, policy, steps: int, obs: np.ndarray, starts: bool, rng) -> tuple[dict, np.ndarray, bool]:
    """``steps`` decisions from where the simulator is; episodes start again as they end."""
    out = {k: [] for k in FIELDS}
    episodes = []
    for i in range(steps):
        action, log_prob = policy.sample(obs, rng)
        out["observations"].append(obs)
        out["actions"].append(action)
        out["values"].append(policy.value(obs))
        out["log_probs"].append(log_prob)
        out["episode_starts"].append(starts)
        obs, reward, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
        starts = terminated or truncated
        out["rewards"].append(reward)
        out["taken"].append(info.get("taken", action))
        # an episode that is only cut off would have gone on: count what was still to come
        out["cut_off_values"].append(policy.value(obs) if truncated and not terminated else 0.0)
        if starts:
            episodes.append((i, info["outcome"]))
            obs, _ = env.reset()
    result = {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}
    result.update(last_values=policy.value(obs), last_dones=starts, last_observations=obs, episodes=episodes)
    return result, obs, starts


def full_speed() -> bool:
    """Ask Windows not to slow this process down. On battery, or without a window of their own,
    processes are otherwise kept on the processor's slow cores. Does nothing on other systems."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    off = PowerThrottling(1, 1, 0)                   # take control of execution speed, and switch throttling off
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(off), ctypes.sizeof(off)))


def next_result(results, processes, wait: float = 5.0):
    """The next item of the queue ``results`` that the still busy ``processes`` fill. A process the system has
    ended, mostly because memory ran out, cannot hand over an error: this notices it instead of waiting for ever."""
    while True:
        lost = [p for p in processes if p.exitcode not in (None, 0)]       # before looking: its last items count
        try:
            return results.get(timeout=wait)
        except queue.Empty:
            if lost:
                raise RuntimeError(f"a worker process was ended (exit code {lost[0].exitcode}). If memory ran out, "
                                   "run the command again with fewer workers") from None


def _process(pipe, make_env, seed: int) -> None:
    env = None
    try:
        full_speed()
        env = make_env()
        rng = np.random.default_rng(seed)
        obs, _ = env.reset()
        starts = True
        pipe.send((len(obs), env.action_space.shape[0]))
        while True:
            order, args = pipe.recv()
            if order == "drive":
                weights, steps = args
                result, obs, starts = _drive(env, policy_from(weights), steps, obs, starts, rng)
                pipe.send(result)
            elif order == "save_memory":
                env.save_memory(args)
                pipe.send(None)
            else:
                break
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception as e:
        pipe.send(e)
    finally:
        if env is not None:
            env.close()


class Simulators:
    """``make_envs``: one picklable function per process that builds its environment."""

    def __init__(self, make_envs, seed: int = 0):
        ctx = mp.get_context("spawn" if sys.platform == "win32" else "forkserver")
        self.pipes, self.processes = [], []
        for i, make in enumerate(make_envs):
            ours, theirs = ctx.Pipe()
            p = ctx.Process(target=_process, args=(theirs, make, 100_003 * seed + i), daemon=True)
            p.start()
            theirs.close()
            self.pipes.append(ours)
            self.processes.append(p)
        self.observation_size, self.action_size = self._answers()[0]

    def __len__(self) -> int:
        return len(self.pipes)

    def _answers(self) -> list:
        return [self._answer(p) for p in self.pipes]

    @staticmethod
    def _answer(pipe):
        try:
            answer = pipe.recv()
        except (EOFError, ConnectionResetError):
            raise RuntimeError("a simulator process was ended. If memory ran out, use fewer simulators; "
                               "the same command continues the run from its last save") from None
        if isinstance(answer, Exception):
            raise RuntimeError("a simulator process failed") from answer
        return answer

    def drive(self, policy, steps: int) -> Rollout:
        """``steps`` decisions in every simulator with ``policy``."""
        self.start(policy, steps)
        return self.finish()

    def start(self, policy, steps: int) -> None:
        """Set the simulators driving; ``finish`` waits for them and returns the experience."""
        for p in self.pipes:
            p.send(("drive", (policy.weights, steps)))

    def finish(self) -> Rollout:
        parts = self._answers()
        out = Rollout({k: np.stack([q[k] for q in parts], axis=1) for k in FIELDS})
        out["last_values"] = np.array([q["last_values"] for q in parts], dtype=np.float32)
        out["last_observations"] = np.stack([q["last_observations"] for q in parts])
        out["last_dones"] = np.array([q["last_dones"] for q in parts])
        out["episodes"] = sorted((step, i, row) for i, q in enumerate(parts) for step, row in q["episodes"])
        return out

    def save_memory(self, path) -> None:
        """Save the prediction errors the first simulator's agent has gathered."""
        self.pipes[0].send(("save_memory", str(path)))
        self._answer(self.pipes[0])

    def close(self) -> None:
        for pipe, p in zip(self.pipes, self.processes):
            try:
                pipe.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.processes:
            p.join(timeout=20)
            if p.is_alive():
                p.terminate()


class RewardScale:
    """Divides rewards by the running spread of the discounted return, so the value network
    learns numbers around one whatever the reward's units are."""

    def __init__(self, simulators: int, gamma: float, clip: float = 10.0):
        self.gamma, self.clip = gamma, clip
        self.returns = np.zeros(simulators)
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def __call__(self, rewards: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Rewards (steps, simulators) scaled; ``ends`` marks the steps that end an episode."""
        seen = np.empty(rewards.shape)
        for t in range(len(rewards)):
            self.returns = self.returns * self.gamma + rewards[t]
            seen[t] = self.returns
            self.returns = np.where(ends[t], 0.0, self.returns)
        n, mean, var = seen.size, seen.mean(), seen.var()
        total, d = self.count + n, mean - self.mean
        self.var = (self.var * self.count + var * n + d * d * self.count * n / total) / total
        self.mean, self.count = self.mean + d * n / total, total
        return np.clip(rewards / np.sqrt(self.var + 1e-8), -self.clip, self.clip)

    def state(self) -> dict:
        return {"mean": float(self.mean), "var": float(self.var), "count": float(self.count)}

    def load(self, state: dict) -> None:
        self.mean, self.var, self.count = state["mean"], state["var"], state["count"]


__all__ = ["Simulators", "Rollout", "RewardScale", "next_result", "full_speed"]
