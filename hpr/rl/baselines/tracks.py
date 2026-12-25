"""Recorded traffic: how the vehicles around the ego really moved, to train and calibrate predictors.

``record`` drives training episodes (never test seeds) with an ego that wanders over the road
behind the safety shield, and notes every vehicle it sees at every decision. ``windows`` cuts
the tracks into what a predictor gets: the last 4 s of a vehicle, in its own frame, and where it
went in the next 4 s.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
from pathlib import Path

import numpy as np

from ..rollouts import full_speed, next_result

STEP = 0.2                           # s between two observations
PAST = 21                            # observations a predictor sees: now and the 4 s before
AHEAD = 20                           # steps predicted (4 s)
MIXES = ("mostly_static", "mostly_dynamic", "only_dynamic")

SCALE = np.array([20.0, 5.0, 0.5, 12.0, 5.0])        # x (m), y (m), heading (rad), speed (m/s), acceleration (m/s^2)


def features(past: np.ndarray) -> np.ndarray:
    """The network's input from the last ``PAST`` states ``(..., PAST, 4)`` of x, y, yaw and speed:
    place and heading as seen from the vehicle now, speed and acceleration, scaled to about one."""
    now = past[..., -1:, :]
    c, s = np.cos(now[..., 2]), np.sin(now[..., 2])
    dx, dy = past[..., 0] - now[..., 0], past[..., 1] - now[..., 1]
    turn = np.remainder(past[..., 2] - now[..., 2] + np.pi, 2.0 * np.pi) - np.pi
    v = past[..., 3]
    accel = np.diff(v, axis=-1, prepend=v[..., :1]) / STEP
    out = np.stack([dx * c + dy * s, -dx * s + dy * c, turn, v, accel], axis=-1) / SCALE
    return np.clip(out, -5.0, 5.0).astype(np.float32)


def fill_past(t: np.ndarray, states: np.ndarray, now: float) -> np.ndarray:
    """The states ``(PAST, 4)`` at ``now`` and every ``STEP`` before it from irregular observations.
    Before the first one the vehicle is taken to have come at a constant speed."""
    grid = now - STEP * np.arange(PAST - 1, -1, -1)
    yaw = np.unwrap(states[:, 2])
    out = np.column_stack([np.interp(grid, t, q) for q in (states[:, 0], states[:, 1], yaw, states[:, 3])])
    before = np.minimum(grid - t[0], 0.0) * states[0, 3]
    out[:, 0] += before * np.cos(states[0, 2])
    out[:, 1] += before * np.sin(states[0, 2])
    return out


# --------------------------------------------------------------- recording
def _record(scenarios, seeds, results) -> None:
    from ..env import DrivingConfig, DrivingEnv
    logging.disable(logging.INFO)
    full_speed()
    try:
        env = DrivingEnv(scenarios, DrivingConfig(stuck_after=10.0))
        for seed in seeds:
            rng = np.random.default_rng(seed)
            env.reset(options={"seed": seed, "mix": MIXES[seed % len(MIXES)]})
            rows, names, action, done = [], {}, np.zeros(2), False
            while not done:
                for o in env.state.obstacles:
                    if o.kind != "static":
                        rows.append((seed, names.setdefault(o.id, len(names)), env.state.time, o.x, o.y, o.yaw, o.v))
                if rng.random() < 0.05:
                    action = np.array([rng.uniform(-0.4, 1.0), rng.normal(0.0, 0.4)])
                _, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
            results.put(np.array(rows, dtype=np.float64).reshape(-1, 7))
        results.put(mp.current_process().pid)    # done
    except Exception as e:
        results.put(e)
    finally:
        scenarios.close()


def record(scenarios, path, seeds, workers: int = 4, progress=None) -> Path:
    """Drive the episodes ``seeds`` and save every vehicle's track in ``path``."""
    seeds = list(seeds)
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    n = max(1, min(workers, len(seeds)))
    procs = [ctx.Process(target=_record, args=(scenarios, seeds[k::n], results), daemon=True) for k in range(n)]
    for p in procs:
        p.start()
    parts = []
    while procs:
        part = next_result(results, procs)
        if isinstance(part, Exception):
            for p in procs:
                p.terminate()
            raise part
        if isinstance(part, int):
            next(p for p in procs if p.pid == part).join(timeout=20)
            procs = [p for p in procs if p.pid != part]
            continue
        parts.append(part)
        if progress is not None:
            progress(len(parts), len(seeds))
    rows = np.vstack(parts)
    rows = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rows=rows)
    return path


# ----------------------------------------------------------------- windows
def windows(rows: np.ndarray, every: int = 2, shortest: int = 3) -> dict[str, np.ndarray]:
    """Training samples from the ``rows`` (episode, vehicle, time, x, y, yaw, speed) of a recording:
    ``past`` (N, PAST, 4), ``ahead`` (N, AHEAD, 2) in metres in the vehicle's own frame, ``episode`` (N,).

    One sample every ``every`` observations of a vehicle seen at least ``shortest`` times before."""
    past, ahead, episode = [], [], []
    ends = np.nonzero(np.any(np.diff(rows[:, :2], axis=0) != 0.0, axis=1))[0] + 1
    for track in np.split(rows, ends):
        t, states = track[:, 2], track[:, 3:7]
        for i in range(shortest - 1, len(track) - AHEAD, every):
            j = i + AHEAD
            if abs(t[j] - t[i] - AHEAD * STEP) > 0.05 or t[i] - t[max(0, i - 1)] > 1.5 * STEP:
                continue                                 # it was out of sight in between
            x, y, yaw, _ = states[i]
            first = max(0, i - PAST - 5)
            past.append(fill_past(t[first:i + 1], states[first:i + 1], t[i]))
            dx, dy = states[i + 1:j + 1, 0] - x, states[i + 1:j + 1, 1] - y
            c, s = np.cos(yaw), np.sin(yaw)
            ahead.append(np.column_stack([dx * c + dy * s, -dx * s + dy * c]))
            episode.append(track[0, 0])
    return {"past": np.array(past), "ahead": np.array(ahead), "episode": np.array(episode, dtype=int)}


__all__ = ["record", "windows", "features", "fill_past", "STEP", "PAST", "AHEAD"]
