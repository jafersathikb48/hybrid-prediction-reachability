"""The neural refinement of the predicted paths in the driving agent.

The network of ``hpr.prediction.neural`` corrects the paths that the motion model predicts. For
the agent it is trained on MetaDrive's traffic: ``traffic_rows`` drives training episodes with a
trained agent and notes, for every moving vehicle at every decision, the network's input and
where the vehicle really went in the next 4 s.

A trained agent can then be given the better paths without training its policy again
(``refine``): only the safety margins are learned anew, on training roads, because they are made
of the errors of the predicted paths.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np

from hpr.prediction import TrafficMemory
from hpr.prediction.neural import N_FEATURES, RecordingModel

from .methods import RL_METHODS
from .rollouts import full_speed, next_result
from .scenarios import MIX_NAMES

MOVING = tuple(m for m in MIX_NAMES if m != "only_static")
STEPS = 20                           # 4 s
LANE = 1.75                          # m from a path up to which a vehicle counts as following it


# ------------------------------------------------- what the traffic really did
def drive_and_note(env, driver, seed: int, mix: str) -> tuple[list, dict]:
    """Drive an episode; every call of the motion model, and where each vehicle really was at each time."""
    obs, _ = env.reset(options={"seed": seed, "mix": mix})
    predictor = env.stack.predictor
    predictor.model = noted = RecordingModel(predictor.model, env.sim.get_map())
    places, done = {}, False
    while not done:
        places[round(env.sim.time, 1)] = {o.id: (o.x, o.y) for o in env.sim.true_obstacles() if o.kind != "static"}
        obs, _, terminated, truncated, _ = env.step(driver(obs))
        done = terminated or truncated
    return noted.rows, places


def rows_of(calls: list, places: dict, shortest: int = 5) -> dict[str, np.ndarray]:
    """Inputs ``x`` and targets ``y`` (metres along and across the path from the roll-out, with a
    ``mask`` for the steps that were seen) for the first path in ``calls``, the likeliest, that the vehicle stayed on."""
    x, y, mask, last = [], [], [], None
    for vehicle, t, _, f, s, e, path in calls:
        if (vehicle, t) == last:
            continue                             # a likelier path was the right one
        future = np.array([places.get(round(t + 0.2 * k, 1), {}).get(vehicle, (np.nan, np.nan)) for k in range(1, STEPS + 1)])
        ok = np.isfinite(future[:, 0])
        if ok.sum() < shortest:
            continue
        along, across = path.path.project_window_many(future[ok, 0], future[ok, 1], s[0] - 5.0, s[0] + 140.0)
        if np.abs(across).max() >= LANE:
            continue
        target = np.zeros(2 * STEPS, dtype=np.float32)
        target[:STEPS][ok], target[STEPS:][ok] = along - s[1:][ok], across - e[1:][ok]
        x.append(f)
        y.append(target)
        mask.append(np.tile(ok, 2))
        last = (vehicle, t)
    n = len(x)
    return {"x": np.array(x, dtype=np.float32).reshape(n, N_FEATURES),
            "y": np.array(y, dtype=np.float32).reshape(n, 2 * STEPS), "mask": np.array(mask, dtype=bool).reshape(n, 2 * STEPS)}


def _drive(agent, scenarios, seeds, results) -> None:
    import logging

    from .evaluation import make_driver
    logging.disable(logging.INFO)
    full_speed()
    try:
        env, driver = make_driver(agent, scenarios)
        for seed in seeds:
            rows = rows_of(*drive_and_note(env, driver, seed, MOVING[seed % len(MOVING)]))
            results.put({**rows, "run": np.full(len(rows["x"]), seed, dtype=np.int32)})
        results.put(mp.current_process().pid)    # done
    except Exception as e:                       # hand the error to the parent instead of hanging it
        results.put(e)
    finally:
        scenarios.close()


def traffic_rows(agent, scenarios, seeds, workers: int = 4, progress=None) -> dict[str, np.ndarray]:
    """Training data for the network from the episodes ``seeds``, driven by ``agent``."""
    seeds = list(seeds)
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    n = max(1, min(workers, len(seeds)))
    procs = [ctx.Process(target=_drive, args=(agent, scenarios, seeds[k::n], results), daemon=True) for k in range(n)]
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
    parts.sort(key=lambda q: q["run"][0] if len(q["run"]) else -1)
    return {k: np.concatenate([q[k] for q in parts]) for k in ("x", "y", "mask", "run")}


# ---------------------------------------------------- a trained agent with it
def refine(agent, scenarios, out, seeds, method: str = "neural_paths", progress=None) -> Path:
    """The policy of ``agent`` with the paths of ``method``, saved as a trained agent in ``out``.

    Its margins start empty and are learned while it drives the training episodes ``seeds``."""
    from .evaluation import run_episode
    from .policy import load_policy
    seeds, out = list(seeds), Path(out)
    env = RL_METHODS[method].env(scenarios, TrafficMemory())
    driver = load_policy(Path(agent.folder) / "policy.npz")
    for i, seed in enumerate(seeds):
        row = run_episode(env, driver, seed, MIX_NAMES[seed % len(MIX_NAMES)])
        if progress is not None:
            progress(i + 1, len(seeds), row)
    out.mkdir(parents=True, exist_ok=True)
    env.memory.save(str(out / "memory.npz"))
    shutil.copy(Path(agent.folder) / "policy.npz", out / "policy.npz")
    (out / "settings.json").write_text(json.dumps(
        {"method": method, "seed": agent.seed, "policy": f"{agent.method}/seed_{agent.seed}",
         "margins": {"episodes": len(seeds), "first_seed": seeds[0]}}, indent=2))
    return out


__all__ = ["drive_and_note", "rows_of", "traffic_rows", "refine"]
