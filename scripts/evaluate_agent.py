"""Test trained agents on MetaDrive roads they have not seen, with every obstacle mix.

    python scripts/evaluate_agent.py                               # all agents in outputs/agents
    python scripts/evaluate_agent.py --episodes 20 --workers 8
    python scripts/evaluate_agent.py --dense --out outputs/evaluation_dense    # with more obstacles
    python scripts/evaluate_agent.py --replot                      # tables and figures from saved results
    python scripts/evaluate_agent.py --map maps/avinashi_road_peelamedu.net.xml --first-seed 100 --episodes 10
                                                                   # on a real road network

Writes to ``--out``: ``episodes.jsonl`` (one line per episode; a stopped run is continued),
``summary.json``, ``results.md``, the learning curves, the metrics per mix and the trajectories
from source to destination.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from hpr.rl.evaluation import (convergence_step, evaluate, find_agents, learning_curve, load_rows, make_driver, report,
                               run_episode, summarise)
from hpr.rl.plots import plot_learning, plot_metrics, plot_trajectories
from hpr.rl.scenarios import MIX_NAMES, BuiltInScenarios, MetaDriveScenarios, dense_traffic


def drive_for_plots(agents, scenarios, seeds) -> list[dict]:
    """The same episode of every mix, driven by the first agent of every method."""
    first = {}
    for a in agents:
        first.setdefault(a.method, a)
    panels = [{"drives": {}} for _ in MIX_NAMES]
    for method, agent in first.items():
        env, driver = make_driver(agent, scenarios, record=True)
        for panel, mix, seed in zip(panels, MIX_NAMES, seeds):
            out = run_episode(env, driver, seed, mix)
            panel["drives"][method] = (list(env.trace), out)
            panel["map"], panel["route"] = env.sim.get_map(), np.asarray(env.stack.route.points)
            panel["title"] = mix.replace("_", " ").capitalize()
    return panels


def default_folder(road: str | None, dense: bool, built_in: bool) -> str:
    """A folder of its own for each kind of test, so that their episodes do not end up in one table."""
    kind = Path(road).name.removesuffix(".net.xml") if road else "dense" if dense else "built_in" if built_in else ""
    return "outputs/evaluation" + (f"_{kind}" if kind else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", default="outputs/agents", help="folder of trained agents")
    ap.add_argument("--methods", nargs="*", help="only these methods")
    ap.add_argument("--episodes", type=int, default=50, help="test episodes per obstacle mix")
    ap.add_argument("--dense", action="store_true", help="the harder test: up to twice as many obstacles, on other roads")
    ap.add_argument("--first-seed", type=int, help="seed of the first test episode (default 0, or 100 with --dense)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", help="default: outputs/evaluation, or outputs/evaluation_<dense, built_in or name of the map>")
    ap.add_argument("--plot-seeds", type=int, nargs=4, default=(3, 4, 11, 22), help="episode drawn for each mix")
    ap.add_argument("--replot", action="store_true", help="no new test episodes")
    ap.add_argument("--no-trajectories", action="store_true")
    ap.add_argument("--built-in", action="store_true", help="use the built-in 2D simulator instead of MetaDrive")
    ap.add_argument("--map", help="drive MetaDrive's car on this road network (.net.xml) instead of generated roads")
    a = ap.parse_args()
    if (a.map is not None) + a.dense + a.built_in > 1:
        ap.error("--map, --dense and --built-in are different tests: give one of them")
    logging.disable(logging.INFO)
    out = Path(a.out or default_folder(a.map, a.dense, a.built_in))
    agents = [g for g in find_agents(a.agents) if not a.methods or g.method in a.methods]
    if not agents:
        raise SystemExit(f"no trained agents in {a.agents}; train one with scripts/train_agent.py")
    if a.map:
        from hpr.env.metadrive_roads import RealRoadScenarios
        scenarios = RealRoadScenarios(a.map)
    elif a.built_in:
        scenarios = BuiltInScenarios()
    else:
        scenarios = MetaDriveScenarios(dense_traffic() if a.dense else None, fresh=True)
    first = a.first_seed if a.first_seed is not None else 100 if a.dense else 0
    t0 = time.time()

    def progress(n, total, row):
        if n % 20 == 0 or n == total:
            print(f"{n}/{total} episodes, {time.time() - t0:.0f} s", flush=True)

    if a.replot:
        rows = load_rows(out / "episodes.jsonl")
    else:
        rows = evaluate(agents, scenarios, range(first, first + a.episodes), out / "episodes.jsonl", workers=a.workers,
                        progress=progress)
    known = {(g.method, g.seed) for g in agents}
    rows = [r for r in rows if (r["method"], r["train_seed"]) in known]
    if not rows:
        raise SystemExit(f"no test episodes of these agents in {out}; run without --replot first")
    convergence = {}
    for g in agents:
        steps, reward, _ = learning_curve(g.folder)
        convergence[g.method, g.seed] = convergence_step(steps, reward)
    summary = summarise(rows, convergence)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    seeds = len({g.seed for g in agents})
    episodes = len({(r["seed"], r["mix"]) for r in rows})
    text = report(summary, f"{episodes} test episodes per agent, {seeds} training seed{'s' * (seeds > 1)} per method"
                           + (" (mean ± standard deviation over the training seeds)." if seeds > 1 else "."))
    (out / "results.md").write_text(text, encoding="utf-8")
    plot_learning(agents, out / "learning.png")
    plot_metrics(summary, out / "metrics.png")
    if not a.no_trajectories:
        plot_trajectories(drive_for_plots(agents, scenarios, a.plot_seeds), out / "trajectories.png")
        scenarios.close()
    print(text)
    print(f"saved in {out}")


if __name__ == "__main__":
    main()
