"""Give trained agents the neural refinement of the predicted paths, without training them again.

    python scripts/refine_agent.py                                # all agents of the full method
    python scripts/refine_agent.py --agents outputs/agents/hybrid/seed_0 --episodes 120

Only the safety margins are learned anew, from an empty memory, while the agent drives training
episodes; its policy stays as it is. The result is saved as ``outputs/agents/neural_paths/seed_<n>``
and tested like every other method: ``scripts/evaluate_agent.py --methods hybrid neural_paths``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from hpr.rl.evaluation import Trained, find_agents
from hpr.rl.neural_paths import refine
from hpr.rl.scenarios import MetaDriveScenarios


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", nargs="*", help="agent folders, <method>/seed_<n> (default: outputs/agents/hybrid/*)")
    ap.add_argument("--episodes", type=int, default=120, help="training episodes in which the margins are learned")
    ap.add_argument("--first-seed", type=int, default=3000)
    ap.add_argument("--out", default="outputs/agents", help="folder of trained agents")
    a = ap.parse_args()
    logging.disable(logging.INFO)
    if a.agents:
        agents = [Trained(Path(f).parent.name, int(Path(f).name.split("_")[1]), f) for f in a.agents]
    else:
        agents = [g for g in find_agents(a.out) if g.method == "hybrid"]
    scenarios = MetaDriveScenarios()

    def progress(n, total, row):
        if n % 20 == 0 or n == total:
            print(f"  {n}/{total} episodes, last one: {row['outcome']}", flush=True)

    for agent in agents:
        print(f"{agent.method}, seed {agent.seed}", flush=True)
        seeds = range(a.first_seed + 1000 * agent.seed, a.first_seed + 1000 * agent.seed + a.episodes)
        print("saved in", refine(agent, scenarios, Path(a.out) / "neural_paths" / f"seed_{agent.seed}", seeds, progress=progress))
    scenarios.close()


if __name__ == "__main__":
    main()
