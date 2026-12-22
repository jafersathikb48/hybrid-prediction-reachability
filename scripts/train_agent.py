"""Train the driving agent, or one of the methods it is compared with, in MetaDrive.

    python scripts/train_agent.py                                  # the full method, seed 0
    python scripts/train_agent.py --method no_shield --seed 3
    python scripts/train_agent.py --method cls_td3                 # a published method
    python scripts/train_agent.py --steps 1000000 --simulators 10

Methods with motion predictors of their own (``cls_td3``, ``conformal_mpc``) train them first, on
traffic recorded once into ``--tracks``. ``conformal_mpc`` needs nothing more.

A run that was stopped is continued by the same command. Agents are saved in
``outputs/agents/<method>/seed_<n>``; ``scripts/evaluate_agent.py`` tests them.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from hpr.rl.methods import RL_METHODS, TD3
from hpr.rl.scenarios import BuiltInScenarios, MetaDriveScenarios
from hpr.rl.training import PPOSettings, train


def main() -> None:
    d = PPOSettings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=sorted(RL_METHODS), default="hybrid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=d.total_steps, help="decisions of 0.2 s in all")
    ap.add_argument("--simulators", type=int, default=d.simulators, help="simulators run in parallel")
    ap.add_argument("--out", default="outputs/agents")
    ap.add_argument("--tracks", default="outputs/tracks.npz", help="recorded traffic; recorded first if missing")
    ap.add_argument("--built-in", action="store_true", help="use the built-in 2D simulator instead of MetaDrive")
    ap.add_argument("--restart", action="store_true", help="start again instead of continuing a stopped run")
    ap.add_argument("--max-minutes", type=float, help="stop after this long (continue with the same command)")
    a = ap.parse_args()
    logging.disable(logging.INFO)
    scenarios = BuiltInScenarios() if a.built_in else MetaDriveScenarios()
    out = Path(a.out) / a.method / f"seed_{a.seed}"
    if RL_METHODS[a.method].algorithm == TD3:
        from hpr.rl.baselines.td3 import TD3Settings
        settings = TD3Settings(total_steps=a.steps, simulators=a.simulators)
    else:
        settings = PPOSettings(total_steps=a.steps, simulators=a.simulators)
    folder = train(scenarios, out, a.method, a.seed, settings, resume=not a.restart, max_minutes=a.max_minutes,
                   tracks=a.tracks)
    print(f"saved in {folder}")


if __name__ == "__main__":
    main()
