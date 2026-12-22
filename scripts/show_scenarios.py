"""Draw one MetaDrive road with each obstacle mix, as the episodes start.

    python scripts/show_scenarios.py --seed 2 --out docs/images/metadrive-mixes.png

Every seed is another road. The ego's route is blue, static obstacles (broken-down
cars, barriers, cones) are dark, and moving vehicles are coloured by what they will do.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpr.env.metadrive_sim import MetaDriveConfig, MetaDriveSim  # noqa: E402
from hpr.env.render import EGO, draw_map  # noqa: E402

KINDS = {"static": ("#333333", "static"), "sudden_brake": ("#d62728", "brakes suddenly"),
         "cut_in": ("#ff7f0e", "cuts in"), "crossing": ("#9467bd", "enters from another arm"),
         "cruise": ("#2ca02c", "drives along")}


def draw_start(ax, sim) -> None:
    """The road, the ego's route and every obstacle where the episode starts."""
    route = sim.route.points
    lo, hi = route.min(axis=0) - 25.0, route.max(axis=0) + 25.0
    draw_map(ax, sim.lane_map, region=(lo[0], hi[0], lo[1], hi[1]))
    ax.plot(route[:, 0], route[:, 1], color=EGO, lw=1.6, alpha=0.7, zorder=2)
    ax.plot(*route[-1], marker="*", color=EGO, ms=13, zorder=5)
    ego = sim.get_ego_state()
    ax.plot(ego.x, ego.y, marker="o", color=EGO, ms=8, mec="black", mew=0.6, zorder=6)
    for o in sim.true_obstacles():
        colour = next(c for kind, (c, _) in KINDS.items() if o.id.startswith(kind))
        ax.plot(o.x, o.y, marker="s" if o.kind == "static" else "o", color=colour, ms=5.5, mec="black", mew=0.4,
                zorder=5)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(labelsize=7)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default="outputs/metadrive_mixes.png")
    args = ap.parse_args()
    from hpr.env.metadrive_traffic import MIXES
    sim = MetaDriveSim(MetaDriveConfig(sensor=None))
    sim.load(args.seed)
    span = np.ptp(sim.route.points, axis=0) + 50.0
    wide = span[0] >= span[1]
    rows, cols = (2, 2)
    width = 11.0
    height = width * rows / cols * float(np.clip(span[1] / span[0], 0.3, 1.4)) + 1.0
    fig, axes = plt.subplots(rows, cols, figsize=(width, height))
    for ax, mix in zip(axes.flat if wide else axes.T.flat, MIXES):
        sim.load(args.seed, mix)
        draw_start(ax, sim)
        ax.set_title(mix.replace("_", " "), fontsize=11)
    handles = [Line2D([], [], color=EGO, lw=1.6, marker="o", mec="black", label="ego and its route")]
    handles += [Line2D([], [], ls="", marker="s" if k == "static" else "o", color=c, mec="black", mew=0.4, label=text)
                for k, (c, text) in KINDS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    sim.close()
    print(f"{out} (seed {args.seed}: blocks {sim.blocks}, route {sim.route.length:.0f} m)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
