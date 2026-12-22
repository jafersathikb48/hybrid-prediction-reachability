"""Environment demo: run a scenario with the simple reference driver and save an animation.

Examples (from the repository folder):

    python examples/environment_demo.py                          # all scenarios -> outputs/
    python examples/environment_demo.py --scenario straight_cut_in --show
    python examples/environment_demo.py --scenario intersection_turns --traffic-side right
    python examples/environment_demo.py --map-only               # just draw the two maps
"""

from __future__ import annotations

import argparse
import os
import time

import matplotlib

from hpr.env import SCENARIOS, ReferenceDriver, ego_route, make_scenario
from hpr.env.geometry import box_corners, box_distance

PLAN_PERIOD = 0.2   # the planner replans every 0.2 s, as in the design


def run(name: str, traffic_side: str = "left"):
    sim = make_scenario(name, traffic_side=traffic_side)
    driver = ReferenceDriver(ego_route(sim), cruise_speed=12.0, params=sim.model.params)
    steps = sim.steps_per(PLAN_PERIOD)
    t0 = time.perf_counter()
    while not sim.done:
        sim.apply_control(*driver(sim.get_state()))
        for _ in range(steps):
            r = sim.step()
            if sim.done:
                break
    wall = time.perf_counter() - t0
    r = sim.last_result
    outcome = ("COLLISION with " + ", ".join(r.collided_with) if r.collision
               else "goal reached" if r.goal_reached else "time limit reached")
    print(f"{name:24s} sim time {r.time:5.1f} s | {outcome:28s} | "
          f"min gap {min_gap(sim):5.2f} m | ran in {wall:.2f} s")
    return sim


def min_gap(sim) -> float:
    """Smallest distance between the ego body and any obstacle body over the run (m)."""
    best = float("inf")
    for f in sim.history:
        ego = box_corners(f.ego.x, f.ego.y, f.ego.yaw, f.ego.length, f.ego.width)
        for o in f.obstacles:
            best = min(best, box_distance(ego, box_corners(o.x, o.y, o.yaw, o.length, o.width)))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS) + ["all"], default="all")
    ap.add_argument("--traffic-side", choices=["left", "right"], default="left")
    ap.add_argument("--out", default="outputs", help="folder for .gif and .png files")
    ap.add_argument("--show", action="store_true", help="open a live animation window")
    ap.add_argument("--no-gif", action="store_true", help="skip the GIF (faster)")
    ap.add_argument("--map-only", action="store_true", help="only draw the maps with destinations")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from hpr.env import four_way_intersection, straight_road
    from hpr.env.render import animate, draw_map, plot_snapshot

    os.makedirs(args.out, exist_ok=True)

    if args.map_only:
        for m, lane in ((four_way_intersection(traffic_side=args.traffic_side), "S_in_0"),
                        (straight_road(traffic_side=args.traffic_side), "E_1")):
            fig, ax = plt.subplots(figsize=(8, 8) if "inter" in m.name else (12, 4))
            draw_map(ax, m, show_ids=True, destinations_from=lane)
            ax.set_title(f"{m.name} ({args.traffic_side}-hand traffic), destinations from {lane}")
            fig.tight_layout()
            out = os.path.join(args.out, f"map_{m.name}.png")
            fig.savefig(out, dpi=120)
            print("saved", out)
        if args.show:
            plt.show()
        return

    names = sorted(SCENARIOS) if args.scenario == "all" else [args.scenario]
    for name in names:
        sim = run(name, args.traffic_side)
        png = os.path.join(args.out, f"{name}.png")
        plot_snapshot(sim, png, show_destinations=True)
        print("   saved", png)
        if args.show:
            anim = animate(sim)  # noqa: F841 - keep a reference so it is not garbage-collected  # noqa: F841
            plt.show()
        elif not args.no_gif:
            gif = os.path.join(args.out, f"{name}.gif")
            animate(sim, gif, every=2, fps=10)
            print("   saved", gif)
        plt.close("all")


if __name__ == "__main__":
    main()
