"""Screening demo: run the test scenarios with obstacle screening and colour every
obstacle by its label.

    red        high-risk dynamic (goes to prediction, its recent track is drawn)
    green      low-risk dynamic (goes to reachability)
    dark grey  static (goes to reachability)
    faded      dropped: cannot reach the ego within the planning horizon

The ego is driven by the simple reference driver; screening runs every
0.2 s, as the planner will.

Examples (from the repository folder):

    python examples/screening_demo.py                         # all scenarios -> outputs/
    python examples/screening_demo.py --scenario straight_cut_in --show
    python examples/screening_demo.py --no-gif                # timelines only, fast
    python examples/screening_demo.py --horizon 3 --ttc-high 3
    python examples/screening_demo.py --traffic sample_area --seed 3 --sensor realistic
    python examples/screening_demo.py --traffic gandhipuram --level peak   # after osm_to_net.py
"""

from __future__ import annotations

import argparse
import os

import matplotlib
import numpy as np

from hpr.env import SCENARIOS, ReferenceDriver, ego_route, make_scenario
from hpr.env.generator import ScenarioConfig, random_scenario
from hpr.env.places import PLACES, TRAFFIC_LEVELS, place_scenario, traffic_config
from hpr.env.sensors import REALISTIC
from hpr.screening.evaluation import _resolve_map
from hpr.screening import (HIGH_RISK, IRRELEVANT, LOW_RISK, STATIC, ObstacleScreener,
                           ScreeningConfig)

PLAN_PERIOD = 0.2
COLOURS = {HIGH_RISK: "#d62728", LOW_RISK: "#2ca02c", STATIC: "#555555", IRRELEVANT: "#bbbbbb"}
NAMES = {HIGH_RISK: "high-risk", LOW_RISK: "low-risk", STATIC: "static", IRRELEVANT: "dropped"}
EGO = "#1f77b4"


def run(sim, config: ScreeningConfig, cruise_speed: float = 12.0):
    """Drive one scenario, screening every 0.2 s. Returns the sim and the screening results."""
    route = ego_route(sim)
    driver = ReferenceDriver(route, cruise_speed=cruise_speed, params=sim.model.params)
    screener = ObstacleScreener(config, ego_params=sim.model.params)
    results = []
    while not sim.done:
        state = sim.get_state()
        results.append(screener.update(state, route))
        sim.apply_control(*driver(state))
        for _ in range(sim.steps_per(PLAN_PERIOD)):
            sim.step()
            if sim.done:
                break
    return sim, results


def summary(name: str, results) -> str:
    """One line per obstacle: its label changes over time."""
    changes: dict[str, list] = {}
    for r in results:
        for o in r.obstacles:
            seq = changes.setdefault(o.id, [])
            if not seq or seq[-1][1] != o.label:
                seq.append((r.time, o.label, o.reason))
    times = [r.compute_time * 1000 for r in results]
    lines = [f"{name}  ({len(results)} screening calls, mean {np.mean(times):.2f} ms, "
             f"max {np.max(times):.2f} ms)"]
    for oid, seq in changes.items():
        steps = "  ->  ".join(f"{t:4.1f}s {NAMES[label]} ({reason})" for t, label, reason in seq)
        lines.append(f"   {oid:14s} {steps}")
    return "\n".join(lines)


def _result_at(results, t):
    """The latest screening result at or before time t."""
    best = results[0]
    for r in results:
        if r.time <= t + 1e-9:
            best = r
        else:
            break
    return best


def _box(ax, s, colour, alpha=1.0, z=4, dashed=False):
    from matplotlib.patches import Polygon
    from hpr.env.geometry import box_corners
    poly = Polygon(box_corners(s.x, s.y, s.yaw, s.length, s.width), closed=True, fc=colour,
                   ec="black", lw=0.6, alpha=alpha, zorder=z, ls="--" if dashed else "-")
    ax.add_patch(poly)
    return poly


def _legend(ax):
    from matplotlib.patches import Patch
    handles = [Patch(fc=EGO, ec="black", label="ego")]
    handles += [Patch(fc=COLOURS[k], ec="black", label=NAMES[k], alpha=0.4 if k == IRRELEVANT else 1)
                for k in (HIGH_RISK, LOW_RISK, STATIC, IRRELEVANT)]
    ax.legend(handles=handles, loc="upper right", fontsize=7, ncol=5)


def animate(sim, results, path: str | None = None, fps: int = 10, every: int = 2):
    from matplotlib import animation
    from matplotlib import pyplot as plt
    from hpr.env.render import draw_map

    h = sim.history[::every]
    is_road = sim.lane_map.name == "straight_road"
    x0, x1, _, _ = sim.lane_map.bounds()
    follow = not is_road and x1 - x0 > 200.0          # big map: keep the ego in view
    fig, ax = plt.subplots(figsize=(10, 4.5) if is_road else (7, 7.4))
    region = None
    if follow:      # draw only the roads the view will pass over
        ex = [f.ego.x for f in h]
        ey = [f.ego.y for f in h]
        region = (min(ex) - 90.0, max(ex) + 90.0, min(ey) - 90.0, max(ey) + 90.0)
    draw_map(ax, sim.lane_map, region=region)
    _legend(ax)
    title = ax.set_title("")
    artists: list = []
    _, _, y0, y1 = sim.lane_map.bounds()

    def frame(i):
        for a in artists:
            a.remove()
        artists.clear()
        f = h[i]
        r = _result_at(results, f.time)
        hit = any(ct <= f.time + 1e-6 for ct, _ in sim.collisions)
        artists.append(_box(ax, f.ego, "#d62728" if hit else EGO, z=5))
        for o in f.obstacles:
            so = r.get(o.id)
            label = so.label if so else LOW_RISK
            faded = label == IRRELEVANT
            artists.append(_box(ax, o, COLOURS[label], alpha=0.35 if faded else 1.0, dashed=faded))
            if label == HIGH_RISK:
                if so.history is not None and len(so.history) > 1:
                    track = so.history.as_array()
                    (ln,) = ax.plot(track[:, 1], track[:, 2], ".", color=COLOURS[HIGH_RISK],
                                    ms=3, zorder=3)
                    artists.append(ln)
                artists.append(ax.text(o.x, o.y + 2.6, so.reason, fontsize=7, ha="center",
                                       color=COLOURS[HIGH_RISK], zorder=6, clip_on=True,
                                       bbox=dict(fc="white", ec="none", alpha=0.7, pad=1)))
        if is_road:
            ax.set_xlim(f.ego.x - 30, f.ego.x + 70)
            ax.set_ylim(y0, y1)
        elif follow:
            ax.set_xlim(f.ego.x - 60, f.ego.x + 60)
            ax.set_ylim(f.ego.y - 60, f.ego.y + 60)
        n = {k: len(r.with_label(k)) for k in (HIGH_RISK, LOW_RISK, STATIC, IRRELEVANT)}
        title.set_text(f"{sim.name}   t = {f.time:4.1f} s   to prediction: {n[HIGH_RISK]}   "
                       f"to reachability: {n[LOW_RISK] + n[STATIC]}   dropped: {n[IRRELEVANT]}")
        return artists + [title]

    anim = animation.FuncAnimation(fig, frame, frames=len(h), interval=1000 / fps, blit=False)
    if path:
        anim.save(path, writer=animation.PillowWriter(fps=fps), dpi=80)
    return anim


def plot_timeline(name: str, results, path: str | None = None):
    """Label of every obstacle against time, one row per obstacle."""
    from matplotlib import pyplot as plt

    ids: list[str] = []
    for r in results:
        for o in r.obstacles:
            if o.id not in ids:
                ids.append(o.id)
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(ids) + 1.4))
    for row, oid in enumerate(ids):
        for k, r in enumerate(results):
            o = r.get(oid)
            if o is None:
                continue
            t1 = results[k + 1].time if k + 1 < len(results) else r.time + PLAN_PERIOD
            ax.barh(row, t1 - r.time, left=r.time, height=0.6, color=COLOURS[o.label], lw=0)
    ax.set_yticks(range(len(ids)))
    ax.set_yticklabels(ids)
    ax.invert_yaxis()
    ax.set_xlabel("time (s)")
    ax.set_xlim(0, results[-1].time + PLAN_PERIOD)
    ax.set_title(f"{name}: screening label of each obstacle")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COLOURS[k], label=NAMES[k])
                       for k in (HIGH_RISK, LOW_RISK, STATIC, IRRELEVANT)],
              loc="upper center", bbox_to_anchor=(0.5, -0.35 if len(ids) < 4 else -0.2),
              ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS) + ["all"], default="all")
    ap.add_argument("--traffic-side", choices=["left", "right"], default="left")
    ap.add_argument("--out", default="outputs", help="folder for .gif and .png files")
    ap.add_argument("--show", action="store_true", help="open a live animation window")
    ap.add_argument("--no-gif", action="store_true", help="skip the GIFs (faster)")
    ap.add_argument("--horizon", type=float, help="planning horizon for the reach check (s)")
    ap.add_argument("--ttc-high", type=float, help="time to collision that counts as high-risk (s)")
    ap.add_argument("--traffic", metavar="MAP", help="instead of the scripted scenarios, a random traffic "
                    "scenario on MAP (built-in name, maps/ name or .net.xml file)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random traffic scenario")
    ap.add_argument("--level", choices=sorted(TRAFFIC_LEVELS),
                    help="traffic level (default: the place's own level, or moderate)")
    ap.add_argument("--sensor", choices=["perfect", "realistic"], default="perfect",
                    help="sensor model for the random traffic scenario")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    config = ScreeningConfig()
    if args.horizon is not None:
        config.horizon = args.horizon
    if args.ttc_high is not None:
        config.ttc_high = args.ttc_high

    os.makedirs(args.out, exist_ok=True)
    if args.traffic:
        sensor = REALISTIC if args.sensor == "realistic" else None
        if args.traffic in PLACES:
            scenario = place_scenario(args.traffic, args.level, sensor=sensor, duration=40.0)
        else:
            scenario = ScenarioConfig(traffic=traffic_config(args.level or "moderate"), sensor=sensor,
                                      duration=40.0)
        sims = [random_scenario(_resolve_map(args.traffic), seed=args.seed, config=scenario)]
    else:
        names = sorted(SCENARIOS) if args.scenario == "all" else [args.scenario]
        sims = [make_scenario(n, traffic_side=args.traffic_side) for n in names]
    for sim in sims:
        name = sim.name
        sim, results = run(sim, config, 10.0 if args.traffic else 12.0)
        if args.traffic:
            n = [len(r.obstacles) for r in results]
            hr = [len(r.high_risk) for r in results]
            print(f"{name}: {len(results)} screening calls, {np.mean(n):.1f} obstacles seen and "
                  f"{np.mean(hr):.2f} high-risk per call, mean {np.mean([r.compute_time for r in results]) * 1000:.2f} ms")
        else:
            print(summary(name, results))
            png = os.path.join(args.out, f"screening_{name}_timeline.png")
            plot_timeline(name, results, png)
            print("   saved", png)
        if args.show:
            anim = animate(sim, results)  # noqa: F841 - keep a reference so it is not garbage-collected
            plt.show()
        elif not args.no_gif:
            gif = os.path.join(args.out, f"screening_{name}.gif")
            animate(sim, results, gif)
            print("   saved", gif)
        plt.close("all")
        print()


if __name__ == "__main__":
    main()
