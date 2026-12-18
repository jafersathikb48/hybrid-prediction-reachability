"""Reachability demo: the areas the ego must avoid, and which ways forward stay safe.

Every 0.2 s the scenario goes through screening, prediction and
reachability. The animation shows, for the chosen policy:

* the area every obstacle may occupy over the next 4 s, coloured by kind of
  set (darker for the first second, lighter up to 4 s): grey for static
  boxes, green for worst-case sets along lanes, orange for the destination
  sets of high-risk vehicles, red after a speed failure, purple for the
  first moments of a high-risk vehicle and for worst cases off the lane map;
* the ego's own reachable area (light blue);
* five ways for the ego to continue along its route (speeding up, keeping
  its speed, braking at three strengths), green when they stay clear of
  every set and red from the point where they would enter one.

``--compare`` draws one moment with the worst-case, constant-velocity and
hybrid policies side by side.

Examples (from the repository folder):

    python examples/reachability_demo.py                          # scripted scenarios -> outputs/
    python examples/reachability_demo.py --scenario straight_cut_in --show
    python examples/reachability_demo.py --scenario intersection_turns --compare 4.0
    python examples/reachability_demo.py --traffic sample_grid --seed 3
    python examples/reachability_demo.py --traffic gandhipuram --seed 1 --no-gif --snapshot 12
"""

from __future__ import annotations

import argparse
import os
import time

import matplotlib
import numpy as np

from hpr.env import SCENARIOS, ReferenceDriver, ego_route, make_scenario
from hpr.env.generator import ScenarioConfig, random_scenario
from hpr.env.places import PLACES, TRAFFIC_LEVELS, place_scenario, traffic_config
from hpr.env.sensors import REALISTIC
from hpr.prediction import Predictor, TrafficMemory
from hpr.prediction.evaluation import resolve_map
from hpr.reachability import (CV, ENVELOPE, FREE, LANE, NEAR, POLICIES, PREDICTED, STATIC, STOPPED, Reachability,
                              ReachabilityConfig)
from hpr.reachability.evaluation import CANDIDATE_ACCELS, route_candidates
from hpr.screening import ObstacleScreener

PLAN_PERIOD = 0.2
EGO = "#1f77b4"
KIND_COLOURS = {STATIC: "#555555", STOPPED: "#555555", LANE: "#2ca02c", FREE: "#9467bd", PREDICTED: "#ff7f0e",
                ENVELOPE: "#d62728", NEAR: "#9467bd", CV: "#8c564b"}
KIND_LABELS = {STATIC: "static box", LANE: "worst case along lanes", PREDICTED: "per-destination set",
               ENVELOPE: "speed-failure envelope", NEAR: "near future / off-map worst case", CV: "constant velocity"}
COMPARE = ("worst_case", "constant_velocity", "hybrid")


# ------------------------------------------------------------------- running
def warm_up(map_name: str, runs: int, memory: TrafficMemory, seed0: int = 1000) -> None:
    """Drive ``runs`` random scenarios on the map so prediction learns its margins from traffic."""
    cfg = ScenarioConfig(sensor=REALISTIC, duration=60.0)
    for k in range(runs):
        sim = random_scenario(resolve_map(map_name), seed=seed0 + k, config=cfg)
        driver = ReferenceDriver(ego_route(sim), 10.0, params=sim.model.params)
        pred = Predictor(sim.get_map(), memory=memory)
        while not sim.done:
            state = sim.get_state()
            pred.update(state)
            sim.apply_control(*driver(state))
            for _ in range(sim.steps_per(PLAN_PERIOD)):
                if sim.step().done:
                    break
        pred.reset()


def run(sim, memory: TrafficMemory, policies: tuple, cruise_speed: float = 10.0):
    """Drive one scenario with screening, prediction and reachability every 0.2 s."""
    route = ego_route(sim)
    driver = ReferenceDriver(route, cruise_speed=cruise_speed, params=sim.model.params)
    screener = ObstacleScreener(ego_params=sim.model.params)
    predictor = Predictor(sim.get_map(), memory=memory)
    builders = {p: Reachability(sim.get_map(), ReachabilityConfig(policy=POLICIES[p]), sim.model.params)
                for p in policies}
    out = []
    s_route = None
    while not sim.done:
        state = sim.get_state()
        screened = screener.update(state, route)
        pred = predictor.update(state, screened)
        results = {p: b.update(state, screened, pred) for p, b in builders.items()}
        first = next(iter(results.values()))
        cands, s_route = route_candidates(route, state.ego.x, state.ego.y, state.ego.v, first.times,
                                          s_hint=s_route)
        checks = {p: r.check(cands) for p, r in results.items()}
        out.append((state.time, screened, pred, results, cands, checks))
        sim.apply_control(*driver(state))
        for _ in range(sim.steps_per(PLAN_PERIOD)):
            if sim.step().done:
                break
    predictor.reset()
    return sim, out


def summary(name: str, out, policy: str) -> str:
    safe = [chk[policy].safe for *_, chk in out]
    build = [res[policy].compute_time * 1000 for _, _, _, res, _, _ in out]
    check = np.mean([np.mean(s) for s in safe])
    kinds: dict[str, int] = {}
    for _, _, _, res, _, _ in out:
        for o in res[policy].occupancies:
            kinds[o.kind] = kinds.get(o.kind, 0) + 1
    n = len(out)
    lines = [f"{name}  ({n} steps, policy {policy}: build mean {np.mean(build):.1f} ms, max {np.max(build):.1f} ms)"]
    lines.append("   sets per step: " + ", ".join(f"{KIND_LABELS.get(k, k)} {v / n:.1f}" for k, v in
                                               sorted(kinds.items(), key=lambda kv: -kv[1])))
    per = np.mean(np.array(safe), axis=0)
    lines.append(f"   candidates judged safe: {check:.0%} overall; " + ", ".join(
        f"{a:+g} m/s² {p:.0%}" for a, p in zip(CANDIDATE_ACCELS, per)))
    return "\n".join(lines)


# ------------------------------------------------------------------- drawing
def capsule_path(caps: np.ndarray, n: int = 10):
    """One matplotlib path for a union of capsules (all rings the same way round, so the
    union is filled once and overlaps are not darker)."""
    from matplotlib.path import Path as MplPath
    if not len(caps):
        return None
    ang = np.arctan2(caps[:, 3] - caps[:, 1], caps[:, 2] - caps[:, 0])
    u = np.linspace(0.0, np.pi, n)
    a1 = ang[:, None] + np.pi / 2 + u[None, :]
    a2 = ang[:, None] - np.pi / 2 + u[None, :]
    r = caps[:, 4:5]
    ring = np.concatenate([np.stack([caps[:, 0:1] + r * np.cos(a1), caps[:, 1:2] + r * np.sin(a1)], axis=2),
                           np.stack([caps[:, 2:3] + r * np.cos(a2), caps[:, 3:4] + r * np.sin(a2)], axis=2)], axis=1)
    m = ring.shape[1]
    verts = np.concatenate([ring, ring[:, :1]], axis=1).reshape(-1, 2)
    codes = np.tile(np.array([MplPath.MOVETO] + [MplPath.LINETO] * (m - 1) + [MplPath.CLOSEPOLY]), len(caps))
    return MplPath(verts, codes)


def _patch(ax, caps, colour, alpha, z=2):
    from matplotlib.patches import PathPatch
    path = capsule_path(caps)
    if path is None:
        return None
    patch = PathPatch(path, fc=colour, ec="none", alpha=alpha, zorder=z)
    ax.add_patch(patch)
    return patch


def _box(ax, s, colour, alpha=1.0, z=5, edge="black", lw=0.6):
    from matplotlib.patches import Polygon
    from hpr.env.geometry import box_corners
    poly = Polygon(box_corners(s.x, s.y, s.yaw, s.length, s.width), closed=True, fc=colour, ec=edge, lw=lw,
                   alpha=alpha, zorder=z)
    ax.add_patch(poly)
    return poly


def draw_sets(ax, res, near: int = 5) -> list:
    """Every obstacle's set: the union over the first ``near`` intervals darker, the rest lighter."""
    artists = []
    a = _patch(ax, np.vstack([c for c in res.ego_reach if len(c)] or [np.zeros((0, 5))]), EGO, 0.07, z=1)
    if a is not None:
        artists.append(a)
    for occ in res.occupancies:
        colour = KIND_COLOURS.get(occ.kind, "#555555")
        if occ.kind in (STATIC, STOPPED):
            a = _patch(ax, occ.sets[0], colour, 0.35)
            artists += [a] if a is not None else []
            if occ.kind == STATIC:
                continue
        early = [s for s in occ.sets[:near] if len(s)]
        late = [s for s in occ.sets[near:] if len(s)]
        alpha = 0.12 if occ.rear else 1.0
        for group, base in ((late, 0.16), (early, 0.30)):
            if group:
                a = _patch(ax, np.vstack(group), colour, base * alpha)
                if a is not None:
                    artists.append(a)
        if NEAR in occ.kinds:
            near_caps = [s for s in occ.sets[:3] if len(s)]
            if near_caps:
                a = _patch(ax, np.vstack(near_caps), KIND_COLOURS[NEAR], 0.25)
                artists += [a] if a is not None else []
    return artists


def draw_candidates(ax, cands, chk) -> list:
    artists = []
    for c in range(len(cands)):
        xy = cands[c, :, :2]
        k = int(chk.first_conflict[c])
        if k < 0:
            (ln,) = ax.plot(xy[:, 0], xy[:, 1], color="#2ca02c", lw=1.4, zorder=6, solid_capstyle="round")
            artists.append(ln)
        else:
            (a,) = ax.plot(xy[:k + 1, 0], xy[:k + 1, 1], color="#2ca02c", lw=1.4, zorder=6)
            (b,) = ax.plot(xy[k:, 0], xy[k:, 1], color="#d62728", lw=1.4, zorder=6, ls=(0, (2, 1.5)))
            (x,) = ax.plot(xy[k, 0], xy[k, 1], marker="x", color="#d62728", ms=6, mew=1.6, zorder=7)
            artists += [a, b, x]
    return artists


def _legend(ax, below: float):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(fc=EGO, alpha=0.25, label="ego reachable area")]
    handles += [Patch(fc=KIND_COLOURS[k], alpha=0.45, label=KIND_LABELS[k])
                for k in (STATIC, LANE, PREDICTED, ENVELOPE, NEAR, CV)]
    handles += [Line2D([], [], color="#2ca02c", lw=1.6, label="ego option: clear"),
                Line2D([], [], color="#d62728", lw=1.6, ls=(0, (2, 1.5)), label="ego option: enters a set")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, below), fontsize=7, ncol=5, frameon=False,
              handlelength=1.6, columnspacing=1.2)


def _at(out, t):
    best = out[0]
    for item in out:
        if item[0] <= t + 1e-9:
            best = item
        else:
            break
    return best


class Scene:
    """One figure that can draw any moment of a run, for one or several policies side by side."""

    def __init__(self, sim, out, policies: tuple, view: float | None = None):
        from matplotlib import pyplot as plt
        from hpr.env.render import draw_map
        self.sim, self.out, self.policies, self.view = sim, out, policies, view
        self.is_road = sim.lane_map.name == "straight_road"
        x0, x1, y0, y1 = sim.lane_map.bounds()
        self.bounds = (x0, x1, y0, y1)
        self.follow = not self.is_road and max(x1 - x0, y1 - y0) > 200.0
        n = len(policies)
        if self.is_road:
            size = (11, 2.6 * n + 1.2)
            self.fig, axes = plt.subplots(n, 1, figsize=size, squeeze=False)
        else:
            size = (6.6 * n, 7.4)
            self.fig, axes = plt.subplots(1, n, figsize=size, squeeze=False)
        self.axes = list(axes.ravel())
        region = None
        if self.follow:
            ex = [f.ego.x for f in sim.history]
            ey = [f.ego.y for f in sim.history]
            region = (min(ex) - 90.0, max(ex) + 90.0, min(ey) - 90.0, max(ey) + 90.0)
        for ax in self.axes:
            draw_map(ax, sim.lane_map, region=region)
            ax.set_aspect("equal")
        _legend(self.axes[-1], -0.35 if self.is_road else -0.08)
        self.titles = [ax.set_title("", fontsize=8.5) for ax in self.axes]
        self.artists: list = []

    def draw(self, f):
        for a in self.artists:
            a.remove()
        self.artists.clear()
        _, screened, pred, results, cands, checks = _at(self.out, f.time)
        hit = any(ct <= f.time + 1e-6 for ct, _ in self.sim.collisions)
        for ax, title, pol in zip(self.axes, self.titles, self.policies):
            res = results[pol]
            self.artists += draw_sets(ax, res)
            self.artists += draw_candidates(ax, cands, checks[pol])
            self.artists.append(_box(ax, f.ego, "#d62728" if hit else EGO, z=8))
            kinds = {o.id: o.kind for o in res.occupancies}
            for o in f.obstacles:
                k = kinds.get(o.id)
                colour = "#cccccc" if k is None else KIND_COLOURS.get(k, "#cccccc")
                self.artists.append(_box(ax, o, colour, alpha=0.95 if k else 0.5, z=7))
            x0, x1, y0, y1 = self.bounds
            if self.is_road:
                ax.set_xlim(f.ego.x - 25, f.ego.x + 95)
                ax.set_ylim(y0, y1)
            elif self.follow:
                r = self.view or 55.0
                ax.set_xlim(f.ego.x - r, f.ego.x + r)
                ax.set_ylim(f.ego.y - r, f.ego.y + r)
            elif self.view:
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                ax.set_xlim(cx - self.view, cx + self.view)
                ax.set_ylim(cy - self.view, cy + self.view)
            else:
                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)
            n_safe = int(checks[pol].safe.sum())
            title.set_text(f"{self.sim.name}  {pol.replace('_', ' ')}   t = {f.time:4.1f} s   "
                           f"options clear: {n_safe}/{len(cands)}   sets {res.compute_time * 1000:.0f} ms")
        return self.artists + self.titles

    def save_still(self, t: float, path: str):
        frame = min(self.sim.history, key=lambda f: abs(f.time - t))
        self.draw(frame)
        self.fig.savefig(path, dpi=150, bbox_inches="tight")

    def animate(self, path: str | None = None, fps: int = 10, every: int = 2):
        from matplotlib import animation
        h = self.sim.history[::every]
        anim = animation.FuncAnimation(self.fig, lambda i: self.draw(h[i]), frames=len(h), interval=1000 / fps,
                                       blit=False)
        if path:
            anim.save(path, writer=animation.PillowWriter(fps=fps), dpi=80)
        return anim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS) + ["all"], default="all")
    ap.add_argument("--traffic", metavar="MAP", help="a random traffic scenario on MAP instead (built-in name, "
                    "maps/ name or .net.xml file)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random traffic scenario")
    ap.add_argument("--level", choices=sorted(TRAFFIC_LEVELS), help="traffic level (default: the place's own)")
    ap.add_argument("--sensor", choices=["perfect", "realistic"], default="realistic")
    ap.add_argument("--duration", type=float, default=40.0, help="seconds of random traffic")
    ap.add_argument("--policy", choices=sorted(POLICIES), default="hybrid", help="policy for the animation")
    ap.add_argument("--warmup", type=int, default=3, help="random scenarios driven first so margins are learned")
    ap.add_argument("--memory", help="load a prediction memory saved earlier instead of warming up (.npz)")
    ap.add_argument("--view", type=float, help="half-width of the view (m)")
    ap.add_argument("--compare", type=float, action="append", default=[],
                    help="save a still at this time (s) with the worst-case, constant-velocity and hybrid "
                         "policies side by side; can be repeated")
    ap.add_argument("--snapshot", type=float, action="append", default=[],
                    help="save a still of the chosen policy at this time (s); can be repeated")
    ap.add_argument("--out", default="outputs", help="folder for .gif and .png files")
    ap.add_argument("--show", action="store_true", help="open a live animation window")
    ap.add_argument("--no-gif", action="store_true", help="skip the GIFs (faster)")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    sensor = REALISTIC if args.sensor == "realistic" else None
    if args.traffic:
        if args.traffic in PLACES:
            scenario = place_scenario(args.traffic, args.level, sensor=sensor, duration=args.duration)
        else:
            scenario = ScenarioConfig(traffic=traffic_config(args.level or "moderate"), sensor=sensor,
                                      duration=args.duration)
        jobs = [(args.traffic, lambda: random_scenario(resolve_map(args.traffic), seed=args.seed, config=scenario))]
    else:
        names = sorted(SCENARIOS) if args.scenario == "all" else [args.scenario]
        jobs = [(n, lambda n=n: make_scenario(n)) for n in names]

    policies = tuple(dict.fromkeys((args.policy,) + (COMPARE if args.compare else ())))
    memories: dict[str, TrafficMemory] = {}
    for _, make in jobs:
        sim = make()
        key = args.traffic or sim.lane_map.name
        memory = memories.get(key)
        if memory is None:
            if args.memory:
                memory = TrafficMemory.load(args.memory)
            else:
                memory = TrafficMemory()
                t0 = time.perf_counter()
                warm_up(key, args.warmup, memory)
                if args.warmup:
                    print(f"memory: learned from {memory.checked:,} checked predictions on {key} "
                          f"in {time.perf_counter() - t0:.0f} s")
            memories[key] = memory
        name = sim.name
        sim, out = run(sim, memory, policies, 10.0 if args.traffic else 12.0)
        print(summary(name, out, args.policy))
        for t in args.compare:
            scene = Scene(sim, out, COMPARE, view=args.view)
            still = os.path.join(args.out, f"reachability_{name}_compare_{t:.1f}s.png")
            scene.save_still(t, still)
            plt.close(scene.fig)
            print("   saved", still)
        scene = Scene(sim, out, (args.policy,), view=args.view)
        for t in args.snapshot:
            still = os.path.join(args.out, f"reachability_{name}_{t:.1f}s.png")
            scene.save_still(t, still)
            print("   saved", still)
        if args.show:
            scene.anim = scene.animate()      # keep a reference so it is not garbage-collected
            plt.show()
        elif not args.no_gif:
            gif = os.path.join(args.out, f"reachability_{name}.gif")
            scene.animate(gif)
            print("   saved", gif)
        plt.close("all")
        print()


if __name__ == "__main__":
    main()
