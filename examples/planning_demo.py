"""Planning demo: the ego drives itself with the whole stack in the loop.

Every 0.2 s the scenario goes through screening, prediction, reachability
and planning; between planning steps pure pursuit and the PID speed
controller follow the plan. The animation shows

* the areas the obstacles may occupy over the next 4 s (light: later),
  coloured by kind of set as in the reachability demo;
* every candidate path, coloured by its best speed profile: green when the
  profile stays clear, amber when only a stop stays clear, red when nothing
  on that path is safe;
* the chosen trajectory in blue with a dot every second, and where its
  fail-safe branch would come to rest;
* obstacles coloured by screening label (red high-risk, orange low-risk,
  grey static), and below, the ego's speed with the speed limit and the
  planned profile.

Before each map's scenarios the ego drives a few random scenarios there so
prediction has learned its margins (or load a saved memory with --memory).

Examples (from the repository folder):

    python examples/planning_demo.py                                   # scripted scenarios -> outputs/
    python examples/planning_demo.py --scenario straight_static --show
    python examples/planning_demo.py --traffic sample_grid --seed 3
    python examples/planning_demo.py --traffic gandhipuram --seed 1 --snapshot 12 --no-gif
"""

from __future__ import annotations

import argparse
import os
import time

import matplotlib
import numpy as np

from hpr.env import SCENARIOS, make_scenario
from hpr.env.generator import ScenarioConfig, random_scenario
from hpr.env.places import PLACES, TRAFFIC_LEVELS, place_scenario, traffic_config
from hpr.env.sensors import REALISTIC
from hpr.planning import CLEAR, FAIL_SAFE, FALLBACK, HARD_BRAKE, DrivingStack, drive
from hpr.planning.evaluation import warm_up
from hpr.prediction import TrafficMemory
from hpr.prediction.evaluation import resolve_map
from hpr.reachability import CV, ENVELOPE, FREE, LANE, NEAR, PREDICTED, STATIC, STOPPED

EGO = "#1f77b4"
KIND_COLOURS = {STATIC: "#555555", STOPPED: "#555555", LANE: "#2ca02c", FREE: "#9467bd", PREDICTED: "#ff7f0e",
                ENVELOPE: "#d62728", NEAR: "#9467bd", CV: "#8c564b"}
STATUS_COLOURS = {CLEAR: "#2ca02c", FAIL_SAFE: "#e6a100", HARD_BRAKE: "#e06000", FALLBACK: "#d62728"}
LABEL_COLOURS = {"high_risk": "#d62728", "low_risk": "#ff9f4a", "static": "#777777"}


# ------------------------------------------------------------------- drawing
def capsule_path(caps: np.ndarray, n: int = 10):
    """One matplotlib path for a union of capsules."""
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
    out = []
    for occ in res.occupancies:
        colour = KIND_COLOURS.get(occ.kind, "#555555")
        fade = 0.35 if occ.rear else 1.0
        if occ.kind in (STATIC, STOPPED):
            a = _patch(ax, occ.sets[0], colour, 0.3)
            out += [a] if a is not None else []
            if occ.kind == STATIC:
                continue
        early = [s for s in occ.sets[:near] if len(s)]
        late = [s for s in occ.sets[near:] if len(s)]
        for group, base in ((late, 0.10), (early, 0.22)):
            if group:
                a = _patch(ax, np.vstack(group), colour, base * fade)
                out += [a] if a is not None else []
    return out


def draw_plan(ax, plan) -> list:
    out = []
    for j, xy, status, kind in plan.candidates:
        path = plan.paths[j]
        n = max(2, int(np.searchsorted(path.sigma, min(path.sigma[-1], max(plan.sigma[-1], 25.0)))))
        (ln,) = ax.plot(xy[:n, 0], xy[:n, 1], color=STATUS_COLOURS.get(status, "#999999"), lw=0.9, alpha=0.8,
                        zorder=6, ls="-" if status in (CLEAR, FAIL_SAFE) else (0, (2, 1.5)))
        out.append(ln)
    poses = plan.poses(plan.t)
    colour = STATUS_COLOURS.get(plan.status, EGO)
    (ln,) = ax.plot(poses[:, 0], poses[:, 1], color=EGO, lw=2.6, zorder=8, solid_capstyle="round")
    sec = poses[:: int(round(1.0 / (plan.t[1] - plan.t[0])))]
    (dots,) = ax.plot(sec[:, 0], sec[:, 1], "o", color="white", mec=EGO, ms=4, mew=1.4, zorder=9)
    rest_xy, _ = plan.path.at([plan.branch_sigma[-1]])
    (stop,) = ax.plot(rest_xy[:, 0], rest_xy[:, 1], marker="|", color=colour, ms=12, mew=2.5, zorder=9)
    out += [ln, dots, stop]
    return out


def _legend(ax):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(fc=KIND_COLOURS[k], alpha=0.45, label=lab) for k, lab in
               ((LANE, "worst case along lanes"), (PREDICTED, "per-destination set"), (ENVELOPE, "speed failure"),
                (NEAR, "near future / off map"), (STATIC, "static"))]
    handles += [Line2D([], [], color=STATUS_COLOURS[CLEAR], lw=1.4, label="path: clear"),
                Line2D([], [], color=STATUS_COLOURS[FAIL_SAFE], lw=1.4, label="path: only a stop is clear"),
                Line2D([], [], color=STATUS_COLOURS[FALLBACK], lw=1.4, ls=(0, (2, 1.5)), label="path: not safe"),
                Line2D([], [], color=EGO, lw=2.6, marker="o", mfc="white", ms=4, label="chosen, dot every 1 s")]
    ax.axis("off")
    ax.legend(handles=handles, loc="center", fontsize=7, ncol=5, frameon=False, handlelength=1.6,
              columnspacing=1.1)


class Scene:
    def __init__(self, sim, episode, view: float | None = None):
        from matplotlib import pyplot as plt
        from hpr.env.render import draw_map
        self.sim, self.ep, self.view = sim, episode, view
        self.items = episode.plans
        self.is_road = sim.lane_map.name == "straight_road"
        x0, x1, y0, y1 = sim.lane_map.bounds()
        self.bounds = (x0, x1, y0, y1)
        self.follow = not self.is_road and max(x1 - x0, y1 - y0) > 200.0
        # map, a row of its own for the legend (so it never hides an axis label), then the speed panel
        if self.is_road:
            size, ratios = (11, 5.9), [1.7, 0.3, 1]
        else:
            size, ratios = (7.2, 9.4), [3, 0.15, 1]
        self.fig, (self.ax, key, self.sp) = plt.subplots(3, 1, figsize=size, gridspec_kw={"height_ratios": ratios})
        region = None
        if self.follow:
            ex = [f.ego.x for f in sim.history]
            ey = [f.ego.y for f in sim.history]
            region = (min(ex) - 90.0, max(ex) + 90.0, min(ey) - 90.0, max(ey) + 90.0)
        draw_map(self.ax, sim.lane_map, region=region)
        self.ax.set_aspect("equal")
        _legend(key)
        self.title = self.ax.set_title("", fontsize=8.5, loc="left")
        t = np.array([f.time for f in sim.history])
        v = np.array([f.ego.v for f in sim.history]) * 3.6
        self.sp.plot(t, v, color="#cccccc", lw=1.0)
        self.limit_t = np.array([s.time for s in episode.steps])
        (self.v_line,) = self.sp.plot([], [], color=EGO, lw=1.6, label="ego speed")
        (self.plan_line,) = self.sp.plot([], [], color=EGO, lw=1.2, ls="--", label="planned (4 s)")
        self.cursor = self.sp.axvline(0.0, color="#999999", lw=0.8)
        self.sp.set_xlim(0.0, max(t[-1], 1.0))
        self.sp.set_ylim(0.0, max(10.0, v.max() * 1.15 + 5.0))
        self.sp.set_xlabel("time (s)")
        self.sp.set_ylabel("km/h")
        self.sp.legend(loc="upper right", fontsize=7, frameon=False)
        self.fig.tight_layout(h_pad=0.3)
        self._t, self._v = t, v
        self.artists: list = []

    def _item(self, time_now):
        best = self.items[0]
        for item in self.items:
            if item[0].time <= time_now + 1e-9:
                best = item
            else:
                break
        return best

    def draw(self, f):
        for a in self.artists:
            a.remove()
        self.artists.clear()
        plan, res, screened, _ = self._item(f.time)
        ax = self.ax
        self.artists += draw_sets(ax, res)
        self.artists += draw_plan(ax, plan)
        hit = any(ct <= f.time + 1e-6 for ct, _ in self.sim.collisions)
        self.artists.append(_box(ax, f.ego, "#d62728" if hit else EGO, z=10))
        labels = screened.labels if screened is not None else {}
        for o in f.obstacles:
            colour = LABEL_COLOURS.get(labels.get(o.id), "#dddddd")
            self.artists.append(_box(ax, o, colour, alpha=0.95 if o.id in labels else 0.6, z=7))
        x0, x1, y0, y1 = self.bounds
        if self.is_road:
            ax.set_xlim(f.ego.x - 25, f.ego.x + 85)
            ax.set_ylim(y0, y1)
        elif self.follow or self.view:
            r = self.view or 50.0
            cx, cy = (f.ego.x, f.ego.y) if self.follow else (0.5 * (x0 + x1), 0.5 * (y0 + y1))
            ax.set_xlim(cx - r, cx + r)
            ax.set_ylim(cy - r, cy + r)
        else:
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
        reason = plan.reason if len(plan.reason) < 95 else plan.reason[:92] + "..."
        self.title.set_text(f"{self.sim.name}   t = {f.time:4.1f} s   {f.ego.v * 3.6:4.1f} km/h   "
                            f"[{plan.status}]\n{reason}")
        k = self._t <= f.time + 1e-9
        self.v_line.set_data(self._t[k], self._v[k])
        self.plan_line.set_data(plan.time + plan.t, plan.v * 3.6)
        self.cursor.set_xdata([f.time, f.time])
        return self.artists + [self.title, self.v_line, self.plan_line, self.cursor]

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


def report(ep) -> str:
    plan_ms = np.array([s.planning_ms for s in ep.steps])
    total = np.array([s.screening_ms + s.prediction_ms + s.reachability_ms + s.planning_ms for s in ep.steps])
    shares = ", ".join(f"{st} {ep.share(st):.0%}" for st in (CLEAR, FAIL_SAFE, HARD_BRAKE, FALLBACK) if ep.share(st))
    v = np.array([s.v for s in ep.steps])
    lines = [f"{ep.name:24s} {ep.outcome:9s} {ep.time:5.1f} s  route {ep.completion:4.0%}"
             f"  mean {v.mean() * 3.6:4.1f} km/h  collisions {len(ep.collisions)}",
             f"   plans: {shares}",
             f"   planning {plan_ms.mean():.0f} ms (max {plan_ms.max():.0f}), whole stack {total.mean():.0f} ms "
             f"(max {total.max():.0f})"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS) + ["all"], default="all")
    ap.add_argument("--traffic", metavar="MAP", help="a random traffic scenario on MAP instead (built-in name, "
                    "maps/ name or .net.xml file)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random traffic scenario")
    ap.add_argument("--level", choices=sorted(TRAFFIC_LEVELS), help="traffic level (default: the place's own)")
    ap.add_argument("--sensor", choices=["perfect", "realistic"], default="realistic")
    ap.add_argument("--duration", type=float, default=60.0, help="time limit of the random traffic scenario (s)")
    ap.add_argument("--warmup", type=int, default=3, help="random scenarios driven first so margins are learned")
    ap.add_argument("--memory", help="load a prediction memory saved earlier instead of warming up (.npz)")
    ap.add_argument("--view", type=float, help="half-width of the view (m)")
    ap.add_argument("--snapshot", type=float, action="append", default=[], help="save a still at this time (s)")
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
        stack = DrivingStack.for_sim(sim, memory=memory)
        ep = drive(sim, stack, keep_plans=True)
        stack.predictor.reset()
        print(report(ep))
        scene = Scene(sim, ep, view=args.view)
        for t in args.snapshot:
            still = os.path.join(args.out, f"planning_{sim.name}_{t:.1f}s.png")
            scene.save_still(t, still)
            print("   saved", still)
        if args.show:
            scene.anim = scene.animate()
            plt.show()
        elif not args.no_gif:
            gif = os.path.join(args.out, f"planning_{sim.name}.gif")
            scene.animate(gif)
            print("   saved", gif)
        plt.close("all")
        print()


if __name__ == "__main__":
    main()
