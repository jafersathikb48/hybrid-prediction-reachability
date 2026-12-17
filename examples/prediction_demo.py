"""Prediction demo: screening, then prediction for every high-risk vehicle.

For each high-risk vehicle the animation shows the destinations in its
destination set: the predicted trajectory to each (thicker = more likely,
coloured by move type) inside its learned safety margin, and a label with
the most likely destinations and any prediction failure with its response.
Vehicles whose prediction is not trusted (behaviour or tracking failure)
are outlined in red: they go to worst-case reachability instead.

Before the scenario the ego drives a few random scenarios on the same map,
so its error memory has learned margins from passing traffic (``--warmup``),
or it loads a memory saved earlier (``--memory``).

Examples (from the repository folder):

    python examples/prediction_demo.py                         # scripted scenarios -> outputs/
    python examples/prediction_demo.py --scenario intersection_turns --show
    python examples/prediction_demo.py --traffic sample_grid --seed 3
    python examples/prediction_demo.py --traffic gandhipuram --seed 1      # after osm_to_net.py
    python examples/prediction_demo.py --traffic sample_area --neural models/neural_predictor.npz
    python examples/prediction_demo.py --scenario straight_sudden_brake --snapshot 6.4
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
from hpr.env.render import MOVE_COLOURS
from hpr.env.sensors import REALISTIC
from hpr.prediction import BEHAVIOUR, INTENT, SPEED, TRACKING, PredictionConfig, Predictor, TrafficMemory
from hpr.prediction.evaluation import resolve_map
from hpr.screening import IRRELEVANT, ObstacleScreener

PLAN_PERIOD = 0.2
EGO = "#1f77b4"
OTHER = "#c7c7c7"
STATIC = "#555555"
PREDICTED = "#ff7f0e"
FAILURE_COLOURS = {INTENT: "#9467bd", SPEED: "#d62728", BEHAVIOUR: "#d62728", TRACKING: "#7f7f7f"}
RESPONSES = {INTENT: "destination set widened", SPEED: "along-path envelope",
             BEHAVIOUR: "worst-case reachability", TRACKING: "worst-case reachability"}


# ------------------------------------------------------------------- running
def warm_up(map_name: str, runs: int, memory: TrafficMemory, seed0: int = 1000) -> None:
    """Drive ``runs`` random scenarios on the map so the memory learns from passing traffic."""
    if runs <= 0:
        return
    cfg = ScenarioConfig(sensor=REALISTIC, duration=60.0)
    lm = None
    for k in range(runs):
        sim = random_scenario(resolve_map(map_name), seed=seed0 + k, config=cfg)
        lm = lm or sim.get_map()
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


def run(sim, memory: TrafficMemory, model=None, cruise_speed: float = 10.0):
    """Drive one scenario with screening and prediction every 0.2 s."""
    route = ego_route(sim)
    driver = ReferenceDriver(route, cruise_speed=cruise_speed, params=sim.model.params)
    screener = ObstacleScreener(ego_params=sim.model.params)
    predictor = Predictor(sim.get_map(), PredictionConfig(), memory=memory, model=model)
    out = []
    while not sim.done:
        state = sim.get_state()
        screened = screener.update(state, route)
        out.append((screened, predictor.update(state, screened)))
        sim.apply_control(*driver(state))
        for _ in range(sim.steps_per(PLAN_PERIOD)):
            if sim.step().done:
                break
    predictor.reset()
    return sim, out


def summary(name: str, out) -> str:
    """Per high-risk vehicle: how its most likely destination and failure state changed."""
    changes: dict[str, list] = {}
    for screened, pred in out:
        for p in pred.for_planning:
            top = p.top
            what = f"{top.move.replace('_', ' ')} {top.probability:.0%}" if top else "none"
            if p.failure and p.failure_reason != "new track":
                what += f" [{p.failure}: {p.failure_reason}]"
            seq = changes.setdefault(p.id, [])
            if not seq or seq[-1][1] != what:
                seq.append((pred.time, what))
    ms = [pred.compute_time * 1000 for _, pred in out]
    lines = [f"{name}  ({len(out)} steps, prediction mean {np.mean(ms):.1f} ms, max {np.max(ms):.1f} ms)"]
    for vid, seq in changes.items():
        lines.append(f"   {vid:12s} " + "  ->  ".join(f"{t:4.1f}s {w}" for t, w in seq[:8])
                     + ("  ..." if len(seq) > 8 else ""))
    return "\n".join(lines)


# ------------------------------------------------------------------- drawing
def _at(out, t):
    best = out[0]
    for item in out:
        if item[1].time <= t + 1e-9:
            best = item
        else:
            break
    return best


def _box(ax, s, colour, alpha=1.0, z=4, edge="black", lw=0.6, ls="-"):
    from matplotlib.patches import Polygon
    from hpr.env.geometry import box_corners
    poly = Polygon(box_corners(s.x, s.y, s.yaw, s.length, s.width), closed=True, fc=colour, ec=edge,
                   lw=lw, alpha=alpha, zorder=z, ls=ls)
    ax.add_patch(poly)
    return poly


def _tube(mode, upto: int | None = None, sub: int = 4, sides: int = 28):
    """The margin around a predicted trajectory: every point within ``margin[k]`` of the
    predicted position at step ``k`` (up to step ``upto``), drawn as the union of discs
    along the trajectory (one path, so overlaps are not darker)."""
    from matplotlib.path import Path as MplPath
    k = np.arange(len(mode.xy) if upto is None else upto + 1)
    fine = np.linspace(0, k[-1], sub * k[-1] + 1)
    n = len(k)
    xs = np.interp(fine, k, mode.xy[:n, 0])
    ys = np.interp(fine, k, mode.xy[:n, 1])
    rs = np.interp(fine, k, mode.margin[:n])
    a = np.linspace(0.0, 2.0 * np.pi, sides + 1)
    verts, codes = [], []
    for x, y, r in zip(xs, ys, rs):
        ring = np.column_stack([x + r * np.cos(a), y + r * np.sin(a)])
        verts.append(ring)
        codes += [MplPath.MOVETO] + [MplPath.LINETO] * (sides - 1) + [MplPath.CLOSEPOLY]
    return MplPath(np.vstack(verts), codes)


def draw_predictions(ax, pred, frame_xy: dict, everyone: bool = False) -> list:
    """Destination sets, margins and labels of the high-risk vehicles (or of every vehicle)."""
    from matplotlib.patches import PathPatch, Polygon
    artists = []
    for p in (pred.vehicles.values() if everyone else pred.for_planning):
        x, y = frame_xy.get(p.id, (p.kinematics.x, p.kinematics.y))
        if p.fallback:
            ring = Polygon(np.column_stack([x + 3.2 * np.cos(np.linspace(0, 2 * np.pi, 30)),
                                            y + 3.2 * np.sin(np.linspace(0, 2 * np.pi, 30))]),
                           closed=True, fc="none", ec="#d62728", lw=1.4, ls="--", zorder=6)
            ax.add_patch(ring)
            artists.append(ring)
        modes = p.destination_set if not p.fallback else p.modes[:1]
        for m in modes:
            col = MOVE_COLOURS.get(m.move, "#555555")
            # the first 2 s darker than the rest of the 4 s horizon
            for upto, alpha in ((None, 0.08 + 0.10 * m.probability), (len(m.xy) // 2, 0.10 + 0.12 * m.probability)):
                poly = PathPatch(_tube(m, upto), fc=col, ec="none", alpha=alpha, zorder=2)
                ax.add_patch(poly)
                artists.append(poly)
            (ln,) = ax.plot(m.xy[:, 0], m.xy[:, 1], color=col, lw=0.8 + 2.4 * m.probability, zorder=3,
                            solid_capstyle="round")
            artists.append(ln)
            if m.along is not None:       # speed failure: anywhere along this stretch of path
                s_lo, s_hi = float(m.along[:, 0].min()), float(m.along[:, 1].max())
                pts = m.path.xy(np.linspace(s_lo, s_hi, 30))
                (env,) = ax.plot(pts[:, 0], pts[:, 1], color="#d62728", lw=5, alpha=0.35, zorder=3)
                artists.append(env)
        probs = ", ".join(f"{m.move.replace('_', ' ')} {m.probability:.0%}" for m in p.modes[:2]
                          if m.move != "unmapped")
        text = f"{p.id}: {probs}" if probs else p.id
        colour = "#333333"
        if p.failure and p.failure_reason != "new track":
            text += f"\n{p.failure}: {RESPONSES[p.failure]}"
            colour = FAILURE_COLOURS[p.failure]
        artists.append(ax.text(x, y + 3.0, text, fontsize=6.5, ha="center", va="bottom", color=colour,
                               zorder=7, clip_on=True, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1)))
    return artists


def _legend(ax, below: float = -0.1):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(fc=EGO, ec="black", label="ego"), Patch(fc=PREDICTED, ec="black", label="predicted"),
               Patch(fc=OTHER, ec="black", label="low-risk")]
    handles += [Line2D([], [], color=MOVE_COLOURS[k], lw=2.5, label=k.replace("_", " "))
                for k in ("straight", "left", "right", "lane_change_left", "lane_change_right")]
    handles += [Line2D([], [], color="#d62728", lw=5, alpha=0.35, label="speed envelope"),
                Line2D([], [], color="#d62728", lw=1.4, ls="--", label="worst-case")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, below), fontsize=7, ncol=5,
              frameon=False, handlelength=1.6, columnspacing=1.2)


class Scene:
    """One figure that can draw any moment of a run (for the GIF and for stills)."""

    def __init__(self, sim, out, size=None, everyone: bool = False, view: float | None = None):
        from matplotlib import pyplot as plt
        from hpr.env.render import draw_map
        self.sim, self.out, self.everyone, self.view = sim, out, everyone, view
        self.is_road = sim.lane_map.name == "straight_road"
        x0, x1, y0, y1 = sim.lane_map.bounds()
        self.bounds = (x0, x1, y0, y1)
        self.follow = not self.is_road and max(x1 - x0, y1 - y0) > 200.0
        self.fig, self.ax = plt.subplots(figsize=size or ((10, 4.2) if self.is_road else (7.4, 8.0)))
        region = None
        if self.follow:
            ex = [f.ego.x for f in sim.history]
            ey = [f.ego.y for f in sim.history]
            region = (min(ex) - 90.0, max(ex) + 90.0, min(ey) - 90.0, max(ey) + 90.0)
        draw_map(self.ax, sim.lane_map, region=region)
        self.ax.set_aspect("equal")
        _legend(self.ax, -0.3 if self.is_road else -0.08)
        self.title = self.ax.set_title("", fontsize=9)
        self.artists: list = []

    def draw(self, f):
        ax = self.ax
        for a in self.artists:
            a.remove()
        self.artists.clear()
        screened, pred = _at(self.out, f.time)
        high = {p.id for p in pred.for_planning}
        hit = any(ct <= f.time + 1e-6 for ct, _ in self.sim.collisions)
        self.artists.append(_box(ax, f.ego, "#d62728" if hit else EGO, z=5))
        for o in f.obstacles:
            so = screened.get(o.id)
            if o.kind == "static":
                colour, alpha = STATIC, 1.0
            elif o.id in high or (self.everyone and pred.get(o.id) is not None):
                colour, alpha = PREDICTED, 1.0
            else:
                colour, alpha = OTHER, 0.45 if so is not None and so.label == IRRELEVANT else 0.9
            p = pred.get(o.id)
            fb = p is not None and p.fallback and o.id in high
            self.artists.append(_box(ax, o, colour, alpha=alpha, edge="#d62728" if fb else "black",
                                     lw=1.4 if fb else 0.6))
        self.artists += draw_predictions(ax, pred, {o.id: (o.x, o.y) for o in f.obstacles}, self.everyone)
        x0, x1, y0, y1 = self.bounds
        if self.is_road:
            ax.set_xlim(f.ego.x - 30, f.ego.x + 80)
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
        n_fb = sum(1 for p in pred.for_planning if p.fallback)
        self.title.set_text(f"{self.sim.name}   t = {f.time:4.1f} s   predicted: {len(high)}   "
                            f"worst-case: {n_fb}   {pred.compute_time * 1000:.0f} ms")
        return self.artists + [self.title]

    def save_still(self, t: float, path: str):
        frame = min(self.sim.history, key=lambda f: abs(f.time - t))
        self.draw(frame)
        self.fig.savefig(path, dpi=150, bbox_inches="tight")

    def animate(self, path: str | None = None, fps: int = 10, every: int = 2):
        from matplotlib import animation
        h = self.sim.history[::every]
        anim = animation.FuncAnimation(self.fig, lambda i: self.draw(h[i]), frames=len(h),
                                       interval=1000 / fps, blit=False)
        if path:
            anim.save(path, writer=animation.PillowWriter(fps=fps), dpi=80)
        return anim


def plot_probabilities(name: str, out, path: str | None = None, max_vehicles: int = 4):
    """Probability of each destination over time for the vehicles predicted longest."""
    from matplotlib import pyplot as plt
    series: dict[str, dict[str, list]] = {}
    seen: dict[str, int] = {}
    for _, pred in out:
        for p in pred.for_planning:
            seen[p.id] = seen.get(p.id, 0) + 1
            for m in p.modes:
                if m.move != "unmapped":
                    series.setdefault(p.id, {}).setdefault(m.move, []).append((pred.time, m.probability))
    ids = sorted(seen, key=lambda v: -seen[v])[:max_vehicles]
    if not ids:
        return None
    fig, axes = plt.subplots(len(ids), 1, figsize=(8, 1.7 * len(ids) + 0.6), sharex=True, squeeze=False)
    for ax, vid in zip(axes[:, 0], ids):
        for move, pts in series[vid].items():
            t, pr = zip(*pts)
            ax.plot(t, pr, ".-", ms=2.5, lw=1.2, color=MOVE_COLOURS.get(move, "#555555"),
                    label=move.replace("_", " "))
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel(vid, fontsize=8)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("time (s)")
    axes[0, 0].set_title(f"{name}: destination probabilities of the predicted vehicles", fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS) + ["all"], default="all")
    ap.add_argument("--traffic", metavar="MAP", help="a random traffic scenario on MAP instead (built-in "
                    "name, maps/ name or .net.xml file)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random traffic scenario")
    ap.add_argument("--level", choices=sorted(TRAFFIC_LEVELS), help="traffic level (default: the place's own)")
    ap.add_argument("--sensor", choices=["perfect", "realistic"], default="realistic")
    ap.add_argument("--duration", type=float, default=40.0, help="seconds of random traffic")
    ap.add_argument("--warmup", type=int, default=3, help="random scenarios driven first to fill the memory")
    ap.add_argument("--memory", help="load a memory saved earlier instead of warming up (.npz)")
    ap.add_argument("--save-memory", help="save the memory after the run (.npz)")
    ap.add_argument("--neural", help="trained weights for the neural trajectory refinement (.npz)")
    ap.add_argument("--view", type=float, help="half-width of the view (m): around the ego on large maps, "
                    "around the map centre on small ones")
    ap.add_argument("--all", action="store_true", help="draw the predictions of every vehicle, not only "
                    "the high-risk ones that go to planning")
    ap.add_argument("--out", default="outputs", help="folder for .gif and .png files")
    ap.add_argument("--show", action="store_true", help="open a live animation window")
    ap.add_argument("--no-gif", action="store_true", help="skip the GIFs (faster)")
    ap.add_argument("--snapshot", type=float, action="append", default=[],
                    help="also save a still at this time (s); can be repeated")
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
        jobs = [(args.traffic, lambda: random_scenario(resolve_map(args.traffic), seed=args.seed,
                                                       config=scenario))]
    else:
        names = sorted(SCENARIOS) if args.scenario == "all" else [args.scenario]
        jobs = [(n, lambda n=n: make_scenario(n)) for n in names]

    memories: dict[str, TrafficMemory] = {}
    for label, make in jobs:
        sim = make()
        map_key = args.traffic or sim.lane_map.name
        memory = memories.get(map_key)
        if memory is None:
            if args.memory:
                memory = TrafficMemory.load(args.memory)
            else:
                memory = TrafficMemory()
                t0 = time.perf_counter()
                warm_up(args.traffic or sim.lane_map.name, args.warmup, memory)
                if args.warmup:
                    print(f"memory: learned from {memory.checked:,} checked predictions on "
                          f"{map_key} in {time.perf_counter() - t0:.0f} s")
            memories[map_key] = memory
        model = None
        if args.neural:
            from hpr.prediction.neural import NeuralTrajectoryModel
            model = NeuralTrajectoryModel(args.neural, sim.get_map())
        name = sim.name
        sim, out = run(sim, memory, model, 10.0 if args.traffic else 12.0)
        print(summary(name, out))
        png = os.path.join(args.out, f"prediction_{name}_probabilities.png")
        if plot_probabilities(name, out, png) is not None:
            print("   saved", png)
        scene = Scene(sim, out, everyone=args.all, view=args.view)
        for t in args.snapshot:
            still = os.path.join(args.out, f"prediction_{name}_{t:.1f}s.png")
            scene.save_still(t, still)
            print("   saved", still)
        if args.show:
            scene.anim = scene.animate()     # keep a reference so it is not garbage-collected
            plt.show()
        elif not args.no_gif:
            gif = os.path.join(args.out, f"prediction_{name}.gif")
            scene.animate(gif)
            print("   saved", gif)
        plt.close("all")
        print()
    if args.save_memory:
        next(iter(memories.values())).save(args.save_memory)
        print("saved memory to", args.save_memory)


if __name__ == "__main__":
    main()
