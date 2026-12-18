"""Evaluate planning and control in closed loop: the ego drives itself through random traffic.

    python scripts/evaluate_planning.py
    python scripts/evaluate_planning.py --maps gandhipuram avinashi_road_lakshmi_mills --seeds 100-109
    python scripts/evaluate_planning.py --runs 3                 # quick check: 3 scenarios per map
    python scripts/evaluate_planning.py --policy worst_case     # plan on plain worst-case sets

For every map, prediction first watches traffic on the warm-up scenarios
(the simple reference driver drives them), so its margins are learned. Then
the whole stack drives every evaluation scenario from start to goal, and
the reference driver drives the same scenarios as a baseline. Each drive is
scored on outcome, safety, progress, comfort, tracking, decisions and
compute time (see hpr/planning/evaluation.py).

Writes results.md, results.json and figures to --out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hpr.env.places import PLACES  # noqa: E402
from hpr.planning.evaluation import (drive_planner, drive_reference, scenario_for, summarise,  # noqa: E402
                                     to_dict, warm_up)
from hpr.prediction import TrafficMemory  # noqa: E402
from hpr.prediction.evaluation import run_jobs  # noqa: E402
from hpr.reachability import POLICIES  # noqa: E402

MAPS = ["sample_grid", "sample_area", "four_way_intersection", "straight_road"]
# status palette: good, warning, serious, critical (always shown with their names)
STATUS_COLOURS = {"clear": "#0aac23", "fail-safe": "#fbb315", "fail-safe (hard)": "#f18a59", "fallback": "#dc3c3d"}
TEXT, TEXT_2, AXIS = "#191919", "#666666", "#bbbbbb"


def seed_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def default_workers(maps: list[str]) -> int:
    cores = os.cpu_count() or 1
    return cores if all(m not in PLACES for m in maps) else min(cores, 4)


# ------------------------------------------------------------------- jobs
def _memory_path(cache: str, map_name: str, level: str | None, runs: int) -> str:
    return os.path.join(cache, f"{map_name}_{level or 'default'}_{runs}.npz")


def _warm_job(job) -> str:
    """Learn prediction margins on one map (cached)."""
    map_name, level, runs, cache = job
    path = _memory_path(cache, map_name, level, runs)
    if not os.path.exists(path):
        mem = TrafficMemory()
        warm_up(map_name, runs, mem, level=level)
        mem.save(path)
    return path


def _drive_job(job) -> list[dict]:
    map_name, seed, level, duration, memory_path, policy, baseline = job
    scenario = scenario_for(map_name, level, duration)
    mem = TrafficMemory.load(memory_path) if memory_path else TrafficMemory()
    score, _ = drive_planner(map_name, seed, scenario, mem, policy=policy)
    out = [to_dict(score)]
    if baseline:
        out.append(to_dict(drive_reference(map_name, seed, scenario)))
    return out


# ----------------------------------------------------------------- report
def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def _scores(rows: list[dict], driver: str, map_name: str | None = None):
    from hpr.planning.evaluation import DriveScore
    keep = [r for r in rows if r["driver"] == driver and (map_name is None or r["map"] == map_name)]
    fields = DriveScore.__dataclass_fields__
    return [DriveScore(**{k: v for k, v in r.items() if k in fields}) for r in keep]


def report(rows: list[dict], args, seconds: float) -> tuple[str, dict]:
    maps = list(dict.fromkeys(r["map"] for r in rows))
    drivers = ["planner"] + (["reference"] if any(r["driver"] == "reference" for r in rows) else [])
    totals = {d: summarise(_scores(rows, d)) for d in drivers}
    per_map = {m: {d: summarise(_scores(rows, d, m)) for d in drivers} for m in maps}
    n = totals["planner"]["drives"]
    lines = ["# Planning and control: closed-loop results", "",
             f"Maps: {', '.join(maps)}. {n} drives with the planner"
             + (" and the same scenarios with the reference driver" if "reference" in drivers else "")
             + f"; reachability policy `{args.policy}`; traffic level "
             + (args.level or "each map's own") + f"; warm-up {args.warmup} scenarios per map; "
             f"realistic sensing; {args.duration:.0f} s per drive at most. Took {seconds / 60:.1f} min.", ""]

    def row(name, fmt, key, sub=None):
        cells = []
        for d in drivers:
            v = totals[d].get(key)
            if sub is not None and v is not None:
                v = v.get(sub)
            cells.append("n/a" if v is None else fmt(v))
        return f"| {name} | " + " | ".join(cells) + " |"

    lines += ["## All maps", "", "| | " + " | ".join(drivers) + " |", "|---|" + "---|" * len(drivers),
              row("Reached the goal", _pct, "goal_rate"),
              row("Collisions (share of drives)", _pct, "collision_rate"),
              row("Timed out", _pct, "timeout_rate"),
              row("Route driven", _pct, "completion"),
              row("Smallest true gap, 5th percentile", lambda v: f"{v:.2f} m", "min_gap_p5"),
              row("Mean speed", lambda v: f"{3.6 * v:.1f} km/h", "mean_speed"),
              row("Time stopped", _pct, "stopped_share"),
              row("Longest stop", lambda v: f"{v:.1f} s", "longest_stop"),
              row("Hard brakes (< -4 m/s²) per km", lambda v: f"{v:.1f}", "hard_brakes_per_km"),
              row("RMS jerk", lambda v: f"{v:.2f} m/s³", "rms_jerk"),
              row("Sideways acceleration, 95th percentile", lambda v: f"{v:.2f} m/s²", "lat_accel_p95"),
              ""]
    kinds = {d: totals[d].get("collisions_by_kind", {}) for d in drivers}
    if any(kinds.values()):
        lines += ["Collisions by kind: " + "; ".join(f"{d}: " + (", ".join(f"{k} {v}" for k, v in kinds[d].items())
                                                                  or "none") for d in drivers), ""]
    p = totals["planner"]
    lines += ["## Planner decisions and tracking", "",
              "| Planning steps | share |", "|---|---|"]
    lines += [f"| {k} | {_pct(v)} |" for k, v in p.get("status", {}).items()]
    lines += ["", f"Tracking: cross-track error {p.get('cross_track_rms', 0):.2f} m RMS, "
              f"speed error {p.get('speed_error_rms', 0):.2f} m/s RMS.", "",
              "| Compute per planning step | mean | worst drive's 99th percentile |", "|---|---|---|"]
    lines += [f"| {m} | {mean:.1f} ms | {p99:.1f} ms |" for m, (mean, p99) in p.get("compute_ms", {}).items()]
    lines += ["", "## Per map", "",
              "| Map | driver | goal | collisions | route driven | mean speed | stopped | fallback steps |",
              "|---|---|---|---|---|---|---|---|"]
    for m in maps:
        for d in drivers:
            s = per_map[m][d]
            fb = s.get("status", {}).get("fallback")
            lines.append(f"| {m} | {d} | {_pct(s['goal_rate'])} | {_pct(s['collision_rate'])} | "
                         f"{_pct(s['completion'])} | {3.6 * s['mean_speed']:.1f} km/h | {_pct(s['stopped_share'])} | "
                         f"{'' if fb is None else _pct(fb)} |")
    lines.append("")
    return "\n".join(lines), {"totals": totals, "per_map": per_map}


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, length=3)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def plot(rows: list[dict], out: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    files = []
    planner = [r for r in rows if r["driver"] == "planner"]
    maps = list(dict.fromkeys(r["map"] for r in planner))
    drivers = [d for d in ("planner", "reference") if any(r["driver"] == d for r in rows)]
    # drives that reached the goal, per map and driver (collisions noted on the bars)
    fig, ax = plt.subplots(figsize=(6.8, 3.2), dpi=150)
    x = np.arange(len(maps))
    w = 0.36 if len(drivers) > 1 else 0.5
    for n, (d, colour) in enumerate(zip(drivers, ("#257de0", "#f47230"))):
        off = (n - (len(drivers) - 1) / 2.0) * w
        mine = [[r for r in rows if r["driver"] == d and r["map"] == m] for m in maps]
        goal = [100.0 * np.mean([r["outcome"] == "goal" for r in rr]) for rr in mine]
        hits = [sum(r["outcome"] == "collision" for r in rr) for rr in mine]
        ax.bar(x + off, goal, w, color=colour, label=d, edgecolor="white", linewidth=2)
        for xi, g, c in zip(x + off, goal, hits):
            label = f"{g:.0f}%" + (f"\n{c} collision" + ("s" if c > 1 else "") if c else "")
            ax.text(xi, g + 2, label, ha="center", va="bottom", fontsize=7.5, color=TEXT, linespacing=1.1)
    ax.set_xticks(x, maps)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_ylabel("drives that reached the goal")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=8, labelcolor=TEXT,
              handlelength=1.2, borderaxespad=0.3)
    _style(ax)
    fig.tight_layout()
    path = os.path.join(out, "planning_outcomes.png")
    fig.savefig(path)
    plt.close(fig)
    files.append(path)
    # decisions per map: one stacked bar per map, 2 px surface gap between segments
    fig, ax = plt.subplots(figsize=(7.5, 1.1 + 0.42 * len(maps)), dpi=150)
    y = np.arange(len(maps))[::-1]
    left = np.zeros(len(maps))
    for k, colour in STATUS_COLOURS.items():
        vals = 100.0 * np.array([np.mean([r["status"].get(k, 0.0) for r in planner if r["map"] == m])
                                 for m in maps])
        ax.barh(y, vals, left=left, color=colour, label=k, height=0.62, edgecolor="white", linewidth=2)
        for yi, l0, v in zip(y, left, vals):
            if v >= 7.0:          # direct labels only where they fit
                ax.text(l0 + v / 2.0, yi, f"{v:.0f}%", ha="center", va="center", fontsize=7.5, color=TEXT)
        left += vals
    ax.set_yticks(y, maps)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel("share of planning steps")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=8, labelcolor=TEXT,
              handlelength=1.2, borderaxespad=0.3)
    _style(ax)
    fig.tight_layout()
    path = os.path.join(out, "planning_decisions.png")
    fig.savefig(path)
    plt.close(fig)
    files.append(path)
    # compute time per planning step, module by module
    fig, ax = plt.subplots(figsize=(6.8, 3.4), dpi=150)
    mods = ["screening", "prediction", "reachability", "planning", "total"]
    means = [np.mean([r["compute_ms"][m][0] for r in planner]) for m in mods]
    p99 = [np.max([r["compute_ms"][m][1] for r in planner]) for m in mods]
    x = np.arange(len(mods))
    w = 0.36
    for off, vals, colour, name in ((-w / 2, means, "#1b64be", "mean"),
                                    (w / 2, p99, "#84b9f3", "worst drive's 99th percentile")):
        ax.bar(x + off, vals, w, color=colour, label=name, edgecolor="white", linewidth=2)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.axhline(200.0, color=TEXT_2, lw=1, ls="--")
    ax.text(len(mods) - 0.55, 196, "planning period (200 ms)", color=TEXT_2, ha="right", va="top", fontsize=8)
    ax.set_xticks(x, mods)
    ax.set_ylim(0, 215)
    ax.set_ylabel("ms per planning step")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=8, labelcolor=TEXT,
              handlelength=1.2, borderaxespad=0.3)
    _style(ax)
    fig.tight_layout()
    path = os.path.join(out, "planning_compute.png")
    fig.savefig(path)
    plt.close(fig)
    files.append(path)
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", nargs="+", default=MAPS, help="built-in names, maps/ names (places) or .net.xml files")
    ap.add_argument("--seeds", default="100-119", help="evaluation scenarios")
    ap.add_argument("--runs", type=int, default=None, help="use only the first N seeds (quick check)")
    ap.add_argument("--warmup", type=int, default=6, help="scenarios per map that only teach prediction")
    ap.add_argument("--level", default=None, help="traffic level for every map (light, moderate, heavy, peak)")
    ap.add_argument("--duration", type=float, default=90.0, help="seconds per drive at most")
    ap.add_argument("--policy", default="hybrid", choices=sorted(POLICIES), help="reachability policy")
    ap.add_argument("--no-baseline", action="store_true", help="skip the reference driver")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel processes (default: all cores on built-in maps, at most 4 on real roads)")
    ap.add_argument("--cache", default=os.path.join("outputs", "planning_memory"))
    ap.add_argument("--out", default=os.path.join("outputs", "planning_eval"))
    ap.add_argument("--replot", action="store_true", help="redraw figures from results.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.replot:
        with open(os.path.join(args.out, "results.json")) as fh:
            saved = json.load(fh)
        print("redrew", ", ".join(os.path.basename(f) for f in plot(saved["drives"], args.out)))
        return
    os.makedirs(args.cache, exist_ok=True)
    t0 = time.time()
    workers = args.workers or default_workers(args.maps)
    seeds = seed_range(args.seeds)[:args.runs] if args.runs else seed_range(args.seeds)
    print(f"warming up prediction on {len(args.maps)} maps ...")
    paths = run_jobs(_warm_job, [(m, args.level, args.warmup, args.cache) for m in args.maps], workers)
    memory = dict(zip(args.maps, paths))
    jobs = [(m, s, args.level, args.duration, memory[m], args.policy, not args.no_baseline)
            for m in args.maps for s in seeds]
    print(f"driving {len(jobs)} scenarios with {workers} processes ...")
    rows = [r for out in run_jobs(_drive_job, jobs, workers) for r in out]
    seconds = time.time() - t0
    text, summary = report(rows, args, seconds)
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump({"maps": args.maps, "seeds": args.seeds, "warmup": args.warmup, "level": args.level,
                   "policy": args.policy, "duration": args.duration, "seconds": seconds,
                   "summary": summary, "drives": rows}, fh, indent=1, default=float)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    figs = plot(rows, args.out)
    print(text)
    print("wrote", os.path.join(args.out, "results.md"), "and", ", ".join(os.path.basename(f) for f in figs))


if __name__ == "__main__":
    main()
