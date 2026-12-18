"""Evaluate reachability on many random scenarios, with every policy side by side.

    python scripts/evaluate_reachability.py
    python scripts/evaluate_reachability.py --maps gandhipuram trichy_road --calib-seeds 60-64 --test-seeds 100-109
    python scripts/evaluate_reachability.py --runs 3          # quick check: 3 test scenarios per map

The scenarios are the prediction evaluation's (realistic sensor, cached in
outputs/prediction_runs, so the two evaluations share recordings). For every
map the predictor first learns on the calibration scenarios; then, on every
planning step of the test scenarios, every policy builds its sets from the
same screening and prediction:

* worst_case          every moving vehicle: worst case along its lanes, lane changes included
* constant_velocity   every moving vehicle keeps its speed and heading, fixed margin 1 m + 0.5 m/s
* hybrid_full_worst   the method, but low-risk vehicles get the worst case over the whole 4 s
* hybrid_fixed        the method, with a fixed margin instead of the learned ones
* hybrid_pooled       the method, with one conformal margin pooled over all traffic
* hybrid              the method (per-destination margins learned from traffic)

Each policy then judges five ways for the ego to continue along its route
(speeding up, keeping its speed, braking at three strengths) and is scored
against what really happened (see hpr/reachability/evaluation.py).

Writes results.md, results.json and figures to --out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hpr.env.generator import ScenarioConfig  # noqa: E402
from hpr.env.map_loader import load_map  # noqa: E402
from hpr.env.sensors import REALISTIC  # noqa: E402
from hpr.prediction.evaluation import cached_run, resolve_map, run_jobs  # noqa: E402
from hpr.reachability.evaluation import (CANDIDATE_ACCELS, EVAL_POLICIES, POLICY_LABELS, ReachScores,  # noqa: E402
                                         replay, summary)

MAPS = ["sample_grid", "sample_area", "four_way_intersection", "straight_road"]
COLOURS = {"worst_case": "#9aa5b1", "constant_velocity": "#f2a541", "hybrid_full_worst": "#b9c9dc",
           "hybrid_fixed": "#6fb07f", "hybrid_pooled": "#3b8bc2", "hybrid": "#1d3f72"}
SHORT = {"worst_case": "worst\ncase", "constant_velocity": "constant\nvelocity",
         "hybrid_full_worst": "hybrid,\nfull worst\ncase", "hybrid_fixed": "hybrid,\nfixed\nmargins",
         "hybrid_pooled": "hybrid,\npooled\nmargin", "hybrid": "hybrid\n(used)"}


def seed_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def default_workers(maps: list[str]) -> int:
    cores = os.cpu_count() or 1
    return cores if all(m in MAPS for m in maps) else min(cores, 4)


def _record_job(job):
    map_name, seed, cache = job
    cached_run(map_name, seed, ScenarioConfig(sensor=REALISTIC), cache)
    return map_name, seed


def _replay_job(job):
    map_name, calib, test, cache, neural, policies = job
    cfg = ScenarioConfig(sensor=REALISTIC)
    model = None
    if neural:
        from hpr.prediction.neural import NeuralTrajectoryModel
        model = NeuralTrajectoryModel(neural, load_map(resolve_map(map_name)))
    runs = (cached_run(map_name, s, cfg, cache) for s in list(calib) + list(test))
    t0 = time.time()
    sc, _ = replay(runs, policies=policies, warmup=len(calib), model=model)
    return map_name, sc, time.time() - t0


# ------------------------------------------------------------------ report
def fmt(v, spec="{:.2f}"):
    return "–" if v is None or v != v else spec.format(v)


def report(res: dict, per_map: dict, args, seconds: float) -> str:
    pols = [p for p in EVAL_POLICIES if p in res["policies"]]
    P = res["policies"]
    lines = ["# Reachability evaluation", ""]
    lines += [f"Maps: {', '.join(args.maps)}. Per map: {len(seed_range(args.calib_seeds))} calibration "
              f"scenarios (prediction learns only), then {args.n_test} test scenarios (seeds {args.test_seeds}), "
              f"realistic sensor. {res['steps']:,} planning steps, {res['candidates']:,} candidate trajectories "
              f"({len(CANDIDATE_ACCELS)} per step: accelerations "
              f"{', '.join(f'{a:+g}' for a in CANDIDATE_ACCELS)} m/s² along the route), of which "
              f"{res['true_conflicts']:,} truly touch another vehicle within 4 s (on "
              f"{res['conflict_steps']:,} steps). Run time {seconds / 60:.1f} min.", ""]
    lines += ["## Safety and freedom", "",
              "| Policy | Conflicts caught | Caught no later than they happen | False alarms | "
              "Steps with a safe choice | Choice really in conflict | Distance in 4 s (m) |",
              "|---|---|---|---|---|---|---|"]
    for p in pols:
        s = P[p]
        lines.append(f"| {POLICY_LABELS[p]} | {fmt(s['conflicts_caught'], '{:.1%}')} | "
                     f"{fmt(s['conflicts_caught_in_time'], '{:.1%}')} | {fmt(s['false_alarms'], '{:.1%}')} | "
                     f"{fmt(s['steps_with_safe_choice'], '{:.1%}')} | {fmt(s['chosen_in_conflict'], '{:.2%}')} | "
                     f"{fmt(s['chosen_progress_m'], '{:.1f}')} |")
    lines += ["", "*Choice*: the fastest candidate the policy allows, or the hardest brake when it allows none.", ""]
    lines += ["## Size of the sets", "",
              f"Share of the ego's own reachable area that some set occupies (the ego's reachable area is "
              f"{', '.join(f'{v:.0f} m² at {k}' for k, v in res['reach_area_m2'].items())}).", "",
              "| Policy | 1 s | 2 s | 3 s | 4 s |", "|---|---|---|---|---|"]
    for p in pols:
        occ = P[p]["occupied_share"]
        lines.append(f"| {POLICY_LABELS[p]} | " + " | ".join(fmt(occ.get(k), '{:.1%}') for k in
                                                           ("1 s", "2 s", "3 s", "4 s")) + " |")
    lines += ["", "## Containment of the true motion", "",
              "Share of (obstacle, 0.2 s interval) pairs where the obstacle's true body stayed inside its set, and "
              "share of true body points inside the ego's reachable area that were inside the set.", "",
              "| Policy | Kind of set | Intervals | Whole body inside | Points near the ego inside |",
              "|---|---|---|---|---|"]
    for p in pols:
        lines.append(f"| {POLICY_LABELS[p]} | all | | {fmt(P[p]['containment'], '{:.1%}')} | "
                     f"{fmt(P[p]['near_points_contained'], '{:.2%}')} |")
        for kind, c in sorted(P[p]["containment_by_kind"].items(), key=lambda kv: -kv[1]["intervals"]):
            lines.append(f"| | {kind.replace('_', ' ')} | {c['intervals']:,} | {fmt(c['contained'], '{:.1%}')} | "
                         f"{fmt(c['near_points_contained'], '{:.2%}')} |")
    lines += ["", "## Per map", "", "| Map | Policy | Caught | False alarms | Safe choice | Distance (m) |",
              "|---|---|---|---|---|---|"]
    for mp, s in per_map.items():
        for p in ("worst_case", "constant_velocity", "hybrid"):
            if p in s["policies"]:
                q = s["policies"][p]
                lines.append(f"| {mp} | {POLICY_LABELS[p]} | {fmt(q['conflicts_caught'], '{:.1%}')} | "
                             f"{fmt(q['false_alarms'], '{:.1%}')} | {fmt(q['steps_with_safe_choice'], '{:.1%}')} | "
                             f"{fmt(q['chosen_progress_m'], '{:.1f}')} |")
    lines += ["", "## Compute", "", "| Policy | Sets per step | Build mean (ms) | Build 99th pct (ms) | "
              "Check of 5 candidates (ms) |", "|---|---|---|---|---|"]
    for p in pols:
        s = P[p]
        lines.append(f"| {POLICY_LABELS[p]} | {fmt(s['sets_per_step'], '{:.1f}')} | {fmt(s['build_ms_mean'], '{:.1f}')} | "
                     f"{fmt(s['build_ms_p99'], '{:.1f}')} | {fmt(s['check_ms_mean'], '{:.1f}')} |")
    lines.append("")
    return "\n".join(lines)


def plot(res: dict, out: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    P = res["policies"]
    pols = [p for p in EVAL_POLICIES if p in P]
    paths = []
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    panels = [("conflicts_caught", "Conflicts caught", "{:.1%}", (0.85, 1.0)),
              ("false_alarms", "False alarms", "{:.0%}", (0.0, 1.0)),
              ("steps_with_safe_choice", "Steps with a safe choice", "{:.0%}", (0.0, 1.0)),
              ("chosen_progress_m", "Distance of the choice in 4 s (m)", "{:.1f}", None)]
    for ax, (key, title, spec, lim) in zip(axes, panels):
        vals = [P[p][key] for p in pols]
        bars = ax.bar(range(len(pols)), vals, color=[COLOURS[p] for p in pols])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, spec.format(v), ha="center", va="bottom", fontsize=7)
        if lim:
            lo = min(lim[0], min(vals) - 0.03) if key == "conflicts_caught" else lim[0]
            ax.set_ylim(lo, lim[1] * 1.04)
        ax.set_xticks(range(len(pols)))
        ax.set_xticklabels([SHORT[p] for p in pols], fontsize=6.5)
        ax.set_title(title, fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    paths.append(os.path.join(out, "safety_and_freedom.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    t = [1, 2, 3, 4]
    for p in pols:
        occ = P[p]["occupied_share"]
        if occ:
            axes[0].plot(t, [occ[f"{k} s"] for k in t], marker="o", color=COLOURS[p], lw=1.8,
                         label=POLICY_LABELS[p])
    axes[0].set_xticks(t)
    axes[0].set_xlabel("time ahead (s)")
    axes[0].set_ylabel("share occupied")
    axes[0].set_title("Share of the ego's reachable area that is occupied", fontsize=9.5)
    axes[0].legend(fontsize=7, frameon=False)
    ax = axes[1]
    xs = [P[p]["false_alarms"] for p in pols]
    ys = [P[p]["conflicts_caught"] for p in pols]
    span_x = max(max(xs) - min(xs), 1e-9)
    span_y = max(max(ys) - min(ys), 1e-9)
    placed = []
    for p, x, y in sorted(zip(pols, xs, ys), key=lambda q: -q[2]):
        ax.scatter(x, y, s=60, color=COLOURS[p], zorder=3, edgecolor="black", lw=0.5)
        # policies that score almost the same stack their labels instead of printing over each other
        nx, ny = (x - min(xs)) / span_x, (y - min(ys)) / span_y
        same = sum(abs(nx - qx) < 0.03 and abs(ny - qy) < 0.03 for qx, qy in placed)
        placed.append((nx, ny))
        ax.annotate(SHORT[p].replace("\n", " "), (x, y), textcoords="offset points",
                    xytext=(6, -3 + 9 * same), fontsize=7)
    ax.set_xlabel("false alarms (safe candidates rejected)")
    ax.set_ylabel("conflicts caught")
    ax.set_title("Safety against conservatism (up and left is better)", fontsize=9.5)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    paths.append(os.path.join(out, "set_size.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", nargs="+", default=MAPS, help="built-in names, maps/ names (places) or .net.xml files")
    ap.add_argument("--calib-seeds", default="60-79", help="scenarios that only teach the prediction memory")
    ap.add_argument("--test-seeds", default="100-139", help="scored scenarios")
    ap.add_argument("--runs", type=int, default=None, help="use only the first N test seeds (quick check)")
    ap.add_argument("--chunks", type=int, default=None,
                    help="split each map's test scenarios over this many processes (each learns on the "
                         "calibration scenarios first); default: enough to keep every process busy")
    ap.add_argument("--neural", default=None, help="weights from train_neural_predictor.py")
    ap.add_argument("--policies", nargs="+", default=list(EVAL_POLICIES), choices=list(EVAL_POLICIES))
    ap.add_argument("--cache", default=os.path.join("outputs", "prediction_runs"))
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel processes (default: all cores on built-in maps, at most 4 on real roads)")
    ap.add_argument("--out", default=os.path.join("outputs", "reachability_eval"))
    ap.add_argument("--replot", action="store_true", help="only redraw the figures from OUT/results.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.replot:
        with open(os.path.join(args.out, "results.json")) as fh:
            saved = json.load(fh)
        print("redrew", ", ".join(os.path.basename(f) for f in plot(saved["results"], args.out)))
        return
    t0 = time.time()
    workers = args.workers or default_workers(args.maps)
    calib, test = seed_range(args.calib_seeds), seed_range(args.test_seeds)
    if args.runs:
        test = test[:args.runs]
    args.n_test = len(test)
    if set(calib) & set(test):
        sys.exit("calibration and test seeds must not overlap")

    jobs = [(m, s, args.cache) for m in args.maps for s in calib + test]
    print(f"recording {len(jobs)} scenarios with {workers} processes (cached in {args.cache}) ...")
    run_jobs(_record_job, jobs, workers)
    print(f"  done in {time.time() - t0:.0f} s; replaying ...")
    chunks = args.chunks or max(1, min(len(test), -(-workers // len(args.maps))))
    parts = [test[i::chunks] for i in range(chunks)]
    out = run_jobs(_replay_job, [(m, calib, part, args.cache, args.neural, tuple(args.policies))
                                 for m in args.maps for part in parts if part], workers)
    total = ReachScores(policies=tuple(args.policies))
    by_map: dict[str, ReachScores] = {}
    for map_name, sc, _ in out:
        total.merge(sc)
        if map_name not in by_map:
            by_map[map_name] = ReachScores(policies=sc.policies)
        by_map[map_name].merge(sc)
    res = summary(total)
    per_map = {m: summary(sc) for m, sc in by_map.items()}
    seconds = time.time() - t0
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump({"maps": args.maps, "calibration_seeds": args.calib_seeds, "test_seeds": args.test_seeds,
                   "test_runs": len(test), "neural": args.neural, "results": res, "per_map": per_map,
                   "seconds": seconds}, fh, indent=1, default=float)
    text = report(res, per_map, args, seconds)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    figs = plot(res, args.out)
    print(text)
    print("wrote", os.path.join(args.out, "results.md"), "and", ", ".join(os.path.basename(f) for f in figs))


if __name__ == "__main__":
    main()
