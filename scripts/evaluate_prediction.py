"""Evaluate the prediction module on many random scenarios.

    python scripts/evaluate_prediction.py
    python scripts/evaluate_prediction.py --neural models/neural_predictor.npz
    python scripts/evaluate_prediction.py --maps gandhipuram town_hall --calib-seeds 60-64 --test-seeds 100-109

For every map the ego first drives the calibration scenarios, where the
predictor only learns (its error memory fills from passing traffic), then
the test scenarios, where every prediction is scored against the
simulator's ground truth while the memory keeps learning. Recordings use
the realistic sensor and are cached in outputs/prediction_runs.

Margins are scored for each policy side by side on the same predictions:

* fixed           a hand-set margin that grows with time (1 m + 0.5 m/s)
* pooled          one conformal margin learned from all traffic together
* by_destination  conformal margins per destination / move type
* personal        ... scaled to each vehicle's own error level
* full            ... with the level adapting online (the method used)

With ``--neural`` everything is run a second time with the neural
trajectory refinement, so the statistical and statistical + neural
predictors are compared on the same scenarios.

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

from hpr.env.generator import ScenarioConfig  # noqa: E402
from hpr.env.lane_map import MOVE_TYPES  # noqa: E402
from hpr.env.map_loader import load_map  # noqa: E402
from hpr.env.sensors import REALISTIC  # noqa: E402
from hpr.prediction import PredictionConfig  # noqa: E402
from hpr.prediction.evaluation import (Scores, cached_run, coverage_curves, replay, resolve_map,  # noqa: E402
                                       run_jobs, summary)

MAPS = ["sample_grid", "sample_area", "four_way_intersection", "straight_road"]
POLICIES = ("fixed", "pooled", "by_destination", "personal")
POLICY_LABELS = {"fixed": "Fixed margin", "pooled": "Pooled conformal", "by_destination": "Per destination",
                 "personal": "Per destination + personal", "full": "Full (+ adaptive level)"}
MODEL_STAT, MODEL_NEURAL = "statistical", "statistical + neural"


def default_workers(maps: list[str]) -> int:
    """All cores for the small built-in maps; at most 4 processes for real-road maps, which need
    about 1 GB of memory each (8 used up a 16 GB laptop)."""
    cores = os.cpu_count() or 1
    small = all(m in MAPS for m in maps)
    return cores if small else min(cores, 4)


def seed_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def _record_job(job):
    map_name, seed, cache = job
    cached_run(map_name, seed, ScenarioConfig(sensor=REALISTIC), cache)
    return map_name, seed


def _replay_job(job):
    map_name, calib, test, cache, neural, every = job
    cfg = ScenarioConfig(sensor=REALISTIC)
    model = None
    if neural:
        from hpr.prediction.neural import NeuralTrajectoryModel
        model = NeuralTrajectoryModel(neural, load_map(resolve_map(map_name)))
    runs = (cached_run(map_name, s, cfg, cache) for s in list(calib) + list(test))
    t0 = time.time()
    sc, memory = replay(runs, config=PredictionConfig(background_every=every), model=model, policies=POLICIES,
                        warmup=len(calib))
    return map_name, MODEL_NEURAL if neural else MODEL_STAT, sc, memory.stats(), time.time() - t0


# ------------------------------------------------------------------ report
def fmt(v, spec="{:.2f}"):
    return "–" if v is None or v != v else spec.format(v)


def report(results: dict, per_map: dict, args, seconds: float) -> str:
    models = list(results)
    stat = results[MODEL_STAT]
    lines = ["# Prediction evaluation", ""]
    lines += [f"Maps: {', '.join(args.maps)}. Per map: {len(seed_range(args.calib_seeds))} calibration "
              f"scenarios (memory learns only), then {len(seed_range(args.test_seeds))} test scenarios "
              f"(seeds {args.test_seeds}), realistic sensor. {stat['steps']:,} planning steps, "
              f"{stat['vehicle_steps']:,} vehicle predictions scored per model. Target miss rate "
              f"alpha = 5 %. Run time {seconds / 60:.1f} min.", ""]

    lines += ["## Destinations", "", "| | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    rows = [("Most likely destination is the true one", lambda s: s["destination"]["top1"], "{:.1%}"),
            ("Most likely path is the true path (4 s)", lambda s: s["destination"]["path_top1"], "{:.1%}"),
            ("... when the true path turns or changes lane", lambda s: s["destination"]["manoeuvre_path_top1"],
             "{:.1%}"),
            ("True destination in the destination set", lambda s: s["destination"]["set_contains_truth"], "{:.1%}"),
            ("Destinations in the set (mean)", lambda s: s["destination"]["mean_set_size"], "{:.2f}"),
            ("Log loss of the true destination", lambda s: s["destination"]["log_loss"], "{:.3f}"),
            ("Lane changes detected", lambda s: s["lane_changes"]["detected"], "{:.1%}"),
            ("... median delay after they start (s)", lambda s: s["lane_changes"]["median_delay_s"], "{:.1f}")]
    for name, get, spec in rows:
        lines.append(f"| {name} | " + " | ".join(fmt(get(results[m]), spec) for m in models) + " |")
    lines.append("")

    lines += ["## Trajectory error (m, mean distance to the true position)", "",
              "| Model | 1 s | 2 s | 3 s | 4 s |", "|---|---|---|---|---|"]
    base = stat["trajectory_error_m"]
    for name in ("constant velocity", "CTRA"):
        lines.append(f"| {name} | " + " | ".join(fmt(v) for v in base[name].values()) + " |")
    for m in models:
        te = results[m]["trajectory_error_m"]
        lines.append(f"| {m}, most likely destination | " + " | ".join(fmt(v) for v in te["most likely destination"].values()) + " |")
        lines.append(f"| {m}, true destination | " + " | ".join(fmt(v) for v in te["true destination"].values()) + " |")
    lines.append("")

    for m in models:
        s = results[m]
        lines += [f"## Safety margins ({m})", "",
                  "Coverage: share of horizon steps where the true position was inside the margin "
                  "of the true destination's trajectory. Worst move: the lowest coverage of any move type.", "",
                  "| Policy | Coverage | Worst move | Mean margin (m) |", "|---|---|---|---|"]
        for pol in ("fixed", "pooled", "by_destination", "personal", "full"):
            if pol in s["coverage"]:
                lines.append(f"| {POLICY_LABELS[pol]} | {fmt(s['coverage'][pol], '{:.1%}')} | "
                             f"{fmt(s['coverage_by_move'][pol]['worst'], '{:.1%}')} | "
                             f"{fmt(s['mean_margin_m'][pol])} |")
        lines += ["", "| Coverage by move | " + " | ".join(MOVE_TYPES) + " |", "|---|" + "---|" * len(MOVE_TYPES)]
        for pol in ("fixed", "pooled", "by_destination", "personal", "full"):
            if pol in s["coverage_by_move"]:
                lines.append(f"| {POLICY_LABELS[pol]} | " + " | ".join(
                    fmt(s["coverage_by_move"][pol].get(mv), "{:.1%}") for mv in MOVE_TYPES) + " |")
        oc = s["overall_coverage"]
        lines += ["", f"Destination set as a whole (every destination in the set with its margin, failure "
                      f"responses on): {fmt(oc.get('all'), '{:.1%}')} of true positions covered "
                      f"({fmt(oc.get('high_risk'), '{:.1%}')} for high-risk vehicles).", ""]

    lines += ["## Prediction failures (statistical)", ""]
    f = stat["failures"]
    lines += ["| | |", "|---|---|"]
    for k, v in f["onsets"].items():
        lines.append(f"| {k.capitalize()} failures detected | {v} |")
    lines.append(f"| Vehicle-steps handed to worst-case reachability | {fmt(f['fallback_share'], '{:.1%}')} |")
    lines.append(f"| True hard brakes (below -3.5 m/s²) caught as speed failures within 1 s | "
                 f"{fmt(f['hard_brakes_caught'], '{:.1%}')} of {f['hard_brakes']} |")
    for k, r in f["response"].items():
        article = "an" if k[0] in "aeiou" else "a"
        lines.append(f"| Coverage in the 1.2 s after {article} {k} failure: with its response / without | "
                     f"{fmt(r['coverage_with'], '{:.1%}')} / {fmt(r['coverage_without'], '{:.1%}')} |")
    lines.append("")

    lab = stat["labels"]
    lines += ["## Learning without ground truth", "",
              "Each prediction's errors are filed under the destination the predictor decided the vehicle "
              "took, from its own observations. Agreement with the simulator's truth:", "",
              "| Decided by | Predictions | Agrees with truth |", "|---|---|---|"]
    for how, n in lab["how"].items():
        lines.append(f"| {how} | {n:,} | {fmt(lab['agree_when_seen'].get(how), '{:.1%}')} |")
    lines.append("")

    lines += ["## Per map", "", "| Map | Model | Coverage (full) | Mean margin (m) | Error at 4 s, most likely (m) |",
              "|---|---|---|---|---|"]
    for (mp, m), s in sorted(per_map.items()):
        lines.append(f"| {mp} | {m} | {fmt(s['coverage'].get('full'), '{:.1%}')} | "
                     f"{fmt(s['mean_margin_m'].get('full'))} | "
                     f"{fmt(s['trajectory_error_m']['most likely destination'].get('4 s'))} |")
    lines.append("")
    lines += ["## Compute", "", "| Model | Mean per planning step (ms) | 99th percentile (ms) |", "|---|---|---|"]
    for m in models:
        lines.append(f"| {m} | {fmt(results[m]['compute_ms_mean'], '{:.1f}')} | "
                     f"{fmt(results[m]['compute_ms_p99'], '{:.1f}')} |")
    lines.append("")
    return "\n".join(lines)


def curves(scores: dict) -> dict:
    """Coverage and mean margin per horizon step, per model and policy (kept in results.json)."""
    out = {}
    for model, sc in scores.items():
        out[model] = {}
        for pol in sc.policies:
            if (pol, "all") in sc.cov_hit:
                cov, mg = coverage_curves(sc, pol)
                out[model][pol] = {"coverage": [float(c) for c in cov], "margin": [float(m) for m in mg]}
    return out


def plot(results: dict, curve: dict, out: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    paths = []
    colours = {"fixed": "#9aa5b1", "pooled": "#f2a541", "by_destination": "#6fb07f", "personal": "#3b8bc2",
               "full": "#1d3f72"}
    s = results[MODEL_STAT]

    # 1. coverage per move type and policy
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [3, 1.3]})
    ax = axes[0]
    pols = [p for p in ("fixed", "pooled", "by_destination", "personal", "full") if p in s["coverage_by_move"]]
    width = 0.8 / len(pols)
    for i, pol in enumerate(pols):
        vals = [s["coverage_by_move"][pol].get(mv, np.nan) for mv in MOVE_TYPES]
        ax.bar(np.arange(len(MOVE_TYPES)) + (i - (len(pols) - 1) / 2) * width, vals, width,
               label=POLICY_LABELS[pol], color=colours[pol])
    lowest = min(v for pol in pols for v in s["coverage_by_move"][pol].values() if v == v)
    bottom = max(0.0, min(0.7, np.floor((lowest - 0.03) * 20) / 20))
    ax.axhline(0.95, color="#c0392b", lw=1, ls="--")
    ax.text(1.005, 0.95, "target\n95 %", color="#c0392b", fontsize=7, ha="left", va="center",
            transform=ax.get_yaxis_transform())
    ax.set_xticks(range(len(MOVE_TYPES)))
    ax.set_xticklabels([m.replace("lane_change_", "lane change\n").replace("_", " ") for m in MOVE_TYPES], fontsize=8)
    ax.set_ylim(bottom, 1.0)
    ax.set_ylabel("coverage")
    ax.set_title("Coverage of the true position, by move type", fontsize=10)
    ax.legend(fontsize=7, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    vals = [s["mean_margin_m"][p] for p in pols]
    bars = ax.bar(range(len(pols)), vals, color=[colours[p] for p in pols])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(pols)))
    ax.set_xticklabels([p.replace("by_destination", "per dest.") for p in pols], fontsize=7, rotation=20)
    ax.set_title("Mean margin (m)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    paths.append(os.path.join(out, "margin_coverage.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    if not curve:           # results saved before the curves were kept: the first figure only
        return paths

    # 2. coverage and margin over the horizon
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for pol in pols:
        cov, mg = np.array(curve[MODEL_STAT][pol]["coverage"]), np.array(curve[MODEL_STAT][pol]["margin"])
        t = 0.2 * np.arange(1, len(cov) + 1)
        axes[0].plot(t, cov, color=colours[pol], label=POLICY_LABELS[pol], lw=1.6)
        axes[1].plot(t, mg, color=colours[pol], lw=1.6)
    axes[0].axhline(0.95, color="#c0392b", lw=1, ls="--")
    axes[0].set_ylim(bottom, 1.0)
    axes[0].set_title("Coverage over the horizon", fontsize=10)
    axes[1].set_title("Mean margin over the horizon (m)", fontsize=10)
    for ax in axes:
        ax.set_xlabel("time ahead (s)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    paths.append(os.path.join(out, "margin_horizon.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 3. trajectory error against baselines, and what a better trajectory does to the margins
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    t = [1, 2, 3, 4]
    styles = [("constant velocity", s, "#9aa5b1", "--"), ("CTRA", s, "#f2a541", "--"),
              ("most likely destination", s, "#3b8bc2", "-")]
    for name, src, col, ls in styles:
        label = name if name != "most likely destination" else f"{MODEL_STAT} (most likely)"
        ax.plot(t, list(src["trajectory_error_m"][name].values()), ls, color=col, marker="o", label=label)
    if MODEL_NEURAL in results:
        n = results[MODEL_NEURAL]
        ax.plot(t, list(n["trajectory_error_m"]["most likely destination"].values()), "-", color="#1d3f72",
                marker="o", label=f"{MODEL_NEURAL} (most likely)")
    ax.set_xlabel("time ahead (s)")
    ax.set_ylabel("mean error (m)")
    ax.set_xticks(t)
    ax.set_title("Trajectory error", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    for model, col in ((MODEL_STAT, "#3b8bc2"), (MODEL_NEURAL, "#1d3f72")):
        if model in curve:
            mg = np.array(curve[model]["full"]["margin"])
            tt = 0.2 * np.arange(1, len(mg) + 1)
            ax.plot(tt, mg, color=col, lw=1.8,
                    label=f"{model} (coverage {results[model]['coverage']['full']:.1%})")
    ax.set_xlabel("time ahead (s)")
    ax.set_ylabel("mean margin (m)")
    ax.set_title("Learned margin (full method)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    paths.append(os.path.join(out, "trajectory_error.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", nargs="+", default=MAPS, help="built-in names, maps/ names (places) or .net.xml files")
    ap.add_argument("--calib-seeds", default="60-79", help="scenarios that only teach the memory")
    ap.add_argument("--test-seeds", default="100-139", help="scored scenarios")
    ap.add_argument("--neural", default=None, help="weights from train_neural_predictor.py, to compare")
    ap.add_argument("--background-every", type=int, default=1,
                    help="predict vehicles that are not high-risk every n-th step (PredictionConfig)")
    ap.add_argument("--cache", default=os.path.join("outputs", "prediction_runs"))
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel processes (default: all cores on built-in maps, at most 4 on real roads)")
    ap.add_argument("--out", default=os.path.join("outputs", "prediction_eval"))
    ap.add_argument("--replot", action="store_true", help="only redraw the figures from OUT/results.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.replot:
        with open(os.path.join(args.out, "results.json")) as fh:
            saved = json.load(fh)
        figs = plot(saved["results"], saved.get("curves", {}), args.out)
        print("redrew", ", ".join(os.path.basename(f) for f in figs))
        return
    t0 = time.time()
    workers = args.workers or default_workers(args.maps)

    calib, test = seed_range(args.calib_seeds), seed_range(args.test_seeds)
    if set(calib) & set(test):
        sys.exit("calibration and test seeds must not overlap")
    if args.neural:
        meta = json.loads(str(np.load(args.neural)["meta"]))
        trained = {}
        for item in meta.get("maps", []):
            name, _, seeds = item.partition(":")
            trained[name] = set(seed_range(seeds or str(meta.get("seeds", "0-59"))))
        if any(trained.get(m, set()) & (set(calib) | set(test)) for m in args.maps):
            print("warning: the network was trained on some of these scenarios")
    jobs = [(m, s, args.cache) for m in args.maps for s in calib + test]
    print(f"recording {len(jobs)} scenarios with {workers} processes (cached in {args.cache}) ...")
    run_jobs(_record_job, jobs, workers)
    print(f"  done in {time.time() - t0:.0f} s; replaying ...")

    models = [None] + ([args.neural] if args.neural else [])
    out = run_jobs(_replay_job, [(m, calib, test, args.cache, nn, args.background_every)
                                 for nn in models for m in args.maps], workers)
    scores: dict[str, Scores] = {}
    per_map = {}
    memory_stats = {}
    for map_name, model, sc, mem, secs in out:
        per_map[(map_name, model)] = summary(sc)
        memory_stats[f"{map_name} / {model}"] = mem
        if model not in scores:
            scores[model] = Scores(policies=sc.policies)
        scores[model].merge(sc)
    results = {m: summary(sc) for m, sc in scores.items()}
    curve = curves(scores)
    seconds = time.time() - t0

    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump({"maps": args.maps, "calibration_seeds": args.calib_seeds, "test_seeds": args.test_seeds,
                   "background_every": args.background_every, "results": results, "curves": curve,
                   "per_map": {f"{k[0]} / {k[1]}": v for k, v in per_map.items()},
                   "memory": memory_stats, "seconds": seconds}, fh, indent=1, default=float)
    text = report(results, per_map, args, seconds)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    figs = plot(results, curve, args.out)
    print(text)
    print("wrote", os.path.join(args.out, "results.md"), "and", ", ".join(os.path.basename(f) for f in figs))


if __name__ == "__main__":
    main()
