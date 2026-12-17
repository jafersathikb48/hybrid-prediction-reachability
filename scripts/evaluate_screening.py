"""Measure obstacle screening on many random traffic scenarios.

Records random scenarios (in parallel), then scores the basic and the
tuned screening settings on exactly the same recordings, with and without
sensor noise. Writes a Markdown table, a JSON file and a figure.

Examples (PowerShell or any shell):

    python scripts/evaluate_screening.py                     # 25 runs per map, both sensor settings
    python scripts/evaluate_screening.py --runs 5            # quick check
    python scripts/evaluate_screening.py --sensor realistic --workers 8
    python scripts/evaluate_screening.py --maps sample_grid maps/avinashi_road_peelamedu.net.xml

Recordings are cached in the output folder, so re-scoring with other
settings later is fast; pass --fresh to record again.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hpr.env.generator import ScenarioConfig  # noqa: E402
from hpr.env.sensors import REALISTIC  # noqa: E402
from hpr.screening.evaluation import BASIC_CONFIG, evaluate, record_many  # noqa: E402
from hpr.screening.screener import ScreeningConfig  # noqa: E402

MAPS = ["sample_grid", "sample_area", "four_way_intersection", "straight_road"]
SETTINGS = {
    "basic": (BASIC_CONFIG, False),
    "tuned": (ScreeningConfig(), True),
}
ROWS = [
    ("moving_episodes", "Dangerous episodes (queue creeping left out)", "{:d}"),
    ("moving_recall", "... handled before the conflict", "{:.1%}"),
    ("episode_recall_1s", "... handled at least 1 s before (all episodes)", "{:.1%}"),
    ("recall", "Dangerous moving vehicle-steps flagged high-risk", "{:.1%}"),
    ("recall_imminent", "... when 2 s or less from the conflict", "{:.1%}"),
    ("imminent_steps", "... (number of such steps)", "{:d}"),
    ("median_lead", "Median warning time (s)", "{:.1f}"),
    ("unsafe_drops", "Dangerous vehicles wrongly dropped", "{:d}"),
    ("missed_low_risk", "Dangerous steps left low-risk", "{:.1%}"),
    ("vehicles_per_step", "Vehicles checked per step", "{:.1f}"),
    ("high_risk_per_step", "Vehicles sent to prediction per step", "{:.2f}"),
    ("dropped_share", "Checks dropped by the reach test", "{:.1%}"),
    ("false_alarm_rate", "High-risk labels that were false alarms", "{:.1%}"),
    ("compute_ms_mean", "Screening time per step, mean (ms)", "{:.2f}"),
    ("compute_ms_p99", "Screening time per step, 99th percentile (ms)", "{:.2f}"),
]


def plot(results: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    sensors = list(results)
    metrics = [("moving_recall", "Dangers handled in time", 1.0),
               ("recall_imminent", "Imminent moving dangers flagged", 1.0),
               ("high_risk_per_step", "Sent to prediction / step", None),
               ("false_alarm_rate", "False-alarm share", 1.0)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.2))
    colours = {"basic": "#9aa5b1", "tuned": "#1f77b4"}
    for ax, (key, title, top) in zip(axes, metrics):
        width = 0.38
        for i, name in enumerate(SETTINGS):
            vals = [results[s][name][key] for s in sensors]
            xs = [k + (i - 0.5) * width for k in range(len(sensors))]
            bars = ax.bar(xs, vals, width, label=name, color=colours[name])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}", ha="center",
                        va="bottom", fontsize=7)
        ax.set_xticks(range(len(sensors)))
        ax.set_xticklabels(sensors, fontsize=8)
        ax.set_title(title, fontsize=9)
        if top:
            ax.set_ylim(0, top * 1.12)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", nargs="+", default=MAPS, help="built-in names, maps/ names or .net.xml files")
    ap.add_argument("--runs", type=int, default=25, help="random scenarios per map")
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--sensor", choices=["realistic", "perfect", "both"], default="both")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: all cores)")
    ap.add_argument("--out", default=os.path.join("outputs", "screening_eval"))
    ap.add_argument("--fresh", action="store_true", help="ignore cached recordings")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    sensors = ["realistic", "perfect"] if args.sensor == "both" else [args.sensor]
    seeds = list(range(args.first_seed, args.first_seed + args.runs))
    results, lines = {}, []
    for sensor in sensors:
        cache = os.path.join(args.out, f"runs_{sensor}_{args.first_seed}_{args.runs}.pkl")
        if os.path.exists(cache) and not args.fresh:
            with open(cache, "rb") as f:
                runs = pickle.load(f)
            print(f"[{sensor}] loaded {len(runs)} recordings from {cache}")
        else:
            t0 = time.time()
            scenario = ScenarioConfig(sensor=REALISTIC if sensor == "realistic" else None)
            runs = record_many(args.maps, seeds, scenario, workers=args.workers)
            with open(cache, "wb") as f:
                pickle.dump(runs, f)
            print(f"[{sensor}] recorded {len(runs)} runs in {time.time() - t0:.0f} s")
        results[sensor] = {}
        for name, (config, use_route) in SETTINGS.items():
            summary, _ = evaluate(runs, config, use_route=use_route)
            results[sensor][name] = asdict(summary)
        r = results[sensor]
        minutes = r["tuned"]["sim_minutes"]
        lines += [f"### Sensor: {sensor}", "",
                  f"{r['tuned']['runs']} runs, {minutes:.0f} simulated minutes, maps: {', '.join(args.maps)}", "",
                  "| Measure | Basic | Tuned |", "|---|---:|---:|"]
        for key, label, fmt in ROWS:
            lines.append(f"| {label} | {fmt.format(r['basic'][key])} | {fmt.format(r['tuned'][key])} |")
        lines.append("")

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    plot(results, os.path.join(args.out, "results.png"))
    print("\n".join(lines))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
