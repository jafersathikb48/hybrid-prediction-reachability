"""Test the prediction module on real traffic: Argoverse 2 motion forecasting.

    python scripts/get_argoverse.py --split train --count 34000      # about 9 GB
    python scripts/get_argoverse.py --split val                      # 6 GB
    python scripts/train_neural_predictor.py --argoverse outputs/argoverse2 --out outputs/argoverse2/neural.npz
    python scripts/evaluate_argoverse.py --neural outputs/argoverse2/neural.npz \\
        --simulated models/neural_predictor.npz

The first 5 s of each recording are observed and the next 6 s predicted. Margins are
learned on training recordings only and then tested, unchanged, on the validation
recordings (``hpr/benchmarks/forecasting.py`` explains the steps). Two tests:

* the benchmark's own: the one focal vehicle of each validation recording;
* everyday traffic: every vehicle in part of the recordings, with margins learned from
  every vehicle, the way the car learns them.

``--simulated`` also tries the network that was trained on simulated traffic, over the 4 s it
was made for, to see how much of what it learned there holds on real roads.

Writes results.md, results.json and figures to --out. Forecasts are kept in
<data>/forecasts, so only the first run is slow (about 45 minutes on four cores);
delete that folder after changing the prediction module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hpr.benchmarks.argoverse import load_recording, recordings  # noqa: E402
from hpr.benchmarks.forecasting import (ALL, FOCAL, POLICY_ORDER, accuracy, coverage, forecast,  # noqa: E402
                                        forecast_many, learn_margins, training_parts, warm_up)
from hpr.env.lane_map import MOVE_TYPES  # noqa: E402
from hpr.prediction import POLICIES, TrafficMemory  # noqa: E402

STATISTICAL, NEURAL = "statistical", "statistical + neural"
POLICY_LABELS = {"fixed": "Fixed (1 m + 0.5 m per second ahead)", "pooled": "One margin for all moves",
                 "by_destination": "Per type of move", "personal": "... scaled to the vehicle",
                 "full": "... with the adapted level (**used**)"}
LEARN_ALL = 1000                    # training recordings that teach the everyday-traffic margins


def cached_forecasts(folders, memory_path, which, weights, args, horizon: float = 6.0) -> list:
    """``forecast_many``, kept on disk by what it was made from."""
    key = hashlib.sha1("|".join([which, f"{horizon:g}", weights or "-", str(os.path.getmtime(weights)) if weights else "-",
                                 str(os.path.getmtime(memory_path)), *map(os.path.basename, folders)]).encode())
    path = os.path.join(args.data, "forecasts", key.hexdigest()[:16] + ".pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    t0 = time.time()
    out = forecast_many(folders, memory_path, which, weights, horizon, args.workers)
    print(f"  {len(folders):,} recordings, {which} vehicles, {'neural' if weights else 'statistical'}: "
          f"{len(out):,} forecasts in {time.time() - t0:.0f} s", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def warm_memory(folders, data: str, weights: str | None = None, horizon: float = 6.0) -> str:
    """The warmed-up memory for one model and horizon, made once per network."""
    name = "warm_up" if weights is None else "warm_up_" + os.path.splitext(os.path.basename(weights))[0]
    path = os.path.join(data, name + ("" if horizon == 6.0 else f"_{horizon:g}s") + ".npz")
    if not os.path.exists(path) or (weights and os.path.getmtime(path) < os.path.getmtime(weights)):
        warm_up(folders, horizon, weights).save(path)
    return path


def evaluate(args) -> tuple[dict, dict]:
    """All numbers of the report, and the learned memories per test and model."""
    first, learn, _ = training_parts(args.data)
    test = recordings(args.data, "val")[: args.recordings]
    if len(learn) < 100 or not test:
        sys.exit("no data: run scripts/get_argoverse.py for both splits first")
    results = {"recordings": {"warm_up": len(first), "learn": len(learn), "test": len(test)}, "models": {}}
    memories = {}
    for name, weights in ((STATISTICAL, None), (NEURAL, args.neural)):
        if name == NEURAL and not weights:
            continue
        memory_path = warm_memory(first, args.data, weights)
        focal_learn = cached_forecasts(learn, memory_path, FOCAL, weights, args)
        focal_test = cached_forecasts(test, memory_path, FOCAL, weights, args)
        all_learn = cached_forecasts(learn[:LEARN_ALL], memory_path, ALL, weights, args)
        all_test = cached_forecasts(test[: args.everyday], memory_path, ALL, weights, args)
        focal_memory, all_memory = learn_margins(focal_learn), learn_margins(all_learn)
        moving = [f for f in all_test if f.v0 > 1.0]
        memories[name] = {"focal": focal_memory, "everyday": all_memory}
        results["models"][name] = {
            "accuracy": {k: {"n": a.n, "ade": a.ade, "fde": a.fde, "miss": a.miss, "curve": a.curve.tolist()}
                         for k, a in accuracy(focal_test).items()},
            "focal": coverage(focal_test, focal_memory),
            "everyday": coverage(all_test, all_memory),
            "everyday_moving": coverage(moving, all_memory, ("full",)),
            "focal_with_everyday_margins": coverage(focal_test, all_memory, ("full",))}
    if args.simulated:
        memory_path = warm_memory(first, args.data, args.simulated, 4.0)
        short = cached_forecasts(test, memory_path, FOCAL, args.simulated, args, 4.0)
        results["simulated_network"] = accuracy(short)["k1"].curve.tolist()
    results["recordings"]["everyday"] = min(len(test), args.everyday)
    results["recordings"]["everyday_learn"] = min(len(learn), LEARN_ALL)
    return results, memories


# ------------------------------------------------------------------ report
def pct(v) -> str:
    return "–" if v is None or v != v else f"{v:.1%}"


def report(results: dict) -> str:
    rec, models = results["recordings"], results["models"]
    stat = models[STATISTICAL]
    n = stat["accuracy"]["k1"]["n"]
    lines = ["# Prediction on Argoverse 2", "",
             f"Real traffic from six American cities: 5 s observed, 6 s predicted. Tested on {n:,} focal vehicles "
             f"(cars, buses, motorcycles) from {rec['test']:,} validation recordings. Margins were learned on "
             f"{rec['learn']:,} other recordings from the training split and not changed during the test.", ""]

    lines += ["## Distance error (focal vehicles)", "",
              "ADE: average distance to the true position over the 6 s. FDE: distance at 6 s. Miss: more than 2 m off "
              "at 6 s.", "", "| Model | ADE (m) | FDE (m) | Miss rate | 1 s | 2 s | 3 s | 4 s | 5 s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def row(label, a):
        at = " | ".join(f"{a['curve'][10 * s - 1]:.2f}" for s in range(1, 6))
        return f"| {label} | {a['ade']:.2f} | {a['fde']:.2f} | {pct(a['miss'])} | {at} |"
    lines += [row("Constant velocity", stat["accuracy"]["cv"]),
              row("Constant turn rate and acceleration", stat["accuracy"]["ctra"])]
    for name, m in models.items():
        label = name.capitalize()
        lines += [row(f"{label}, most likely destination (K = 1)", m["accuracy"]["k1"]),
                  row(f"{label}, best of up to 6 destinations (K = 6)", m["accuracy"]["k6"]),
                  row(f"{label}, destination taken", m["accuracy"]["taken"])]
    lines.append("")

    if "simulated_network" in results:
        rows = [("Statistical", stat["accuracy"]["k1"]["curve"]),
                ("... with the network trained on simulated traffic", results["simulated_network"])]
        if NEURAL in models:
            rows.append(("... with the network trained on Argoverse 2", models[NEURAL]["accuracy"]["k1"]["curve"]))
        lines += ["**Simulated or real training traffic** (most likely destination, mean error in metres; the network "
                  "trained in simulation looks 4 s ahead):", "", "| Model | 1 s | 2 s | 3 s | 4 s |",
                  "|---|---:|---:|---:|---:|"]
        lines += [f"| {label} | " + " | ".join(f"{c[10 * s - 1]:.2f}" for s in range(1, 5)) + " |" for label, c in rows]
        lines.append("")

    for key, title in (("focal", "Learned margins (focal vehicles)"), ("everyday", "Learned margins (everyday traffic)")):
        lines += [f"## {title}", ""]
        if key == "everyday":
            lines += [f"Every vehicle in {rec['everyday']:,} validation recordings, with margins learned from every "
                      f"vehicle in {rec['everyday_learn']:,} training recordings.", ""]
        for name, m in models.items():
            c = m[key]
            lines += [f"**{name.capitalize()}.** Inside the margin of any destination passed on to planning: "
                      f"**{pct(c['set']['all'])}** of true positions (standard error {c['set_error']:.2%}, "
                      f"{c['forecasts']:,} vehicles, {c['set_size']:.2f} destinations on average).", "",
                      "| Margin | Coverage | Worst move (50 vehicles or more) | Mean margin (m) |", "|---|---:|---:|---:|"]
            for p in POLICY_ORDER:
                v = c["policies"][p]
                worst = min(x["coverage"] for x in v["moves"].values() if x["vehicles"] >= 50)
                lines.append(f"| {POLICY_LABELS[p]} | {pct(v['coverage'])} | {pct(worst)} | {v['margin']:.2f} |")
            full = c["policies"]["full"]
            lines += ["", "| Margin used | " + " | ".join(f"{s} s" for s in range(1, 7)) + " |", "|---|" + "---:|" * 6,
                      "| Coverage | " + " | ".join(pct(full["curve"][5 * s - 1]) for s in range(1, 7)) + " |",
                      "| Mean margin (m) | " + " | ".join(f"{full['margin_curve'][5 * s - 1]:.1f}" for s in range(1, 7)) + " |",
                      "", "| Type of move | Vehicles | Coverage | One margin for all | Mean margin (m) |",
                      "|---|---:|---:|---:|---:|"]
            for mv in MOVE_TYPES:
                if mv in full["moves"]:
                    v = full["moves"][mv]
                    lines.append(f"| {mv.replace('_', ' ').capitalize()} | {v['vehicles']:,} | {pct(v['coverage'])} | "
                                 f"{pct(c['policies']['pooled']['moves'][mv]['coverage'])} | {v['margin']:.2f} |")
            lines += ["", f"The tables above need a destination, so they leave out vehicles that followed none of their "
                      f"predicted paths ({pct(c['unexplained'])}) and vehicles on no lane, mostly parked "
                      f"({pct(c['off_map'])}); the share in bold counts both. Prediction not trusted, worst-case "
                      f"reachability used instead: {pct(c['fallback'])}.", ""]
    lines += ["## Other checks", "", "| Inside any passed-on margin | " + " | ".join(models) + " |",
              "|---|" + "---:|" * len(models)]
    for key, part, label in (
            ("everyday_moving", "all", "Everyday traffic, moving vehicles only"),
            ("everyday_moving", "predicted", "... those whose prediction is trusted"),
            ("everyday_moving", "worst case", "... those handed to worst-case reachability instead"),
            ("focal_with_everyday_margins", "all", "Focal vehicles, with margins learned from everyday traffic")):
        lines.append(f"| {label} | " + " | ".join(pct(m[key]["set"][part]) for m in models.values()) + " |")
    lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------- figures
COLOURS = {"cv": "#9aa5b1", "ctra": "#f2a541", STATISTICAL: "#3b8bc2", NEURAL: "#1d3f72"}


def _tidy(ax, title: str, xlabel: str | None = None) -> None:
    ax.set_title(title, fontsize=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)


def plot(results: dict, out: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    models = results["models"]
    paths = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    t = np.arange(1, 61) / 10.0
    stat = models[STATISTICAL]["accuracy"]
    axes[0].plot(t, stat["cv"]["curve"], "--", color=COLOURS["cv"], label="constant velocity")
    axes[0].plot(t, stat["ctra"]["curve"], "--", color=COLOURS["ctra"], label="constant turn rate, acceleration")
    k = np.arange(1, 31) * 0.2
    for name, m in models.items():
        axes[0].plot(t, m["accuracy"]["k1"]["curve"], color=COLOURS[name], label=name)
        full = m["focal"]["policies"]["full"]
        axes[1].plot(k, full["curve"], color=COLOURS[name], label=name)
        axes[2].plot(k, full["margin_curve"], color=COLOURS[name], label=name)
    fixed = models[STATISTICAL]["focal"]["policies"]["fixed"]
    axes[1].plot(k, fixed["curve"], "--", color=COLOURS["cv"], label="fixed margin (1 m + 0.5 m/s)")
    axes[2].plot(k, fixed["margin_curve"], "--", color=COLOURS["cv"])
    axes[1].axhline(0.95, color="#c0392b", lw=1, ls=":")
    axes[1].text(6.05, 0.95, "95%", color="#c0392b", fontsize=8, va="center")
    axes[1].set_ylim(0.3, 1.0)
    axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    _tidy(axes[0], "Mean distance error, most likely destination (m)", "time ahead (s)")
    _tidy(axes[1], "True position inside the margin", "time ahead (s)")
    _tidy(axes[2], "Mean margin (m)", "time ahead (s)")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].legend(fontsize=8, frameon=False, loc="lower left")
    for ax in (axes[0], axes[2]):
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    paths.append(os.path.join(out, "error_and_coverage.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def plot_examples(folders: list[str], memory_path: str, margins: TrafficMemory, weights: str | None,
                  out: str) -> str:
    """The first validation recording for each of four situations, with the predicted paths and margins."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Circle

    from hpr.benchmarks.forecasting import MARK
    from hpr.prediction.neural import NeuralTrajectoryModel

    memory = TrafficMemory.load(memory_path)
    wanted = {"straight": "Straight on", "left": "Left turn", "right": "Right turn",
              "lane_change_left": "Lane change to the left"}
    order = list(wanted)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    for folder in folders:
        if not wanted:
            break
        rec = load_recording(folder)
        memory.start_map(rec.id)
        model = NeuralTrajectoryModel(weights, rec.map) if weights else None
        made, predictor = forecast(rec, memory, FOCAL, model)
        if not made or made[0].realized is None or made[0].v0 < 3.0 or made[0].how == "most likely":
            continue
        f = made[0]
        move = f.moves[f.realized]
        if move not in wanted:
            continue
        ax = axes[order.index(move)]
        ax.set_title(wanted.pop(move), fontsize=10)
        for lane in rec.map.lanes.values():
            p = lane.centerline.points
            ax.plot(p[:, 0], p[:, 1], color="#d5dae0", lw=5, solid_capstyle="round", zorder=0)
        pending = predictor.tracks[rec.ids[rec.focal]].pending[-1]
        for j, m in reversed(list(enumerate(pending.modes))):
            if f.probs[j] < 0.03:
                continue
            margin, _ = margins.margins(None, m.dest.move, f.v0, f.scale, POLICIES["full"])
            for s in (5, 10, 15, 20):
                ax.add_patch(Circle(m.xy[s], margin[s], fc="#3b8bc2", ec="none", alpha=0.10, zorder=1))
            ax.plot(m.xy[:, 0], m.xy[:, 1], color="#3b8bc2", lw=1.6, zorder=3)
            ax.annotate(f"{f.probs[j]:.0%}", m.xy[-1], xytext=(6, 4 - 15 * j), textcoords="offset points", fontsize=8, color="#1d3f72", zorder=5,
                        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
        past, future = rec.xy[rec.focal, : MARK + 1], rec.xy[rec.focal, MARK:]
        ax.plot(past[:, 0], past[:, 1], color="#555", lw=2.2, zorder=4)
        ax.plot(future[:, 0], future[:, 1], color="#e07b00", lw=2.2, zorder=4)
        ax.plot(*past[-1], "o", color="#333", ms=5, zorder=6)
        shown = np.vstack([past, future, *[m.xy for j, m in enumerate(pending.modes) if f.probs[j] >= 0.03]])
        mid, half = (np.nanmin(shown, 0) + np.nanmax(shown, 0)) / 2, max(np.ptp(shown, axis=0)) / 2 + 8
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half, mid[1] + half)
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_color("#cccccc")
    handles = [plt.Line2D([], [], color="#555", lw=2.2), plt.Line2D([], [], color="#e07b00", lw=2.2),
               plt.Line2D([], [], color="#3b8bc2", lw=1.6), plt.Line2D([], [], color="#3b8bc2", lw=8, alpha=0.25)]
    fig.legend(handles, ["observed, 5 s", "what it did next, 6 s", "predicted destinations and their probability",
                         "learned margin 1 to 4 s ahead"], ncol=4, loc="lower center", fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    path = os.path.join(out, "examples.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join("outputs", "argoverse2"), help="folder of get_argoverse.py")
    ap.add_argument("--neural", default=None, help="weights from train_neural_predictor.py --argoverse, to compare")
    ap.add_argument("--simulated", default=None, help="weights of a network trained on simulated traffic, to compare")
    ap.add_argument("--recordings", type=int, default=None, help="validation recordings to test on (default: all)")
    ap.add_argument("--everyday", type=int, default=3000, help="of these, recordings scored on every vehicle")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=os.path.join("outputs", "argoverse_eval"))
    ap.add_argument("--replot", action="store_true", help="only write results.md and the curves from OUT/results.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    saved = os.path.join(args.out, "results.json")
    if args.replot:
        with open(saved) as fh:
            results = json.load(fh)
        figures = []
    else:
        results, memories = evaluate(args)
        with open(saved, "w") as fh:
            json.dump(results, fh, indent=1)
        name = NEURAL if args.neural else STATISTICAL
        figures = [plot_examples(recordings(args.data, "val"),
                                 warm_memory(training_parts(args.data)[0], args.data, args.neural),
                                 memories[name]["focal"], args.neural, args.out)]
    text = report(results)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    figures += plot(results, args.out)
    print(text)
    print("wrote", ", ".join([os.path.join(args.out, "results.md"), *figures]))


if __name__ == "__main__":
    main()
