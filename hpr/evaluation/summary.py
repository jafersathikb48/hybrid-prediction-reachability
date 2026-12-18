"""Totals, confidence intervals and the comparison report over many drives."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .methods import METHODS
from .runner import AREA_STEPS, MODULES

MIN_DEST_CHECKS = 20         # destinations with fewer checked predictions are left out of the spread


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a rate ``k / n``."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _merge(rows: list[dict], key: str) -> dict:
    out = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        for k, v in r.get(key, {}).items():
            for i in range(3):
                out[k][i] += v[i]
    return dict(out)


def summarise(rows: list[dict]) -> dict:
    """Rates and means over the drives of one method."""
    n = len(rows)
    if not n:
        return {}
    goal = sum(r["outcome"] == "goal" for r in rows)
    hit = sum(r["outcome"] == "collision" for r in rows)
    out = {
        "drives": n,
        "goal_rate": goal / n, "goal_ci": wilson(goal, n),
        "collision_rate": hit / n, "collision_ci": wilson(hit, n),
        "timeout_rate": sum(r["outcome"] == "timeout" for r in rows) / n,
        "completion": float(np.mean([r["completion"] for r in rows])),
        "collisions_by_kind": {},
        "min_gap_p5": float(np.percentile([min(r["min_gap"], 50.0) for r in rows], 5)),
        "mean_speed": float(np.mean([r["mean_speed"] for r in rows])),
        "stopped_share": float(np.mean([r["stopped_share"] for r in rows])),
        "hard_brakes_per_km": 1000.0 * sum(r["hard_brakes"] for r in rows)
        / max(sum(r["progress"] for r in rows), 1.0),
        "rms_jerk": float(np.mean([r["rms_jerk"] for r in rows])),
        "high_risk": float(np.mean([r["high_risk"] for r in rows])),
        "status": {k: float(np.mean([r["status"].get(k, 0.0) for r in rows])) for k in rows[0]["status"]},
    }
    for r in rows:
        if r["collision_kind"]:
            out["collisions_by_kind"][r["collision_kind"]] = out["collisions_by_kind"].get(r["collision_kind"], 0) + 1
    # compute: mean over all steps, 99th percentile over all steps
    samples = np.concatenate([np.asarray(r["compute_samples"], float) for r in rows if r["compute_samples"]])
    steps = np.array([r["steps"] for r in rows], float)
    out["compute_ms"] = {m: float(np.average([r["compute_ms"][m][0] for r in rows], weights=steps))
                         for m in (*MODULES, "total")}
    out["compute_p99_ms"] = float(np.percentile(samples, 99)) if len(samples) else 0.0
    out["compute_max_ms"] = float(samples.max()) if len(samples) else 0.0
    out["over_period"] = float(np.mean(samples > 200.0)) if len(samples) else 0.0
    # set size
    n_area = sum(r["area_samples"] for r in rows)
    if n_area:
        occ = np.sum([r["occupied_m2"] for r in rows], axis=0)
        reach = np.sum([r["reach_m2"] for r in rows], axis=0)
        labels = [f"{(k + 1) * 0.2:.0f} s" for k in AREA_STEPS]
        out["occupied_m2"] = dict(zip(labels, (occ / n_area).tolist()))
        out["occupied_share"] = dict(zip(labels, (occ / np.maximum(reach, 1e-9)).tolist()))
    # coverage
    dest = _merge(rows, "coverage_dest")
    if dest:
        move = _merge(rows, "coverage_move")
        cov = sum(v[0] for v in dest.values())
        obs = sum(v[1] for v in dest.values())
        out["coverage"] = cov / max(obs, 1)
        out["coverage_by_move"] = {k: v[0] / max(v[1], 1) for k, v in sorted(move.items())}
        out["checks_by_move"] = {k: v[2] for k, v in sorted(move.items())}
        per = np.array([v[0] / v[1] for v in dest.values() if v[2] >= MIN_DEST_CHECKS and v[1]])
        out["destinations"] = len(per)
        if len(per):
            out["dest_coverage_p10"] = float(np.percentile(per, 10))
            out["dest_coverage_min"] = float(per.min())
            out["dest_at_least_90"] = float(np.mean(per >= 0.90))
        steps_cov = np.sum([r["coverage_step"] for r in rows if r["coverage_step"]], axis=0)
        out["coverage_by_step"] = (steps_cov[:, 0] / np.maximum(steps_cov[:, 1], 1)).tolist()
        margins = [r["margin_m"] for r in rows if r["margin_m"]]
        if margins:
            out["margin_m"] = dict(zip(("1 s", "2 s", "3 s", "4 s"), np.mean(margins, axis=0).tolist()))
        cold = np.sum([r["cold_start"] for r in rows], axis=0)
        out["cold_start_share"] = float(cold[0] / max(cold[1], 1))
    return out


def paired(rows: list[dict], method: str, against: str = "hybrid") -> dict:
    """Drive-by-drive comparison on the scenarios both methods drove."""
    a = {(r["map"], r["seed"]): r for r in rows if r["method"] == against}
    b = {(r["map"], r["seed"]): r for r in rows if r["method"] == method}
    both = sorted(set(a) & set(b))
    out = {"drives": len(both), "only_ours_collided": 0, "only_theirs_collided": 0,
           "only_ours_reached": 0, "only_theirs_reached": 0}
    for k in both:
        ca, cb = a[k]["outcome"] == "collision", b[k]["outcome"] == "collision"
        ga, gb = a[k]["outcome"] == "goal", b[k]["outcome"] == "goal"
        out["only_ours_collided"] += ca and not cb
        out["only_theirs_collided"] += cb and not ca
        out["only_ours_reached"] += ga and not gb
        out["only_theirs_reached"] += gb and not ga
    return out


def summarise_all(rows: list[dict]) -> dict:
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    maps = list(dict.fromkeys(r["map"] for r in rows))
    return {
        "methods": methods,
        "maps": maps,
        "totals": {m: summarise([r for r in rows if r["method"] == m]) for m in methods},
        "per_map": {mp: {m: summarise([r for r in rows if r["method"] == m and r["map"] == mp]) for m in methods}
                    for mp in maps},
        "paired": {m: paired(rows, m) for m in methods if m != "hybrid"} if "hybrid" in methods else {},
    }


# ------------------------------------------------------------------ report
def _pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100.0 * x:.{digits}f}%"


def _ci(lo_hi) -> str:
    lo, hi = lo_hi
    return f"{100 * lo:.1f} to {100 * hi:.1f}"


def report(summary: dict, header: str) -> str:
    methods, totals = summary["methods"], summary["totals"]
    label = {m: METHODS[m].label for m in methods}
    t = [totals[m] for m in methods]
    head = "| | " + " | ".join(label[m] for m in methods) + " |"
    sep = "|---|" + "---|" * len(methods)

    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(s) for s in t) + " |"

    lines = ["# End-to-end comparison", "", header, "",
             "Every method drives the same scenarios with the same tracking, planner and controller; "
             "only the way obstacle sets are made changes (see `hpr/evaluation/methods.py`).", "",
             "## Outcome and safety", "", head, sep,
             row("Drives", lambda s: str(s["drives"])),
             row("Reached the goal", lambda s: _pct(s["goal_rate"])),
             row("  95% interval", lambda s: _ci(s["goal_ci"])),
             row("Collisions (share of drives)", lambda s: _pct(s["collision_rate"])),
             row("  95% interval", lambda s: _ci(s["collision_ci"])),
             row("Timed out", lambda s: _pct(s["timeout_rate"])),
             row("Route driven", lambda s: _pct(s["completion"])),
             row("Smallest true gap, 5th percentile", lambda s: f"{s['min_gap_p5']:.2f} m"),
             row("Mean speed", lambda s: f"{3.6 * s['mean_speed']:.1f} km/h"),
             row("Time stopped", lambda s: _pct(s["stopped_share"])),
             row("Hard brakes per km", lambda s: f"{s['hard_brakes_per_km']:.1f}"),
             row("RMS jerk", lambda s: f"{s['rms_jerk']:.2f} m/s³"),
             row("Fallback steps (nothing safe)", lambda s: _pct(s["status"].get("fallback"))),
             ""]
    kinds = [(label[m], totals[m]["collisions_by_kind"]) for m in methods if totals[m]["collisions_by_kind"]]
    if kinds:
        lines += ["Collisions by kind: " + "; ".join(f"{n}: " + ", ".join(f"{k} {v}" for k, v in d.items())
                                                     for n, d in kinds) + ".", ""]
    if summary["paired"]:
        lines += ["## Drive by drive against the hybrid method", "",
                  "| Method | drives | collided, hybrid did not | hybrid collided, it did not | "
                  "reached the goal, hybrid did not | hybrid reached the goal, it did not |",
                  "|---|---|---|---|---|---|"]
        for m, p in summary["paired"].items():
            lines.append(f"| {label[m]} | {p['drives']} | {p['only_theirs_collided']} | {p['only_ours_collided']} | "
                         f"{p['only_theirs_reached']} | {p['only_ours_reached']} |")
        lines.append("")
    steps = list(t[0].get("occupied_m2", {}).keys())
    if steps:
        lines += ["## Set size", "",
                  "Area inside the ego's own reachable area that obstacle sets occupy (mean over planning steps, "
                  "sampled every second). Smaller leaves the planner more room; it counts only together "
                  "with the collision rate.", "", head, sep]
        for st in steps:
            lines.append(row(f"Occupied at {st}", lambda s, st=st: f"{s['occupied_m2'][st]:.1f} m² "
                                                                 f"({_pct(s['occupied_share'][st], 0)})"))
        lines += [row("Vehicles sent to prediction per step", lambda s: f"{s['high_risk']:.1f}"), ""]
    cov_methods = [m for m in methods if "coverage" in totals[m]]
    if cov_methods:
        moves = sorted({k for m in cov_methods for k in totals[m]["coverage_by_move"]})
        ch = "| | " + " | ".join(label[m] for m in cov_methods) + " |"
        cs = "|---|" + "---|" * len(cov_methods)
        lines += ["## Prediction coverage", "",
                  "Share of horizon steps (0.2 to 4 s) where a vehicle stayed within the margin of the destination "
                  "it really took; the target is 95%. Constant velocity and worst case do not size their sets "
                  "with these margins, so they are not listed.", "", ch, cs]

        def crow(name, fn):
            return f"| {name} | " + " | ".join(fn(totals[m]) for m in cov_methods) + " |"

        lines.append(crow("All checked predictions", lambda s: _pct(s["coverage"])))
        for mv in moves:
            lines.append(crow(f"  {mv.replace('_', ' ')}", lambda s, mv=mv: (
                f"{_pct(s['coverage_by_move'][mv])} ({s['checks_by_move'][mv]})" if mv in s["coverage_by_move"]
                else "n/a")))
        lines += [crow(f"Destinations (with {MIN_DEST_CHECKS}+ checks)", lambda s: str(s["destinations"])),
                  crow("  worst 10% of destinations, coverage", lambda s: _pct(s.get("dest_coverage_p10"))),
                  crow("  worst destination", lambda s: _pct(s.get("dest_coverage_min"))),
                  crow("  destinations at 90% or more", lambda s: _pct(s.get("dest_at_least_90"))),
                  crow("Coverage at 1 s / 4 s ahead", lambda s: f"{_pct(s['coverage_by_step'][4])} / "
                                                                 f"{_pct(s['coverage_by_step'][-1])}"),
                  crow("Mean margin at 1 s / 4 s", lambda s: (
                      f"{s['margin_m']['1 s']:.2f} / {s['margin_m']['4 s']:.2f} m" if "margin_m" in s else "n/a")),
                  crow("Predictions on the cold-start margin", lambda s: _pct(s["cold_start_share"])), ""]
    lines += ["## Compute per planning step", "", head, sep]
    for mod in (*MODULES, "total"):
        lines.append(row(mod, lambda s, mod=mod: f"{s['compute_ms'][mod]:.1f} ms"))
    lines += [row("total, 99th percentile", lambda s: f"{s['compute_p99_ms']:.0f} ms"),
              row("total, slowest step", lambda s: f"{s['compute_max_ms']:.0f} ms"),
              row("steps over the 200 ms period", lambda s: _pct(s["over_period"], 2)), ""]
    lines += ["## Per map", "", "| Map | method | goal | collisions | route driven | occupied at 4 s | "
              "coverage | total compute |", "|---|---|---|---|---|---|---|---|"]
    for mp, per in summary["per_map"].items():
        for m in methods:
            s = per[m]
            occ = s.get("occupied_m2", {}).get("4 s")
            lines.append(f"| {mp} | {label[m]} | {_pct(s['goal_rate'])} | {_pct(s['collision_rate'])} | "
                         f"{_pct(s['completion'])} | {'n/a' if occ is None else f'{occ:.0f} m²'} | "
                         f"{_pct(s.get('coverage'))} | {s['compute_ms']['total']:.0f} ms |")
    lines.append("")
    return "\n".join(lines)


__all__ = ["wilson", "summarise", "summarise_all", "paired", "report"]
