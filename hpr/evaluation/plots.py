"""Charts of the end-to-end comparison (matplotlib, written as PNG)."""

from __future__ import annotations

import os

import numpy as np

from .methods import METHODS
from .runner import MODULES

TEXT, TEXT_2, AXIS, GRID = "#191919", "#666666", "#bbbbbb", "#e6e6e6"
OURS, OTHERS = "#1b64be", "#9aa5b1"
MODULE_COLOURS = {"screening": "#84b9f3", "prediction": "#257de0", "reachability": "#f47230", "planning": "#0aac23"}
MOVE_COLOURS = ["#1b64be", "#84b9f3", "#f47230", "#fbb315", "#0aac23", "#8f5ad1"]


def _style(ax, grid_axis: str | None = None) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, length=3)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def _legend(ax, ncol: int) -> None:
    ax.legend(ncol=ncol, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=8, labelcolor=TEXT,
              handlelength=1.2, borderaxespad=0.3)


def plot_all(summary: dict, out: str, prefix: str = "") -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    methods, totals = summary["methods"], summary["totals"]
    labels = [METHODS[m].label for m in methods]
    colours = [OURS if m == "hybrid" else OTHERS for m in methods]
    files = []

    def save(fig, name):
        path = os.path.join(out, prefix + name)
        fig.savefig(path)
        plt.close(fig)
        files.append(path)

    # 1. goal and collision rates with 95% intervals
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 0.9 + 0.42 * len(methods)), dpi=150, sharey=True)
    y = np.arange(len(methods))[::-1]
    for ax, key, title in ((axes[0], "goal", "drives that reached the goal"),
                           (axes[1], "collision", "drives with a collision")):
        vals = np.array([100 * totals[m][f"{key}_rate"] for m in methods])
        lo = np.array([100 * totals[m][f"{key}_ci"][0] for m in methods])
        hi = np.array([100 * totals[m][f"{key}_ci"][1] for m in methods])
        ax.barh(y, vals, color=colours, height=0.62, edgecolor="white", linewidth=2)
        ax.errorbar(vals, y, xerr=[vals - lo, hi - vals], fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=2.5)
        top = max(hi.max(), 1.0)
        for yi, v, h in zip(y, vals, hi):
            ax.text(h + top * 0.02, yi, f"{v:.1f}%", va="center", fontsize=7.5, color=TEXT)
        ax.set_xlim(0, top * 1.22 if key == "collision" else 112)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_xlabel(title)
        _style(ax, "x")
    axes[0].set_yticks(y, labels)
    fig.tight_layout()
    save(fig, "outcomes.png")

    # 2. safety against room: collision rate vs occupied area at 4 s
    if all("occupied_m2" in totals[m] for m in methods):
        fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
        xs = [totals[m]["occupied_m2"]["4 s"] for m in methods]
        ys = [100 * totals[m]["collision_rate"] for m in methods]
        ax.scatter(xs, ys, s=46, c=colours, zorder=3, edgecolors="white", linewidths=1)
        for x, yv, lab in zip(xs, ys, labels):
            ax.annotate(lab, (x, yv), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=TEXT)
        ax.set_xlabel("area occupied by obstacle sets 4 s ahead (m², inside the ego's reach)")
        ax.set_ylabel("drives with a collision")
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=1))
        ax.set_ylim(bottom=min(0.0, min(ys)) - 0.2, top=max(ys) * 1.25 + 0.5)
        pad = (max(xs) - min(xs)) * 0.15 + 1
        ax.set_xlim(min(xs) - pad, max(xs) + 2.2 * pad)
        ax.text(0.99, 0.02, "better: lower and further left", transform=ax.transAxes, ha="right", fontsize=7.5,
                color=TEXT_2)
        _style(ax, "both")
        fig.tight_layout()
        save(fig, "safety_and_room.png")

    # 3. coverage by move type for the methods that use prediction margins
    cov = [m for m in methods if "coverage" in totals[m]]
    if cov:
        moves = sorted({k for m in cov for k, n in totals[m]["checks_by_move"].items() if n >= 30})
        fig, ax = plt.subplots(figsize=(7.6, 3.4), dpi=150)
        x = np.arange(len(cov))
        w = 0.8 / max(len(moves), 1)
        for i, (mv, c) in enumerate(zip(moves, MOVE_COLOURS)):
            vals = [100 * totals[m]["coverage_by_move"].get(mv, np.nan) for m in cov]
            ax.bar(x + (i - (len(moves) - 1) / 2) * w, vals, w, color=c, label=mv.replace("_", " "),
                   edgecolor="white", linewidth=1)
        ax.axhline(95, color=TEXT_2, lw=1, ls="--")
        ax.text(len(cov) - 0.5, 95.4, "target 95%", ha="right", va="bottom", fontsize=7.5, color=TEXT_2)
        ax.set_xticks(x, [METHODS[m].label for m in cov])
        ax.set_ylim(50, 101)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_ylabel("steps within the margin")
        _legend(ax, min(len(moves), 6))
        _style(ax, "y")
        fig.tight_layout()
        save(fig, "coverage.png")

    # 4. compute per module
    fig, ax = plt.subplots(figsize=(7.6, 0.9 + 0.42 * len(methods)), dpi=150)
    left = np.zeros(len(methods))
    for mod in MODULES:
        vals = np.array([totals[m]["compute_ms"][mod] for m in methods])
        ax.barh(y, vals, left=left, color=MODULE_COLOURS[mod], label=mod, height=0.62, edgecolor="white",
                linewidth=1.5)
        left += vals
    for yi, m, tot in zip(y, methods, left):
        ax.text(tot + 1, yi, f"{tot:.0f} ms (p99 {totals[m]['compute_p99_ms']:.0f})", va="center", fontsize=7.5,
                color=TEXT)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, left.max() * 1.45)
    ax.set_xlabel("mean ms per planning step (the period is 200 ms)")
    _legend(ax, 4)
    _style(ax, "x")
    fig.tight_layout()
    save(fig, "compute.png")
    return files


__all__ = ["plot_all"]
