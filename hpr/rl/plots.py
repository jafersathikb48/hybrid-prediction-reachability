"""Figures of the learning methods: learning curves, metrics side by side, and driven trajectories."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from hpr.env.geometry import box_corners

from .env import COLLISION, GOAL
from .evaluation import METRICS, learning_curve
from .methods import RL_METHODS
from .scenarios import MIX_NAMES

TEXT, TEXT_2, AXIS, GRID = "#191919", "#666666", "#bbbbbb", "#e6e6e6"
STANDING, MOVING = "#3d3d3d", "#8f8f8f"
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
           "#8a5a2b", "#1f9bb3")
PANEL = 1.35                                 # width over height of a trajectory panel
COLOURS = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(RL_METHODS)}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax, grid: str | None = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, length=3, labelsize=8)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def _save(fig, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    _plt().close(fig)
    return str(path)


# --------------------------------------------------------- learning curves
def plot_learning(agents, path, window: int = 100) -> str:
    """Reward and success rate over training, mean and spread over the training seeds."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    for method in dict.fromkeys(a.method for a in agents):
        curves = [learning_curve(a.folder, window) for a in agents if a.method == method]
        curves = [c for c in curves if len(c[0]) > window]
        if not curves:
            continue
        grid = np.linspace(max(c[0][window - 1] for c in curves), min(c[0][-1] for c in curves), 200)
        for ax, i, factor in ((axes[0], 1, 1.0), (axes[1], 2, 100.0)):
            vals = factor * np.array([np.interp(grid, c[0], c[i]) for c in curves])
            mean = vals.mean(axis=0)
            ax.plot(grid / 1e3, mean, color=COLOURS[method], lw=2, label=RL_METHODS[method].label)
            if len(curves) > 1:
                std = vals.std(axis=0, ddof=1)
                ax.fill_between(grid / 1e3, mean - std, mean + std, color=COLOURS[method], alpha=0.15, lw=0)
    axes[0].set_title("Episodic reward", loc="left", fontsize=10, color=TEXT)
    axes[1].set_title("Episodes that reach the goal (%)", loc="left", fontsize=10, color=TEXT)
    axes[1].set_ylim(0, 103)
    for ax in axes:
        ax.set_xlabel("training steps (thousands)", fontsize=8)
        _style(ax)
    if len({a.method for a in agents}) > 1:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6, frameon=False,
                   fontsize=8, labelcolor=TEXT)
    return _save(fig, path)


# ---------------------------------------------------------- metric charts
def plot_metrics(summary: dict, path, keys=("success", "collision", "reward", "min_gap")) -> str:
    """One panel per metric: a group of bars per obstacle mix, a bar per method."""
    plt = _plt()
    methods = list(summary)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3.4), layout="constrained")
    groups = (*MIX_NAMES, "all")
    width = min(0.8 / len(methods), 0.32)
    for ax, key in zip(np.atleast_1d(axes), keys):
        label, digits, factor = METRICS[key]
        for j, m in enumerate(methods):
            x = np.arange(len(groups)) + (j - (len(methods) - 1) / 2) * width
            vals = [summary[m].get(g, {}).get(key, (math.nan, 0.0)) for g in groups]
            mean, std = factor * np.array([v[0] for v in vals]), factor * np.array([v[1] for v in vals])
            ax.bar(x, mean, width * 0.92, color=COLOURS[m], label=RL_METHODS[m].label)
            spread = std if summary[m]["all"]["agents"] > 1 else 0.0 * std
            if spread.any():
                ax.errorbar(x, mean, yerr=spread, fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=2)
            if len(methods) <= 2:
                for q, v, top in zip(x, mean, mean + spread):
                    if math.isfinite(v):
                        ax.annotate(f"{v:.{digits}f}", (q, max(top, 0.0)), (0, 3), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=7, color=TEXT)
        ax.set_title(label, loc="left", fontsize=9.5, color=TEXT)
        ax.set_xticks(range(len(groups)), [g.replace("_", "\n") for g in groups])
        _style(ax)
        if key == "success":
            ax.set_ylim(0, 108)
        elif key == "collision":
            ax.set_ylim(0, max(5.0, ax.get_ylim()[1]))
    if len(methods) > 1:
        fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="outside lower center", ncol=len(methods),
                   frameon=False, fontsize=8, labelcolor=TEXT)
    return _save(fig, path)


# ------------------------------------------------------------ trajectories
def draw_trajectories(ax, lane_map, route, drives: dict, title: str = "") -> None:
    """The road from source to destination with the path each method drove.

    ``drives`` maps a method to ``(trace, outcome)``: the environment's trace and the episode's
    summary. Moving vehicles are drawn as in the first drive: a thin line for where they went, and
    their body where the ego came closest to them."""
    from matplotlib.patches import Polygon

    from hpr.env.render import draw_map
    lo, hi = route.min(axis=0) - 22.0, route.max(axis=0) + 22.0
    size = np.maximum(hi - lo, (hi - lo)[::-1] * (PANEL, 1.0 / PANEL))            # fill the panel
    lo, hi = (lo + hi - size) / 2, (lo + hi + size) / 2
    draw_map(ax, lane_map, region=(lo[0], hi[0], lo[1], hi[1]))
    first = next(iter(drives.values()))[0]
    tracks: dict[str, list] = {}
    for frame in first:
        ex, ey = frame["ego"][:2]
        for oid, kind, x, y, yaw, length, width in frame["obstacles"]:
            tracks.setdefault(oid, []).append((math.hypot(x - ex, y - ey), kind, x, y, yaw, length, width))
    for track in tracks.values():
        near = min(track, key=lambda q: q[0])
        if near[1] != "static":
            if near[0] > 25.0:
                continue
            xy = np.array([q[2:4] for q in track])
            ax.plot(xy[:, 0], xy[:, 1], color=MOVING, lw=0.8, alpha=0.7, zorder=3)
        ax.add_patch(Polygon(box_corners(*near[2:]), closed=True, fc=STANDING if near[1] == "static" else "white",
                             ec=STANDING if near[1] == "static" else MOVING, lw=0.8, zorder=4))
    for method, (trace, out) in drives.items():
        xy = np.array([f["ego"][:2] for f in trace])
        ax.plot(xy[:, 0], xy[:, 1], color="white", lw=3.6, zorder=5)
        ax.plot(xy[:, 0], xy[:, 1], color=COLOURS[method], lw=2.0, zorder=6)
        if out["outcome"] != GOAL:
            ax.plot(*xy[-1], marker="X" if out["outcome"] == COLLISION else "s", color=COLOURS[method], ms=9, mec="white",
                    mew=1.0, zorder=8)
    ax.plot(*route[0], marker="o", color=TEXT, ms=7, mec="white", mew=1.0, zorder=7)
    ax.plot(*route[-1], marker="*", color=TEXT, ms=13, mec="white", mew=0.8, zorder=7)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xlabel="", ylabel="metres")
    ax.yaxis.label.set(color=TEXT_2, fontsize=7)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7, colors=TEXT_2, length=2)
    for s in ax.spines.values():
        s.set_color(AXIS)
    ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)


def plot_trajectories(panels: list[dict], path) -> str:
    """One panel per episode: ``{"map", "route", "drives", "title"}`` (see ``draw_trajectories``)."""
    plt = _plt()
    from matplotlib.lines import Line2D
    cols = 2 if len(panels) > 1 else 1
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.6 * cols, (5.6 / PANEL + 0.25) * rows + 0.4), layout="constrained",
                             squeeze=False)
    for ax, p in zip(axes.flat, panels):
        draw_trajectories(ax, p["map"], p["route"], p["drives"], p["title"])
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    methods = list(dict.fromkeys(m for p in panels for m in p["drives"]))
    handles = [Line2D([], [], color=COLOURS[m], lw=2, label=RL_METHODS[m].label) for m in methods]
    handles += [Line2D([], [], ls="", marker="o", color=TEXT, label="source"),
                Line2D([], [], ls="", marker="*", ms=11, color=TEXT, label="destination"),
                Line2D([], [], ls="", marker="s", color=STANDING, label="static obstacle"),
                Line2D([], [], ls="-", lw=0.8, marker="s", mfc="white", color=MOVING, label="moving vehicle")]
    if any(out["outcome"] == COLLISION for p in panels for _, out in p["drives"].values()):
        handles.append(Line2D([], [], ls="", marker="X", ms=8, color=TEXT_2, label="collision"))
    if any(out["outcome"] not in (GOAL, COLLISION) for p in panels for _, out in p["drives"].values()):
        handles.append(Line2D([], [], ls="", marker="s", ms=8, color=TEXT_2, label="off road or out of time"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 6), frameon=False, fontsize=8,
               labelcolor=TEXT)
    return _save(fig, path)


__all__ = ["plot_learning", "plot_metrics", "plot_trajectories", "draw_trajectories", "COLOURS"]
