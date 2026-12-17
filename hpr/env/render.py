"""Matplotlib drawing and animation for the 2D simulator."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from matplotlib import animation
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon

from .geometry import box_corners
from .lane_map import LaneMap

ROAD = "#d9d9d9"
LANE_LINE = "#ffffff"
EGO = "#1f77b4"
VEHICLE = "#ff7f0e"
STATIC = "#555555"
COLLISION = "#d62728"

MOVE_COLOURS = {"straight": "#2ca02c", "left": "#9467bd", "right": "#8c564b",
                "lane_change_left": "#17becf", "lane_change_right": "#e377c2", "u_turn": "#7f7f7f"}


def draw_map(ax, lane_map: LaneMap, show_ids: bool = False, destinations_from: str | None = None):
    """Draw road surface, lane edges and (optionally) one lane's destinations."""
    for lane in lane_map.lanes.values():
        left = lane.centerline.offset(lane.width / 2.0)
        right = lane.centerline.offset(-lane.width / 2.0)
        ax.add_patch(Polygon(np.vstack([left, right[::-1]]), closed=True, fc=ROAD, ec="none", zorder=0))
    for lane in lane_map.lanes.values():
        if lane.in_junction:
            continue
        for d in (lane.width / 2.0, -lane.width / 2.0):
            edge = lane.centerline.offset(d)
            ax.plot(edge[:, 0], edge[:, 1], color=LANE_LINE, lw=1.0, ls=(0, (6, 6)), zorder=1)
        c = lane.centerline.points
        mid = len(c) // 2
        if mid + 1 < len(c):
            ax.annotate("", xy=c[mid + 1], xytext=c[mid],
                        arrowprops=dict(arrowstyle="->", color="#999999", lw=1.0), zorder=1)
        if show_ids:
            ax.text(*lane.centerline.point_at(lane.length * 0.25), lane.id, fontsize=6, color="#666666")
    if destinations_from:
        for d in lane_map.destinations_from(destinations_from):
            p = d.path.points
            ax.plot(p[:, 0], p[:, 1], color=MOVE_COLOURS.get(d.move, "k"), lw=1.5, alpha=0.8,
                    label=d.move, zorder=2)
        ax.legend(loc="upper right", fontsize=7)
    x0, x1, y0, y1 = lane_map.bounds()
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def _box(ax, s, colour, z=4):
    poly = Polygon(box_corners(s.x, s.y, s.yaw, s.length, s.width), closed=True,
                   fc=colour, ec="black", lw=0.6, zorder=z)
    ax.add_patch(poly)
    return poly


def plot_snapshot(sim, path: str | None = None, frames: Sequence[int] | None = None,
                  show_destinations: bool = False):
    """Static figure: map, ego trail and ego/obstacle boxes at a few instants."""
    fig, ax = plt.subplots(figsize=(13, 3.2) if sim.lane_map.name == "straight_road" else (8, 8))
    ego_lane = None
    if show_destinations and sim.goal.destination_id:
        ego_lane = sim.lane_map.destinations[sim.goal.destination_id].from_lane
    draw_map(ax, sim.lane_map, destinations_from=ego_lane)
    h = sim.history
    trail = np.array([[f.ego.x, f.ego.y] for f in h])
    ax.plot(trail[:, 0], trail[:, 1], color=EGO, lw=1.5, zorder=3, label="ego path")
    idx = frames if frames is not None else np.linspace(0, len(h) - 1, 5).astype(int)
    for k, i in enumerate(idx):
        alpha = 0.25 + 0.75 * (k + 1) / len(idx)
        f = h[i]
        _box(ax, f.ego, EGO).set_alpha(alpha)
        for o in f.obstacles:
            _box(ax, o, STATIC if o.kind == "static" else VEHICLE).set_alpha(alpha)
    for t, oid in sim.collisions[:1]:
        f = min(h, key=lambda fr: abs(fr.time - t))
        ax.plot(f.ego.x, f.ego.y, "x", color=COLLISION, ms=14, mew=3, zorder=6)
    ax.set_title(f"{sim.name}: t = 0 to {h[-1].time:.1f} s, "
                 f"{'collision' if sim.collisions else 'no collision'}")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def animate(sim, path: str | None = None, fps: int = 20, every: int = 1, follow: bool | None = None):
    """Animate ``sim.history``. Saves a .gif (needs only Pillow) or .mp4 (needs ffmpeg)."""
    h = sim.history[::every]
    is_road = sim.lane_map.name == "straight_road"
    follow = is_road if follow is None else follow
    fig, ax = plt.subplots(figsize=(10, 4.5) if is_road else (7, 7))
    draw_map(ax, sim.lane_map)
    title = ax.set_title("")
    (trail_line,) = ax.plot([], [], color=EGO, lw=1.2, zorder=3)
    patches: list = []
    trail: list = []
    _, _, y0, y1 = sim.lane_map.bounds()

    def frame(i):
        for p in patches:
            p.remove()
        patches.clear()
        f = h[i]
        trail.append((f.ego.x, f.ego.y))
        t = np.array(trail)
        trail_line.set_data(t[:, 0], t[:, 1])
        hit = any(ct <= f.time + 1e-6 for ct, _ in sim.collisions)
        patches.append(_box(ax, f.ego, COLLISION if hit else EGO, z=5))
        for o in f.obstacles:
            patches.append(_box(ax, o, STATIC if o.kind == "static" else VEHICLE))
        if follow:
            ax.set_xlim(f.ego.x - 30, f.ego.x + 70)
            ax.set_ylim(y0, y1)
        title.set_text(f"{sim.name}   t = {f.time:4.1f} s   v = {f.ego.v * 3.6:4.1f} km/h"
                       f"   steer = {np.degrees(f.ego.steer):5.1f} deg   accel = {f.ego.accel:5.2f} m/s²")
        return patches + [trail_line, title]

    anim = animation.FuncAnimation(fig, frame, frames=len(h), interval=1000 / fps, blit=False)
    if path:
        writer = animation.PillowWriter(fps=fps) if path.lower().endswith(".gif") else None
        anim.save(path, writer=writer, dpi=80)
    return anim
