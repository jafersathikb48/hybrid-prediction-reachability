"""The ego's route as a reference for planning: progress, lanes alongside and speed limits.

The route is a chain of lane centrelines (from the mission, or the goal
destination's path). Planning works in route coordinates: ``s`` is the
distance along the route and ``d`` the sideways offset from it (+ = left).
For every metre of route, ``RouteReference`` knows

* which route lane it is on, whether that lane is inside a junction, its
  width and speed limit, and the route's curvature;
* the centre offsets of the other lanes in the same direction (from the
  lanes' left and right neighbours), so a lane change is a move to another
  offset, and the drivable corridor (outer edges of those lanes);
* the nearest lane of the oncoming direction, which the planner may borrow
  to pass a parked car when nothing else is free.

The route is extended in a straight line past its end so a full planning
horizon always fits; the goal stays at the original end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hpr.env.geometry import Path, wrap_angle
from hpr.env.lane_map import LaneMap

NO_LANE = np.nan


@dataclass
class Frenet:
    """Ego position in route coordinates."""

    s: float              # distance along the route (m)
    d: float              # sideways offset, + = left (m)
    heading_error: float  # ego heading minus route heading (rad)


def smooth_polyline(points: np.ndarray, sigma: float = 1.5, step: float = 0.5) -> np.ndarray:
    """The polyline resampled every ``step`` metres and smoothed with a Gaussian of width ``sigma`` (m).
    The ends stay where they are (the line is mirrored through them), so do straight lines."""
    pts = np.asarray(points, dtype=float)
    if sigma <= 0.0 or len(pts) < 3:
        return pts
    line = Path(pts)
    q = np.linspace(0.0, line.length, max(2, int(math.ceil(line.length / step)) + 1))
    xy = np.array([line.point_at(v) for v in q])
    m = min(int(math.ceil(3.0 * sigma / step)), len(xy) - 1)
    if m < 1:
        return xy
    pre = 2.0 * xy[0] - xy[1:m + 1][::-1]
    post = 2.0 * xy[-1] - xy[-m - 1:-1][::-1]
    ext = np.vstack([pre, xy, post])
    k = np.exp(-0.5 * (np.arange(-m, m + 1) * step / sigma) ** 2)
    k /= k.sum()
    return np.column_stack([np.convolve(ext[:, i], k, mode="valid") for i in (0, 1)])


def drivable_polyline(points: np.ndarray, sigma: float = 1.5, max_curvature: float = 0.21, step: float = 0.5,
                      wider: tuple = (1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0)) -> np.ndarray:
    """``smooth_polyline``, and where that is still too tight to steer round (a junction turn
    drawn tighter than the ego can turn), blended into a smoother version there only, the
    smallest one that brings the bend within ``max_curvature`` (1/m)."""
    base = smooth_polyline(points, sigma, step)
    if len(base) < 5 or sigma <= 0.0:
        return base

    def curvature(xy):
        line = Path(xy)
        return np.abs(line.curvature_many(np.linspace(0.0, line.length, len(xy)), ds=2.0))

    tight = curvature(base) > max_curvature
    if not tight.any():
        return base
    out = base
    for sg in wider:
        smooth = smooth_polyline(points, sg, step)
        if len(smooth) != len(base):
            break
        # blend weight: 1 over the tight stretch and the smoothing reach around it, easing off to 0
        reach = int(math.ceil(3.0 * sg / step))
        near = np.convolve(tight.astype(float), np.ones(2 * reach + 1), mode="same") > 0
        m = int(math.ceil(3.0 * sigma / step))
        k = np.exp(-0.5 * (np.arange(-m, m + 1) * step / sigma) ** 2)
        w = np.clip(np.convolve(near.astype(float), k / k.sum(), mode="same"), 0.0, 1.0)[:, None]
        out = (1.0 - w) * base + w * smooth
        if not (curvature(out) > max_curvature).any():
            break
    return out


def _segments_cross(a: np.ndarray, b: np.ndarray) -> bool:
    """Do polylines ``a`` and ``b`` (n, 2) cross anywhere away from their end points?"""
    p, r = a[:-1], np.diff(a, axis=0)
    q, t = b[:-1], np.diff(b, axis=0)
    cross = r[:, None, 0] * t[None, :, 1] - r[:, None, 1] * t[None, :, 0]
    qp = q[None, :, :] - p[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (qp[..., 0] * t[None, :, 1] - qp[..., 1] * t[None, :, 0]) / cross
        w = (qp[..., 0] * r[:, None, 1] - qp[..., 1] * r[:, None, 0]) / cross
    ok = (np.abs(cross) > 1e-9) & (u > 0.02) & (u < 0.98) & (w > 0.02) & (w < 0.98)
    return bool(ok.any())


def _alongside(line: Path, s: float, x: float, y: float, slack: float = 0.3) -> bool:
    """Is the point beside ``line``, whose nearest point is at ``s``, rather than before its start or
    past its end by more than ``slack`` metres? (Where one road joins the next, it is level with the end.)"""
    if 0.05 < s < line.length - 0.05:
        return True
    at_end = s > 0.5 * line.length
    ex, ey = line.end if at_end else line.start
    h = line.heading_at(line.length if at_end else 0.0)
    past = (x - ex) * math.cos(h) + (y - ey) * math.sin(h)
    return (past if at_end else -past) <= slack


_CONFLICTS: dict = {}


def conflicts(lane_map: LaneMap, lane_id: str) -> bool:
    """True when another junction lane crosses ``lane_id`` or joins the same exit from another
    approach (traffic from another arm can meet a car on it)."""
    key = (id(lane_map), lane_id)
    hit = _CONFLICTS.get(key)
    if hit is not None:
        return hit
    lane = lane_map.lanes[lane_id]
    pts = lane.centerline.points
    start, end = pts[0], pts[-1]
    lo, hi = pts.min(axis=0) - 1.0, pts.max(axis=0) + 1.0
    found = False
    for other in lane_map.lanes_near(float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2),
                                     radius=float(np.max(hi - lo)) / 2 + 5.0):
        if other.id == lane_id or not other.in_junction:
            continue
        op = other.centerline.points
        if (op.max(axis=0) < lo).any() or (op.min(axis=0) > hi).any():
            continue
        if np.linalg.norm(op[0] - start) < 1.0:
            continue                      # same entry: the road splitting, not crossing traffic
        if np.linalg.norm(op[-1] - end) < 1.0 or _segments_cross(pts, op):
            found = True
            break
    _CONFLICTS[key] = found
    return found


class RouteReference:
    """Route geometry and the lanes along it, sampled every ``step`` metres.

    Parameters
    ----------
    lane_map:  the road network
    route:     the route path (lane centrelines joined)
    lane_ids:  the route's lanes in order, when known (better junction handling);
               otherwise every station is matched to the nearest lane
    step:      station spacing (m)
    extend:    straight extension past the route end (m)
    max_side_lanes: lanes looked at on each side of the route lane
    smoothing: width (m) of the Gaussian that rounds the corners of the route polyline (road
               networks draw junction turns as a few straight pieces; the ego cannot steer round a
               corner, and paths offset from a cornered line get tighter still)
    max_curvature: bends still tighter than this (1/m) after that are smoothed further where they are
               (a turn drawn tighter than the ego can steer: it has to take it a little wider)
    """

    def __init__(self, lane_map: LaneMap, route: Path, lane_ids: list[str] | None = None,
                 step: float = 1.0, extend: float = 80.0, max_side_lanes: int = 3, smoothing: float = 1.5,
                 max_curvature: float = 0.21):
        self.map = lane_map
        self.route = route
        self.step = step
        h_end = route.heading_at(route.length)
        tail = route.end + extend * np.array([math.cos(h_end), math.sin(h_end)])
        self.path = Path(drivable_polyline(np.vstack([route.points, tail]), sigma=smoothing,
                                           max_curvature=max_curvature))
        self.goal_s = self.path.project(*route.end)[0]
        n = int(math.floor(self.path.length / step)) + 1
        self.s = np.arange(n) * step
        xy = np.array([self.path.point_at(q) for q in self.s])
        self.xy = xy
        self.heading = np.array([self.path.heading_at(q) for q in self.s])
        self.curvature = self.path.curvature_many(self.s, ds=2.0)
        self.lane_id: list[str | None] = [None] * n
        self.in_junction = np.zeros(n, dtype=bool)
        self.width = np.full(n, 3.5)
        self.speed_limit = np.full(n, 13.9)
        self.left_offsets: list[tuple[float, ...]] = [()] * n     # centres of lanes to the left (m, ascending)
        self.right_offsets: list[tuple[float, ...]] = [()] * n    # centres of lanes to the right (m, descending)
        self.left_edge = np.zeros(n)
        self.right_edge = np.zeros(n)
        self.oncoming = np.full(n, NO_LANE)       # centre offset of the nearest oncoming lane
        self.oncoming_width = np.full(n, NO_LANE)
        self.max_side_lanes = max_side_lanes
        self.crossing = np.zeros(n, dtype=bool)   # junction stations that other traffic crosses or merges into
        self._assign_lanes(lane_ids)
        self._side_lanes()
        self._crossings()

    # ------------------------------------------------------------ building
    def _assign_lanes(self, lane_ids: list[str] | None) -> None:
        m = self.map
        n = len(self.s)
        if lane_ids:
            # lane boundaries along the joined route, as Path.concat joins them
            bounds, s_acc, prev_end = [], 0.0, None
            for lid in lane_ids:
                c = m.lanes[lid].centerline
                if prev_end is not None:
                    gap = float(np.linalg.norm(c.points[0] - prev_end))
                    if gap > 1e-6:
                        s_acc += gap
                bounds.append((s_acc, s_acc + c.length, lid))
                s_acc += c.length
                prev_end = c.points[-1]
            j = 0
            for i, q in enumerate(self.s):
                while j + 1 < len(bounds) and q > bounds[j][1]:
                    j += 1
                self.lane_id[i] = bounds[j][2] if q <= self.goal_s + 1e-6 else None
        else:
            for i in range(n):
                if self.s[i] > self.goal_s + 1e-6:
                    break
                hit = m.nearest_lane(self.xy[i, 0], self.xy[i, 1], self.heading[i], math.radians(45.0))
                self.lane_id[i] = hit[0].id if hit is not None else None
        last = None
        for i in range(n):
            lid = self.lane_id[i]
            if lid is None:
                lid = last
            if lid is None:
                continue
            last = lid
            lane = m.lanes[lid]
            self.in_junction[i] = lane.in_junction and self.s[i] <= self.goal_s
            self.width[i] = lane.width
            self.speed_limit[i] = lane.speed_limit
        # stations before the first known lane take the first lane's values
        first = next((i for i in range(n) if self.lane_id[i] is not None), None)
        if first:
            self.width[:first] = self.width[first]
            self.speed_limit[:first] = self.speed_limit[first]

    def _crossings(self) -> None:
        """Mark the junction stations whose lane another junction lane crosses, or merges into
        from another arm. Junctions where the road only splits or joins its own lanes are left out:
        nobody comes across there."""
        m = self.map
        for lid in {self.lane_id[i] for i in np.nonzero(self.in_junction)[0]}:
            if lid is None or not conflicts(m, lid):
                continue
            self.crossing |= self.in_junction & np.array([x == lid for x in self.lane_id])

    def _side_lanes(self) -> None:
        """Centre offsets of the same-direction lanes beside the route, the corridor
        edges, and the nearest oncoming lane, station by station."""
        m = self.map
        cache: dict[tuple[str, str], object] = {}
        for i, lid in enumerate(self.lane_id):
            half = self.width[i] / 2.0
            left, right = [], []
            le, re = half, -half
            if lid is not None:          # junction lanes only have neighbours where whole roads cross in parallel
                x, y = self.xy[i]
                lane = m.lanes[lid]
                for attr, out in (("left_id", left), ("right_id", right)):
                    other, seen = lane, {lane.id}
                    for _ in range(self.max_side_lanes):
                        nid = getattr(other, attr)
                        if not nid or nid in seen:
                            break
                        seen.add(nid)
                        other = m.lanes[nid]
                        s_o, d_o = other.centerline.project(x, y)
                        if not _alongside(other.centerline, s_o, x, y):
                            break            # the neighbour does not run alongside here
                        off = -d_o           # route point relative to the lane -> lane relative to the route
                        if (attr == "left_id") != (off > 0):
                            break            # neighbour on the wrong side: inconsistent map, ignore it
                        out.append(off)
                        if attr == "left_id":
                            le = max(le, off + other.width / 2.0)
                        else:
                            re = min(re, off - other.width / 2.0)
            self.left_offsets[i] = tuple(left)
            self.right_offsets[i] = tuple(right)
            self.left_edge[i], self.right_edge[i] = le, re
        self._fill_gaps()
        for i, lid in enumerate(self.lane_id):
            if lid is not None and not self.in_junction[i]:
                self._oncoming_at(i, cache)

    def _fill_gaps(self, longest: float = 3.0) -> None:
        """Side lanes missing for no more than ``longest`` metres are there all the same: where two pieces
        of road join in a bend, the end of the neighbouring lane is not quite level with the route's.
        Without this the road would seem to narrow to one lane at such a joint."""
        n, most = len(self.s), max(1, int(round(longest / self.step)))
        for offsets, edges, side in ((self.left_offsets, self.left_edge, 1.0),
                                     (self.right_offsets, self.right_edge, -1.0)):
            for q in range(self.max_side_lanes):         # the q-th lane on this side, nearest first
                seen = [i for i in range(n) if len(offsets[i]) > q]
                for a, b in zip(seen, seen[1:]):
                    if not 1 < b - a <= most + 1:
                        continue
                    for k in range(a + 1, b):
                        if len(offsets[k]) == q:
                            w = (k - a) / (b - a)
                            centre = (1.0 - w) * offsets[a][q] + w * offsets[b][q]
                            offsets[k] = (*offsets[k], centre)
                            edges[k] = centre + side * self.width[k] / 2.0

    def _oncoming_at(self, i: int, cache: dict) -> None:
        """The oncoming lane next to the corridor, on the road-centre side."""
        side = -1.0 if self.map.traffic_side == "left" else 1.0    # road centre is to the right in India
        edge = self.right_edge[i] if side < 0 else self.left_edge[i]
        h = self.heading[i]
        nx, ny = -math.sin(h), math.cos(h)
        probe = edge + side * self.width[i] / 2.0
        px, py = self.xy[i, 0] + nx * probe, self.xy[i, 1] + ny * probe
        hit = self.map.nearest_lane(px, py, wrap_angle(h + math.pi), math.radians(30.0))
        if hit is None:
            return
        lane, s_o, d_o = hit
        if abs(d_o) > lane.width / 2.0 or lane.in_junction or s_o <= 0.5 or s_o >= lane.length - 0.5:
            return
        cx, cy = lane.centerline.point_at(s_o)
        off = (cx - self.xy[i, 0]) * nx + (cy - self.xy[i, 1]) * ny
        if abs(abs(off - edge) - lane.width / 2.0) > 1.0:
            return                   # not next to the corridor (median or gap between)
        self.oncoming[i] = off
        self.oncoming_width[i] = lane.width

    # ------------------------------------------------------------- queries
    def index(self, s) -> np.ndarray | int:
        """Station index at or before ``s`` (clamped)."""
        i = np.floor(np.asarray(s, dtype=float) / self.step).astype(int)
        return np.clip(i, 0, len(self.s) - 1)

    def nearest_station(self, xs, ys, reach: float = 12.0) -> np.ndarray:
        """Index of the route station nearest each point (``-1`` farther than ``reach``), from a
        grid built once per route: a lookup instead of a projection on every segment."""
        grid = getattr(self, "_grid", None)
        if grid is None or grid[3] != reach:
            grid = self._grid = self._build_grid(reach)
        lo, cell, idx, _ = grid
        cx = np.floor((np.asarray(xs, dtype=float) - lo[0]) / cell).astype(int)
        cy = np.floor((np.asarray(ys, dtype=float) - lo[1]) / cell).astype(int)
        ok = (cx >= 0) & (cx < idx.shape[0]) & (cy >= 0) & (cy < idx.shape[1])
        out = np.full(cx.shape, -1, dtype=int)
        out[ok] = idx[cx[ok], cy[ok]]
        return out

    def _build_grid(self, reach: float):
        lo = self.xy.min(axis=0) - reach
        span = self.xy.max(axis=0) + reach - lo
        cell = max(1.0, math.sqrt(span[0] * span[1] / 4.0e6))        # at most about 4 million cells
        shape = (int(span[0] // cell) + 1, int(span[1] // cell) + 1)
        r = int(math.ceil(reach / cell))
        ox, oy = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing="ij")
        ox, oy = ox.ravel(), oy.ravel()
        st = np.floor((self.xy - lo) / cell).astype(int)                         # (n, 2)
        gx = st[:, 0:1] + ox[None, :]
        gy = st[:, 1:2] + oy[None, :]
        dist = np.hypot(lo[0] + (gx + 0.5) * cell - self.xy[:, 0:1], lo[1] + (gy + 0.5) * cell - self.xy[:, 1:2])
        keep = (dist <= reach) & (gx >= 0) & (gx < shape[0]) & (gy >= 0) & (gy < shape[1])
        station = np.broadcast_to(np.arange(len(self.xy))[:, None], dist.shape)[keep]
        flat = gx[keep] * shape[1] + gy[keep]
        order = np.lexsort((dist[keep], flat))                                   # by cell, nearest first
        flat, station = flat[order], station[order]
        first = np.ones(len(flat), dtype=bool)
        first[1:] = flat[1:] != flat[:-1]
        idx = np.full(shape[0] * shape[1], -1, dtype=np.int32)
        idx[flat[first]] = station[first]
        return lo, cell, idx.reshape(shape), reach

    def locate(self, x: float, y: float, yaw: float, s_hint: float | None = None) -> Frenet:
        """Route coordinates of a pose. ``s_hint`` (the last known ``s``) keeps the
        search on the nearby part of the route, so routes that pass close to
        themselves are handled."""
        if s_hint is None:
            s, d = self.path.project(x, y)
        else:
            s, d = self.path.project_window(x, y, s_hint - 15.0, s_hint + 40.0)
            if abs(d) > 8.0:
                s, d = self.path.project(x, y)
        return Frenet(s, d, wrap_angle(yaw - self.path.heading_at(s)))

    def pose(self, s, d) -> tuple[np.ndarray, np.ndarray]:
        """Points (n, 2) and route headings (n,) at route coordinates ``(s, d)``."""
        s = np.asarray(s, dtype=float)
        d = np.asarray(d, dtype=float)
        sc = np.clip(s, 0.0, self.s[-1])
        x = np.interp(sc, self.s, self.xy[:, 0])
        y = np.interp(sc, self.s, self.xy[:, 1])
        h = np.interp(sc, self.s, np.unwrap(self.heading))
        return np.column_stack([x - np.sin(h) * d, y + np.cos(h) * d]), h

    def lane_targets(self, s: float, d_now: float) -> list[float]:
        """Centre offsets of the lanes the ego could aim for from station ``s``:
        the route lane, and the same-direction lanes beside it."""
        i = int(self.index(s))
        return [0.0, *self.left_offsets[i], *self.right_offsets[i]]

    def corridor(self, s, allow_oncoming: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Drivable offsets ``(right edge, left edge)`` at stations ``s``."""
        i = self.index(s)
        lo, hi = self.right_edge[i].copy(), self.left_edge[i].copy()
        if allow_oncoming:
            on = self.oncoming[i]
            ok = ~np.isnan(on)
            w = self.oncoming_width[i]
            lo = np.where(ok & (on < 0), np.minimum(lo, on - w / 2.0), lo)
            hi = np.where(ok & (on > 0), np.maximum(hi, on + w / 2.0), hi)
        return lo, hi

    def lane_at(self, s: float) -> str | None:
        i = int(self.index(s))
        lid = self.lane_id[i]
        while lid is None and i > 0:
            i -= 1
            lid = self.lane_id[i]
        return lid

    def remaining(self, s: float) -> float:
        return self.goal_s - s

    def __repr__(self) -> str:
        return f"RouteReference({self.goal_s:.0f} m, {len(self.s)} stations)"


__all__ = ["RouteReference", "Frenet", "smooth_polyline", "drivable_polyline", "conflicts"]
