"""Map side of prediction: which lane a vehicle is on, which destinations it
may be heading for, and a reference path for each of them that is long
enough for the prediction horizon.

A destination's own path ends at the end of its exit lane, which on real
roads can be only a few metres past a junction. ``RouteIndex.path`` extends
it along the most likely continuation (straight on, biggest road) so a
trajectory can always be rolled out for the full horizon.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hpr.env.geometry import Path, wrap_angle
from hpr.env.lane_map import (LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, STRAIGHT, Destination, Lane,
                              LaneMap)

LANE_CHANGES = (LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT)


@dataclass
class LaneMatch:
    lane: Lane
    s: float          # arc length along the lane
    d: float          # signed lateral offset (m, + = left)
    heading_error: float


class PathSampler:
    """Fast, vectorised look-ups on one ``Path``: points, headings and normals at many ``s``."""

    __slots__ = ("path", "_s", "_x", "_y", "_head", "_last", "length", "v_curve_cache")

    def __init__(self, path: Path):
        self.path = path
        self._s = path.s
        self._x, self._y = path.points[:, 0], path.points[:, 1]
        d = path._seg_dir
        self._head = np.arctan2(d[:, 1], d[:, 0])
        self._last = len(self._head) - 1
        self.length = path.length
        self.v_curve_cache: dict = {}

    def xy(self, s: np.ndarray) -> np.ndarray:
        s = np.minimum(np.maximum(s, 0.0), self.length)
        return np.column_stack([np.interp(s, self._s, self._x), np.interp(s, self._s, self._y)])

    def heading(self, s: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self._s, np.minimum(np.maximum(s, 0.0), self.length), side="right") - 1
        return self._head[np.minimum(np.maximum(i, 0), self._last)]

    def pose(self, s: np.ndarray, d: np.ndarray | float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Points shifted sideways by ``d`` (+ = left) and the path heading there."""
        p = self.xy(s)
        h = self.heading(s)
        d = np.broadcast_to(np.asarray(d, dtype=float), h.shape)
        p = p + np.column_stack([-np.sin(h) * d, np.cos(h) * d])
        return p, h

    def bend_speed(self, lat_accel: float, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Speed at which each point (every ``step`` m) can be taken at ``lat_accel``
        (infinite on straight parts). Cached."""
        key = ("bend", lat_accel, step)
        hit = self.v_curve_cache.get(key)
        if hit is not None:
            return hit
        s = np.arange(0.0, self.length + step, step)
        k = np.abs(self.path.curvature_many(s, ds=2.0))
        v_k = np.where(k > 1e-3, np.sqrt(lat_accel / np.maximum(k, 1e-9)), np.inf)
        self.v_curve_cache[key] = (s, v_k)
        return s, v_k

    def curve_speed(self, lat_accel: float, decel: float, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Highest speed at each ``s`` (every ``step`` m) from which the driver can still slow
        down at ``decel`` for every later bend taken at ``lat_accel``. Cached."""
        key = (lat_accel, decel, step)
        hit = self.v_curve_cache.get(key)
        if hit is not None:
            return hit
        s, v_k = self.bend_speed(lat_accel, step)
        # backward pass: v(s) <= sqrt(v(s+step)^2 + 2 decel step)
        v = v_k.copy()
        for i in range(len(v) - 2, -1, -1):
            nxt = v[i + 1]
            if np.isfinite(nxt):
                v[i] = min(v[i], math.sqrt(nxt * nxt + 2.0 * decel * step))
        self.v_curve_cache[key] = (s, v)
        return s, v


    def curve_speed_list(self, lat_accel: float, decel: float, step: float = 1.0) -> tuple[list, list]:
        """``curve_speed`` as plain Python lists (quicker to index one value at a time)."""
        key = ("list", lat_accel, decel, step)
        hit = self.v_curve_cache.get(key)
        if hit is None:
            s, v = self.curve_speed(lat_accel, decel, step)
            hit = self.v_curve_cache[key] = (s.tolist(), v.tolist())
        return hit


class RouteIndex:
    """Lane matching, destination candidates and extended reference paths for one map."""

    def __init__(self, lane_map: LaneMap, extend: float = 80.0, match_heading: float = math.radians(50.0),
                 match_margin: float = 1.2):
        self.map = lane_map
        self.extend = extend
        self.match_heading = match_heading
        self.match_margin = match_margin
        self._paths: dict[str, PathSampler] = {}
        self._boxes: dict[str, tuple[float, float, float, float]] = {}
        self._through: dict[str, list[Destination]] = {}
        for d in lane_map.destinations.values():
            if d.move in LANE_CHANGES:
                continue
            for lid in d.lane_ids[1:-1]:
                self._through.setdefault(lid, []).append(d)

    # ------------------------------------------------------------ lanes
    def _box(self, lane: Lane) -> tuple[float, float, float, float]:
        p = lane.centerline.points
        box = (float(p[:, 0].min()), float(p[:, 0].max()), float(p[:, 1].min()), float(p[:, 1].max()))
        self._boxes[lane.id] = box
        return box

    def match(self, x: float, y: float, yaw: float, previous: str | None = None,
              hysteresis: float = 0.4) -> LaneMatch | None:
        """Lane the vehicle is on: the closest lane pointing its way, with a preference for
        the lane it was on before (and that lane's successors), so it does not flicker
        between overlapping junction lanes or at a lane boundary."""
        best = None
        prev_related: set[str] = set()
        if previous is not None and previous in self.map.lanes:
            prev_lane = self.map.lanes[previous]
            prev_related = {previous, *prev_lane.successors}
        boxes = self._boxes
        for lane in self.map.lanes_near(x, y):
            x0, x1, y0, y1 = boxes.get(lane.id) or self._box(lane)
            reach = lane.width / 2.0 + self.match_margin
            if x < x0 - reach or x > x1 + reach or y < y0 - reach or y > y1 + reach:
                continue            # the centreline is further than that everywhere
            s, d = lane.centerline.project(x, y)
            if abs(d) > lane.width / 2.0 + self.match_margin:
                continue
            he = wrap_angle(yaw - lane.centerline.heading_at(s))
            if abs(he) > self.match_heading:
                continue
            score = abs(d) - (hysteresis if lane.id in prev_related else 0.0)
            if best is None or score < best[0]:
                best = (score, LaneMatch(lane, s, d, he))
        return None if best is None else best[1]

    # ----------------------------------------------------- destinations
    def destinations_from(self, lane_id: str) -> list[Destination]:
        return self.map.destinations_from(lane_id)

    def through(self, lane_id: str) -> list[Destination]:
        """Destinations whose route runs through junction lane ``lane_id``."""
        return list(self._through.get(lane_id, ()))

    def candidates(self, match: LaneMatch, anchor: str | None) -> tuple[str | None, list[Destination]]:
        """``(anchor lane, destinations)`` for a vehicle on ``match``.

        On a normal lane the anchor is that lane and the candidates are its
        destinations. Inside a junction the anchor stays the lane the vehicle
        came from, and the candidates are its destinations through the junction;
        a vehicle first seen inside a junction gets every route through the
        lane it is on.
        """
        lane = match.lane
        if not lane.in_junction:
            return lane.id, self.destinations_from(lane.id)
        if anchor is not None:
            ds = [d for d in self.destinations_from(anchor)
                  if d.move not in LANE_CHANGES and len(d.lane_ids) > 1]
            if any(lane.id in d.lane_ids for d in ds):
                return anchor, ds
        return None, self.through(lane.id)

    # ------------------------------------------------------------ paths
    def path(self, dest: Destination) -> PathSampler:
        """Reference path of ``dest`` extended by ``extend`` metres along its most
        likely continuation (cached)."""
        hit = self._paths.get(dest.id)
        if hit is not None:
            return hit
        base = dest.path
        if dest.move in LANE_CHANGES:
            base = self.map.lanes[dest.lane_ids[-1]].centerline
        parts = [base]
        lane_id, total = dest.lane_ids[-1], 0.0
        seen = {lane_id}
        for _ in range(12):
            if total >= self.extend:
                break
            nxt = self._continuation(lane_id)
            if nxt is None:
                break
            new = [i for i in nxt.lane_ids[1:] if i not in seen]
            if not new:
                break
            parts.append(self.map.lane_path(new))
            seen.update(new)
            total += sum(self.map.lanes[i].length for i in new)
            lane_id = new[-1]
        if total < self.extend:
            # map edge: carry straight on
            last = Path.concat(parts)
            h = last.heading_at(last.length)
            end = last.end
            tail = Path([end, end + (self.extend - total) * np.array([math.cos(h), math.sin(h)])])
            parts.append(tail)
        sampler = PathSampler(Path.concat(parts))
        self._paths[dest.id] = sampler
        return sampler

    def _continuation(self, lane_id: str) -> Destination | None:
        """The most likely way on from the end of ``lane_id``: straight on, onto the biggest road."""
        options = [d for d in self.destinations_from(lane_id)
                   if d.move not in LANE_CHANGES and len(d.lane_ids) > 1]
        if not options:
            return None
        here = self.map.road_rank(lane_id)

        def key(d):
            return (d.move == STRAIGHT, self.map.road_rank(d.lane_ids[-1])[:2] >= here[:2],
                    self.map.road_rank(d.lane_ids[-1]))
        return max(options, key=key)


__all__ = ["LaneMatch", "PathSampler", "RouteIndex", "LANE_CHANGES"]
