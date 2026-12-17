"""Lane map: lanes, their connections and the destinations a vehicle can take.

The same structure is produced by the built-in test maps (``maps.py``) and,
later, by the real-road loader (``map_loader.py``), so the planning modules never need to
know where a map came from.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .geometry import Path, blend_paths, wrap_angle

# Move types. Prediction stores prediction errors under these labels, so they are
# kept generic (not tied to one junction) on purpose.
STRAIGHT = "straight"
LEFT = "left"
RIGHT = "right"
LANE_CHANGE_LEFT = "lane_change_left"
LANE_CHANGE_RIGHT = "lane_change_right"
U_TURN = "u_turn"
MOVE_TYPES = (STRAIGHT, LEFT, RIGHT, LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, U_TURN)


def classify_turn(path: Path, threshold_deg: float = 45.0) -> str:
    """Label a route by its total heading change: straight, left, right or u_turn."""
    h0 = path.heading_at(0.0)
    h1 = path.heading_at(path.length)
    dh = math.degrees(wrap_angle(h1 - h0))
    if abs(dh) > 150.0:
        return U_TURN
    if dh > threshold_deg:
        return LEFT
    if dh < -threshold_deg:
        return RIGHT
    return STRAIGHT


@dataclass
class Lane:
    """One lane, driven in the direction of its centreline."""

    id: str
    centerline: Path
    width: float = 3.5
    speed_limit: float = 13.9          # m/s (50 km/h)
    successors: list[str] = field(default_factory=list)
    left_id: str | None = None         # neighbour on the left, same direction
    right_id: str | None = None        # neighbour on the right, same direction
    road_id: str = ""
    in_junction: bool = False
    priority: int = 0                  # road importance (SUMO edge priority); higher = bigger road
    road_type: str = ""                # e.g. "highway.primary" from OpenStreetMap

    @property
    def length(self) -> float:
        return self.centerline.length

    def to_dict(self) -> dict:
        return {
            "id": self.id, "centerline": self.centerline.to_list(), "width": self.width,
            "speed_limit": self.speed_limit, "successors": list(self.successors),
            "left_id": self.left_id, "right_id": self.right_id,
            "road_id": self.road_id, "in_junction": self.in_junction,
            "priority": self.priority, "road_type": self.road_type,
        }

    @staticmethod
    def from_dict(d: dict) -> "Lane":
        d = dict(d)
        d["centerline"] = Path(d["centerline"])
        return Lane(**d)


@dataclass
class Destination:
    """A possible destination (route) for a vehicle that is in ``from_lane``.

    ``move`` is one of ``MOVE_TYPES``. ``lane_ids`` is the lane sequence
    (for a lane change: current lane, then target lane). ``path`` is a
    reference path: the joined centrelines for a route through a junction, or
    the target lane centreline for a lane change (use
    ``LaneMap.lane_change_path`` for a path that starts at a given position).
    """

    id: str
    from_lane: str
    move: str
    lane_ids: list[str]
    path: Path

    def to_dict(self) -> dict:
        return {"id": self.id, "from_lane": self.from_lane, "move": self.move,
                "lane_ids": list(self.lane_ids), "path": self.path.to_list()}

    @staticmethod
    def from_dict(d: dict) -> "Destination":
        d = dict(d)
        d["path"] = Path(d["path"])
        return Destination(**d)


class LaneMap:
    """All lanes of a map plus the destinations available from each lane."""

    def __init__(self, lanes: Iterable[Lane], destinations: Iterable[Destination] = (),
                 name: str = "map", traffic_side: str = "left"):
        if traffic_side not in ("left", "right"):
            raise ValueError("traffic_side must be 'left' or 'right'")
        self.name = name
        self.traffic_side = traffic_side
        self.lanes: dict[str, Lane] = {l.id: l for l in lanes}
        self.destinations: dict[str, Destination] = {d.id: d for d in destinations}

    # ------------------------------------------------------------- queries
    def lane(self, lane_id: str) -> Lane:
        return self.lanes[lane_id]

    def destinations_from(self, lane_id: str) -> list[Destination]:
        """Destinations a vehicle in ``lane_id`` may take."""
        index = getattr(self, "_dest_index", None)
        if index is None or getattr(self, "_dest_count", -1) != len(self.destinations):
            index = {}
            for d in self.destinations.values():
                index.setdefault(d.from_lane, []).append(d)
            self._dest_index, self._dest_count = index, len(self.destinations)
        return list(index.get(lane_id, ()))

    def road_rank(self, lane_id: str) -> tuple:
        """How big a road a lane is on: (priority, lanes in its direction, speed limit)."""
        cache = self.__dict__.setdefault("_rank_cache", {})
        if lane_id in cache:
            return cache[lane_id]
        lane = self.lanes[lane_id]
        width, seen = 1, {lane.id}
        for attr in ("left_id", "right_id"):
            other = lane
            while getattr(other, attr) and getattr(other, attr) not in seen and width < 8:
                other = self.lanes[getattr(other, attr)]
                seen.add(other.id)
                width += 1
        cache[lane_id] = (lane.priority, width, round(lane.speed_limit, 1))
        return cache[lane_id]

    def destinations_by_move(self, move: str) -> list[Destination]:
        return [d for d in self.destinations.values() if d.move == move]

    # ------------------------------------------------------- spatial index
    _CELL = 25.0   # metres per grid cell of the lane index

    def _index(self) -> dict[tuple[int, int], list[str]]:
        """Grid of cells -> lanes passing near them. Built on first use, so
        large real-road maps stay fast for ``on_road`` and ``nearest_lane``."""
        idx = getattr(self, "_grid", None)
        if idx is not None and getattr(self, "_grid_n", -1) == len(self.lanes):
            return idx
        idx = {}
        c = self._CELL
        for lane in self.lanes.values():
            pts = lane.centerline.resample(c / 2.0).points if lane.length > c / 2.0 else lane.centerline.points
            pad = lane.width
            cells = set()
            for x, y in pts:
                for gx in range(int(math.floor((x - pad) / c)), int(math.floor((x + pad) / c)) + 1):
                    for gy in range(int(math.floor((y - pad) / c)), int(math.floor((y + pad) / c)) + 1):
                        cells.add((gx, gy))
            for cell in cells:
                idx.setdefault(cell, []).append(lane.id)
        self._grid, self._grid_n = idx, len(self.lanes)
        return idx

    def lanes_near(self, x: float, y: float, radius: float = 0.0) -> list[Lane]:
        """Lanes whose centreline passes within roughly ``radius`` (plus a lane width) of (x, y)."""
        idx, c = self._index(), self._CELL
        r = int(math.ceil(radius / c))
        gx, gy = int(math.floor(x / c)), int(math.floor(y / c))
        seen: dict[str, Lane] = {}
        for i in range(gx - r, gx + r + 1):
            for j in range(gy - r, gy + r + 1):
                for lid in idx.get((i, j), ()):
                    seen.setdefault(lid, self.lanes[lid])
        return list(seen.values())

    def nearest_lane(self, x: float, y: float, yaw: float | None = None,
                     max_heading_diff: float = math.radians(60.0)) -> tuple[Lane, float, float] | None:
        """Lane closest to (x, y), optionally only lanes pointing roughly along ``yaw``.

        Returns ``(lane, s, d)`` with arc length and signed lateral offset, or
        ``None`` when no lane matches.
        """
        def search(candidates):
            best = None
            for lane in candidates:
                s, d = lane.centerline.project(x, y)
                if yaw is not None:
                    if abs(wrap_angle(lane.centerline.heading_at(s) - yaw)) > max_heading_diff:
                        continue
                key = abs(d)
                if best is None or key < best[0]:
                    best = (key, lane, s, d)
            return best

        best = search(self.lanes_near(x, y))
        if best is None or best[0] > self._CELL / 2.0:
            best = search(self.lanes.values())   # far from every lane: full scan
        return None if best is None else (best[1], best[2], best[3])

    def on_road(self, x: float, y: float, margin: float = 0.0) -> bool:
        """True when (x, y) lies on some lane (within half its width plus ``margin``)."""
        for lane in self.lanes_near(x, y, radius=margin):
            _, d = lane.centerline.project(x, y)   # distance to the closest point of the lane
            if abs(d) <= lane.width / 2.0 + margin:
                return True
        return False

    def lane_path(self, lane_ids: Iterable[str]) -> Path:
        return Path.concat(self.lanes[i].centerline for i in lane_ids)

    def lane_change_path(self, from_lane: str, to_lane: str, s_start: float,
                         length: float = 30.0) -> Path:
        """Smooth path that leaves ``from_lane`` at ``s_start`` and settles in ``to_lane``."""
        return blend_paths(self.lanes[from_lane].centerline, self.lanes[to_lane].centerline,
                           s_start, length)

    def bounds(self, pad: float = 5.0) -> tuple[float, float, float, float]:
        pts = np.vstack([l.centerline.points for l in self.lanes.values()])
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        return x0 - pad, x1 + pad, y0 - pad, y1 + pad

    # ------------------------------------------------------------- storage
    def to_dict(self) -> dict:
        return {"name": self.name, "traffic_side": self.traffic_side,
                "lanes": [l.to_dict() for l in self.lanes.values()],
                "destinations": [d.to_dict() for d in self.destinations.values()]}

    @staticmethod
    def from_dict(d: dict) -> "LaneMap":
        return LaneMap([Lane.from_dict(l) for l in d["lanes"]],
                       [Destination.from_dict(x) for x in d.get("destinations", [])],
                       name=d.get("name", "map"), traffic_side=d.get("traffic_side", "left"))

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    @staticmethod
    def load_json(path: str) -> "LaneMap":
        with open(path, encoding="utf-8") as f:
            return LaneMap.from_dict(json.load(f))

    def __repr__(self) -> str:
        return (f"LaneMap({self.name!r}, {len(self.lanes)} lanes, "
                f"{len(self.destinations)} destinations, {self.traffic_side}-hand traffic)")
