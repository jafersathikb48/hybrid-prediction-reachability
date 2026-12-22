"""Load a SUMO ``.net.xml`` road network as a ``LaneMap``.

Real roads are exported from OpenStreetMap and converted once with SUMO's
``netconvert`` (see ``scripts/osm_to_net.py``). This module reads the result
with the standard library only, so the planner never needs SUMO installed:

* every drivable lane becomes a ``Lane`` (shape, width, speed limit);
* lanes inside junctions (SUMO "internal" lanes) become junction lanes, and
  the connections give each lane its successors;
* each lane gets one destination per connection leaving it, labelled
  straight, left, right or u_turn from the heading change through the
  junction (``classify_turn``), plus lane changes to its neighbours.

Neighbours are worked out from the geometry, not from SUMO's lane index, so
left-hand (``--lefthand``) and right-hand networks both come out right.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np

from .destinations import add_destinations
from .geometry import Path
from .lane_map import Lane, LaneMap

# lanes these classes may use count as drivable for a car
DEFAULT_VCLASS = "passenger"
_SKIP_FUNCTIONS = {"walkingarea", "crossing"}


def _parse_shape(shape: str) -> np.ndarray:
    pts = [tuple(float(v) for v in p.split(",")[:2]) for p in shape.split()]
    return np.asarray(pts, dtype=float)


def _allows(lane: ET.Element, vclass: str) -> bool:
    allow, disallow = lane.get("allow"), lane.get("disallow")
    if allow is not None:
        classes = allow.split()
        return vclass in classes or "all" in classes
    if disallow is not None:
        return vclass not in disallow.split()
    return True


def _make_path(points: np.ndarray) -> Path | None:
    try:
        path = Path(points)
    except ValueError:
        return None
    return path if path.length > 0.05 else None


def load_sumo_net(path: str, vclass: str = DEFAULT_VCLASS, name: str | None = None,
                  min_lane_length: float = 0.05) -> LaneMap:
    """Read ``path`` (a SUMO ``.net.xml``) and return a ``LaneMap``.

    ``vclass`` picks the lanes kept (default: lanes a passenger car may use).
    """
    root = ET.parse(path).getroot()
    lefthand = root.get("lefthand", "false").lower() == "true"
    traffic_side = "left" if lefthand else "right"

    lanes: dict[str, Lane] = {}
    edge_lanes: dict[str, list[str]] = {}        # normal edge id -> lane ids by SUMO index

    for edge in root.iter("edge"):
        func = edge.get("function", "normal")
        if func in _SKIP_FUNCTIONS:
            continue
        is_internal = func == "internal"
        kept: list[tuple[int, str]] = []
        for ln in edge.iter("lane"):
            if not _allows(ln, vclass):
                continue
            centre = _make_path(_parse_shape(ln.get("shape", "")))
            if centre is None or centre.length < min_lane_length:
                continue
            lid = ln.get("id")
            lanes[lid] = Lane(lid, centre, width=float(ln.get("width", 3.2)),
                              speed_limit=float(ln.get("speed", 13.9)), road_id=edge.get("id"),
                              in_junction=is_internal, priority=int(edge.get("priority", 0) or 0),
                              road_type=edge.get("type", "") or "")
            kept.append((int(ln.get("index", 0)), lid))
        if not is_internal and kept:
            edge_lanes[edge.get("id")] = [lid for _, lid in sorted(kept)]

    # successors from connections (normal -> internal -> ... -> normal)
    succ: dict[str, list[str]] = defaultdict(list)
    for c in root.iter("connection"):
        src = f"{c.get('from')}_{c.get('fromLane')}"
        if src not in lanes:
            continue
        via = c.get("via")
        dst = via if via else f"{c.get('to')}_{c.get('toLane')}"
        if dst in lanes and dst not in succ[src]:
            succ[src].append(dst)
    for lid, nxt in succ.items():
        lanes[lid].successors = list(nxt)

    # neighbours on the same edge, side from geometry
    for ids in edge_lanes.values():
        for a, b in zip(ids, ids[1:]):
            la, lb = lanes[a], lanes[b]
            mid = lb.centerline.point_at(lb.length / 2.0)
            _, d = la.centerline.project(*mid)
            if d > 0:
                la.left_id, lb.right_id = b, a
            else:
                la.right_id, lb.left_id = b, a

    lane_map = LaneMap(lanes.values(), [], name=name or _base_name(path), traffic_side=traffic_side)
    return add_destinations(lane_map)


def _base_name(path: str) -> str:
    base = os.path.basename(path)
    for ext in (".net.xml.gz", ".net.xml", ".xml"):
        if base.endswith(ext):
            return base[: -len(ext)]
    return base
