"""Read a MetaDrive road network as a ``LaneMap``.

MetaDrive builds its roads from blocks (straight, curve, junction, ramp,
roundabout) and keeps them as a graph: every pair of nodes holds the parallel
lanes of one road, lane 0 nearest the road's centre line. This module turns
that graph into the same ``LaneMap`` the rest of the system uses for the
built-in maps and real roads, so screening, prediction and reachability work
in MetaDrive unchanged:

* every lane is sampled into a centreline, with its neighbours on the same road;
* a lane leads on to the lanes that start where it ends and point the same way;
* the open area of a junction (MetaDrive calls it an unstructured surface)
  becomes junction lanes, so each way through it is one destination.

MetaDrive drives on the right. Only the road network object is read here;
MetaDrive itself is not imported.
"""

from __future__ import annotations

import math

import numpy as np

from .destinations import add_destinations
from .geometry import Path, wrap_angle
from .lane_map import Lane, LaneMap

JUNCTION_SURFACE = "UNSTRUCTURE"      # part of the type name of lanes inside a junction
DECORATION = "decoration"             # graph entry for painted lines, not a road


def lane_id(index) -> str:
    """The ``LaneMap`` id of a MetaDrive lane index ``(start node, end node, lane number)``."""
    return f"{index[0]}|{index[1]}|{index[2]}"


def _centreline(lane, step: float) -> Path:
    straight = type(lane).__name__ == "StraightLane"
    n = 2 if straight and lane.length < step else max(2, int(math.ceil(lane.length / step)) + 1)
    return Path(np.array([lane.position(s, 0.0)[:2] for s in np.linspace(0.0, lane.length, n)], dtype=float))


def lane_map_from_road_network(network, name: str = "metadrive", speed_limit: float = 12.0, step: float = 2.0,
                               join_distance: float = 0.8, join_heading: float = math.radians(25.0)) -> LaneMap:
    """The ``LaneMap`` of a MetaDrive ``NodeRoadNetwork``.

    ``speed_limit`` (m/s) is used for every lane: MetaDrive's own lane limits are
    markers for a cost term, not speeds traffic drives at. Two lanes are joined when the
    end of one lies within ``join_distance`` metres of the start of the other and their
    headings agree within ``join_heading``.
    """
    lanes: dict[str, Lane] = {}
    for start, ends in network.graph.items():
        if start == DECORATION:
            continue
        for end, group in ends.items():
            ids = []
            for k, md_lane in enumerate(group):
                lid = lane_id((start, end, k))
                kind = str(getattr(md_lane, "metadrive_type", ""))
                lanes[lid] = Lane(lid, _centreline(md_lane, step), width=float(md_lane.width_at(0.0)),
                                  speed_limit=speed_limit, road_id=f"{start}|{end}",
                                  in_junction=JUNCTION_SURFACE in kind)
                ids.append(lid)
            for left, right in zip(ids, ids[1:]):       # lane 0 is the leftmost
                lanes[left].right_id, lanes[right].left_id = right, left

    order = list(lanes.values())
    starts = np.array([l.centerline.start for l in order])
    first = np.array([l.centerline.heading_at(0.0) for l in order])
    for lane in order:
        gap = np.hypot(*(starts - lane.centerline.end).T)
        h = lane.centerline.heading_at(lane.length)
        for j in np.nonzero(gap <= join_distance)[0]:
            if order[j] is not lane and abs(wrap_angle(first[j] - h)) <= join_heading:
                lane.successors.append(order[j].id)
    return add_destinations(LaneMap(order, [], name=name, traffic_side="right"))


def route_lanes(lane_map: LaneMap, nodes: list[str], start_lane: int = 0) -> list[str]:
    """The connected lanes along a MetaDrive route (its checkpoint ``nodes``).

    The chain keeps as near as it can to the lane the ego starts in (``start_lane``) and
    never changes lane: where the lane count changes, the lane that leads on is taken.
    """
    roads = []
    for a, b in zip(nodes, nodes[1:]):
        ids, k = [], 0
        while lane_id((a, b, k)) in lane_map.lanes:
            ids.append(lane_id((a, b, k)))
            k += 1
        if not ids:
            raise ValueError(f"no lanes between {a} and {b}")
        roads.append(ids)
    # keep only the lanes that lead all the way to the last road
    ahead: list[dict[str, str | None]] = [dict.fromkeys(roads[-1])]
    for ids in reversed(roads[:-1]):
        nxt = ahead[0]
        ahead.insert(0, {i: hit[0] for i in ids if (hit := [s for s in lane_map.lanes[i].successors if s in nxt])})
    if not ahead[0]:
        raise ValueError(f"no connected lane along {nodes}")
    lid = min(ahead[0], key=lambda i: abs(roads[0].index(i) - start_lane))
    chain = [lid]
    for level in ahead[:-1]:
        lid = level[lid]
        chain.append(lid)
    return chain


__all__ = ["lane_map_from_road_network", "route_lanes", "lane_id"]
