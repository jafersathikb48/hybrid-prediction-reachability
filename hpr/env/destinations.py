"""Destinations of a road network: every way on from each lane.

A road network file (SUMO) or another simulator (MetaDrive) gives lanes, their
connections and their neighbours. ``add_destinations`` works out from these
where a vehicle on each lane can go: through the junction ahead to each lane it
connects to, on along the road, or into the lane beside it.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .geometry import Path
from .lane_map import (LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, STRAIGHT, Destination, LaneMap, classify_turn)


def add_destinations(lane_map: LaneMap) -> LaneMap:
    """Fill in ``lane_map.destinations`` from its lanes' successors and neighbours; returns the map."""
    for d in _destinations(lane_map):
        lane_map.destinations[d.id] = d
    return lane_map


def _segment_heading(path: Path, at_end: bool, span: float = 5.0) -> float:
    """Average heading over the last (or first) ``span`` metres of a path."""
    if at_end:
        s0, s1 = max(0.0, path.length - span), path.length
    else:
        s0, s1 = 0.0, min(path.length, span)
    a, b = path.point_at(s0), path.point_at(s1)
    if np.linalg.norm(b - a) < 1e-6:
        return path.heading_at(s1 if at_end else s0)
    return math.atan2(b[1] - a[1], b[0] - a[0])


def _through_junction(lane_map: LaneMap, start: str, max_depth: int = 6) -> list[list[str]]:
    """All lane chains from ``start`` through junction lanes to the next normal lane."""
    chains: list[list[str]] = []
    stack = [[start]]
    while stack:
        chain = stack.pop()
        last = chain[-1]
        nxt = lane_map.lanes[last].successors
        if len(chain) > 1 and not lane_map.lanes[last].in_junction:
            chains.append(chain)
            continue
        if len(chain) > max_depth:
            continue
        for n in nxt:
            if n not in chain:
                stack.append(chain + [n])
    return chains


def _destinations(lane_map: LaneMap) -> list[Destination]:
    out: list[Destination] = []
    for lane in lane_map.lanes.values():
        if lane.in_junction:
            continue
        found: list[tuple[str, list[str], Path]] = []
        for chain in _through_junction(lane_map, lane.id):
            route = lane_map.lane_path(chain)
            first, target = lane_map.lanes[chain[0]], lane_map.lanes[chain[-1]]
            h_in = _segment_heading(first.centerline, at_end=True)
            h_out = _segment_heading(target.centerline, at_end=False)
            turn = Path([[0.0, 0.0], [math.cos(h_in), math.sin(h_in)],
                         [math.cos(h_in) + math.cos(h_out), math.sin(h_in) + math.sin(h_out)]])
            found.append((classify_turn(turn), chain, route))
        if not found:   # dead end or map edge: keep driving along the lane
            found.append((STRAIGHT, [lane.id], lane.centerline))
        counts: dict[str, int] = defaultdict(int)
        for move, _, _ in found:
            counts[move] += 1
        for move, chain, route in found:
            did = f"{lane.id}:{move}" if counts[move] == 1 else f"{lane.id}:{move}@{chain[-1]}"
            out.append(Destination(did, lane.id, move, chain, route))
        for nb, move in ((lane.left_id, LANE_CHANGE_LEFT), (lane.right_id, LANE_CHANGE_RIGHT)):
            if nb:
                out.append(Destination(f"{lane.id}:{move}", lane.id, move, [lane.id, nb],
                                       lane_map.lanes[nb].centerline))
    return out


__all__ = ["add_destinations"]
