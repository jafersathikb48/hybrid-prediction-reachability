"""Built-in test maps: a 4-way intersection and a straight multi-lane road.

Both maps support left-hand traffic (India, the default) and right-hand
traffic. Turn labels are worked out from the geometry, not hard-coded, so
they stay correct for either side and for maps loaded from files.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import bezier_connector, straight
from .lane_map import (LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, STRAIGHT, Destination, Lane,
                       LaneMap, classify_turn)

ARMS = {"E": 0.0, "N": math.pi / 2, "W": math.pi, "S": 3 * math.pi / 2}


def _side_sign(traffic_side: str) -> float:
    """+1 when vehicles keep to the left of their direction of travel, -1 for right."""
    if traffic_side not in ("left", "right"):
        raise ValueError("traffic_side must be 'left' or 'right'")
    return 1.0 if traffic_side == "left" else -1.0


def _left_normal(h: float) -> np.ndarray:
    return np.array([-math.sin(h), math.cos(h)])


def _unit(h: float) -> np.ndarray:
    return np.array([math.cos(h), math.sin(h)])


def four_way_intersection(lanes_per_direction: int = 1, lane_width: float = 3.5,
                          approach_length: float = 60.0, speed_limit: float = 11.1,
                          traffic_side: str = "left") -> LaneMap:
    """A 4-way intersection centred at (0, 0) with arms E, N, W and S.

    Lane ids:
      * ``N_in_0``    - lane 0 driving towards the centre on the north arm
      * ``N_out_0``   - lane 0 driving away from the centre on the north arm
      * ``J_N_E_0``   - junction connector from the north arm to the east arm

    Every incoming lane gets three destinations (straight, left, right) with
    ids like ``N_in_0:left``. Lane 0 is the one next to the road centre line.
    """
    side = _side_sign(traffic_side)
    w, n = lane_width, lanes_per_direction
    half_junction = n * w + 4.0
    lanes: dict[str, Lane] = {}

    for arm, theta in ARMS.items():
        u = _unit(theta)
        h_in, h_out = theta + math.pi, theta
        for k in range(n):
            off_in = side * (k + 0.5) * w * _left_normal(h_in)
            off_out = side * (k + 0.5) * w * _left_normal(h_out)
            lin = Lane(f"{arm}_in_{k}",
                       straight(u * (half_junction + approach_length) + off_in, u * half_junction + off_in),
                       w, speed_limit, road_id=arm)
            lout = Lane(f"{arm}_out_{k}",
                        straight(u * half_junction + off_out, u * (half_junction + approach_length) + off_out),
                        w, speed_limit, road_id=arm)
            lanes[lin.id], lanes[lout.id] = lin, lout

    # neighbours: lane k+1 is further from the centre line, i.e. on the traffic side
    for arm in ARMS:
        for kind in ("in", "out"):
            for k in range(n):
                lane = lanes[f"{arm}_{kind}_{k}"]
                outer = f"{arm}_{kind}_{k + 1}" if k + 1 < n else None
                inner = f"{arm}_{kind}_{k - 1}" if k > 0 else None
                if side > 0:
                    lane.left_id, lane.right_id = outer, inner
                else:
                    lane.left_id, lane.right_id = inner, outer

    destinations: list[Destination] = []
    for a, theta_a in ARMS.items():
        for b, theta_b in ARMS.items():
            if a == b:
                continue
            for k in range(n):
                lin, lout = lanes[f"{a}_in_{k}"], lanes[f"{b}_out_{k}"]
                conn = bezier_connector(lin.centerline.end, theta_a + math.pi,
                                        lout.centerline.start, theta_b, n=40)
                cid = f"J_{a}_{b}_{k}"
                lanes[cid] = Lane(cid, conn, w, speed_limit * 0.8, successors=[lout.id],
                                  road_id="junction", in_junction=True)
                lin.successors.append(cid)
                ids = [lin.id, cid, lout.id]
                route = LaneMap([lanes[i] for i in ids]).lane_path(ids)
                move = classify_turn(route)
                destinations.append(Destination(f"{lin.id}:{move}", lin.id, move, ids, route))

    return LaneMap(lanes.values(), destinations, name="four_way_intersection",
                   traffic_side=traffic_side)


def straight_road(lanes_per_direction: int = 3, oncoming_lanes: int = 1, length: float = 250.0,
                  lane_width: float = 3.5, speed_limit: float = 16.7,
                  traffic_side: str = "left") -> LaneMap:
    """A straight road along +x from (0, 0) to (length, 0).

    ``E_k`` lanes drive towards +x (lane 0 next to the centre line), ``W_k``
    lanes drive towards -x. Each lane offers ``straight`` plus a lane change
    to each neighbour in the same direction.
    """
    side = _side_sign(traffic_side)
    w = lane_width
    lanes: dict[str, Lane] = {}

    def build(prefix: str, count: int, heading: float) -> None:
        start = np.array([0.0, 0.0]) if heading == 0.0 else np.array([length, 0.0])
        end = np.array([length, 0.0]) if heading == 0.0 else np.array([0.0, 0.0])
        nl = _left_normal(heading)
        for k in range(count):
            off = side * (k + 0.5) * w * nl
            lanes[f"{prefix}_{k}"] = Lane(f"{prefix}_{k}", straight(start + off, end + off, step=5.0),
                                          w, speed_limit, road_id=prefix)
        for k in range(count):
            lane = lanes[f"{prefix}_{k}"]
            outer = f"{prefix}_{k + 1}" if k + 1 < count else None
            inner = f"{prefix}_{k - 1}" if k > 0 else None
            lane.left_id, lane.right_id = (outer, inner) if side > 0 else (inner, outer)

    build("E", lanes_per_direction, 0.0)
    if oncoming_lanes:
        build("W", oncoming_lanes, math.pi)

    destinations: list[Destination] = []
    for lane in lanes.values():
        destinations.append(Destination(f"{lane.id}:{STRAIGHT}", lane.id, STRAIGHT, [lane.id],
                                        lane.centerline))
        for nb, move in ((lane.left_id, LANE_CHANGE_LEFT), (lane.right_id, LANE_CHANGE_RIGHT)):
            if nb:
                destinations.append(Destination(f"{lane.id}:{move}", lane.id, move,
                                                [lane.id, nb], lanes[nb].centerline))

    return LaneMap(lanes.values(), destinations, name="straight_road", traffic_side=traffic_side)
