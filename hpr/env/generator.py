"""Random traffic scenarios on any map, built from one seed.

``random_scenario(map, seed=...)`` places the ego on a random route of a
given length, fills the map with reactive background traffic
(``traffic.py``) and optionally adds parked vehicles and a sensor model.
The same seed always gives the same scenario, so batches of runs can be
repeated exactly and compared between planners.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field

import numpy as np

from .geometry import Path
from .interface import Goal
from .lane_map import LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, U_TURN, Destination, LaneMap
from .map_loader import load_map
from .obstacles import StaticObstacle
from .sensors import REALISTIC, SensorModel
from .sim2d import Sim2D
from .traffic import TrafficConfig, TrafficManager
from .vehicle import VehicleParams, VehicleState

MAPS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "maps")


@dataclass
class ScenarioConfig:
    """Everything that defines one random scenario apart from the seed."""

    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    ego_route_length: float = 300.0
    ego_speed: float = 8.0
    parked: int = 2                  # parked vehicles at the kerb along random lanes
    duration: float = 60.0
    sensor: dict | None = None       # SensorModel fields, e.g. sensors.REALISTIC; None = perfect
    stop_on_collision: bool = True
    main_roads: bool = True          # start the ego on the bigger roads of the map
    focus_traffic: bool = True       # keep traffic around the ego route (see TrafficConfig.focus_radius)
    ego_turn_radius: float | None = None   # tightest turn the ego can steer (m); None = from VehicleParams


def _too_tight(lane_map: LaneMap, d: Destination, min_radius: float) -> bool:
    """True for a U-turn the ego cannot steer round: the way back starts closer to where it
    leaves than twice its smallest turning radius. Road networks add a turnaround at most
    junctions, a lane width across; two-wheelers manage those, a car needs a wide gap."""
    if d.move != U_TURN or min_radius <= 0.0:
        return False
    a = lane_map.lanes[d.lane_ids[0]].centerline.points[-1]
    b = lane_map.lanes[d.lane_ids[-1]].centerline.points[0]
    return float(np.hypot(*(b - a))) < 2.0 * min_radius


def _route_from(lane_map: LaneMap, lane_id: str, length: float, rng: random.Random,
                prefer_main: bool = False, min_radius: float = 0.0) -> list[str]:
    lanes, total = [lane_id], lane_map.lanes[lane_id].length

    def pick(options):
        if prefer_main:
            # mostly stay on roads at least as big as the current one, sometimes turn off
            here = lane_map.road_rank(lanes[-1])[0]
            weights = [4.0 if lane_map.road_rank(d.lane_ids[-1])[0] >= here else 1.0 for d in options]
            return rng.choices(options, weights)[0]
        return rng.choice(options)

    for _ in range(30):
        options = [d for d in lane_map.destinations_from(lanes[-1])
                   if d.move not in (LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT) and len(d.lane_ids) > 1]
        if not options or total >= length:
            break
        d = pick(options)
        if _too_tight(lane_map, d, min_radius):
            # drawn again only then, so every other route stays the same for its seed
            options = [o for o in options if not _too_tight(lane_map, o, min_radius)]
            if not options:
                break
            d = pick(options)
        for lid in d.lane_ids[1:]:
            lanes.append(lid)
            total += lane_map.lanes[lid].length
    return lanes


def random_scenario(lane_map: LaneMap | str, seed: int = 0, config: ScenarioConfig | None = None,
                    name: str | None = None) -> Sim2D:
    """A random, repeatable traffic scenario on ``lane_map`` (a LaneMap, built-in name or file)."""
    cfg = config or ScenarioConfig()
    m = load_map(lane_map) if isinstance(lane_map, str) else lane_map
    rng = random.Random(seed)

    candidates = [l.id for l in m.lanes.values() if not l.in_junction and l.length > 20.0
                  and m.destinations_from(l.id)]
    starts = candidates
    if cfg.main_roads:
        # keep the lanes on the biggest roads: top third by road rank
        ranked = sorted(candidates, key=lambda lid: m.road_rank(lid), reverse=True)
        cut = m.road_rank(ranked[max(0, len(ranked) // 3 - 1)])
        starts = [lid for lid in candidates if m.road_rank(lid) >= cut] or candidates
    radius = cfg.ego_turn_radius
    if radius is None:
        p = VehicleParams()
        radius = p.wheelbase / math.tan(p.max_steer)
    best = None
    for _ in range(40):
        start = rng.choice(starts)
        lanes = _route_from(m, start, cfg.ego_route_length, rng, prefer_main=cfg.main_roads,
                            min_radius=radius)
        route = m.lane_path(lanes)
        if best is None or route.length > best[1].length:
            best = (lanes, route)
        if route.length >= cfg.ego_route_length * 0.8:
            break
    lanes, route = best
    s0 = min(5.0, route.length * 0.1)
    x, y = route.point_at(s0)
    ego = VehicleState(float(x), float(y), route.heading_at(s0), cfg.ego_speed)
    gx, gy = route.point_at(route.length - 2.0)
    goal = Goal(float(gx), float(gy), None)

    # parked vehicles at the kerb side of random normal lanes, away from the ego start
    obstacles = []
    keep_clear = [(ego.x, ego.y)]
    side = 1.0 if m.traffic_side == "left" else -1.0
    route_pts = np.array([route.point_at(s) for s in np.arange(0.0, route.length + 1e-6, 20.0)])
    near_route = [lid for lid in candidates
                  if np.min(np.hypot(*(route_pts - m.lanes[lid].centerline.point_at(
                      m.lanes[lid].length / 2.0)).T)) < 150.0] or candidates
    for k in range(cfg.parked):
        lane = m.lanes[rng.choice(near_route)]
        if (side > 0 and lane.left_id) or (side < 0 and lane.right_id):
            continue        # only lanes next to the kerb
        if lane.length < 40.0:
            continue
        s = rng.uniform(15.0, lane.length - 15.0)       # away from junction mouths
        p = lane.centerline.point_at(s)
        if abs(p[0] - ego.x) + abs(p[1] - ego.y) < 30.0:
            continue
        h = lane.centerline.heading_at(s)
        off = side * (lane.width / 2.0 + 0.9 + 0.05)   # on the shoulder, touching the lane edge
        px, py = p[0] - math.sin(h) * off, p[1] + math.cos(h) * off
        obstacles.append(StaticObstacle(f"parked_{k + 1}", float(px), float(py), h))
        keep_clear.append((float(px), float(py)))

    focus = None
    if cfg.focus_traffic:
        focus = [tuple(route.point_at(s)) for s in np.arange(0.0, route.length + 1e-6, 20.0)]
    traffic = TrafficManager(m, cfg.traffic, seed=rng.randrange(2**31), keep_clear=keep_clear,
                             static=[o.state() for o in obstacles], focus=focus)
    sensor = SensorModel(**cfg.sensor, seed=seed) if cfg.sensor else None
    sim = Sim2D(m, ego, goal, obstacles, max_time=cfg.duration, name=name or f"{m.name}_seed{seed}",
                stop_on_collision=cfg.stop_on_collision, traffic=traffic, sensor=sensor, route=route)
    sim.route_lanes = lanes
    return sim


def sample_map(name: str) -> str:
    """Path of a road network shipped in ``maps/``."""
    return os.path.join(MAPS_DIR, f"{name}.net.xml")


__all__ = ["ScenarioConfig", "random_scenario", "sample_map", "REALISTIC", "Path"]
