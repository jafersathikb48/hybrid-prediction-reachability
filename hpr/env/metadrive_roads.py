"""Real roads driven with MetaDrive's car.

MetaDrive's own roads come from its block generator. ``RealRoadScenarios`` puts the ego on any road
network this project can read instead, such as OpenStreetMap areas converted by
``scripts/osm_to_net.py``: the road and the traffic are those of the built-in simulator, and the ego
is MetaDrive's car with its Bullet physics (tyres, suspension, engine and brakes), driven through the
same steering and throttle as on the generated roads::

    from hpr.rl.env import DrivingEnv
    env = DrivingEnv(RealRoadScenarios("maps/avinashi_road_peelamedu.net.xml"))

The ego drives on a flat plane; the lanes of the map decide what is road.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import Path, wrap_angle
from .interface import Goal, StepResult
from .lane_map import STRAIGHT, LaneMap
from .map_loader import load_map
from .metadrive_sim import MetaDriveConfig, MetaDriveSim
from .obstacles import StaticObstacle
from .places import MIXES as PLACE_MIXES, PLACES, Route
from .sensors import REALISTIC, SensorModel
from .sim2d import Sim2D
from .traffic import TrafficConfig, TrafficManager
from .vehicle import VehicleState

AWAY = np.array([0.0, 3000.0])       # where the middle of the route lies in MetaDrive, clear of its own road
VEHICLES = {"car": 0.9, "truck": 0.1}
# obstacle mix -> (moving vehicles near the route, m of route per vehicle or barrier standing in a lane)
MIXES = {"only_static": (0, 40.0), "mostly_static": (8, 50.0), "mostly_dynamic": (24, 130.0), "only_dynamic": (30, None)}
# traffic of a crowded road: side by side, mostly on the ego's own road, at little more than half the usual speed
CROWDED = {"crowded": True, "focus_falloff": 20.0, "pace": 0.55}
# rules that let traffic flow on real junctions, and round the corners of converted maps
FLOWING = {"turn_taking": True, "smoothing": 4.0}


class PhysicsCar:
    """MetaDrive's car in the place of the built-in simulator's bicycle model."""

    def __init__(self, config: MetaDriveConfig | None = None):
        self.sim = MetaDriveSim(config or MetaDriveConfig(blocks="S", mix="only_static", sensor=None))
        self.shift = np.zeros(2)
        self._last: VehicleState | None = None

    def fresh(self, middle) -> None:
        """Start again with a car that has not been driven; ``middle`` of the coming route."""
        self.sim.load(0)
        self.params = self.sim.model.params
        self.shift = AWAY - np.asarray(middle, dtype=float)
        self._last = None

    def _place(self, state: VehicleState) -> None:
        car = self.sim.env.agent
        car.set_position((state.x + self.shift[0], state.y + self.shift[1]))
        car.set_heading_theta(state.yaw)
        car.set_velocity([1.0, 0.0], state.v, in_local_frame=True)

    def step(self, state: VehicleState, steer: float, accel: float, dt: float) -> VehicleState:
        if state is not self._last:
            self._place(state)
        car, engine = self.sim.env.agent, self.sim.env.engine
        self.sim.apply_control(steer, accel)
        action = self.sim.action()
        for _ in range(int(round(dt / engine.global_config["physics_world_step_size"]))):
            car.before_step(action)
            engine.step_physics_world()
        (x, y), v = car.position, max(0.0, float(np.dot(car.velocity, car.heading)))
        self._last = VehicleState(float(x - self.shift[0]), float(y - self.shift[1]),
                                  wrap_angle(float(car.heading_theta)), v, state.length, state.width,
                                  self.sim._cmd[0], (v - state.v) / dt)
        return self._last

    def close(self) -> None:
        self.sim.close()


def join_junction_lanes(m: LaneMap) -> None:
    """Make neighbours of junction lanes that lead from neighbours to neighbours. Converted networks leave
    this out, and a road would seem to shrink to one lane in every junction it crosses."""
    before: dict[str, list[str]] = {}
    for lane in m.lanes.values():
        for i in lane.successors:
            before.setdefault(i, []).append(lane.id)
    inside = [l for l in m.lanes.values() if l.in_junction and l.successors and before.get(l.id)]
    ways = {(before[l.id][0], l.successors[0]): l for l in inside}
    for (a, b), lane in ways.items():
        other = ways.get((m.lanes[a].right_id, m.lanes[b].right_id))
        if other is not None and lane.right_id is None and other.left_id is None:
            lane.right_id, other.left_id = other.id, lane.id


class _RoadSim(Sim2D):
    """The built-in simulator with two rules for real roads: vehicles come and go only where the ego's camera
    does not see them, and the hair's breadth two lanes of a curved road may lie apart is road."""

    clear_after = 10.0                       # s after which a standing vehicle out of sight is taken off the road
    seam = 0.15                              # m
    sight = 350.0                            # m ahead that count as seen, ...
    half_view = math.radians(42.0)           # ... this far to both sides (the film shows 31 degrees), ...
    behind = 20.0                            # ... from this far behind the ego

    def seen(self, x: float, y: float) -> bool:
        """Whether a film of the drive could show the place."""
        c, s = math.cos(self.ego.yaw), math.sin(self.ego.yaw)
        dx, dy = x - self.ego.x + self.behind * c, y - self.ego.y + self.behind * s
        ahead, side = c * dx + s * dy, c * dy - s * dx
        return 0.0 < ahead < self.sight and abs(side) < ahead * math.tan(self.half_view) + 5.0

    def step(self) -> StepResult:
        if self.traffic is not None:
            self.traffic.seen = self.seen
        out = super().step()
        if self.traffic is not None:
            standing = {v.id: self._standing.get(v.id, 0.0) + self.dt for v in self.traffic.vehicles if v.v < 0.1}
            self._standing = standing
            for v in list(self.traffic.vehicles):
                if standing.get(v.id, 0.0) > self.clear_after and not self.seen(*v.xy()):
                    self.traffic.vehicle_left(v)
        return out

    def _check(self) -> StepResult:
        out = super()._check()
        out.off_road = out.off_road and not self.lane_map.on_road(self.ego.x, self.ego.y, margin=self.seam)
        return out


@dataclass
class RealRoadScenarios:
    """Episodes on the bigger one-way roads of a network, for ``hpr.rl.env.DrivingEnv``.

    A seed draws where the ego starts, on any road with at least ``lanes`` lanes its way; the route
    follows that road for ``length`` metres. Obstacle mixes have the names and the meaning they have on
    MetaDrive's own roads, but the moving vehicles come from the built-in simulator's traffic."""

    map: str
    length: float = 350.0                    # m of route
    lanes: int = 2                           # lanes per direction a road needs to start on it
    speed_limit: float = 13.9                # m/s, where the map has none or a higher one (50 km/h)
    start_speed: float = 6.0                 # m/s
    past: tuple[float, float] | None = None  # a place in the map every route has to pass, ...
    past_within: float = 25.0                # m ... this close
    clear_start: float = 35.0                # m kept free ahead of the ego
    clear_end: float = 20.0                  # ... and before the goal
    in_ego_lane: float = 0.5                 # share of the standing obstacles in the ego's lane
    min_pace: float = 4.0                    # m/s: an episode may take what the route takes at this speed, ...
    min_time: float = 100.0                  # s ... or this, if that is longer
    busy: float = 1.0                        # times the usual number of moving vehicles, in the dynamic mixes
    sensor: dict | None = field(default_factory=lambda: dict(REALISTIC))
    traffic: TrafficConfig = field(default_factory=lambda: TrafficConfig(mix=dict(VEHICLES), focus_radius=120.0))
    metadrive: MetaDriveConfig | None = None
    _map: LaneMap | None = field(default=None, repr=False)
    _car: PhysicsCar | None = field(default=None, repr=False)

    def start(self, seed: int, mix: str) -> Sim2D:
        if self._map is None:
            self._map = load_map(self.map)
            join_junction_lanes(self._map)
            for lane in self._map.lanes.values():
                lane.speed_limit = min(lane.speed_limit, self.speed_limit)
        self.close()                         # a new simulator per episode, so that episodes repeat exactly
        self._car = PhysicsCar(self.metadrive)
        return self._scenario(random.Random(f"{seed} {mix}"), seed, mix)

    def close(self) -> None:
        if self._car is not None:
            self._car.close()
            self._car = None

    # ------------------------------------------------------------ building
    def _scenario(self, rng: random.Random, seed: int, mix: str) -> Sim2D:
        m = self._map
        ids, begin = self._route(rng)
        whole = m.lane_path(ids)
        route = Path(np.array([whole.point_at(s) for s in np.arange(0.0, begin + self.length + 0.5, 1.0)]))
        points = np.array([route.point_at(s) for s in np.arange(begin, route.length, 15.0)])
        self._car.fresh((points.min(axis=0) + points.max(axis=0)) / 2.0)
        p = self._car.params
        x, y = route.point_at(begin)
        ego = VehicleState(float(x), float(y), route.heading_at(begin), self.start_speed, p.length, p.width)
        moving, spacing = MIXES[mix]
        if mix.endswith("dynamic"):
            moving = int(round(moving * self.busy))
        standing = self._standing(rng, ids, begin, spacing) if spacing else []
        traffic = None
        if moving:
            traffic = TrafficManager(m, replace(self.traffic, n_vehicles=moving), seed=rng.randrange(2 ** 31),
                                     keep_clear=[(ego.x, ego.y)] + [(o.x, o.y) for o in standing],
                                     static=[o.state() for o in standing], focus=[tuple(q) for q in points])
        gx, gy = route.end
        sim = _RoadSim(m, ego, Goal(float(gx), float(gy), None, tolerance=5.0), standing, dt=0.1,
                       max_time=max(self.min_time, self.length / self.min_pace), name=f"{m.name}_{mix}_seed{seed}",
                       traffic=traffic, sensor=SensorModel(**self.sensor, seed=seed) if self.sensor else None,
                       route=route)
        sim.model, sim.route_lanes, sim._standing = self._car, ids, {}
        return sim

    def _route(self, rng: random.Random) -> tuple[list[str], float]:
        """The lanes of a route, and how far along them it begins."""
        m = self._map
        big = [l for l in m.lanes.values() if not l.in_junction and m.road_rank(l.id)[1] >= self.lanes]
        if not big:
            raise ValueError(f"{m.name} has no road with {self.lanes} lanes in one direction")
        for _ in range(200 if self.past is None else 5000):
            lane = rng.choices(big, [l.length for l in big])[0]
            begin = rng.uniform(0.0, max(0.0, lane.length - 10.0))
            ids, left = [lane.id], lane.length - begin
            while left < self.length + 1.0:
                on = [d for d in m.destinations_from(ids[-1]) if d.move == STRAIGHT and len(d.lane_ids) > 1
                      and m.road_rank(d.lane_ids[-1])[1] >= self.lanes]
                if not on:
                    break
                ids += on[0].lane_ids[1:]
                left += sum(m.lanes[i].length for i in on[0].lane_ids[1:])
            else:
                if self.past is None or self._passes(ids, begin):
                    return ids, begin
        raise ValueError(f"no route of {self.length:.0f} m on the big roads of {m.name}")

    def _passes(self, ids: list[str], begin: float) -> bool:
        """Whether the middle part of a route comes by the place ``past``."""
        s, _ = self._map.lane_path(ids).project(*self.past)
        near = np.hypot(*(self._map.lane_path(ids).point_at(s) - np.asarray(self.past))) <= self.past_within
        return bool(near and 0.25 * self.length <= s - begin <= 0.8 * self.length)

    def _standing(self, rng: random.Random, ids: list[str], begin: float, spacing: float) -> list[StaticObstacle]:
        """Broken-down cars and barriers in the lanes along the route."""
        m, out = self._map, []
        ends = np.cumsum([m.lanes[i].length for i in ids])
        n = max(2, int(round((self.length - self.clear_start - self.clear_end) / spacing)))
        cell = (self.length - self.clear_start - self.clear_end) / n
        for k in range(n):
            s = begin + self.clear_start + (k + rng.uniform(0.0, 0.5)) * cell      # at least half a cell apart
            i = int(np.searchsorted(ends, s))
            lane = m.lanes[ids[i]]
            if lane.in_junction:
                continue
            beside = [j for j in (lane.left_id, lane.right_id) if j]
            if beside and rng.random() >= self.in_ego_lane:
                lane = m.lanes[rng.choice(beside)]
            q = min(s - (ends[i] - m.lanes[ids[i]].length), lane.length - 1.0)
            (x, y), h = lane.centerline.point_at(q), lane.centerline.heading_at(q)
            off = rng.uniform(-0.3, 0.3)
            car = rng.random() < 0.6
            out.append(StaticObstacle(f"static_{k + 1}", float(x - off * math.sin(h)), float(y + off * math.cos(h)), h,
                                      *((4.4, 1.8, "parked_car") if car else (0.5, 2.0, "TrafficBarrier"))))
        return out


def from_degrees(net_path, places) -> list[tuple[float, float]]:
    """(longitude, latitude) pairs as places of a converted network (.net.xml)."""
    import pyproj
    with open(net_path, encoding="utf-8") as f:
        head = f.read(20_000)
    dx, dy = (float(v) for v in re.search(r'netOffset="([^"]+)"', head).group(1).split(","))
    project = pyproj.Proj(re.search(r'projParameter="([^"]+)"', head).group(1))
    return [(x + dx, y + dy) for x, y in (project(*p) for p in places)]


def route_scenarios(route: Route, folder="maps", busy: float = 1.0) -> RealRoadScenarios:
    """Test drives on one of ``hpr.env.places.ROUTES``, in the mix of vehicles that fits the place. With ``busy``
    above 1 the roads are crowded, and there is more time to arrive."""
    net = f"{folder}/{route.place}.net.xml"
    traffic = TrafficConfig(mix=dict(PLACE_MIXES[PLACES[route.place].mix]), focus_radius=120.0, **FLOWING,
                            **(CROWDED if busy > 1.0 else {}))
    return RealRoadScenarios(net, past=from_degrees(net, [route.past])[0], past_within=route.within, traffic=traffic,
                             busy=busy, min_pace=2.5 if busy > 1.0 else 4.0)



__all__ = ["PhysicsCar", "RealRoadScenarios", "MIXES", "join_junction_lanes", "from_degrees",
           "route_scenarios"]
