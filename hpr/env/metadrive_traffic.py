"""Obstacles for MetaDrive episodes: parked cars, barriers and cones, and vehicles that misbehave.

An episode has a set number of obstacles along the ego's route, and an
``ObstacleMix`` says how many of them move. The four mixes used throughout are

==================  =======================================
``only_static``     parked cars, barriers and cones only
``mostly_static``   three static obstacles for every vehicle
``mostly_dynamic``  one static obstacle for every three vehicles
``only_dynamic``    vehicles only
==================  =======================================

Moving vehicles are driven by ``TrafficDriver``: MetaDrive's own car-following
and lane-change model, with a cruising speed per vehicle, attention to
whatever is on the road ahead and to crossing vehicles, less speed in bends, a
route that goes on to the end of the map, and one planned event for some of
them:

* **sudden brake**  the vehicle ahead of the ego brakes hard to a stop, waits and drives on;
* **cut-in**        a vehicle in the next lane moves into the ego's lane just ahead of it;
* **crossing**      a vehicle enters a junction from another arm as the ego gets there.
  About half of these drivers do not give way to the ego.

Everything is drawn from MetaDrive's scenario seed, so a seed and a mix always
give the same episode. This module imports MetaDrive and is loaded only by
``metadrive_sim``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from metadrive.constants import DEFAULT_AGENT
from metadrive.component.static_object.traffic_object import TrafficBarrier, TrafficCone
from metadrive.component.vehicle.vehicle_type import LVehicle, MVehicle, SVehicle, XLVehicle
from metadrive.manager.base_manager import BaseManager
from metadrive.policy.idm_policy import IDMPolicy

BRAKE = "sudden_brake"
CUT_IN = "cut_in"
CROSSING = "crossing"
CRUISE = "cruise"


@dataclass(frozen=True)
class ObstacleMix:
    """How the obstacles of an episode are made up."""

    name: str
    static_share: float


MIXES: dict[str, ObstacleMix] = {m.name: m for m in (
    ObstacleMix("only_static", 1.0),
    ObstacleMix("mostly_static", 0.75),
    ObstacleMix("mostly_dynamic", 0.25),
    ObstacleMix("only_dynamic", 0.0),
)}


@dataclass
class ObstacleConfig:
    spacing: float = 22.0             # m of route per obstacle
    clear_start: float = 35.0         # m kept free ahead of the ego's start
    clear_end: float = 25.0           # m kept free before the goal
    static_gap: float = 20.0          # m between static obstacles along the route
    junction_gap: float = 8.0         # m between a static obstacle and a junction
    vehicle_gap: float = 14.0         # m between vehicles (and to static obstacles) in one lane
    in_ego_lane: float = 0.5          # share of static obstacles placed in the ego's route lane
    cruise_speed: tuple = (6.0, 11.5)     # m/s, drawn per vehicle
    brake_share: float = 0.35         # share of the vehicles along the route that brake suddenly
    cut_in_share: float = 0.35        # ... that cut in
    crossing_share: float = 0.4       # share of all vehicles that come from other arms (routes with a junction)
    brake_decel: tuple = (5.0, 8.0)       # m/s^2
    brake_hold: tuple = (1.0, 3.5)        # s stopped
    event_range: tuple = (8.0, 22.0)      # m ahead of the ego at which a vehicle brakes or cuts in
    polite_share: float = 0.5         # crossing drivers that give way to the ego
    clear_after: float = 10.0         # s a moving obstacle may stand before it is taken off the road (jammed)
    wake_range: float = 85.0          # m from the ego at which a vehicle sets off (just past the sensor range)


def _box_distance(points: np.ndarray, thing) -> np.ndarray:
    """Distance of each point (n, 2) to the box of a vehicle or object."""
    rel = points - np.asarray(thing.position, dtype=float)
    c, s = math.cos(thing.heading_theta), math.sin(thing.heading_theta)
    along = np.abs(rel[:, 0] * c + rel[:, 1] * s) - max(thing.LENGTH, 0.4) / 2.0
    across = np.abs(rel[:, 1] * c - rel[:, 0] * s) - max(thing.WIDTH, 0.4) / 2.0
    return np.hypot(np.maximum(along, 0.0), np.maximum(across, 0.0))


class TrafficDriver(IDMPolicy):
    """MetaDrive's IDM driver with its own cruising speed, a look at the road ahead, and one event."""

    LOOK_AHEAD = 35.0                 # m of road ahead that is checked for obstacles
    CONFLICT_TIME = 3.0               # s ahead that crossing vehicles are checked for
    CHANGE_GAP = 2.0                  # m to the vehicles in the next lane to change into it ...
    CHANGE_TIME = 2.0                 # ... and s of closing in on them
    BEND_ACCEL = 4.0                  # m/s^2 sideways in bends
    BEND_BRAKING = 1.5                # m/s^2 of braking towards a bend from which it is worth starting
    BRAKE_PER_ACTION = 16.3           # m/s^2 of braking at full brake action (MetaDrive's cars, about)

    def __init__(self, control_object, random_seed, event: str = CRUISE, speed: float = 8.3, polite: bool = True,
                 decel: float = 6.0, hold: float = 2.0, trigger: float = 15.0):
        super().__init__(control_object=control_object, random_seed=random_seed)
        self.NORMAL_SPEED = 3.6 * speed         # km/h; read by the lane-change model
        self.target_speed = self.NORMAL_SPEED
        self.event, self.polite = event, polite
        self.decel, self.hold, self.trigger = decel, hold, trigger
        self.phase = "waiting"                  # event: waiting -> active -> done
        self._stopped_at = None
        self._target = None                     # lane a cut-in moves to
        self._since = 0

    # ----------------------------------------------------------- driving
    def act(self, *args, **kwargs):
        car = self.control_object
        ego = self.engine.agent_manager.active_agents.get(DEFAULT_AGENT)
        on_route = self.move_to_next_road()
        objects = list(car.lidar.get_surrounding_objects(car))
        self._update_event(ego)
        lane = self.routing_target_lane
        front, dist = None, self.MAX_LONG_DIST
        if self._target is not None:
            lane = self._target
        elif on_route:
            try:
                front, dist, lane = self.lane_change_policy(objects)
            except (AssertionError, AttributeError, IndexError, TypeError, ValueError):
                # the model's bookkeeping fails where lanes split or end: keep to the lane
                front, dist, lane = None, self.MAX_LONG_DIST, self.routing_target_lane
        if on_route and self._target is None and lane is not self.routing_target_lane \
                and not self._room_beside(objects, lane):
            lane = self.routing_target_lane         # someone is there: fall back a little and try again
            front, dist = None, self.MAX_LONG_DIST
            wait = -0.05
        else:
            wait = 1.0
        path = self._road_ahead(lane)
        acc = min(self.acceleration(front, dist), wait, self._keep_clear(objects, path, ego), self._ease_off(path))
        if self.event == BRAKE and self.phase == "active":
            acc = -self.decel / self.BRAKE_PER_ACTION
        action = [self.steering_control(lane), float(np.clip(acc, -0.5, 1.0))]
        self.action_info["action"] = action
        return action

    def move_to_next_road(self) -> bool:
        """Follow the route onto the next road, in the lane that carries on from the car's own.
        (MetaDrive takes the first lane of the next road, and the car jerks towards it.)"""
        lanes, lane = self.control_object.navigation.current_ref_lanes, self.routing_target_lane
        if lane is None or lane in lanes:
            return super().move_to_next_road()
        onward = next((n for n in lanes if lane.is_previous_lane_of(n)), None)
        if onward is None:
            onward = min(lanes, key=lambda n: abs(n.local_coordinates(self.control_object.position)[1]))
        self.routing_target_lane = onward
        return True

    def _room_beside(self, objects, lane) -> bool:
        """Is there room in ``lane`` next to the car? MetaDrive's own check only sees vehicles on the
        same stretch of road, and misses one that is just before or past a joint."""
        car = self.control_object
        s0, _ = lane.local_coordinates(car.position)
        for o in objects:
            s, lat = lane.local_coordinates(o.position)
            if abs(lat) > lane.width / 2.0 + 0.3:
                continue
            closing = car.speed - getattr(o, "speed", 0.0)      # on the one ahead; the one behind closes at -closing
            room = (car.LENGTH + o.LENGTH) / 2.0 + self.CHANGE_GAP + self.CHANGE_TIME * max(
                closing if s > s0 else -closing, 0.0)
            if abs(s - s0) < room:
                return False
        return True

    def _road_ahead(self, lane) -> np.ndarray:
        """Points every 2.5 m along ``lane`` and the lane after it, from the car's front on."""
        car = self.control_object
        s0, _ = lane.local_coordinates(car.position)
        s = s0 + car.LENGTH / 2.0 + np.arange(1.0, self.LOOK_AHEAD, 2.5)
        pts = [lane.position(q, 0.0)[:2] for q in s[s <= lane.length]]
        rest = s[s > lane.length] - lane.length
        following = self.control_object.navigation.next_ref_lanes
        if len(rest) and following:
            nxt = next((n for n in following if lane.is_previous_lane_of(n)), None)
            if nxt is not None:
                pts += [nxt.position(q, 0.0)[:2] for q in rest if q <= nxt.length]
        return np.array(pts, dtype=float).reshape(-1, 2)

    def _ease_off(self, path) -> float:
        """Slow down in time for the bends ahead (MetaDrive's drivers do not, and slide out of tight ones)."""
        if len(path) < 4:
            return 1.0
        heading = np.unwrap(np.arctan2(*np.diff(path, axis=0).T[::-1]))
        bend = np.maximum(np.abs(heading[2:] - heading[:-2]) / 5.0, 1e-3)          # 1/m
        away = 1.0 + 2.5 * np.arange(len(bend))
        v = self.control_object.speed
        need = float(np.max((v * v - self.BEND_ACCEL / bend) / (2.0 * away)))
        return -need / self.BRAKE_PER_ACTION if need > self.BEND_BRAKING else 1.0

    def _keep_clear(self, objects, path, ego) -> float:
        """Brake for whatever stands on the road ahead (``path``), and for a vehicle about to cross it first."""
        car = self.control_object
        v = max(car.speed, 0.1)
        heading = np.asarray(car.heading)
        front = np.asarray(car.position) + heading * car.LENGTH / 2.0
        straight = front + np.arange(1.0, max(v * v / 10.0, 1.0) + 2.5, 2.5)[:, None] * heading
        if not len(path):
            path = straight
        out = 1.0
        t = np.arange(0.5, self.CONFLICT_TIME + 0.01, 0.5)
        own = path[np.minimum((v * t / 2.5).astype(int), len(path) - 1)]
        half = car.WIDTH / 2.0 + 0.5
        for o in objects:
            pos = np.asarray(o.position, dtype=float)
            near = _box_distance(path, o) < half
            if o is ego and not near.any():         # in the way the car points while it changes lanes or turns
                near = _box_distance(straight, o) < half
            speed = getattr(o, "speed", 0.0)
            if near.any():
                along = max(float(np.dot(np.asarray(getattr(o, "velocity", (0.0, 0.0))), heading)), 0.0)
                gap = max(1.0 + 2.5 * int(np.argmax(near)) - 2.5, 0.1)
                need = (v * v - along * along) / (2.0 * gap)
                if need > 1.5:
                    out = min(out, -need / self.BRAKE_PER_ACTION)
                elif gap < 2.0 and along < 0.5:
                    out = min(out, -0.2)
                continue
            if speed < 0.5 or (o is ego and not self.polite):
                continue
            if abs(float(np.dot(np.asarray(o.heading), heading))) > 0.85:
                continue                        # going the same or the opposite way: not crossing
            there = pos + np.outer(t, np.asarray(o.velocity, dtype=float))
            near = np.hypot(*(there - own).T) < 4.5
            if near.any():
                k = int(np.argmax(near))
                meet = own[k]
                mine, theirs = np.hypot(*(meet - car.position)), np.hypot(*(meet - pos))
                if mine / v >= theirs / max(speed, 0.1) and mine > car.LENGTH / 2.0 + 2.0:
                    need = v * v / (2.0 * max(mine - car.LENGTH / 2.0 - 3.0, 0.5))
                    out = min(out, -min(need, 6.0) / self.BRAKE_PER_ACTION)
        return out

    # ------------------------------------------------------------ events
    def _update_event(self, ego) -> None:
        if self.event not in (BRAKE, CUT_IN) or self.phase == "done" or ego is None:
            return
        car = self.control_object
        if self.phase == "waiting":
            heading = np.asarray(ego.heading)
            rel = np.asarray(car.position) - np.asarray(ego.position)
            along = float(np.dot(rel, heading))
            side = float(-rel[0] * heading[1] + rel[1] * heading[0])
            gap = along - (car.LENGTH + ego.LENGTH) / 2.0
            same_way = float(np.dot(np.asarray(car.heading), heading)) > 0.9
            if not same_way or not 3.0 < gap <= self.trigger or ego.speed < 3.0:
                return
            if self.event == BRAKE and abs(side) < 2.0 and car.speed > 3.0:
                self.phase = "active"
            elif self.event == CUT_IN and 2.0 < abs(side) < 5.0 and car.speed > 2.0:
                lanes = self.control_object.navigation.current_ref_lanes
                if self.routing_target_lane in lanes and ego.lane in lanes and \
                        abs(lanes.index(self.routing_target_lane) - lanes.index(ego.lane)) == 1:
                    self.phase, self._target = "active", ego.lane
                    self._since = self.engine.episode_step
        elif self.event == BRAKE:
            if car.speed < 0.3:
                now = self.engine.episode_step * self._step_time()
                self._stopped_at = now if self._stopped_at is None else self._stopped_at
                if now - self._stopped_at >= self.hold:
                    self.phase = "done"
        else:
            _, lat = self._target.local_coordinates(car.position)
            late = (self.engine.episode_step - self._since) * self._step_time() > 5.0
            if abs(lat) < 0.4 or late or self._target not in car.navigation.current_ref_lanes:
                if car.lane is self._target:
                    self.routing_target_lane = self._target
                self.phase, self._target = "done", None

    def _step_time(self) -> float:
        cfg = self.engine.global_config
        return cfg["physics_world_step_size"] * cfg["decision_repeat"]


class ObstacleManager(BaseManager):
    """Places the obstacles of an episode along the ego's route and drives the moving ones."""

    PRIORITY = 12                     # after the map and the ego, whose route it needs

    def __init__(self, mix: ObstacleMix, config: ObstacleConfig | None = None):
        super().__init__()
        self.mix, self.config = mix, config or ObstacleConfig()
        self.static: list = []
        self.asleep: list = []        # vehicles that have not set off yet
        self.driving: list = []
        self.stood: dict = {}         # vehicle id -> s it has been standing
        self.leaving = set()                      # ids of vehicles whose road ends with the map
        self.names: dict[str, str] = {}

    # ------------------------------------------------------------- episode
    def before_reset(self) -> None:
        super().before_reset()
        self.static, self.asleep, self.driving, self.names, self.stood = [], [], [], {}, {}

    def reset(self) -> None:
        cfg, rng = self.config, self.np_random
        ego = self.engine.agent_manager.episode_created_agents[DEFAULT_AGENT]
        nodes = ego.navigation.checkpoints
        graph = self.engine.current_map.road_network.graph
        roads = [(a, b, graph[a][b]) for a, b in zip(nodes, nodes[1:])]
        lengths = np.array([group[0].length for _, _, group in roads])
        begin = np.concatenate([[0.0], np.cumsum(lengths)])
        start = float(ego.config["spawn_longitude"])
        lo, hi = start + cfg.clear_start, begin[-1] - cfg.clear_end
        total = max(2, int(round((hi - lo) / cfg.spacing)))
        n_static = int(round(total * self.mix.static_share))
        taken: list[tuple[float, int]] = []          # (distance along the route, lane number) in use

        def place(s: float):
            k = int(np.clip(np.searchsorted(begin, s, side="right") - 1, 0, len(roads) - 1))
            group = roads[k][2]
            return group, float(np.clip((s - begin[k]) / lengths[k], 0.0, 1.0))

        ego_lane = int(ego.lane_index[2])
        spots = np.arange(lo, hi, 1.0)
        for _ in range(n_static):
            ok = [s for s in spots if all(abs(s - q) >= cfg.static_gap for q, _ in taken)
                  and not any(self._in_junction(place(s + q)[0]) for q in (-cfg.junction_gap, 0.0, cfg.junction_gap))
                  and len(place(s)[0]) > 1]
            if not ok:
                break
            s = float(ok[rng.randint(0, len(ok))])
            group, share = place(s)
            n = len(group)
            k = min(ego_lane, n - 1) if rng.rand() < cfg.in_ego_lane else rng.randint(0, n)
            self._static_obstacle(group[k], share * group[k].length)
            taken.append((s, int(k)))

        n_moving = total - n_static
        arms = self._other_arms(nodes)
        n_cross = int(round(n_moving * cfg.crossing_share)) if arms else 0
        used: dict[tuple, list[float]] = {}
        for _ in range(n_cross):
            lanes = arms[rng.randint(0, len(arms))]
            lane = lanes[rng.randint(0, len(lanes))]
            free = [q for q in np.arange(2.0, lane.length - 6.0, 2.0)
                    if all(abs(q - u) >= cfg.vehicle_gap for u in used.get(lane.index, []))]
            if free:
                q = float(free[rng.randint(0, len(free))])
                used.setdefault(lane.index, []).append(q)
                self._vehicle(lane, q, CROSSING)
        for _ in range(n_moving - n_cross):
            options = []
            for s in spots[::2]:
                group, _ = place(s)
                if self._in_junction(group):
                    continue
                options += [(s, k) for k in range(len(group))
                            if all(abs(s - q) >= cfg.vehicle_gap or k != j for q, j in taken)]
            if not options:
                break
            s, k = options[rng.randint(0, len(options))]
            group, share = place(s)
            draw = rng.rand()
            event = BRAKE if draw < cfg.brake_share else CUT_IN if draw < cfg.brake_share + cfg.cut_in_share \
                else CRUISE
            self._vehicle(group[k], share * group[k].length, event)
            taken.append((s, k))

    @staticmethod
    def _in_junction(group) -> bool:
        return "UNSTRUCTURE" in str(getattr(group[0], "metadrive_type", ""))

    def _other_arms(self, nodes) -> list:
        """Lanes leading into the route's junctions from arms the ego does not use."""
        graph = self.engine.current_map.road_network.graph
        on_route = set(zip(nodes, nodes[1:]))
        out = []
        for block in self.engine.current_map.blocks:
            if block.ID not in ("X", "T", "O"):
                continue
            inside = {n for a, ends in block.block_network.graph.items() for n in (a, *ends)}
            if not any(a in inside and b in inside for a, b in on_route):
                continue
            for road in block.get_respawn_roads():
                a, b = road.start_node, road.end_node
                if (a, b) not in on_route and a in graph and b in graph[a]:
                    out.append(graph[a][b])
        return out

    # ----------------------------------------------------------- obstacles
    def _static_obstacle(self, lane, s: float) -> None:
        rng = self.np_random
        draw = rng.rand()
        lateral = float(rng.uniform(-0.4, 0.4))
        if draw < 0.5:
            car = self.spawn_object(self._vehicle_class(), vehicle_config=self._vehicle_config(lane, s, lateral))
            car.set_break_down()
            self._add_static(car)
            return
        heading = lane.heading_theta_at(s)
        fixed = dict(lane=lane, heading_theta=heading, static=True)
        if draw < 0.8:
            self._add_static(self.spawn_object(TrafficBarrier, position=lane.position(s, lateral), **fixed))
        else:
            for offset in (-1.0, 0.0, 1.0):
                self._add_static(self.spawn_object(TrafficCone, position=lane.position(s, lateral + offset), **fixed))

    def _add_static(self, obj) -> None:
        self.names[obj.id] = f"static_{len(self.static) + 1}"
        self.static.append(obj)

    def _vehicle_class(self):
        return (SVehicle, MVehicle, LVehicle, XLVehicle)[int(self.np_random.choice(4, p=[0.3, 0.35, 0.25, 0.1]))]

    def _vehicle_config(self, lane, s: float, lateral: float = 0.0, destination: str | None = None) -> dict:
        return {**self.engine.global_config["traffic_vehicle_config"], "spawn_lane_index": lane.index,
                "destination": destination or lane.index[1],
                "spawn_longitude": float(s), "spawn_lateral": float(lateral), "enable_reverse": False}

    def _destination(self, lane) -> str:
        """Where a vehicle that starts in ``lane`` is going: half of them the ego's way, the
        others to any road out of a block that their road leads to."""
        network = self.engine.current_map.road_network
        start, end = lane.index[:2]
        ego = self.engine.agent_manager.episode_created_agents[DEFAULT_AGENT].navigation.checkpoints[-1]
        exits = []
        for block in self.engine.current_map.blocks[1:]:
            for socket in block.get_socket_list():
                node = socket.positive_road.end_node
                way = network.shortest_path(lane.index, node)
                if len(way) > 2 and way[1] == end and start not in way[1:]:
                    exits.append(node)
        if ego in exits and self.np_random.rand() < 0.5:
            return ego
        return exits[self.np_random.randint(0, len(exits))] if exits else end

    def _vehicle(self, lane, s: float, event: str) -> None:
        cfg, rng = self.config, self.np_random
        car = self.spawn_object(self._vehicle_class(), vehicle_config=self._vehicle_config(lane, s, 0.0, self._destination(lane)))
        self.names[car.id] = f"{event}_{len(self.asleep) + 1}"
        self.add_policy(car.id, TrafficDriver, car, self.generate_seed(), event,
                        float(rng.uniform(*cfg.cruise_speed)), event != CROSSING or rng.rand() < cfg.polite_share,
                        float(rng.uniform(*cfg.brake_decel)), float(rng.uniform(*cfg.brake_hold)),
                        float(rng.uniform(*cfg.event_range)))
        self.asleep.append(car)

    # ------------------------------------------------------------ stepping
    def before_step(self) -> dict:
        ego = self.engine.agent_manager.active_agents.get(DEFAULT_AGENT)
        if ego is not None and self.asleep:
            here = np.asarray(ego.position)
            waiting = []
            for car in self.asleep:
                if math.hypot(*(np.asarray(car.position) - here)) > self.config.wake_range:
                    waiting.append(car)
                    continue
                speed = self.engine.get_policy(car.name).NORMAL_SPEED / 3.6
                car.set_velocity([1.0, 0.0], 0.8 * speed, in_local_frame=True)
                self.driving.append(car)
            self.asleep = waiting
        for car in self.driving:
            self._drive_on(car)
            car.before_step(self.engine.get_policy(car.name).act())
        return {}

    def _drive_on(self, car) -> None:
        """Give a vehicle on the last road of its route a new destination further on, if there is one,
        and one that took another way than planned a route from where it is. Either would otherwise go
        straight on without a lane."""
        nav, driver = car.navigation, self.engine.get_policy(car.name)
        if driver.routing_target_lane is not None:
            s, lat = driver.routing_target_lane.local_coordinates(car.position)
            if s > driver.routing_target_lane.length + 3.0 or abs(lat) > 4.0:
                nav.set_route(car.lane.index, self._destination(car.lane))
                driver.routing_target_lane = car.lane
                self.leaving.discard(car.id)
        if nav.next_ref_lanes is None and car.id not in self.leaving:
            lane = nav.current_ref_lanes[0]
            onward = self._destination(lane)
            if onward == lane.index[1]:
                self.leaving.add(car.id)             # the road ends there, and so does the map
            else:
                nav.set_route(lane.index, onward)

    def after_step(self, *args, **kwargs) -> dict:
        gone = []
        step = self.engine.global_config["physics_world_step_size"] * self.engine.global_config["decision_repeat"]
        for car in self.driving:
            car.after_step()
            self.stood[car.id] = self.stood.get(car.id, 0.0) + step if car.speed < 0.3 else 0.0
            if not car.on_lane or self.stood[car.id] > self.config.clear_after:
                gone.append(car)
        for car in gone:                      # drove off the end of the map, or jammed with another
            self.driving.remove(car)
            self.clear_objects([car.id])
        return {}


__all__ = ["ObstacleMix", "MIXES", "ObstacleConfig", "ObstacleManager", "TrafficDriver", "BRAKE", "CUT_IN", "CROSSING",
           "CRUISE"]
