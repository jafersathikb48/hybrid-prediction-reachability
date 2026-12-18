"""The built-in 2D simulator."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

from .geometry import box_corners, boxes_overlap
from .interface import Goal, SimulatorInterface, StepResult, WorldState
from .lane_map import LaneMap
from .obstacles import Obstacle, ScriptedVehicle
from .vehicle import KinematicBicycle, VehicleParams, VehicleState


@dataclass
class Frame:
    """One logged instant, used for animation and for evaluation."""

    time: float
    ego: VehicleState
    obstacles: list
    steer_cmd: float
    accel_cmd: float


class Sim2D(SimulatorInterface):
    """Kinematic bicycle ego vehicle on a lane map with scripted obstacles.

    Parameters
    ----------
    lane_map:  the road network
    ego:       initial ego state
    goal:      where the ego should go
    obstacles: static and scripted dynamic obstacles
    dt:        simulation step (s). The planner normally runs every 0.2 s,
               i.e. every ``steps_per(0.2)`` steps.
    max_time:  episode time limit (s)
    traffic:   optional ``TrafficManager`` with reactive background vehicles
    sensor:    optional ``SensorModel``; ``get_state`` then reports noisy,
               range-limited obstacles (the truth stays in ``history``)
    route:     optional ego reference route; defaults to the goal destination's path
    """

    def __init__(self, lane_map: LaneMap, ego: VehicleState, goal: Goal,
                 obstacles: list[Obstacle] | None = None, dt: float = 0.05,
                 ego_params: VehicleParams | None = None, max_time: float = 40.0,
                 name: str = "scenario", stop_on_collision: bool = True,
                 traffic=None, sensor=None, route=None):
        self.lane_map = lane_map
        self.dt = dt
        self.max_time = max_time
        self.name = name
        self.stop_on_collision = stop_on_collision
        self.model = KinematicBicycle(ego_params or VehicleParams(length=ego.length, width=ego.width))
        self.sensor = sensor
        self.route = route
        memo = {id(lane_map): lane_map}     # never copy the (possibly large) map
        self._init = (ego.copy(), copy.deepcopy(goal), copy.deepcopy((obstacles or [], traffic), memo))
        self.reset()

    # ------------------------------------------------------------ interface
    def reset(self) -> WorldState:
        ego, goal, world = self._init
        self.ego = ego.copy()
        self.goal = copy.deepcopy(goal)
        obstacles, traffic = copy.deepcopy(world, {id(self.lane_map): self.lane_map})
        self.obstacles: list[Obstacle] = obstacles
        self.traffic = traffic
        if self.sensor is not None:
            self.sensor.reset()
        self.time = 0.0
        self._cmd = (0.0, 0.0)
        self.last_result = StepResult(0.0)
        self.history: list[Frame] = []
        self.collisions: list[tuple[float, str]] = []
        self._record()
        return self.get_state()

    def _true_obstacles(self) -> list:
        states = [o.state() for o in self.obstacles if o.active]
        if self.traffic is not None:
            states += self.traffic.states()
        return states

    def get_state(self) -> WorldState:
        obstacles = self._true_obstacles()
        if self.sensor is not None:
            obstacles = self.sensor.observe(self.ego, obstacles)
        return WorldState(self.time, self.ego.copy(), obstacles, copy.copy(self.goal))

    def get_ego_state(self) -> VehicleState:
        return self.ego.copy()

    def get_map(self) -> LaneMap:
        return self.lane_map

    def apply_control(self, steer: float, accel: float) -> None:
        if not (math.isfinite(steer) and math.isfinite(accel)):
            raise ValueError("steer and accel must be finite numbers")
        self._cmd = (float(steer), float(accel))

    def step(self) -> StepResult:
        if self.done:
            return self.last_result
        steer, accel = self._cmd
        self.ego = self.model.step(self.ego, steer, accel, self.dt)
        for o in self.obstacles:
            if getattr(o, "keep_distance", False):
                o.ego = self.ego
            o.update(self.time, self.dt)
        if self.traffic is not None:
            self.traffic.update(self.time, self.dt, self.ego)
        self.time = round(self.time + self.dt, 9)
        self.last_result = self._check()
        self._record()
        return self.last_result

    # -------------------------------------------------------------- extras
    @property
    def done(self) -> bool:
        r = self.last_result
        return r.goal_reached or r.timed_out or (r.collision and self.stop_on_collision)

    def true_obstacles(self) -> list:
        """Where every obstacle really is, without sensor noise (evaluation only, like ``ground_truth``)."""
        return self._true_obstacles()

    def ground_truth(self) -> dict[str, str | None]:
        """True destination of each scripted vehicle (for evaluation only)."""
        truth = {o.id: o.true_destination for o in self.obstacles if isinstance(o, ScriptedVehicle)}
        if self.traffic is not None:
            truth.update({v.id: v.true_destination for v in self.traffic.vehicles if v.active})
        return truth

    def _check(self) -> StepResult:
        e = self.ego
        ego_box = box_corners(e.x, e.y, e.yaw, e.length, e.width)
        hits = []
        for s in self._true_obstacles():
            # cheap distance check before the exact box test
            if math.hypot(s.x - e.x, s.y - e.y) > (s.length + e.length) * 0.75 + 1.0:
                continue
            if boxes_overlap(ego_box, box_corners(s.x, s.y, s.yaw, s.length, s.width)):
                hits.append(s.id)
        for h in hits:
            self.collisions.append((self.time, h))
        g = self.goal
        return StepResult(
            time=self.time,
            collision=bool(hits),
            collided_with=hits,
            off_road=not self.lane_map.on_road(e.x, e.y),
            goal_reached=math.hypot(e.x - g.x, e.y - g.y) <= g.tolerance,
            timed_out=self.time >= self.max_time - 1e-9,
        )

    def _record(self) -> None:
        self.history.append(Frame(self.time, self.ego.copy(), self._true_obstacles(), *self._cmd))
