"""The built-in 2D simulator (M1)."""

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
    """One logged instant, used for animation and for M6."""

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
    """

    def __init__(self, lane_map: LaneMap, ego: VehicleState, goal: Goal,
                 obstacles: list[Obstacle] | None = None, dt: float = 0.05,
                 ego_params: VehicleParams | None = None, max_time: float = 40.0,
                 name: str = "scenario", stop_on_collision: bool = True):
        self.lane_map = lane_map
        self.dt = dt
        self.max_time = max_time
        self.name = name
        self.stop_on_collision = stop_on_collision
        self.model = KinematicBicycle(ego_params or VehicleParams(length=ego.length, width=ego.width))
        self._init = (ego.copy(), copy.deepcopy(goal), copy.deepcopy(obstacles or []))
        self.reset()

    # ------------------------------------------------------------ interface
    def reset(self) -> WorldState:
        ego, goal, obstacles = self._init
        self.ego = ego.copy()
        self.goal = copy.deepcopy(goal)
        self.obstacles: list[Obstacle] = copy.deepcopy(obstacles)
        self.time = 0.0
        self._cmd = (0.0, 0.0)
        self.last_result = StepResult(0.0)
        self.history: list[Frame] = []
        self.collisions: list[tuple[float, str]] = []
        self._record()
        return self.get_state()

    def get_state(self) -> WorldState:
        return WorldState(self.time, self.ego.copy(),
                          [o.state() for o in self.obstacles if o.active],
                          copy.copy(self.goal))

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
            o.update(self.time, self.dt)
        self.time = round(self.time + self.dt, 9)
        self.last_result = self._check()
        self._record()
        return self.last_result

    # -------------------------------------------------------------- extras
    @property
    def done(self) -> bool:
        r = self.last_result
        return r.goal_reached or r.timed_out or (r.collision and self.stop_on_collision)

    def ground_truth(self) -> dict[str, str | None]:
        """True destination of each scripted vehicle (for evaluation only)."""
        return {o.id: o.true_destination for o in self.obstacles if isinstance(o, ScriptedVehicle)}

    def _check(self) -> StepResult:
        e = self.ego
        ego_box = box_corners(e.x, e.y, e.yaw, e.length, e.width)
        hits = []
        for o in self.obstacles:
            if not o.active:
                continue
            s = o.state()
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
        self.history.append(Frame(self.time, self.ego.copy(),
                                  [o.state() for o in self.obstacles if o.active], *self._cmd))
