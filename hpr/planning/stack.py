"""The whole driving stack in one object, and the loop that drives a simulator with it.

Every 0.2 s::

    state --> screening --> prediction --> reachability --> planning --> plan
                 ^                                                       |
                 +------------ intended path (last plan) <---------------+

and at every simulator step in between, the controller follows the plan.
Screening's time to collision runs along the path the ego intends to drive
(the last plan's path), so a lane change is screened along the new lane.

``drive(sim, stack)`` runs one episode through the simulator interface
only (``get_state``, ``apply_control``, ``step``, plus ``get_ego_state`` for
the controller's high-rate ego pose) and returns an ``Episode`` with what
happened and how long each module took.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from hpr.env.geometry import Path
from hpr.env.lane_map import LaneMap
from hpr.env.vehicle import VehicleParams
from hpr.prediction import PredictionConfig, Predictor, TrafficMemory
from hpr.reachability import Reachability, ReachabilityConfig
from hpr.screening import ObstacleScreener, ScreeningConfig

from .control import PIDConfig, PurePursuitConfig, TrajectoryTracker
from .planner import CLEAR, FAIL_SAFE, FALLBACK, Plan, Planner, PlannerConfig

PLAN_PERIOD = 0.2


@dataclass
class StepRecord:
    """One planning step."""

    time: float
    x: float
    y: float
    v: float
    status: str
    reason: str
    path_kind: str
    target_lane: int
    profile: str
    screening_ms: float
    prediction_ms: float
    reachability_ms: float
    planning_ms: float
    candidates: int
    safe: int
    clear: int
    high_risk: int
    obstacles: int
    clearance: float          # smallest clearance of the chosen profile over the horizon (m)


@dataclass
class Episode:
    name: str
    outcome: str                      # "goal", "collision" or "timeout"
    time: float
    steps: list[StepRecord]
    collisions: list                  # (time, obstacle id)
    distance: float                   # metres driven
    route_length: float
    progress: float                   # metres of route covered
    tracking: list = field(default_factory=list)
    plans: list = field(default_factory=list)       # kept only when asked for (drawing)
    extra: dict = field(default_factory=dict)

    @property
    def completion(self) -> float:
        return min(1.0, self.progress / max(self.route_length, 1e-6))

    def share(self, status: str) -> float:
        return sum(1 for s in self.steps if s.status == status) / max(len(self.steps), 1)


class DrivingStack:
    """Screening, prediction, reachability, planning and control, wired together."""

    def __init__(self, lane_map: LaneMap, route: Path, lane_ids: list[str] | None = None,
                 ego_params: VehicleParams | None = None, memory: TrafficMemory | None = None, model=None,
                 screening: ScreeningConfig | None = None, prediction: PredictionConfig | None = None,
                 reachability: ReachabilityConfig | None = None, planner: PlannerConfig | None = None,
                 pursuit: PurePursuitConfig | None = None, pid: PIDConfig | None = None,
                 use_screening: bool = True):
        self.params = ego_params or VehicleParams()
        self.route = route
        self.screener = ObstacleScreener(screening, ego_params=self.params)
        self.predictor = Predictor(lane_map, prediction, memory=memory, model=model)
        self.reach = Reachability(lane_map, reachability, ego_params=self.params)
        self.planner = Planner(lane_map, route, lane_ids, planner, ego_params=self.params)
        self.tracker = TrajectoryTracker(self.params, pursuit, pid)
        self.use_screening = use_screening     # False: every obstacle goes on to prediction and reachability
        self.last_screening = None
        self.last_prediction = None
        self.last_reach = None
        self.last_plan: Plan | None = None
        self.timing: dict[str, float] = {}

    @classmethod
    def for_sim(cls, sim, **kwargs) -> "DrivingStack":
        """A stack for a simulator scenario: its map, route, route lanes and ego limits."""
        from hpr.env import ego_route
        lane_ids = getattr(sim, "route_lanes", None)
        if lane_ids is None and getattr(sim, "goal", None) is not None and sim.goal.destination_id:
            lane_ids = sim.lane_map.destinations[sim.goal.destination_id].lane_ids
        return cls(sim.get_map(), ego_route(sim), lane_ids, ego_params=sim.model.params, **kwargs)

    def reset(self) -> None:
        """Start a new drive (the prediction memory is kept)."""
        self.screener.reset()
        self.predictor.reset()
        self.reach.reset()
        self.planner.reset()
        self.tracker.reset()
        self.last_plan = None

    def perceive(self, state, intended: Path | None = None):
        """Screening, prediction and reachability of one step: ``(screened, predicted, sets)``.
        ``intended`` is the path the ego means to drive (default: its route)."""
        t0 = time.perf_counter()
        screened = self.screener.update(state, intended or self.route) if self.use_screening else None
        t1 = time.perf_counter()
        predicted = self.predictor.update(state, screened)
        t2 = time.perf_counter()
        result = self.reach.update(state, screened, predicted)
        t3 = time.perf_counter()
        self.last_screening, self.last_prediction, self.last_reach = screened, predicted, result
        self.timing = {"screening": t1 - t0, "prediction": t2 - t1, "reachability": t3 - t2}
        return screened, predicted, result

    def plan(self, state) -> Plan:
        intended = self.last_plan.intended_path() if self.last_plan is not None else None
        _, _, result = self.perceive(state, intended)
        t0 = time.perf_counter()
        plan = self.planner.plan(state, result)
        self.timing["planning"] = time.perf_counter() - t0
        self.tracker.set_plan(plan)
        self.last_plan = plan
        return plan

    def control(self, ego, now: float) -> tuple[float, float]:
        return self.tracker(ego, now)

    def record(self, state, plan: Plan) -> StepRecord:
        tm = self.timing
        if self.last_screening is not None:
            hr = len(self.last_screening.for_prediction)
        else:
            hr = sum(1 for o in state.obstacles if o.kind != "static")
        clear = plan.clearance[np.isfinite(plan.clearance)]
        return StepRecord(state.time, state.ego.x, state.ego.y, state.ego.v, plan.status, plan.reason,
                          plan.path.kind, plan.path.lane, plan.profile.name,
                          1e3 * tm.get("screening", 0.0), 1e3 * tm.get("prediction", 0.0),
                          1e3 * tm.get("reachability", 0.0), 1e3 * tm.get("planning", 0.0),
                          plan.counts.get("candidates", 0), plan.counts.get("safe", 0), plan.counts.get("clear", 0),
                          hr, len(state.obstacles), float(clear.min()) if len(clear) else math.inf)


def drive(sim, stack: DrivingStack, period: float = PLAN_PERIOD, keep_plans: bool = False,
          on_plan=None) -> Episode:
    """Drive one episode: plan every ``period`` seconds, control at every simulator step."""
    n = sim.steps_per(period)
    steps: list[StepRecord] = []
    plans = []
    ego_state = getattr(sim, "get_ego_state", None)
    start = sim.get_state().ego
    dist = 0.0
    off_road = 0
    last_xy = (start.x, start.y)
    while not sim.done:
        state = sim.get_state()
        plan = stack.plan(state)
        steps.append(stack.record(state, plan))
        if keep_plans:
            plans.append((plan, stack.last_reach, stack.last_screening, stack.last_prediction))
        if on_plan is not None:
            on_plan(state, plan, stack)
        for i in range(n):
            ego = state.ego if i == 0 or ego_state is None else ego_state()
            steer, accel = stack.control(ego, state.time + i * sim.dt)
            sim.apply_control(steer, accel)
            res = sim.step()
            off_road += bool(getattr(res, "off_road", False))
            if ego_state is not None:
                e = ego_state()
                dist += math.hypot(e.x - last_xy[0], e.y - last_xy[1])
                last_xy = (e.x, e.y)
            if res.done:
                break
    res = sim.last_result
    outcome = "collision" if res.collision else ("goal" if res.goal_reached else "timeout")
    final = sim.get_state().ego
    ref = stack.planner.ref
    progress = ref.locate(final.x, final.y, final.yaw, stack.planner._s).s
    return Episode(sim.name, outcome, sim.time, steps, list(getattr(sim, "collisions", [])), dist, ref.goal_s,
                   min(progress, ref.goal_s), list(stack.tracker.log), plans,
                   extra={"off_road_time": off_road * sim.dt})


__all__ = ["DrivingStack", "drive", "Episode", "StepRecord", "PLAN_PERIOD", "CLEAR", "FAIL_SAFE", "FALLBACK"]
