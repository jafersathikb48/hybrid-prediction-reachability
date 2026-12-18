"""One closed-loop drive with one method, scored for the comparison.

The whole stack drives the ego from its start to its goal through random
traffic (see ``hpr.planning.stack``) and the drive is scored on:

* **outcome**      goal reached, collision (and how), or time out; share of the route driven
* **safety**       smallest true gap to any road user; time off the road
* **progress and comfort**  mean speed, time stopped, hard brakes, RMS jerk
* **set size**     the area inside the ego's own reachable area that the obstacle sets
                   occupy, 1 to 4 s ahead (every 5th planning step, on a 1 m grid). The
                   smaller it is, the more room the planner has; it only means something
                   next to the collision rate
* **coverage**     for methods whose sets are sized by prediction margins: of every
                   checked prediction, the share of horizon steps where the vehicle
                   stayed within the margin of the destination it really took, kept per
                   destination and per move type
* **decisions**    share of planning steps that were clear, fail-safe or fallback
* **compute**      milliseconds per planning step, module by module

Every method drives exactly the same scenarios (map, seed, traffic), so
methods can be compared drive by drive.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field

import numpy as np

from hpr.env.generator import ScenarioConfig, random_scenario
from hpr.planning.evaluation import _collision_kind, _motion, _true_gap
from hpr.planning.planner import CLEAR, FAIL_SAFE, FALLBACK, HARD_BRAKE
from hpr.planning.stack import DrivingStack, drive
from hpr.prediction import TrafficMemory
from hpr.prediction.evaluation import resolve_map

from .methods import METHODS, Method

AREA_STEPS = (4, 9, 14, 19)          # intervals ending at 1, 2, 3, 4 s
AREA_EVERY = 5                       # planning steps between area samples (1 s)
MODULES = ("screening", "prediction", "reachability", "planning")


@dataclass
class DriveResult:
    """How one drive with one method went."""

    map: str
    seed: int
    method: str
    outcome: str                      # "goal", "collision" or "timeout"
    time: float
    route_length: float
    progress: float
    collision_kind: str = ""
    min_gap: float = math.inf
    off_road_time: float = 0.0
    mean_speed: float = 0.0
    stopped_share: float = 0.0
    hard_brakes: int = 0
    rms_jerk: float = 0.0
    steps: int = 0
    high_risk: float = 0.0            # vehicles sent to prediction per planning step
    status: dict = field(default_factory=dict)          # share of planning steps per status
    compute_ms: dict = field(default_factory=dict)      # module -> [mean, p99, max]
    compute_samples: list = field(default_factory=list)  # total ms of every planning step
    # set size: sums over the sampled steps (divide by area_samples)
    area_samples: int = 0
    reach_m2: list = field(default_factory=lambda: [0.0] * len(AREA_STEPS))
    occupied_m2: list = field(default_factory=lambda: [0.0] * len(AREA_STEPS))
    # coverage: key -> [covered horizon steps, observed horizon steps, checked predictions]
    coverage_dest: dict = field(default_factory=dict)
    coverage_move: dict = field(default_factory=dict)
    coverage_step: list = field(default_factory=list)   # per horizon step [covered, observed]
    margin_m: list = field(default_factory=list)        # mean margin of the realised mode at 1..4 s
    cold_start: list = field(default_factory=lambda: [0, 0])   # checked predictions on the cold-start margin, all

    @property
    def completion(self) -> float:
        if self.outcome == "goal":
            return 1.0
        return min(1.0, self.progress / max(self.route_length, 1e-6))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["completion"] = self.completion
        return d


def build_stack(sim, method: Method, memory: TrafficMemory | None = None, model=None) -> DrivingStack:
    return DrivingStack.for_sim(sim, memory=memory, model=model, prediction=method.prediction_config(),
                                reachability=method.reachability_config(), use_screening=method.screening)


def run_drive(map_name: str, seed: int, method: Method | str, scenario: ScenarioConfig,
              memory: TrafficMemory | None = None, model=None, areas: bool = True) -> DriveResult:
    """Drive one scenario with one method and score it."""
    method = METHODS[method] if isinstance(method, str) else method
    sim = random_scenario(resolve_map(map_name), seed=seed, config=scenario)
    stack = build_stack(sim, method, memory, model)
    gaps: list[float] = []
    reach = np.zeros(len(AREA_STEPS))
    occ = np.zeros(len(AREA_STEPS))
    n_area = 0

    def on_plan(state, plan, st):
        nonlocal n_area, reach, occ
        gaps.append(_true_gap(sim))
        if areas and (len(gaps) - 1) % AREA_EVERY == 0 and st.last_reach is not None:
            a = st.last_reach.areas(AREA_STEPS)
            if len(a["k"]) == len(AREA_STEPS):
                reach += a["reach"]
                occ += a["occupied"]
                n_area += 1

    ep = drive(sim, stack, on_plan=on_plan)
    stack.predictor.reset()            # close the open tracks: what can still be checked is checked
    log = ep.tracking
    speed = np.array([x.speed for x in log])
    accel = np.array([x.applied_accel for x in log])
    lat = np.array([x.lat_accel for x in log])
    motion = _motion(None, speed, accel, lat, sim.dt)
    comp = {m: np.array([getattr(s, f"{m}_ms") for s in ep.steps]) for m in MODULES}
    comp["total"] = sum(comp.values())
    res = DriveResult(
        map_name, seed, method.name, ep.outcome, ep.time, ep.route_length, ep.progress,
        collision_kind=_collision_kind(sim), min_gap=float(min(gaps)) if gaps else math.inf,
        off_road_time=ep.extra.get("off_road_time", 0.0),
        mean_speed=motion["mean_speed"], stopped_share=motion["stopped_share"],
        hard_brakes=motion["hard_brakes"], rms_jerk=motion["rms_jerk"], steps=len(ep.steps),
        high_risk=float(np.mean([s.high_risk for s in ep.steps])) if ep.steps else 0.0,
        status={k: ep.share(k) for k in (CLEAR, FAIL_SAFE, HARD_BRAKE, FALLBACK)},
        compute_ms={m: [float(v.mean()), float(np.percentile(v, 99)), float(v.max())]
                    for m, v in comp.items() if len(v)},
        compute_samples=[round(float(x), 2) for x in comp["total"]],
        area_samples=n_area, reach_m2=reach.tolist(), occupied_m2=occ.tolist())
    if method.uses_margins:
        _coverage(res, stack.predictor.outcomes)
    return res


def _coverage(res: DriveResult, outcomes) -> None:
    """Margin coverage of the destination each vehicle really took."""
    dest = defaultdict(lambda: [0, 0, 0])
    move = defaultdict(lambda: [0, 0, 0])
    K = None
    step_cov = step_obs = None
    margin_sum = None
    margin_n = 0
    for out in outcomes:
        r = out.realized
        if r is None or r.dest.move == "unmapped" or out.how == "unexplained":
            continue
        seen = ~np.isnan(out.errors)
        if not seen.any():
            continue
        if K is None:
            K = len(out.errors)
            step_cov, step_obs = np.zeros(K, int), np.zeros(K, int)
            margin_sum = np.zeros(4)
        cov = out.covered & seen
        res.cold_start[0] += r.group == "cold start"
        res.cold_start[1] += 1
        for table, key in ((dest, r.dest.id), (move, r.dest.move)):
            row = table[key]
            row[0] += int(cov.sum())
            row[1] += int(seen.sum())
            row[2] += 1
        step_cov += cov
        step_obs += seen
        idx = [k for k in (5, 10, 15, 20) if k < len(r.margin)]
        if len(idx) == 4:
            margin_sum += np.asarray(r.margin)[idx]
            margin_n += 1
    res.coverage_dest = {k: v for k, v in dest.items()}
    res.coverage_move = {k: v for k, v in move.items()}
    if K is not None:
        res.coverage_step = [[int(c), int(o)] for c, o in zip(step_cov, step_obs)]
    if margin_n:
        res.margin_m = (margin_sum / margin_n).tolist()


__all__ = ["DriveResult", "run_drive", "build_stack", "AREA_STEPS", "MODULES"]
