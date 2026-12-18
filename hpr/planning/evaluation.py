"""Closed-loop evaluation of planning and control: the ego drives itself and is scored.

On every scenario (a map, a seed and a traffic level) the whole stack
(screening, prediction, reachability, planning, control) drives the ego
from its start to its goal through random traffic, and the drive is scored
on what matters on the road:

* **outcome**    reached the goal, collided, or ran out of time; share of the route driven
* **safety**     collisions, and how each happened (the ego moving into something, or the
                 ego hit while standing still or from behind); the smallest true gap to any
                 other road user; time with a wheel off the road
* **progress**   mean speed, share of time stopped, longest stop
* **comfort**    hard braking (below -4 m/s^2), RMS jerk (of the acceleration averaged over
                 0.2 s), 95th percentile of sideways acceleration
* **tracking**   RMS cross-track and speed error of the controller
* **decisions**  share of planning steps that were clear, fail-safe, fail-safe with hard
                 braking, or fallback (nothing safe)
* **compute**    milliseconds per planning step for each module and the whole stack

The simple reference driver (route following with car following, no
prediction, never swerves, does not look out at junctions) drives the same
scenarios as a baseline for progress and comfort. Traffic gives way to the
ego at junctions, so it can do well there; it has no answer to a car cutting
in or a parked car in its lane.

Before scoring on a map, prediction watches traffic there for a few
scenarios (``warm_up``), so its margins are learned, as they would be on a
car that has driven the area before. Evaluation seeds never overlap the
warm-up seeds.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from hpr.env import ReferenceDriver, ego_route
from hpr.env.generator import ScenarioConfig, random_scenario
from hpr.env.geometry import box_corners
from hpr.env.places import PLACES, place_scenario, traffic_config
from hpr.env.sensors import REALISTIC
from hpr.prediction import Predictor, TrafficMemory
from hpr.prediction.evaluation import resolve_map
from hpr.reachability import POLICIES, ReachabilityConfig
from hpr.reachability.geometry import box_gaps

from .planner import CLEAR, FAIL_SAFE, FALLBACK, HARD_BRAKE
from .stack import PLAN_PERIOD, DrivingStack, drive

HARD_BRAKE_DECEL = 4.0          # m/s^2: braking harder than this counts as a hard brake
STOPPED = 0.3                   # m/s


def scenario_for(map_name: str, level: str | None = None, duration: float = 90.0,
                 sensor: dict | None = REALISTIC) -> ScenarioConfig:
    """The scenario settings for a map: a place's own traffic level (or ``level``), realistic sensing."""
    if map_name in PLACES:
        return place_scenario(map_name, level, sensor=sensor, duration=duration)
    cfg = ScenarioConfig(sensor=sensor, duration=duration)
    return replace(cfg, traffic=traffic_config(level)) if level else cfg


def warm_up(map_name: str, runs: int, memory: TrafficMemory, seed0: int = 1000, duration: float = 60.0,
            level: str | None = None) -> None:
    """Drive ``runs`` random scenarios on a map with the simple reference driver while prediction
    watches the traffic, so its error memory (and so its margins) is learned before planning."""
    cfg = scenario_for(map_name, level, duration)
    for k in range(runs):
        sim = random_scenario(resolve_map(map_name), seed=seed0 + k, config=cfg)
        driver = ReferenceDriver(ego_route(sim), 10.0, params=sim.model.params)
        pred = Predictor(sim.get_map(), memory=memory)
        while not sim.done:
            state = sim.get_state()
            pred.update(state)
            sim.apply_control(*driver(state))
            for _ in range(sim.steps_per(PLAN_PERIOD)):
                if sim.step().done:
                    break
        pred.reset()


# ------------------------------------------------------------------ scores
@dataclass
class DriveScore:
    """How one drive went."""

    map: str
    seed: int
    driver: str                          # "planner" or "reference"
    outcome: str                         # "goal", "collision" or "timeout"
    time: float
    route_length: float
    progress: float
    collisions: int = 0
    collision_kind: str = ""             # "ego moving", "hit while stopped", "hit from behind"
    min_gap: float = math.inf            # smallest true gap to another road user (m)
    off_road_time: float = 0.0
    mean_speed: float = 0.0
    stopped_share: float = 0.0
    longest_stop: float = 0.0
    hard_brakes: int = 0
    rms_jerk: float = 0.0
    lat_accel_p95: float = 0.0
    cross_track_rms: float = 0.0
    speed_error_rms: float = 0.0
    status: dict = field(default_factory=dict)       # share of planning steps per status
    compute_ms: dict = field(default_factory=dict)   # module -> (mean, p99)

    @property
    def completion(self) -> float:
        """Share of the route driven (1 at the goal, which is reached a few metres before the route's end)."""
        if self.outcome == "goal":
            return 1.0
        return min(1.0, self.progress / max(self.route_length, 1e-6))


def _true_gap(sim) -> float:
    """Smallest true gap (m) between the ego body and any obstacle within 30 m."""
    e = sim.get_ego_state()
    near = [o for o in sim.true_obstacles() if abs(o.x - e.x) < 30.0 and abs(o.y - e.y) < 30.0]
    if not near:
        return math.inf
    ego = box_corners(e.x, e.y, e.yaw, e.length, e.width)
    boxes = np.array([box_corners(o.x, o.y, o.yaw, o.length, o.width) for o in near])
    return float(box_gaps(ego[None], boxes).min())


def _collision_kind(sim) -> str:
    """How the ego's first collision happened, from where the other road user was."""
    if not sim.collisions:
        return ""
    e = sim.get_ego_state()
    hit = sim.collisions[0][1]
    o = next((x for x in sim.true_obstacles() if x.id == hit), None)
    if e.v < 0.5:
        return "hit while stopped"
    if o is not None:
        along = (o.x - e.x) * math.cos(e.yaw) + (o.y - e.y) * math.sin(e.yaw)
        if along < -0.5 * e.length and o.v > e.v:
            return "hit from behind"
    return "ego moving"


def _motion(times: np.ndarray, speed: np.ndarray, accel: np.ndarray, lat: np.ndarray, dt: float) -> dict:
    stopped = speed < STOPPED
    longest, run = 0.0, 0.0
    for s in stopped:
        run = run + dt if s else 0.0
        longest = max(longest, run)
    hard = accel < -HARD_BRAKE_DECEL
    onsets = int(np.sum(hard[1:] & ~hard[:-1]) + (hard[0] if len(hard) else 0))
    # jerk of the acceleration averaged over each 0.2 s (what the occupants feel; the simulator
    # applies a new acceleration instantly, which no real powertrain does)
    k = max(1, int(round(PLAN_PERIOD / dt)))
    m = len(accel) // k
    smooth = accel[:m * k].reshape(m, k).mean(axis=1) if m else np.zeros(1)
    jerk = np.diff(smooth) / (k * dt) if len(smooth) > 1 else np.zeros(1)
    return {"mean_speed": float(np.mean(speed)) if len(speed) else 0.0,
            "stopped_share": float(np.mean(stopped)) if len(speed) else 0.0,
            "longest_stop": longest, "hard_brakes": onsets,
            "rms_jerk": float(np.sqrt(np.mean(jerk * jerk))),
            "lat_accel_p95": float(np.percentile(np.abs(lat), 95)) if len(lat) else 0.0}


def drive_planner(map_name: str, seed: int, scenario: ScenarioConfig, memory: TrafficMemory | None = None,
                  policy: str = "hybrid", model=None, keep_plans: bool = False):
    """Drive one scenario with the whole stack. Returns ``(DriveScore, Episode)``."""
    sim = random_scenario(resolve_map(map_name), seed=seed, config=scenario)
    reach_cfg = ReachabilityConfig(policy=POLICIES[policy])
    stack = DrivingStack.for_sim(sim, memory=memory, model=model, reachability=reach_cfg)
    gaps = []
    ep = drive(sim, stack, keep_plans=keep_plans, on_plan=lambda state, plan, st: gaps.append(_true_gap(sim)))
    log = ep.tracking
    dt = sim.dt
    speed = np.array([x.speed for x in log])
    accel = np.array([x.applied_accel for x in log])
    lat = np.array([x.lat_accel for x in log])
    ct = np.array([x.cross_track for x in log])
    se = np.array([x.speed_error for x in log])
    modules = ("screening", "prediction", "reachability", "planning")
    comp = {m: np.array([getattr(s, f"{m}_ms") for s in ep.steps]) for m in modules}
    comp["total"] = sum(comp.values())
    score = DriveScore(
        map_name, seed, "planner", ep.outcome, ep.time, ep.route_length, ep.progress,
        collisions=len(ep.collisions), collision_kind=_collision_kind(sim),
        min_gap=float(min(gaps)) if gaps else math.inf, off_road_time=ep.extra.get("off_road_time", 0.0),
        cross_track_rms=float(np.sqrt(np.mean(ct * ct))) if len(ct) else 0.0,
        speed_error_rms=float(np.sqrt(np.mean(se * se))) if len(se) else 0.0,
        status={k: ep.share(k) for k in (CLEAR, FAIL_SAFE, HARD_BRAKE, FALLBACK)},
        compute_ms={m: (float(v.mean()), float(np.percentile(v, 99))) for m, v in comp.items() if len(v)},
        **_motion(np.arange(len(speed)) * dt, speed, accel, lat, dt))
    return score, ep


def drive_reference(map_name: str, seed: int, scenario: ScenarioConfig, cruise_speed: float = 12.0) -> DriveScore:
    """Drive one scenario with the simple reference driver (the baseline)."""
    sim = random_scenario(resolve_map(map_name), seed=seed, config=scenario)
    route = ego_route(sim)
    driver = ReferenceDriver(route, cruise_speed, params=sim.model.params)
    p = sim.model.params
    speed, accel, lat, gaps = [], [], [], []
    off = 0
    while not sim.done:
        state = sim.get_state()
        gaps.append(_true_gap(sim))
        sim.apply_control(*driver(state))
        for _ in range(sim.steps_per(PLAN_PERIOD)):
            res = sim.step()
            e = sim.get_ego_state()
            speed.append(e.v)
            accel.append(e.accel)
            lat.append(e.v * e.v * math.tan(e.steer) / p.wheelbase)
            off += bool(res.off_road)
            if res.done:
                break
    res = sim.last_result
    outcome = "collision" if res.collision else ("goal" if res.goal_reached else "timeout")
    e = sim.get_ego_state()
    s, _ = route.project(e.x, e.y)
    return DriveScore(map_name, seed, "reference", outcome, sim.time, route.length, min(float(s), route.length),
                      collisions=len(sim.collisions), collision_kind=_collision_kind(sim),
                      min_gap=float(min(gaps)) if gaps else math.inf, off_road_time=off * sim.dt,
                      **_motion(None, np.array(speed), np.array(accel), np.array(lat), sim.dt))


# ------------------------------------------------------------------ summary
def summarise(scores: list[DriveScore]) -> dict:
    """Totals and rates over many drives of one driver."""
    if not scores:
        return {}
    n = len(scores)
    out = {
        "drives": n,
        "goal_rate": sum(s.outcome == "goal" for s in scores) / n,
        "collision_rate": sum(s.outcome == "collision" for s in scores) / n,
        "timeout_rate": sum(s.outcome == "timeout" for s in scores) / n,
        "completion": float(np.mean([s.completion for s in scores])),
        "collisions_by_kind": {},
        "min_gap_p5": float(np.percentile([min(s.min_gap, 50.0) for s in scores], 5)),
        "off_road_time": float(np.mean([s.off_road_time for s in scores])),
        "mean_speed": float(np.mean([s.mean_speed for s in scores])),
        "stopped_share": float(np.mean([s.stopped_share for s in scores])),
        "longest_stop": float(np.max([s.longest_stop for s in scores])),
        "hard_brakes_per_km": 1000.0 * sum(s.hard_brakes for s in scores) / max(sum(s.progress for s in scores), 1.0),
        "rms_jerk": float(np.mean([s.rms_jerk for s in scores])),
        "lat_accel_p95": float(np.mean([s.lat_accel_p95 for s in scores])),
    }
    for s in scores:
        if s.collision_kind:
            out["collisions_by_kind"][s.collision_kind] = out["collisions_by_kind"].get(s.collision_kind, 0) + 1
    planned = [s for s in scores if s.status]
    if planned:
        out["cross_track_rms"] = float(np.mean([s.cross_track_rms for s in planned]))
        out["speed_error_rms"] = float(np.mean([s.speed_error_rms for s in planned]))
        out["status"] = {k: float(np.mean([s.status.get(k, 0.0) for s in planned]))
                         for k in (CLEAR, FAIL_SAFE, HARD_BRAKE, FALLBACK)}
        mods = planned[0].compute_ms.keys()
        out["compute_ms"] = {m: (float(np.mean([s.compute_ms[m][0] for s in planned])),
                                 float(np.max([s.compute_ms[m][1] for s in planned]))) for m in mods}
    return out


def to_dict(score: DriveScore) -> dict:
    d = asdict(score)
    d["completion"] = score.completion
    return d


__all__ = ["DriveScore", "scenario_for", "warm_up", "drive_planner", "drive_reference", "summarise", "to_dict",
           "HARD_BRAKE_DECEL"]
