"""Measure obstacle screening on many random traffic scenarios.

Screening is only useful if it never throws away a vehicle that is about
to hit the ego, flags dangerous vehicles early enough to react, and still
keeps most traffic away from the more expensive prediction step. This
module measures exactly that, against ground truth the screener never sees.

Ground truth: is a vehicle dangerous?
-------------------------------------
At every planning step the ego is imagined to keep its current speed along
its route for the next ``horizon`` seconds (it does not brake or swerve).
A moving vehicle is *dangerous* at that step if its **true** future motion,
taken from the simulator log, brings it within ``conflict_gap`` (0.5 m) of
that imagined ego. ``time_to_conflict`` is when that first happens. This is
the standard counterfactual "would they collide if nobody reacts" test, so
it covers rear-end, cut-in, turning and crossing conflicts alike, and it
does not depend on how good the driver is.

Scores
------
A dangerous vehicle is *handled* when it is labelled high-risk (it goes to
prediction) or static (it is stopped, and reachability keeps it as a fixed
obstacle). Both are correct; low-risk or dropped are not.

* **recall**: share of dangerous *moving* vehicle-steps labelled high-risk,
  overall and for imminent ones (time to conflict at most 2 s).
  **handled** is the share of all dangerous vehicle-steps handled, and
  **missed** the share labelled low-risk.
* **episodes**: a run of consecutive dangerous steps for one vehicle.
  Its *lead time* is the time to conflict when it was first handled (0 if
  never: a miss). ``episode_recall_1s`` is the share handled with at least
  1 s to spare; ``moving_recall`` leaves out slow queue creeping, where both
  the ego and the vehicle stay below 1 m/s.
* **unsafe drops**: dangerous vehicle-steps that the reach check dropped.
  This should be zero: dropping is meant to be worst-case safe.
* **load**: share of moving-vehicle checks dropped, sent to reachability
  only, or sent to prediction, and high-risk vehicles per step.
* **false alarms**: high-risk labels on vehicles that were not dangerous
  and stayed more than ``safe_gap`` from the imagined ego.
* **compute time** of each screening call.

``record_run`` drives one scenario with the reference driver and stores
the planner input and the ground truth; the driver does not use screening,
so one recording can be replayed with any number of screening settings by
``score_run``. ``record_many`` runs scenarios in parallel.
"""

from __future__ import annotations

import os
import statistics
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context

import numpy as np

from ..env.generator import ScenarioConfig, random_scenario, sample_map
from ..env.geometry import Path, box_corners, box_distance
from ..env.interface import WorldState
from ..env.reference_driver import ReferenceDriver
from ..env.scenarios import ego_route
from ..env.vehicle import VehicleParams
from .screener import HIGH_RISK, IRRELEVANT, LOW_RISK, STATIC, ObstacleScreener, ScreeningConfig

LABELS = (IRRELEVANT, STATIC, LOW_RISK, HIGH_RISK)

# The first version of screening, kept for comparison: turn rate from two
# headings, no closing-in rule, every manoeuvre within range counts, and a
# longer hold. Scored without the ego route.
BASIC_CONFIG = ScreeningConfig(turn_rate_window=0.4, turn_rate_fit=False, closing_time=0.0,
                               manoeuvre_gate=None, high_risk_hold=1.0)


@dataclass
class RunLog:
    """One recorded scenario: planner input plus ground truth per planning step."""

    name: str
    observed: list[WorldState]
    danger: list[dict[str, float]]         # per step: {vehicle id: true time to conflict (s)}
    near: list[set[str]]                   # per step: vehicles that come within safe_gap
    ego_params: VehicleParams
    collided: bool = False
    sim_seconds: float = 0.0
    route: Path | None = None              # the ego's planned route


def _resolve_map(name: str) -> str:
    path = sample_map(name)
    return path if os.path.exists(path) else name


def _future_danger(times, ego_future, truth, i0, horizon_steps, conflict_gap, safe_gap):
    """For one planning step: dangerous vehicles and vehicles that come near."""
    danger, near = {}, set()
    ex, ey = ego_future[:, 0], ego_future[:, 1]
    e_len, e_wid = ego_future[0, 3], ego_future[0, 4]
    ids = truth[i0].keys()
    for oid in ids:
        pts = [truth[i].get(oid) for i in range(i0, min(len(truth), i0 + horizon_steps + 1))]
        k = len(pts)
        for j in range(k):
            if pts[j] is None:
                k = j
                break
        if k == 0:
            continue
        ob = np.array(pts[:k])
        d = np.hypot(ob[:, 0] - ex[:k], ob[:, 1] - ey[:k])
        reach = (np.hypot(e_len, e_wid) + np.hypot(ob[:, 3], ob[:, 4])) / 2.0
        close = np.nonzero(d < reach + safe_gap)[0]
        if close.size == 0:
            continue
        for j in close:
            g = box_distance(box_corners(*ego_future[j]), box_corners(*ob[j]))
            if g <= safe_gap:
                near.add(oid)
            if g < conflict_gap:
                danger[oid] = round(times[i0 + j] - times[i0], 2)
                near.add(oid)
                break
    return danger, near


def record_run(map_name: str, seed: int, scenario: ScenarioConfig | None = None,
               planner_period: float = 0.2, cruise_speed: float = 10.0, horizon: float = 4.0,
               conflict_gap: float = 0.5, safe_gap: float = 3.0) -> RunLog:
    """Drive one random scenario and keep what screening needs to be scored."""
    sim = random_scenario(_resolve_map(map_name), seed=seed, config=scenario)
    route = ego_route(sim)
    driver = ReferenceDriver(route, cruise_speed, params=sim.model.params)
    n = sim.steps_per(planner_period)
    observed, ego_now, truth, times = [], [], [], []
    while not sim.done:
        state = sim.get_state()
        observed.append(state)
        sim.apply_control(*driver(state))
        for k in range(n):
            if k % 2 == 0:        # truth every 0.1 s
                times.append(sim.time)
                truth.append({o.id: (o.x, o.y, o.yaw, o.length, o.width)
                              for o in sim._true_obstacles() if o.kind != "static"})
            if sim.step().done:
                break
        e = state.ego
        ego_now.append((route.project(e.x, e.y)[0], e.v, e.length, e.width))
    # one more truth sample so the last step has a "now"
    times.append(sim.time)
    truth.append({o.id: (o.x, o.y, o.yaw, o.length, o.width)
                  for o in sim._true_obstacles() if o.kind != "static"})

    dt_truth = 2 * sim.dt
    hsteps = int(round(horizon / dt_truth))
    taus = np.arange(hsteps + 1) * dt_truth
    danger, near = [], []
    for step, (s, v, length, width) in enumerate(ego_now):
        i0 = step * (n // 2)
        if i0 >= len(truth):
            danger.append({})
            near.append(set())
            continue
        ss = np.minimum(s + v * taus, route.length)
        ego_future = np.array([(*route.point_at(si), route.heading_at(si), length, width) for si in ss])
        d, nr = _future_danger(times, ego_future, truth, i0, hsteps, conflict_gap, safe_gap)
        danger.append(d)
        near.append(nr)
    return RunLog(sim.name, observed, danger, near, sim.model.params,
                  collided=bool(sim.collisions), sim_seconds=sim.time, route=route)


@dataclass
class RunScore:
    name: str
    steps: int = 0
    counts: dict = field(default_factory=lambda: dict.fromkeys(LABELS, 0))
    dangerous: int = 0            # dangerous vehicle-steps
    dangerous_moving: int = 0     # ... where the vehicle is moving
    caught: int = 0               # ... and labelled high-risk
    handled: int = 0              # ... high-risk, or static (kept as a fixed obstacle)
    missed: int = 0               # ... moving but labelled low-risk
    imminent: int = 0             # dangerous moving, time to conflict <= 2 s
    imminent_caught: int = 0
    unsafe_drops: int = 0
    unseen_dangerous: int = 0     # dangerous but not reported by the sensor
    leads: list[float] = field(default_factory=list)     # per episode, 0 = missed
    moving: list[bool] = field(default_factory=list)     # per episode: not a slow queue creep
    high_risk: int = 0
    false_alarms: int = 0
    compute_ms: list[float] = field(default_factory=list)
    collided: bool = False


def score_run(run: RunLog, config: ScreeningConfig | None = None, imminent: float = 2.0,
              use_route: bool = True, creep_speed: float = 1.0, moving_speed: float = 0.3) -> RunScore:
    """Replay one recording through a screener and score it (see module docs).

    With ``use_route`` the screener is given the ego's planned route, as the
    planner would do. Episodes where both the ego and the vehicle stay below
    ``creep_speed`` (queues creeping forward) are counted separately.
    """
    screener = ObstacleScreener(config or ScreeningConfig(), ego_params=run.ego_params)
    sc = RunScore(run.name, collided=run.collided)
    open_episode: dict[str, float | None] = {}      # id -> lead time if flagged yet, else None
    episode_moving: dict[str, bool] = {}
    for state, danger, near in zip(run.observed, run.danger, run.near):
        r = screener.update(state, run.route if use_route else None)
        sc.steps += 1
        sc.compute_ms.append(r.compute_time * 1000.0)
        labels = {}
        observed_speed = {o.id: o.v for o in state.obstacles}
        for o in r.obstacles:
            if o.state.kind == "static":
                continue
            labels[o.id] = o.label
            sc.counts[o.label] += 1
            if o.label == HIGH_RISK:
                sc.high_risk += 1
                if o.id not in near:
                    sc.false_alarms += 1
        for oid, ttc in danger.items():
            lab = labels.get(oid)
            sc.dangerous += 1
            if lab is None:
                sc.unseen_dangerous += 1
            hit = lab == HIGH_RISK
            covered = lab in (HIGH_RISK, STATIC)
            sc.handled += covered
            sc.missed += lab == LOW_RISK
            if observed_speed.get(oid, 0.0) >= moving_speed:
                sc.dangerous_moving += 1
                sc.caught += hit
                if ttc <= imminent:
                    sc.imminent += 1
                    sc.imminent_caught += hit
            if lab == IRRELEVANT:
                sc.unsafe_drops += 1
            if oid not in open_episode:
                open_episode[oid] = None
                episode_moving[oid] = False
            ov = observed_speed.get(oid, 0.0)
            if state.ego.v >= creep_speed or ov >= creep_speed:
                episode_moving[oid] = True
            if covered and open_episode[oid] is None:
                open_episode[oid] = ttc
        for oid in [k for k in open_episode if k not in danger]:
            sc.leads.append(open_episode.pop(oid) or 0.0)
            sc.moving.append(episode_moving.pop(oid))
    sc.leads.extend(v or 0.0 for v in open_episode.values())
    sc.moving.extend(episode_moving[k] for k in open_episode)
    return sc


@dataclass
class Summary:
    runs: int
    sim_minutes: float
    collisions: int               # runs where the reference driver hit something
    dangerous_steps: int
    recall: float                 # dangerous moving vehicle-steps labelled high-risk
    recall_imminent: float        # ... with time to conflict <= 2 s
    imminent_steps: int           # how many such steps there were
    handled: float                # all dangerous vehicle-steps labelled high-risk or static
    missed_low_risk: float        # dangerous vehicle-steps labelled low-risk (the real misses)
    episodes: int
    episode_recall: float         # episodes handled (high-risk or static) at some point
    episode_recall_1s: float      # ... with at least 1 s to spare
    moving_episodes: int          # episodes that are not slow queue creeps
    moving_recall: float          # ... flagged at some point
    median_lead: float            # seconds, flagged episodes only
    unsafe_drops: int             # should be 0
    unseen_dangerous: int         # dangerous but missed by the sensor
    dropped_share: float          # moving-vehicle checks dropped outright
    reachability_share: float     # ... sent to reachability only (static + low-risk)
    prediction_share: float       # ... sent to prediction (high-risk)
    high_risk_per_step: float
    vehicles_per_step: float
    false_alarm_rate: float       # high-risk labels on vehicles that never came near
    compute_ms_mean: float
    compute_ms_p99: float

    def as_text(self) -> str:
        return "\n".join(f"{k:20s} {v:.3f}" if isinstance(v, float) else f"{k:20s} {v}"
                         for k, v in asdict(self).items())


def summarise(scores: list[RunScore], runs: list[RunLog] | None = None) -> Summary:
    counts = {k: sum(s.counts[k] for s in scores) for k in LABELS}
    checks = sum(counts.values()) or 1
    steps = sum(s.steps for s in scores) or 1
    leads = [x for s in scores for x in s.leads]
    flagged = [x for x in leads if x > 0]
    mov = [x for s in scores for x, m in zip(s.leads, s.moving) if m]
    dang = sum(s.dangerous for s in scores)
    imm = sum(s.imminent for s in scores)
    hr = sum(s.high_risk for s in scores)
    ms = sorted(m for s in scores for m in s.compute_ms) or [0.0]
    return Summary(
        runs=len(scores),
        sim_minutes=sum(r.sim_seconds for r in runs) / 60.0 if runs else 0.0,
        collisions=sum(s.collided for s in scores),
        dangerous_steps=dang,
        recall=sum(s.caught for s in scores) / (sum(s.dangerous_moving for s in scores) or 1),
        recall_imminent=sum(s.imminent_caught for s in scores) / (imm or 1),
        imminent_steps=imm,
        handled=sum(s.handled for s in scores) / (dang or 1),
        missed_low_risk=sum(s.missed for s in scores) / (dang or 1),
        episodes=len(leads),
        episode_recall=len(flagged) / (len(leads) or 1),
        episode_recall_1s=sum(x >= 1.0 for x in leads) / (len(leads) or 1),
        moving_episodes=len(mov),
        moving_recall=sum(x > 0 for x in mov) / (len(mov) or 1),
        median_lead=statistics.median(flagged) if flagged else 0.0,
        unsafe_drops=sum(s.unsafe_drops for s in scores),
        unseen_dangerous=sum(s.unseen_dangerous for s in scores),
        dropped_share=counts[IRRELEVANT] / checks,
        reachability_share=(counts[STATIC] + counts[LOW_RISK]) / checks,
        prediction_share=counts[HIGH_RISK] / checks,
        high_risk_per_step=counts[HIGH_RISK] / steps,
        vehicles_per_step=checks / steps,
        false_alarm_rate=sum(s.false_alarms for s in scores) / (hr or 1),
        compute_ms_mean=sum(ms) / len(ms),
        compute_ms_p99=ms[min(len(ms) - 1, int(0.99 * len(ms)))],
    )


def _record_job(args):
    map_name, seed, scenario = args
    return record_run(map_name, seed, scenario)


def record_many(maps: list[str], seeds: list[int], scenario: ScenarioConfig | None = None,
                workers: int | None = None) -> list[RunLog]:
    """Record every (map, seed) pair, in parallel when ``workers`` > 1."""
    jobs = [(m, s, scenario) for m in maps for s in seeds]
    workers = min(workers or os.cpu_count() or 1, len(jobs))
    if workers <= 1:
        return [_record_job(j) for j in jobs]
    with get_context("spawn").Pool(workers) as pool:
        return pool.map(_record_job, jobs, chunksize=1)


def evaluate(runs: list[RunLog], config: ScreeningConfig | None = None,
             **kwargs) -> tuple[Summary, list[RunScore]]:
    """Score every recording with one screening setting."""
    scores = [score_run(r, config, **kwargs) for r in runs]
    return summarise(scores, runs), scores


__all__ = ["BASIC_CONFIG", "RunLog", "RunScore", "Summary", "record_run", "record_many", "score_run",
           "summarise", "evaluate"]
