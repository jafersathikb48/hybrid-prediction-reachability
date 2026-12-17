"""Measure prediction on many random traffic scenarios, against ground truth it never sees.

Recording
---------
``record_run`` drives one random scenario with the reference driver and
keeps, at every planning step (0.2 s), what the planner observes (noisy,
range-limited) and the simulator's ground truth for every vehicle: true
position, speed, acceleration and true destination. Recordings do not
depend on the predictor, so one set of recordings scores every variant.

Replay
------
``replay`` feeds the recordings, in order, to one ``Predictor`` per run that
shares a single ``TrafficMemory`` (it keeps learning on the test runs, as it
would while driving). Margins of other policies are computed on the very
same predictions (``PredictionConfig.extra_policies``), so the comparison
with a fixed margin and a pooled conformal margin is exact.

What is scored
--------------
* **Destination**: probability given to the true destination (as log loss),
  top-1 accuracy, whether the destination set contains it, and how the
  probability of the true destination grows as the vehicle nears the end of
  its lane (``by_time_to_exit``). Lane changes: how soon after a lane change
  starts it becomes the most likely destination.
* **Path within the horizon**: whether the most likely destination's path
  is the one the vehicle really drives over the next 4 s (two destinations
  that share a path for the next 4 s are both right).
* **Trajectory error** of the most likely mode and of the true destination's
  mode at 1-4 s, against constant velocity and constant turn rate and
  acceleration (CTRA) baselines.
* **Margin coverage**: share of steps where the true position is inside the
  margin of the true destination's trajectory (per move type, per horizon
  step, per policy), and inside the union of the destination set's margins
  (overall coverage). Smaller margins at the same coverage are better.
* **Failures**: how many of each type, true hard-braking events caught as
  speed failures, and coverage in the 1.2 s after a failure with and
  without its response.
* **Learning without ground truth**: how often the destination the
  predictor decided a vehicle took agrees with the simulator's truth.
"""

from __future__ import annotations

import math
import os
import pickle
from collections import defaultdict
from dataclasses import dataclass, field, replace
from multiprocessing import get_context

import numpy as np

from hpr.env.generator import ScenarioConfig, random_scenario, sample_map
from hpr.env.geometry import Path
from hpr.env.interface import WorldState
from hpr.env.lane_map import LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, MOVE_TYPES
from hpr.env.map_loader import load_map
from hpr.env.places import PLACES, place_scenario
from hpr.env.reference_driver import ReferenceDriver
from hpr.env.scenarios import ego_route
from hpr.env.vehicle import VehicleParams
from hpr.screening.screener import ObstacleScreener

from .failures import INTENT, SPEED
from .memory import speed_band
from .predictor import PredictionConfig, Predictor
from .trajectory import constant_velocity, ctra

HORIZON_CHECKS = (5, 10, 15, 20)      # steps: 1, 2, 3, 4 s
EXIT_BINS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0)


# ---------------------------------------------------------------- recording
@dataclass
class PredictionRun:
    name: str
    map_name: str
    seed: int
    observed: list[WorldState]
    truth: list[dict]          # per step: id -> (x, y, yaw, v, accel, destination)
    route: Path
    ego_params: VehicleParams
    sim_seconds: float = 0.0


def resolve_map(name: str) -> str:
    path = sample_map(name)
    return path if os.path.exists(path) else name


def record_run(map_name: str, seed: int, scenario: ScenarioConfig | None = None,
               planner_period: float = 0.2, cruise_speed: float = 10.0) -> PredictionRun:
    """Drive one random scenario and keep what the ego saw and what really happened.
    A place from ``hpr.env.places`` gets its own traffic level unless ``scenario`` says otherwise
    (its sensor model is kept)."""
    if map_name in PLACES:
        base = scenario or ScenarioConfig()
        scenario = replace(place_scenario(map_name), sensor=base.sensor, duration=base.duration)
    sim = random_scenario(resolve_map(map_name), seed=seed, config=scenario)
    route = ego_route(sim)
    driver = ReferenceDriver(route, cruise_speed, params=sim.model.params)
    n = sim.steps_per(planner_period)
    observed, truth = [], []
    while True:
        state = sim.get_state()
        observed.append(state)
        dest = sim.ground_truth()
        truth.append({o.id: (o.x, o.y, o.yaw, o.v, o.accel, dest.get(o.id))
                      for o in sim._true_obstacles() if o.kind != "static"})
        if sim.done:
            break
        sim.apply_control(*driver(state))
        for _ in range(n):
            if sim.step().done:
                break
    return PredictionRun(sim.name, map_name, seed, observed, truth, route, sim.model.params, sim.time)


def _record_job(args):
    return record_run(*args)


def record_many(maps: list[str], seeds: list[int], scenario: ScenarioConfig | None = None,
                workers: int | None = None) -> list[PredictionRun]:
    jobs = [(m, s, scenario) for m in maps for s in seeds]
    workers = min(workers or os.cpu_count() or 1, len(jobs))
    if workers <= 1:
        return [_record_job(j) for j in jobs]
    with get_context("spawn").Pool(workers) as pool:
        return pool.map(_record_job, jobs, chunksize=1)


def cached_run(map_name: str, seed: int, scenario: ScenarioConfig | None = None,
               cache_dir: str | None = None) -> PredictionRun:
    """``record_run``, kept in ``cache_dir`` (one pickle per map, seed and sensor) when given."""
    if not cache_dir:
        return record_run(map_name, seed, scenario)
    sensor = "realistic" if scenario is not None and scenario.sensor else "perfect"
    name = os.path.splitext(os.path.basename(map_name))[0].replace(".net", "")
    path = os.path.join(cache_dir, f"{name}_{sensor}_{seed}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    run = record_run(map_name, seed, scenario)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(run, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return run


def run_jobs(fn, jobs: list, workers: int | None = None) -> list:
    """``fn`` over ``jobs`` in parallel processes (in order)."""
    workers = min(workers or os.cpu_count() or 1, len(jobs))
    if workers <= 1:
        return [fn(j) for j in jobs]
    with get_context("spawn").Pool(workers) as pool:
        return pool.map(fn, jobs, chunksize=1)


# ------------------------------------------------------------------ scoring
@dataclass
class Scores:
    """Running totals; ``summary()`` turns them into rates."""

    policies: tuple = ()
    steps: int = 0
    vehicle_steps: int = 0
    compute_ms: list = field(default_factory=list)
    # destination
    intent_n: int = 0
    intent_top1: int = 0
    intent_logloss: float = 0.0
    intent_in_set: int = 0
    set_sizes: list = field(default_factory=list)
    path_n: int = 0
    path_top1: int = 0
    manoeuvre_path_n: int = 0           # the true path is not straight on within the horizon
    manoeuvre_path_top1: int = 0
    exit_prob: dict = field(default_factory=lambda: defaultdict(list))     # bin -> probs of truth
    lane_changes: dict = field(default_factory=dict)                       # (vid, start) -> delay
    # trajectories (sum of errors at each check, and counts)
    ade: dict = field(default_factory=lambda: defaultdict(lambda: np.zeros(len(HORIZON_CHECKS))))
    ade_n: dict = field(default_factory=lambda: defaultdict(lambda: np.zeros(len(HORIZON_CHECKS))))
    # margins: (policy, move) -> per-step covered counts / totals / margin sums
    cov_hit: dict = field(default_factory=dict)
    cov_n: dict = field(default_factory=dict)
    margin_sum: dict = field(default_factory=dict)
    joint_hit: dict = field(default_factory=lambda: defaultdict(float))
    joint_n: dict = field(default_factory=lambda: defaultdict(float))
    # failures
    failure_onsets: dict = field(default_factory=lambda: defaultdict(int))
    response_hit: dict = field(default_factory=lambda: defaultdict(float))
    response_plain_hit: dict = field(default_factory=lambda: defaultdict(float))
    response_n: dict = field(default_factory=lambda: defaultdict(float))
    response_margin: dict = field(default_factory=lambda: defaultdict(float))
    response_plain_margin: dict = field(default_factory=lambda: defaultdict(float))
    hard_brakes: int = 0
    hard_brakes_caught: int = 0
    fallback_steps: int = 0
    # labelling without ground truth
    label_n: int = 0
    label_agree: int = 0
    label_how: dict = field(default_factory=lambda: defaultdict(int))
    label_n_how: dict = field(default_factory=lambda: defaultdict(int))
    label_agree_how: dict = field(default_factory=lambda: defaultdict(int))

    def merge(self, other: "Scores") -> "Scores":
        """Add another set of totals (e.g. from another map or process) to these."""
        for k, v in other.__dict__.items():
            if k == "policies":
                continue
            cur = getattr(self, k)
            if isinstance(v, (int, float)):
                setattr(self, k, cur + v)
            elif isinstance(v, list):
                cur.extend(v)
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    if k == "lane_changes" or kk not in cur:
                        cur[kk] = vv.copy() if isinstance(vv, (np.ndarray, list)) else vv
                    elif isinstance(vv, list):
                        cur[kk].extend(vv)
                    else:
                        cur[kk] = cur[kk] + vv
        return self

    def __getstate__(self):
        # plain dicts, so totals can come back from worker processes
        return {k: dict(v) if isinstance(v, defaultdict) else v for k, v in self.__dict__.items()}

    def __setstate__(self, state):
        self.__dict__.update(Scores().__dict__)
        for k, v in state.items():
            cur = self.__dict__.get(k)
            if isinstance(cur, defaultdict):
                cur.update(v)
            else:
                self.__dict__[k] = v

    def _cov(self, key, K):
        if key not in self.cov_hit:
            self.cov_hit[key] = np.zeros(K)
            self.cov_n[key] = np.zeros(K)
            self.margin_sum[key] = np.zeros(K)
        return self.cov_hit[key], self.cov_n[key], self.margin_sum[key]


def _truth_future(run: PredictionRun, i: int, vid: str, K: int) -> np.ndarray:
    out = np.full((K, 2), np.nan)
    for k in range(1, K + 1):
        if i + k >= len(run.truth):
            break
        t = run.truth[i + k].get(vid)
        if t is None:
            break
        out[k - 1] = t[0], t[1]
    return out


def _time_to_exit(run: PredictionRun, i: int, vid: str, dest: str, dt: float, limit: int = 60) -> float | None:
    """Seconds until the vehicle's true destination changes (it reaches its next lane)."""
    for k in range(1, limit):
        if i + k >= len(run.truth):
            return None
        t = run.truth[i + k].get(vid)
        if t is None:
            return None
        if t[5] != dest:
            return k * dt
    return None


def score_run(run: PredictionRun, predictor: Predictor, sc: Scores, screen: bool = True) -> None:
    """Replay one recording through ``predictor`` and add to ``sc``."""
    cfg = predictor.config
    K = cfg.rollout.steps
    dt = cfg.rollout.dt
    screener = ObstacleScreener(ego_params=run.ego_params) if screen else None
    lc_open: dict[str, tuple[float, str]] = {}
    prev_fail: dict[str, str | None] = {}
    brake_open: dict[str, float] = {}
    brake_caught: set[str] = set()
    for i, state in enumerate(run.observed):
        screened = screener.update(state, run.route) if screener else None
        res = predictor.update(state, screened)
        sc.steps += 1
        sc.compute_ms.append(res.compute_time * 1000.0)
        truth_now = run.truth[i]
        for vid, p in res.vehicles.items():
            tr = truth_now.get(vid)
            if tr is None:
                continue
            sc.vehicle_steps += 1
            dest = tr[5]
            fut = _truth_future(run, i, vid, K)
            seen = ~np.isnan(fut[:, 0])
            probs = p.probabilities()
            if p.fallback:
                sc.fallback_steps += 1

            # ---------------------------------------------- destination
            if dest is not None and p.modes and p.modes[0].move != "unmapped":
                sc.intent_n += 1
                pt = probs.get(dest, 0.0)
                sc.intent_top1 += p.top.id == dest
                sc.intent_logloss += -math.log(max(pt, 1e-3))
                sc.intent_in_set += any(m.id == dest for m in p.destination_set)
                sc.set_sizes.append(len(p.destination_set))
                tte = _time_to_exit(run, i, vid, dest, dt)
                if tte is not None:
                    b = next((j for j in range(len(EXIT_BINS) - 1) if EXIT_BINS[j] <= tte < EXIT_BINS[j + 1]), None)
                    if b is not None:
                        sc.exit_prob[b].append(pt)
                # lane changes: delay until the true lane change is the most likely destination
                is_lc = dest.endswith(LANE_CHANGE_LEFT) or dest.endswith(LANE_CHANGE_RIGHT)
                if is_lc and vid not in lc_open:
                    lc_open[vid] = (state.time, dest)
                    sc.lane_changes[(run.map_name, run.seed, vid, state.time)] = None
                if vid in lc_open:
                    start, lc_dest = lc_open[vid]
                    lc_key = (run.map_name, run.seed, vid, start)
                    target = predictor.routes.map.destinations[lc_dest].lane_ids[-1] \
                        if lc_dest in predictor.routes.map.destinations else None
                    if dest != lc_dest:
                        del lc_open[vid]
                    elif sc.lane_changes.get(lc_key) is None and (
                            p.top.id == lc_dest or p.top.destination.from_lane == target):
                        # seen: the lane change is the most likely destination, or the
                        # vehicle is already predicted on in its target lane
                        sc.lane_changes[lc_key] = state.time - start
            # path over the horizon (two routes sharing a path for 4 s are both right)
            if seen.all() and p.modes and p.modes[0].move != "unmapped":
                fits = []
                for m in p.modes:
                    _, e = m.path.path.project_window_many(fut[:, 0], fut[:, 1], float(m.s[0]) - 5.0,
                                                           float(m.s[-1]) + 25.0)
                    fits.append(float(np.mean(np.abs(e))))
                best = min(fits)
                if best < 1.5:
                    sc.path_n += 1
                    ok = fits[0] <= best + 0.5
                    sc.path_top1 += ok
                    straight_fits = [f for m, f in zip(p.modes, fits) if m.move == "straight"]
                    if not straight_fits or min(straight_fits) > best + 0.5:
                        sc.manoeuvre_path_n += 1
                        sc.manoeuvre_path_top1 += ok

            # ---------------------------------------------- trajectories
            kin = p.kinematics
            idx = [k - 1 for k in HORIZON_CHECKS]
            ok_idx = np.array([seen[j] for j in idx])
            if ok_idx.any():
                def add(name, pts):
                    err = np.linalg.norm(pts[[k for k in HORIZON_CHECKS]] - fut[idx], axis=1)
                    sc.ade[name] += np.where(ok_idx, err, 0.0)
                    sc.ade_n[name] += ok_idx
                add("constant velocity", constant_velocity(kin.x, kin.y, kin.yaw, kin.v, cfg.rollout))
                add("CTRA", ctra(kin.x, kin.y, kin.yaw, kin.v, kin.accel, kin.yaw_rate, cfg.rollout))
                if p.modes:
                    add("most likely destination", p.top.xy)
                    truth_mode = next((m for m in p.modes if m.id == dest), None)
                    if truth_mode is not None:
                        add("true destination", truth_mode.xy)

            # ---------------------------------------------- margins
            if not seen.any() or not p.modes:
                continue
            ks = np.nonzero(seen)[0] + 1
            truth_mode = next((m for m in p.modes if m.id == dest), None)
            band = speed_band(kin.v)
            if truth_mode is not None:
                d = _distances(truth_mode, fut, ks)
                margins = {"full": truth_mode.margin, **truth_mode.extra_margins}
                for pol, mg in margins.items():
                    for key in ((pol, truth_mode.move), (pol, "all"), (pol, f"band{band}")):
                        hit, n, msum = sc._cov(key, K)
                        hit[ks - 1] += d <= mg[ks]
                        n[ks - 1] += 1
                        msum[ks - 1] += mg[ks]
            # union of the destination set (the main policy, with failure responses)
            dist_set = [(m, _distances(m, fut, ks)) for m in p.modes if m.in_set]
            covered = np.zeros(len(ks), dtype=bool)
            for m, d in dist_set:
                covered |= d <= m.margin[ks]
            for key in ("all", "high_risk" if p.high_risk else "low_risk"):
                sc.joint_hit[key] += covered.sum()
                sc.joint_n[key] += len(ks)

            # ---------------------------------------------- failures
            f = p.failure
            if f is not None and prev_fail.get(vid) != f and p.failure_reason != "new track":
                sc.failure_onsets[f] += 1
            prev_fail[vid] = f
            if f in (INTENT, SPEED):
                near = ks[ks <= 6]
                if len(near):
                    hit = np.zeros(len(near), dtype=bool)
                    plain = np.zeros(len(near), dtype=bool)
                    for m in p.modes:
                        dd = _distances(m, fut, near)
                        if m.in_set:
                            hit |= dd <= m.margin[near]
                            sc.response_margin[f] += float(np.mean(m.margin[near]))
                        if m.plain_in_set:
                            ddp = np.linalg.norm(m.xy[near] - fut[near - 1], axis=1)
                            plain |= ddp <= m.margin[near] / max(p.bump, 1e-6)
                            sc.response_plain_margin[f] += float(np.mean(m.margin[near] / max(p.bump, 1e-6)))
                    sc.response_hit[f] += hit.sum()
                    sc.response_plain_hit[f] += plain.sum()
                    sc.response_n[f] += len(near)
            # true hard braking: caught as a speed failure within 1 s?
            if tr[4] < -3.5 and tr[3] > 2.0 and vid not in brake_open:
                brake_open[vid] = state.time
                sc.hard_brakes += 1
            if vid in brake_open:
                if f == SPEED and vid not in brake_caught and state.time - brake_open[vid] <= 1.0:
                    sc.hard_brakes_caught += 1
                    brake_caught.add(vid)
                if state.time - brake_open[vid] > 1.0 and tr[4] > -1.0:
                    del brake_open[vid]
                    brake_caught.discard(vid)
    predictor.reset()


def _distances(mode, fut: np.ndarray, ks: np.ndarray) -> np.ndarray:
    if mode.along is None:
        return np.linalg.norm(mode.xy[ks] - fut[ks - 1], axis=1)
    return np.array([mode.distance(fut[k - 1, 0], fut[k - 1, 1], int(k)) for k in ks])


def score_labels(predictor: Predictor, runs_truth: dict, sc: Scores) -> None:
    """Agreement of the destination decided from observations alone with the simulator's truth."""
    for out in predictor.outcomes:
        truth = runs_truth.get((out.vehicle, round(out.t0, 2)))
        sc.label_how[out.how] += 1
        if truth is None or out.realized is None:
            continue
        sc.label_n += 1
        ok = out.realized.dest.id == truth
        sc.label_agree += ok
        sc.label_n_how[out.how] += 1
        sc.label_agree_how[out.how] += ok
    predictor.outcomes.clear()


def replay(runs: list[PredictionRun], config: PredictionConfig | None = None, memory=None, model=None,
           policies: tuple = ("fixed", "pooled", "by_destination", "personal"), warmup: int = 0,
           screen: bool = True) -> tuple[Scores, object]:
    """Score ``runs`` in order with one shared memory. The first ``warmup`` runs only
    teach the memory and are not scored."""
    cfg = replace(config or PredictionConfig(), extra_policies=tuple(policies), record_outcomes=True)
    sc = Scores(policies=("full",) + tuple(policies))
    maps: dict[str, object] = {}
    for j, run in enumerate(runs):
        lm = maps.get(run.map_name)
        if lm is None:
            lm = maps[run.map_name] = load_map(resolve_map(run.map_name))
        pred = Predictor(lm, cfg, memory=memory, model=model)
        memory = pred.memory
        if j < warmup:
            for state in run.observed:
                pred.update(state)
            pred.reset()
            continue
        score_run(run, pred, sc, screen=screen)
        truth = {(vid, round(st.time, 2)): tr[5] for st, step in zip(run.observed, run.truth)
                 for vid, tr in step.items()}
        score_labels(pred, truth, sc)
    return sc, memory


# ------------------------------------------------------------------ summary
def summary(sc: Scores, alpha: float = 0.05) -> dict:
    """Rates from the running totals (plain floats, ready for JSON)."""
    def rate(a, b):
        return float(a) / b if b else float("nan")

    out = {
        "steps": sc.steps, "vehicle_steps": sc.vehicle_steps,
        "compute_ms_mean": float(np.mean(sc.compute_ms)) if sc.compute_ms else 0.0,
        "compute_ms_p99": float(np.percentile(sc.compute_ms, 99)) if sc.compute_ms else 0.0,
        "destination": {
            "top1": rate(sc.intent_top1, sc.intent_n),
            "log_loss": rate(sc.intent_logloss, sc.intent_n),
            "set_contains_truth": rate(sc.intent_in_set, sc.intent_n),
            "mean_set_size": float(np.mean(sc.set_sizes)) if sc.set_sizes else 0.0,
            "path_top1": rate(sc.path_top1, sc.path_n),
            "manoeuvre_path_top1": rate(sc.manoeuvre_path_top1, sc.manoeuvre_path_n),
            "manoeuvre_cases": sc.manoeuvre_path_n,
            "truth_prob_by_time_to_exit": {
                f"{EXIT_BINS[b]:g}-{EXIT_BINS[b + 1]:g} s": float(np.mean(v))
                for b, v in sorted(sc.exit_prob.items()) if v},
        },
        "lane_changes": {
            "count": len(sc.lane_changes),
            "detected": rate(sum(v is not None for v in sc.lane_changes.values()), len(sc.lane_changes)),
            "median_delay_s": float(np.median([v for v in sc.lane_changes.values() if v is not None]))
            if any(v is not None for v in sc.lane_changes.values()) else float("nan"),
        },
        "trajectory_error_m": {
            name: {f"{k * 0.2:g} s": float(e / n) if n else float("nan")
                   for k, e, n in zip(HORIZON_CHECKS, sc.ade[name], sc.ade_n[name])}
            for name in sc.ade},
        "coverage": {}, "mean_margin_m": {}, "coverage_by_move": {}, "margin_by_move": {},
        "overall_coverage": {k: rate(sc.joint_hit[k], sc.joint_n[k]) for k in sc.joint_n},
        "failures": {
            "onsets": dict(sc.failure_onsets),
            "fallback_share": rate(sc.fallback_steps, sc.vehicle_steps),
            "hard_brakes": sc.hard_brakes,
            "hard_brakes_caught": rate(sc.hard_brakes_caught, sc.hard_brakes),
            "response": {f: {"coverage_with": rate(sc.response_hit[f], sc.response_n[f]),
                             "coverage_without": rate(sc.response_plain_hit[f], sc.response_n[f]),
                             "checks": int(sc.response_n[f])} for f in sc.response_n},
        },
        "labels": {"checked": sc.label_n, "agree_with_truth": rate(sc.label_agree, sc.label_n),
                   "agree_when_seen": {h: rate(sc.label_agree_how[h], sc.label_n_how[h])
                                       for h in sc.label_n_how},
                   "how": dict(sc.label_how)},
    }
    for pol in sc.policies:
        hit, n, ms = sc._cov((pol, "all"), 1) if (pol, "all") in sc.cov_hit else (None, None, None)
        if hit is None:
            continue
        out["coverage"][pol] = rate(hit.sum(), n.sum())
        out["mean_margin_m"][pol] = rate(ms.sum(), n.sum())
        out["coverage_by_move"][pol] = {}
        out["margin_by_move"][pol] = {}
        for mv in MOVE_TYPES:
            if (pol, mv) in sc.cov_hit:
                h, nn, m = sc.cov_hit[(pol, mv)], sc.cov_n[(pol, mv)], sc.margin_sum[(pol, mv)]
                out["coverage_by_move"][pol][mv] = rate(h.sum(), nn.sum())
                out["margin_by_move"][pol][mv] = rate(m.sum(), nn.sum())
        # worst per-move coverage: the Mondrian guarantee is per group
        covs = [v for v in out["coverage_by_move"][pol].values() if v == v]
        out["coverage_by_move"][pol]["worst"] = min(covs) if covs else float("nan")
    return out


def coverage_curves(sc: Scores, policy: str, move: str = "all") -> tuple[np.ndarray, np.ndarray]:
    """Coverage and mean margin at each horizon step for one policy."""
    hit, n, ms = sc.cov_hit[(policy, move)], sc.cov_n[(policy, move)], sc.margin_sum[(policy, move)]
    with np.errstate(invalid="ignore", divide="ignore"):
        return hit / n, ms / n


__all__ = ["PredictionRun", "record_run", "record_many", "cached_run", "run_jobs", "Scores", "score_run", "replay", "summary",
           "coverage_curves", "resolve_map", "HORIZON_CHECKS"]
