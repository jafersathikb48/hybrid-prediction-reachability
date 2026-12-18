"""Measure reachability on recorded traffic, against ground truth it never sees.

The recordings are the prediction module's (``hpr.prediction.evaluation``):
what the ego observed every 0.2 s, and the simulator's truth for every
vehicle. Each recording is replayed through screening and prediction (whose
memory first learns on calibration runs), then through reachability with
every policy side by side, so the policies are compared on exactly the same
inputs.

What is scored
--------------
**Candidate trajectories.** At every planning step the ego is given a few
ways to continue along its route for 4 s: speeding up, keeping its speed
and braking at three strengths (the longitudinal choices any planner has).
Each policy judges each candidate safe or not. The truth says whether the
candidate would really have touched a vehicle, using the true positions of
every vehicle (exact boxes, checked every 0.05 s). From this:

* **conflicts caught**: share of truly conflicting candidates the policy
  rejected (missing one is the dangerous error);
* **false alarms**: share of truly conflict-free candidates it rejected
  (the cost of conservatism);
* **steps with a safe choice**: share of steps where it allowed at least
  one candidate, and how often the candidate a planner would pick (the
  fastest allowed one, or the hardest brake when none is allowed) really
  was in conflict, and how far it would get in 4 s.

As in screening's evaluation, the truth is what the other vehicles did while
the recording's ego drove on; they would have reacted to a different ego.
Vehicles behind the ego in its lane must keep their distance, so they are
left out on both sides of the comparison.

**Containment.** For every set and every interval, whether the obstacle's
true body (corners, edge midpoints and centre at the start, middle and end
of the interval) stays inside it. Reported overall, by kind of set, and for
the part of the body inside the ego's own reachable area, which is the part
a planner can act on.

**Size.** The area inside the ego's reachable area that some set occupies,
1 to 4 s ahead.

**Compute time** of building the sets and of checking the candidates.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

from hpr.env.map_loader import load_map
from hpr.prediction import PredictionConfig, Predictor, TrafficMemory
from hpr.prediction.evaluation import PredictionRun, resolve_map
from hpr.screening.screener import ObstacleScreener

from .geometry import box_corner_array, box_gaps, contains_points
from .reachability import (HYBRID, KINDS, POLICIES, Reachability, ReachabilityConfig, ReachabilityPolicy,
                           ReachabilityResult)

CANDIDATE_ACCELS = (1.5, 0.0, -1.5, -3.5, -6.0)    # m/s^2, fastest first
AREA_STEPS = (4, 9, 14, 19)                         # intervals ending at 1, 2, 3, 4 s
EVAL_POLICIES = ("worst_case", "constant_velocity", "hybrid_full_worst", "hybrid_fixed", "hybrid_pooled", "hybrid")
POLICY_LABELS = {
    "worst_case": "Worst case along lanes",
    "constant_velocity": "Constant velocity, fixed margin",
    "hybrid_full_worst": "Hybrid, low-risk worst case over 4 s",
    "hybrid_fixed": "Hybrid, fixed margins",
    "hybrid_pooled": "Hybrid, one pooled margin",
    "hybrid_no_near": "Hybrid, no near-future worst case",
    "hybrid": "Hybrid, per-destination margins (used)",
}


def policy(name: str) -> ReachabilityPolicy:
    if name == "hybrid_no_near":
        return replace(HYBRID, name="hybrid_no_near", near_future=0.0)
    return POLICIES[name]


# ---------------------------------------------------------------- candidates
def route_candidates(route, x: float, y: float, v: float, times: np.ndarray,
                     accels=CANDIDATE_ACCELS, v_max: float = 16.0, s_hint: float | None = None
                     ) -> tuple[np.ndarray, float]:
    """Ego poses (C, K + 1, 3) along ``route`` from its current place, one candidate per
    acceleration (speed kept within 0 and ``v_max``). Also returns the route position."""
    if s_hint is None:
        s0, _ = route.project(x, y)
    else:
        s0, _ = route.project_window(x, y, s_hint - 10.0, s_hint + 30.0)
    t = np.asarray(times, dtype=float)
    out = np.empty((len(accels), len(t), 3))
    for c, a in enumerate(accels):
        if a >= 0:
            t_cap = (v_max - v) / a if a > 0 and v < v_max else 0.0
            tt = np.minimum(t, t_cap)
            dist = v * tt + 0.5 * a * tt * tt + max(v, min(v_max, v + a * t_cap)) * (t - tt) if a > 0 \
                else v * t
        else:
            t_stop = v / -a
            tt = np.minimum(t, t_stop)
            dist = v * tt + 0.5 * a * tt * tt
        s = np.minimum(s0 + dist, route.length)
        pts = np.array([route.point_at(q) for q in s])
        heads = np.array([route.heading_at(q) for q in s])
        out[c, :, 0:2] = pts
        out[c, :, 2] = heads
    return out, s0


# ------------------------------------------------------------------ truth
def _truth_poses(run: PredictionRun, i: int, K: int, sizes: dict, statics: dict):
    """Per vehicle: true poses (K + 1, 3) from step ``i`` (NaN once out of the record)."""
    out = {}
    first = run.truth[i]
    for vid in first:
        arr = np.full((K + 1, 3), np.nan)
        for k in range(K + 1):
            if i + k >= len(run.truth):
                break
            tr = run.truth[i + k].get(vid)
            if tr is None:
                break
            arr[k] = tr[0], tr[1], tr[2]
        out[vid] = arr
    for sid, pose in statics.items():
        out[sid] = np.tile(np.asarray(pose, dtype=float), (K + 1, 1))
    return out


def _interp_poses(poses: np.ndarray, sub: int) -> np.ndarray:
    """Poses at ``sub`` points per interval (K * sub + 1, 3), heading unwrapped."""
    K = len(poses) - 1
    f = np.linspace(0.0, K, K * sub + 1)
    k = np.arange(K + 1)
    yaw = np.unwrap(poses[:, 2])
    return np.column_stack([np.interp(f, k, poses[:, 0]), np.interp(f, k, poses[:, 1]), np.interp(f, k, yaw)])


def _behind(ego, ego_lane, x, y, yaw, length, heading=math.radians(30.0)) -> bool:
    if ego_lane is None:
        return False
    lane = ego_lane[0]
    c, s = math.cos(ego.yaw), math.sin(ego.yaw)
    dx, dy = x - ego.x, y - ego.y
    if dx * c + dy * s > -(ego.length + length) / 2.0:
        return False
    if abs((yaw - ego.yaw + math.pi) % (2 * math.pi) - math.pi) > heading:
        return False
    _, d = lane.centerline.project(x, y)
    return abs(d) < lane.width / 2.0 and abs(-dx * s + dy * c) < lane.width


def truth_conflicts(cands: np.ndarray, ego_size: tuple, truth: dict, sizes: dict, rear: set,
                    sub: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """For each candidate: does its body touch any vehicle's true body, and in which
    interval first (-1 if never)? Checked ``sub`` times per interval."""
    C, K1, _ = cands.shape
    K = K1 - 1
    first = np.full(C, -1)
    fine = np.stack([_interp_poses(c, sub) for c in cands])                        # (C, F, 3)
    ego_box = box_corner_array(fine[..., 0], fine[..., 1], fine[..., 2], *ego_size)  # (C, F, 4, 2)
    for vid, poses in truth.items():
        if vid in rear or vid not in sizes:
            continue
        valid = ~np.isnan(poses[:, 0])
        if not valid[0]:
            continue
        n_ok = int(np.argmin(valid)) if not valid.all() else K1
        p = _interp_poses(poses[:n_ok], sub) if n_ok > 1 else poses[:1]
        F = len(p)
        L, W = sizes[vid]
        ob = box_corner_array(p[:, 0], p[:, 1], p[:, 2], L, W)                     # (F, 4, 2)
        # quick cull: centres further apart than both half-diagonals plus a margin never touch
        reach = 0.5 * (math.hypot(L, W) + math.hypot(*ego_size)) + 0.1
        dc = np.hypot(fine[:, :F, 0] - p[None, :, 0], fine[:, :F, 1] - p[None, :, 1])
        close = dc <= reach
        if not close.any():
            continue
        ci, fi = np.nonzero(close)
        gaps = box_gaps(ego_box[ci, fi], ob[fi])
        touch = gaps <= 0.0
        for c, f in zip(ci[touch], fi[touch]):
            k = min(K - 1, max(0, (int(f) - 1) // sub))
            if first[c] < 0 or k < first[c]:
                first[c] = k
    return first >= 0, first


def body_points(poses: np.ndarray, length: float, width: float) -> np.ndarray:
    """Corners, edge midpoints and centre of a box at each pose: (n, 9, 2)."""
    corners = box_corner_array(poses[:, 0], poses[:, 1], poses[:, 2], length, width)
    mids = 0.5 * (corners + np.roll(corners, -1, axis=1))
    centre = poses[:, None, 0:2]
    return np.concatenate([corners, mids, centre], axis=1)


# ------------------------------------------------------------------ scores
@dataclass
class ReachScores:
    policies: tuple = ()
    steps: int = 0
    candidates: int = 0
    true_conflicts: int = 0
    conflict_steps: int = 0                  # steps where some candidate truly conflicts
    caught: dict = field(default_factory=lambda: defaultdict(int))          # policy -> conflicts rejected
    false_alarms: dict = field(default_factory=lambda: defaultdict(int))    # policy -> safe ones rejected
    any_safe: dict = field(default_factory=lambda: defaultdict(int))        # policy -> steps with a choice
    chosen_conflict: dict = field(default_factory=lambda: defaultdict(int))
    chosen_progress: dict = field(default_factory=lambda: defaultdict(float))
    chosen_accel: dict = field(default_factory=lambda: defaultdict(float))
    early_caught: dict = field(default_factory=lambda: defaultdict(int))    # caught no later than truth
    # containment: (policy, kind) -> [intervals, contained, points near ego, near points contained]
    contain: dict = field(default_factory=dict)
    # areas: policy -> sums at AREA_STEPS
    occupied: dict = field(default_factory=dict)
    reach_area: np.ndarray = field(default_factory=lambda: np.zeros(len(AREA_STEPS)))
    area_n: int = 0
    build_ms: dict = field(default_factory=lambda: defaultdict(list))
    check_ms: dict = field(default_factory=lambda: defaultdict(list))
    obstacles: dict = field(default_factory=lambda: defaultdict(int))       # policy -> sets built
    capsules: dict = field(default_factory=lambda: defaultdict(int))

    def merge(self, other: "ReachScores") -> "ReachScores":
        for k, v in other.__dict__.items():
            if k == "policies":
                continue
            cur = getattr(self, k)
            if isinstance(v, (int, float)):
                setattr(self, k, cur + v)
            elif isinstance(v, np.ndarray):
                setattr(self, k, cur + v)
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    if kk not in cur:
                        cur[kk] = vv.copy() if isinstance(vv, (np.ndarray, list)) else vv
                    elif isinstance(vv, list):
                        cur[kk].extend(vv)
                    else:
                        cur[kk] = cur[kk] + vv
        return self

    def __getstate__(self):
        return {k: dict(v) if isinstance(v, defaultdict) else v for k, v in self.__dict__.items()}

    def __setstate__(self, state):
        self.__dict__.update(ReachScores().__dict__)
        for k, v in state.items():
            cur = self.__dict__.get(k)
            if isinstance(cur, defaultdict):
                cur.update(v)
            else:
                self.__dict__[k] = v


def _contain_key(sc: ReachScores, pol: str, kind: str) -> np.ndarray:
    key = (pol, kind)
    if key not in sc.contain:
        sc.contain[key] = np.zeros(4)
    return sc.contain[key]


def score_containment(res: ReachabilityResult, truth: dict, sizes: dict, sc: ReachScores, pol: str,
                      sub: int = 2) -> None:
    """Does each obstacle's true body stay inside its set, interval by interval?"""
    K = res.steps
    for occ in res.occupancies:
        poses = truth.get(occ.id)
        if poses is None or occ.id not in sizes:
            continue
        L, W = sizes[occ.id]
        valid = ~np.isnan(poses[:, 0])
        n_ok = K + 1 if valid.all() else int(np.argmin(valid))
        if n_ok < 2:
            continue
        fine = _interp_poses(poses[:n_ok], sub)
        pts = body_points(fine, L, W)                                     # (F, 9, 2)
        tally = _contain_key(sc, pol, occ.kind)
        for k in range(n_ok - 1):
            p = pts[k * sub:(k + 1) * sub + 1].reshape(-1, 2)
            inside = contains_points(occ.sets[k], p, 1e-6)
            near = contains_points(res.ego_reach[k], p)
            tally[0] += 1
            tally[1] += bool(inside.all())
            tally[2] += int(near.sum())
            tally[3] += int((near & inside).sum())


def score_step(results: dict, state, run: PredictionRun, i: int, sizes: dict, statics: dict, ego_lane,
               sc: ReachScores, route_s: float | None, containment: bool = True, areas: bool = True) -> float:
    """Score one planning step for every policy; returns the ego's route position."""
    any_res = next(iter(results.values()))
    times = any_res.times
    K = any_res.steps
    ego = state.ego
    cands, s0 = route_candidates(run.route, ego.x, ego.y, ego.v, times, s_hint=route_s)
    truth = _truth_poses(run, i, K, sizes, statics)
    rear = {vid for vid, p in truth.items()
            if vid in sizes and not np.isnan(p[0, 0]) and _behind(ego, ego_lane, p[0, 0], p[0, 1], p[0, 2],
                                                                   sizes[vid][0])}
    hit, first_true = truth_conflicts(cands, (ego.length, ego.width), truth, sizes, rear)
    sc.steps += 1
    sc.candidates += len(cands)
    sc.true_conflicts += int(hit.sum())
    sc.conflict_steps += bool(hit.any())
    progress = np.hypot(np.diff(cands[:, :, 0], axis=1), np.diff(cands[:, :, 1], axis=1)).sum(axis=1)
    do_area = areas and (i % 5 == 0)
    if do_area:
        a = any_res.areas(AREA_STEPS)
        if len(a["k"]) == len(AREA_STEPS):
            sc.reach_area += a["reach"]
            sc.area_n += 1
        else:
            do_area = False
    for name, res in results.items():
        t0 = time.perf_counter()
        chk = res.check(cands)
        sc.check_ms[name].append((time.perf_counter() - t0) * 1000.0)
        flagged = ~chk.safe
        sc.caught[name] += int((flagged & hit).sum())
        sc.early_caught[name] += int((flagged & hit & (chk.first_conflict <= first_true)).sum())
        sc.false_alarms[name] += int((flagged & ~hit).sum())
        allowed = np.nonzero(chk.safe)[0]
        choice = int(allowed[0]) if len(allowed) else len(cands) - 1
        sc.any_safe[name] += bool(len(allowed))
        sc.chosen_conflict[name] += bool(hit[choice])
        sc.chosen_progress[name] += float(progress[choice])
        sc.chosen_accel[name] += CANDIDATE_ACCELS[choice]
        sc.obstacles[name] += len(res.occupancies)
        sc.capsules[name] += sum(len(s) for o in res.occupancies for s in o.sets[:1])
        if containment:
            score_containment(res, truth, sizes, sc, name)
        if do_area:
            a = res.areas(AREA_STEPS)
            sc.occupied.setdefault(name, np.zeros(len(AREA_STEPS)))
            sc.occupied[name] += a["occupied"]
    return s0


def run_sizes(run: PredictionRun) -> tuple[dict, dict]:
    """Body sizes of every obstacle seen, and the static objects' poses (median of sightings)."""
    sizes, seen = {}, defaultdict(list)
    for st in run.observed:
        for o in st.obstacles:
            sizes.setdefault(o.id, (o.length, o.width))
            if o.kind == "static":
                seen[o.id].append((o.x, o.y, math.cos(o.yaw), math.sin(o.yaw)))
    statics = {}
    for sid, rows in seen.items():
        a = np.median(np.asarray(rows), axis=0)
        statics[sid] = (float(a[0]), float(a[1]), math.atan2(a[3], a[2]))
    return sizes, statics


def replay(runs, policies=EVAL_POLICIES, memory: TrafficMemory | None = None, warmup: int = 0,
           model=None, pred_config: PredictionConfig | None = None, containment: bool = True,
           reach_config: ReachabilityConfig | None = None) -> tuple[ReachScores, TrafficMemory]:
    """Replay ``runs`` in order (one shared memory); the first ``warmup`` only teach the memory."""
    pcfg = replace(pred_config or PredictionConfig(), extra_policies=("fixed", "pooled"))
    sc = ReachScores(policies=tuple(policies))
    maps: dict = {}
    for j, run in enumerate(runs):
        lm = maps.get(run.map_name)
        if lm is None:
            lm = maps[run.map_name] = load_map(resolve_map(run.map_name))
        pred = Predictor(lm, pcfg, memory=memory, model=model)
        memory = pred.memory
        if j < warmup:
            for state in run.observed:
                pred.update(state)
            pred.reset()
            continue
        base = reach_config or ReachabilityConfig()
        builders = {name: Reachability(lm, replace(base, policy=policy(name)), run.ego_params) for name in policies}
        screener = ObstacleScreener(ego_params=run.ego_params)
        sizes, statics = run_sizes(run)
        s_route = None
        for i, state in enumerate(run.observed[:-1]):
            screened = screener.update(state, run.route)
            pr = pred.update(state, screened)
            results = {}
            for name, b in builders.items():
                res = b.update(state, screened, pr)
                sc.build_ms[name].append(res.compute_time * 1000.0)
                results[name] = res
            ego_lane = lm.nearest_lane(state.ego.x, state.ego.y, state.ego.yaw)
            s_route = score_step(results, state, run, i, sizes, statics, ego_lane, sc, s_route, containment)
        pred.reset()
    return sc, memory


# ------------------------------------------------------------------ summary
def summary(sc: ReachScores) -> dict:
    def rate(a, b):
        return float(a) / b if b else float("nan")

    safe_n = sc.candidates - sc.true_conflicts
    out = {"steps": sc.steps, "candidates": sc.candidates, "true_conflicts": sc.true_conflicts,
           "conflict_steps": sc.conflict_steps, "policies": {}}
    for name in sc.policies:
        cont = {}
        tot = np.zeros(4)
        for (pol, kind), v in sc.contain.items():
            if pol != name:
                continue
            tot += v
            cont[kind] = {"intervals": int(v[0]), "contained": rate(v[1], v[0]),
                          "near_points_contained": rate(v[3], v[2])}
        occ = sc.occupied.get(name)
        out["policies"][name] = {
            "label": POLICY_LABELS.get(name, name),
            "conflicts_caught": rate(sc.caught[name], sc.true_conflicts),
            "conflicts_caught_in_time": rate(sc.early_caught[name], sc.true_conflicts),
            "false_alarms": rate(sc.false_alarms[name], safe_n),
            "steps_with_safe_choice": rate(sc.any_safe[name], sc.steps),
            "chosen_in_conflict": rate(sc.chosen_conflict[name], sc.steps),
            "chosen_progress_m": rate(sc.chosen_progress[name], sc.steps),
            "chosen_accel": rate(sc.chosen_accel[name], sc.steps),
            "containment": rate(tot[1], tot[0]),
            "near_points_contained": rate(tot[3], tot[2]),
            "containment_by_kind": cont,
            "occupied_share": ({f"{(k + 1) * 0.2:.0f} s": rate(o, r) for k, o, r in
                                zip(AREA_STEPS, occ, sc.reach_area)} if occ is not None else {}),
            "occupied_m2": ({f"{(k + 1) * 0.2:.0f} s": rate(o, sc.area_n) for k, o in zip(AREA_STEPS, occ)}
                            if occ is not None else {}),
            "build_ms_mean": float(np.mean(sc.build_ms[name])) if sc.build_ms[name] else 0.0,
            "build_ms_p99": float(np.percentile(sc.build_ms[name], 99)) if sc.build_ms[name] else 0.0,
            "check_ms_mean": float(np.mean(sc.check_ms[name])) if sc.check_ms[name] else 0.0,
            "sets_per_step": rate(sc.obstacles[name], sc.steps),
        }
    out["reach_area_m2"] = {f"{(k + 1) * 0.2:.0f} s": rate(a, sc.area_n) for k, a in zip(AREA_STEPS, sc.reach_area)}
    return out


__all__ = ["CANDIDATE_ACCELS", "AREA_STEPS", "EVAL_POLICIES", "POLICY_LABELS", "policy", "route_candidates",
           "truth_conflicts", "body_points", "ReachScores", "score_step", "score_containment", "run_sizes",
           "replay", "summary", "KINDS"]
