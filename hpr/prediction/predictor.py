"""The prediction module: one call per planning step.

``Predictor.update(state, screening)`` takes the world state (and,
optionally, the screening result) and returns, for every tracked vehicle,
its likely destinations with probabilities, a predicted trajectory towards
each, a safety margin around each trajectory, and the prediction-failure
state with its response. Behind that call:

1. **Tracking.** A short motion history and a longer record of observed
   positions per vehicle; jumps in a track are caught here.
2. **Destination filter** (``intent.py``): the lane the vehicle is on, its
   candidate destinations, and their probabilities, updated by Bayes' rule.
3. **Trajectories** (``trajectory.py``, or a neural model): one per likely
   destination.
4. **Margins** (``memory.py``): per destination and move type, learned from
   passing traffic, scaled to this vehicle, adapted online.
5. **Failure checks** (``failures.py``): the latest observation against
   earlier predictions, with a response per failure type.
6. **Learning** (``outcomes.py``): once the horizon has passed, each
   prediction is checked against what the vehicle actually did and the
   errors go into the shared memory. Every visible vehicle is used for
   this, not only the high-risk ones, so the memory fills quickly.

Only the ego's own observations are used; the simulator's ground truth is
never read.
"""

from __future__ import annotations

import math
import time
import zlib
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from hpr.env.interface import WorldState
from hpr.env.lane_map import Destination, LaneMap
from hpr.screening.history import MotionHistory

from .failures import (BEHAVIOUR, INTENT, SEVERITY, SPEED, TRACKING, FailureConfig, classify,
                       mode_distance)
from .intent import (Hypothesis, IntentConfig, Kinematics, bayes_update, estimate_kinematics,
                     project)
from .memory import FULL, POLICIES, Policy, TrafficMemory
from .outcomes import Outcome, PendingMode, PendingPrediction, observed_at, resolve
from .routes import LANE_CHANGES, PathSampler, RouteIndex
from .trajectory import Leader, Rollout, RolloutConfig, ctra, rollout, speed_profile


# ------------------------------------------------------------ trajectory models
class PathFollowingModel:
    """The statistical trajectory model: follow each destination's path (see ``trajectory.py``)."""

    name = "statistical"

    def __init__(self, lane_map: LaneMap | None = None, desired_share: float = 0.85):
        self.lane_map = lane_map
        self.desired_share = desired_share    # typical cruising speed as a share of the limit

    def desired_speed(self, h: Hypothesis) -> float | None:
        if self.lane_map is None:
            return None
        return self.desired_share * self.lane_map.lanes[h.dest.lane_ids[0]].speed_limit

    def predict(self, kin: Kinematics, hist: MotionHistory, hyps: list[Hypothesis],
                cfg: RolloutConfig, leaders: list | None = None) -> list[Rollout]:
        leaders = leaders or [None] * len(hyps)
        return [rollout(h.path, h.s, h.e, kin.v, kin.accel, cfg, lane_change=h.lane_change, leader=ld,
                        v_desired=self.desired_speed(h))
                for h, ld in zip(hyps, leaders)]

    def intent_loglik(self, kin: Kinematics, hist: MotionHistory,
                      hyps: list[Hypothesis]) -> np.ndarray | None:
        return None


# ------------------------------------------------------------------ outputs
@dataclass
class Mode:
    """One predicted destination of a vehicle, with its trajectory and safety margin."""

    destination: Destination
    probability: float
    in_set: bool                 # part of the destination set passed on to planning
    t: np.ndarray                # (K+1,) s from now
    xy: np.ndarray               # (K+1, 2)
    yaw: np.ndarray
    v: np.ndarray
    margin: np.ndarray           # (K+1,) m: the true position should be within this of xy
    group: str                   # where the margin came from, e.g. "move/left/1"
    path: PathSampler
    s: np.ndarray                # (K+1,) arc length on the path
    along: np.ndarray | None = None    # (K+1, 2) along-path interval after a speed failure
    extra_margins: dict = field(default_factory=dict)
    plain_in_set: bool = True    # set membership without failure responses (for comparisons)

    @property
    def id(self) -> str:
        return self.destination.id

    @property
    def move(self) -> str:
        return self.destination.move

    def distance(self, x: float, y: float, k: int) -> float:
        return mode_distance(self.xy, self.s, self.along, self.path, k, x, y)[0]

    def contains(self, x: float, y: float, k: int, margin: np.ndarray | None = None) -> bool:
        m = self.margin if margin is None else margin
        return self.distance(x, y, k) <= m[k]


@dataclass
class VehiclePrediction:
    id: str
    time: float
    kinematics: Kinematics
    modes: list[Mode]            # most likely first
    lane: str | None
    failure: str | None = None   # active failure type (see failures.py)
    failure_reason: str = ""
    fallback: bool = False       # True: do not trust prediction, use worst-case reachability
    scale: float = 1.0           # personal margin factor
    high_risk: bool = False
    bump: float = 1.0            # part of ``scale`` added by failure responses

    @property
    def top(self) -> Mode | None:
        return self.modes[0] if self.modes else None

    @property
    def destination_set(self) -> list[Mode]:
        return [m for m in self.modes if m.in_set]

    def probabilities(self) -> dict[str, float]:
        return {m.id: m.probability for m in self.modes}

    def covers(self, x: float, y: float, k: int, set_only: bool = True) -> bool:
        return any(m.contains(x, y, k) for m in self.modes if m.in_set or not set_only)


@dataclass
class PredictionResult:
    time: float
    vehicles: dict[str, VehiclePrediction] = field(default_factory=dict)
    compute_time: float = 0.0

    @property
    def for_planning(self) -> list[VehiclePrediction]:
        """High-risk vehicles: their destination sets and margins go to reachability and planning."""
        return [p for p in self.vehicles.values() if p.high_risk]

    @property
    def fallback(self) -> list[str]:
        """Vehicles whose prediction is not trusted right now (worst-case reachability)."""
        return [p.id for p in self.vehicles.values() if p.fallback]

    def get(self, vehicle_id: str) -> VehiclePrediction | None:
        return self.vehicles.get(vehicle_id)


# ------------------------------------------------------------------- config
@dataclass
class PredictionConfig:
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    intent: IntentConfig = field(default_factory=IntentConfig)
    failures: FailureConfig = field(default_factory=FailureConfig)
    policy: Policy = FULL               # how margins are made (see memory.Policy)
    max_modes: int = 6                  # destinations predicted per vehicle
    learn: bool = True                  # learn margins from passing traffic while driving
    predict_all: bool = True            # track every visible vehicle, not only high-risk ones
    forget_after: float = 2.0           # s without a sighting before a track is closed
    label_timeout: float = 12.0         # s to wait for the lane a vehicle comes out on
    track_window: float = 16.0          # s of observed positions kept per vehicle
    scale_prior: float = 5.0            # pseudo-checks that pull a new vehicle's scale to 1
    scale_forget: float = 0.97          # older checks count less
    background_every: int = 1           # predict vehicles that are not high-risk only every n-th step
                                        # (3 saves about half the time in dense traffic; they still
                                        # feed the memory, just with fewer samples)
    extra_policies: tuple = ()          # also compute margins with these policies (evaluation)
    share_errors: bool = True           # False: each vehicle's margins come only from its own past
                                        # errors (no shared memory; for comparison). The destination
                                        # prior and the typical 1 s error stay shared.
    record_outcomes: bool = False       # keep every checked prediction in ``Predictor.outcomes``


class _Track:
    def __init__(self, vid: str, cfg: PredictionConfig, born: float):
        self.id = vid
        self.hist = MotionHistory(vid, 3.0)
        self.obs_t: deque[float] = deque()
        self.obs_xy: deque[tuple[float, float]] = deque()
        self.lane: str | None = None
        self.anchor: str | None = None
        self.last_anchor: str | None = None     # last normal (non-junction) lane anchor
        self.hyps: list[Hypothesis] = []
        self.exits: list[tuple[float, str | None, str]] = []
        self.pending: deque[PendingPrediction] = deque()
        self.log_sum = 0.0
        self.log_n = 0.0
        self.bump = 1.0
        self.bump_t = born
        self.until: dict[str, float] = {}
        self.reason: dict[str, str] = {}
        self.checks: deque[str | None] = deque(maxlen=cfg.failures.window)
        self.last_seen = born
        self.born = born
        self.memory = None              # own error memory when errors are not shared
        self.lost = False
        self.kin: Kinematics | None = None


class Predictor:
    """Destination, trajectory and margin prediction for every tracked vehicle.

    Usage, once per planning step (after screening)::

        predictor = Predictor(sim.get_map())
        screened = screener.update(state, route)
        result = predictor.update(state, screened)
        for p in result.for_planning:          # high-risk vehicles
            p.destination_set, p.fallback, p.failure

    ``memory`` may be shared between predictors and kept between drives.
    """

    def __init__(self, lane_map: LaneMap, config: PredictionConfig | None = None,
                 memory: TrafficMemory | None = None, model=None):
        self.config = cfg = config or PredictionConfig()
        self.routes = RouteIndex(lane_map)
        self.memory = memory or TrafficMemory()
        if self.memory.config.steps != cfg.rollout.steps or abs(self.memory.config.dt - cfg.rollout.dt) > 1e-9:
            raise ValueError("memory and roll-out must use the same horizon grid")
        self.model = model or PathFollowingModel(lane_map)
        self.tracks: dict[str, _Track] = {}
        self.outcomes: list[Outcome] = []
        self.counts = {"checked": 0, "failures": dict.fromkeys((INTENT, SPEED, BEHAVIOUR, TRACKING), 0)}
        self._step = 0

    def reset(self) -> None:
        """Forget the tracked vehicles (start of a new drive); the memory is kept."""
        for tr in list(self.tracks.values()):
            self._close(tr, math.inf)
        self.tracks.clear()

    # ------------------------------------------------------------- main
    def update(self, state: WorldState, screening=None) -> PredictionResult:
        t_start = time.perf_counter()
        now = state.time
        high = None
        if screening is not None:
            high = {o.id for o in screening.for_prediction}
        result = PredictionResult(now)
        e = state.ego
        # everything a vehicle may have to follow: other vehicles, stopped ones, the ego
        self._others = [(o.id, o.x, o.y, o.yaw, o.v, o.accel, o.length, o.width)
                        for o in state.obstacles]
        self._others.append(("ego", e.x, e.y, e.yaw, e.v, 0.0, e.length, e.width))
        self._others_xy = np.array([(q[1], q[2]) for q in self._others])
        self._step += 1
        every = max(1, self.config.background_every)
        for o in state.obstacles:
            if o.kind == "static":
                continue
            if high is not None and o.id not in high:
                if not self.config.predict_all:
                    continue
                if every > 1 and (self._step + zlib.crc32(o.id.encode())) % every:
                    self._observe(now, o)        # keep its track; predict it on its own step
                    continue
            pred = self._vehicle(now, o)
            pred.high_risk = high is None or o.id in high
            result.vehicles[o.id] = pred
        for vid in [k for k, tr in self.tracks.items() if now - tr.last_seen > self.config.forget_after]:
            self._close(self.tracks.pop(vid), now)
        result.compute_time = time.perf_counter() - t_start
        return result

    # ---------------------------------------------------------- one vehicle
    def _observe(self, now: float, o) -> _Track:
        """Add one observation to the vehicle's track (a new track if it jumped)."""
        cfg = self.config
        fc = cfg.failures
        tr = self.tracks.get(o.id)
        jumped = False
        if tr is not None and tr.obs_t:
            gap_t = now - tr.obs_t[-1]
            px, py = tr.obs_xy[-1]
            v_prev = tr.hist.last.v if tr.hist.last else o.v
            if math.hypot(o.x - px, o.y - py) > max(v_prev, o.v) * gap_t + fc.jump + 1.0:
                jumped = True
        if tr is None or jumped:
            if tr is not None:
                tr.pending.clear()      # predictions of a broken track cannot be checked
            tr = self.tracks[o.id] = _Track(o.id, cfg, now)
            if jumped:
                tr.until[TRACKING] = now + 0.2
                tr.reason[TRACKING] = "track jumped"
        tr.last_seen = now
        tr.hist.add(now, o)
        if not tr.obs_t or now > tr.obs_t[-1] + 1e-9:
            tr.obs_t.append(now)
            tr.obs_xy.append((o.x, o.y))
        while tr.obs_t and tr.obs_t[0] < now - cfg.track_window:
            tr.obs_t.popleft()
            tr.obs_xy.popleft()
        return tr

    def _vehicle(self, now: float, o) -> VehiclePrediction:
        cfg = self.config
        fc = cfg.failures
        tr = self._observe(now, o)
        kin = estimate_kinematics(tr.hist)
        tr.kin = kin

        self._update_intent(tr, kin, now)
        scale = self._personal_scale(tr, kin, now)
        self._check_failures(tr, kin, now)
        if tr.hist.duration < fc.min_history - 1e-9:
            tr.until[TRACKING] = max(tr.until.get(TRACKING, -1.0), now + 1e-6)
            tr.reason.setdefault(TRACKING, "new track")
        active = {f: u for f, u in tr.until.items() if u >= now - 1e-9}
        failure = max(active, key=lambda f: SEVERITY[f]) if active else None
        reason = tr.reason.get(failure, "") if failure else ""
        fallback = failure in (BEHAVIOUR, TRACKING) and fc.responses
        if not tr.hyps:
            fallback = True
            if failure is None or SEVERITY[failure] < SEVERITY[BEHAVIOUR]:
                failure, reason = BEHAVIOUR, "not on any lane in its direction"

        modes = self._modes(tr, kin, scale, active if fc.responses else {}, o)
        self._learn(tr, now)
        if cfg.learn or cfg.record_outcomes:
            tr.pending.append(PendingPrediction(
                now, kin.v, scale, tr.anchor,
                [PendingMode(m.destination, m.probability, m.in_set, m.xy, m.s, m.margin, m.path, m.along,
                             m.v, m.extra_margins, m.group) for m in modes],
                failure=failure))
        bump = tr.bump if fc.responses else 1.0
        return VehiclePrediction(o.id, now, kin, modes, tr.lane, failure, reason, fallback, scale,
                                 bump=bump)

    # -------------------------------------------------------------- intent
    def _update_intent(self, tr: _Track, kin: Kinematics, now: float) -> None:
        cfg = self.config
        match = self.routes.match(kin.x, kin.y, kin.yaw, previous=tr.lane)
        if match is None:
            tr.lane = None
            if tr.hyps:
                for h in tr.hyps:
                    project(h, kin.x, kin.y, kin.v, cfg.rollout.dt, fresh=False)
                bayes_update(tr.hyps, np.array([h.prob for h in tr.hyps]), kin, cfg.intent,
                             switch_rate=0.0)
            return
        tr.lane = match.lane.id
        anchor, dests = self.routes.candidates(match, tr.anchor)
        ids = {d.id for d in dests}
        same = tr.hyps and anchor == tr.anchor and anchor is not None
        if same and ids != {h.dest.id for h in tr.hyps}:
            keep = [h for h in tr.hyps if h.dest.id in ids]     # entering the junction: no lane changes
            same = bool(keep)
            if keep:
                tr.hyps = keep
        if anchor is None and tr.hyps and tr.anchor is None and ids == {h.dest.id for h in tr.hyps}:
            same = True
        if not same:
            if anchor is not None and anchor != tr.last_anchor:
                # the vehicle came out on a new lane: that names the destination it took
                tr.exits.append((now, tr.last_anchor, anchor))
            tr.anchor = anchor
            if anchor is not None:
                tr.last_anchor = anchor
            prior = self.memory.prior.prior(anchor, dests)
            tr.hyps = []
            for d, p in zip(dests, prior):
                h = Hypothesis(d, self.routes.path(d), prob=float(p))
                project(h, kin.x, kin.y, kin.v, cfg.rollout.dt, fresh=True,
                        window=self._window(d, match.lane.id))
                tr.hyps.append(h)
        else:
            for h in tr.hyps:
                project(h, kin.x, kin.y, kin.v, cfg.rollout.dt, fresh=False)
        if not tr.hyps:
            return
        prior = self.memory.prior.prior(tr.anchor, [h.dest for h in tr.hyps])
        extra = self.model.intent_loglik(kin, tr.hist, tr.hyps)
        rate = None
        if tr.until.get(INTENT, -1.0) >= now and cfg.failures.responses:
            rate = cfg.failures.widen_switch_rate
        bayes_update(tr.hyps, prior, kin, cfg.intent, switch_rate=rate, extra=extra,
                     leader_ahead=self._has_leader(tr.id, kin))

    def _has_leader(self, vid: str, kin: Kinematics, reach: float = 25.0) -> bool:
        """Is anything close ahead (within about 2.5 s of travel) that explains braking?"""
        if not len(self._others):
            return False
        d = self._others_xy - np.array([kin.x, kin.y])
        c, s = math.cos(kin.yaw), math.sin(kin.yaw)
        along = d[:, 0] * c + d[:, 1] * s
        side = np.abs(-d[:, 0] * s + d[:, 1] * c)
        near = (along > 1.0) & (along < max(reach, 2.5 * kin.v + 10.0)) & (side < 2.5)
        ids = [self._others[j][0] for j in np.nonzero(near)[0]]
        return any(i != vid for i in ids)

    def _window(self, d: Destination, lane_id: str) -> float:
        """Arc length on ``d``'s path up to the end of ``lane_id`` (where the vehicle can be now)."""
        if d.move in LANE_CHANGES:
            return self.routes.map.lanes[d.lane_ids[-1]].length
        total = 0.0
        for lid in d.lane_ids:
            total += self.routes.map.lanes[lid].length
            if lid == lane_id:
                break
        return total + 5.0

    # ------------------------------------------------------ personal scale
    def _personal_scale(self, tr: _Track, kin: Kinematics, now: float) -> float:
        cfg = self.config
        lag = int(round(1.0 / cfg.rollout.dt))
        p = self._pending_at(tr, now - lag * cfg.rollout.dt)
        if p is None and cfg.background_every > 1:       # predicted every n-th step: about 1 s ago
            lag += 1
            p = self._pending_at(tr, now - lag * cfg.rollout.dt)
        if p is not None and p.modes:
            x, y = tr.obs_xy[-1]
            err = min(math.hypot(m.xy[lag, 0] - x, m.xy[lag, 1] - y) for m in p.modes)
            ref = self.memory.short_reference(p.v0)
            if cfg.learn:
                self.memory.add_short_error(p.v0, err)
            if ref is not None:
                tr.log_sum = tr.log_sum * cfg.scale_forget + math.log(max(err, 0.05) / ref)
                tr.log_n = tr.log_n * cfg.scale_forget + 1.0
        base = math.exp(tr.log_sum / (tr.log_n + cfg.scale_prior))
        decay = math.exp(-(now - tr.bump_t) / cfg.failures.bump_decay)
        tr.bump = 1.0 + (tr.bump - 1.0) * decay
        tr.bump_t = now
        lo, hi = self.memory.config.scale_range
        bump = tr.bump if cfg.failures.responses else 1.0
        return min(hi, max(lo, base * bump))

    def _pending_at(self, tr: _Track, t: float) -> PendingPrediction | None:
        for p in reversed(tr.pending):
            if abs(p.t0 - t) < 0.5 * self.config.rollout.dt:
                return p
            if p.t0 < t - self.config.rollout.dt:
                return None
        return None

    # ------------------------------------------------------------ failures
    def _check_failures(self, tr: _Track, kin: Kinematics, now: float) -> None:
        cfg = self.config
        fc = cfg.failures
        x, y = tr.obs_xy[-1]
        worst = None
        worst_reason = ""
        gross = False
        for lag in fc.check_lags:
            p = self._pending_at(tr, now - lag * cfg.rollout.dt)
            if p is None or not p.modes or p.modes[0].dest.move == "unmapped":
                continue
            dists = [_centre_distance(m, lag, x, y) for m in p.modes]
            top, top_d = p.modes[0], dists[0]
            slack = fc.miss_slack
            if top_d <= top.margin[lag] + slack:
                continue            # the most likely mode covers it: no failure
            hits = [d <= m.margin[lag] + slack for m, d in zip(p.modes, dists)]
            set_hit = any(h for h, m in zip(hits, p.modes) if m.in_set)
            near = False
            if not (set_hit or any(hits)):     # only then does the distance from the paths matter
                near = any(mode_distance(m.xy, m.s, m.along, m.path, lag, x, y)[1]
                           <= max(fc.on_path, 0.5 * m.margin[lag]) for m in p.modes)
            kind = classify(top_d, top.margin[lag] + slack, set_hit, any(hits), near)
            if kind is None:
                continue
            if top_d > fc.gross * top.margin[lag] and kind != INTENT:
                gross = True
            if SEVERITY[kind] > SEVERITY[worst]:
                worst = kind
                if kind == INTENT:
                    alt = next(m for m, h in zip(p.modes, hits) if h)
                    worst_reason = f"took {alt.dest.move.replace('_', ' ')}, not {top.dest.move.replace('_', ' ')}"
                elif kind == SPEED:
                    worst_reason = f"{top_d:.1f} m off along its path ({lag * cfg.rollout.dt:.1f} s check)"
                else:
                    worst_reason = f"{top_d:.1f} m off every predicted path"
        # speed innovation: the measured speed against the speed predicted a moment ago.
        # A sudden brake or start shows here well before the position drifts out of its margin
        if SEVERITY[worst] < SEVERITY[SPEED]:
            for lag in fc.speed_lags:
                p = self._pending_at(tr, now - lag * cfg.rollout.dt)
                if p is None or not p.modes or p.modes[0].v is None or p.modes[0].dest.move == "unmapped":
                    continue
                dv = kin.v - float(p.modes[0].v[lag])
                if abs(dv) > fc.speed_jump + fc.speed_jump_rate * lag * cfg.rollout.dt:
                    worst = SPEED
                    worst_reason = (f"{'braked' if dv < 0 else 'sped up'}: {abs(dv):.1f} m/s "
                                    f"{'below' if dv < 0 else 'above'} the prediction")
                    break
        tr.checks.append(worst)
        if worst is None:
            return
        n_same = sum(1 for c in tr.checks if c is not None and SEVERITY[c] >= SEVERITY[worst])
        if n_same < fc.persist and not gross:
            return
        onset = tr.until.get(worst, -1.0) < now
        if onset:
            self.counts["failures"][worst] += 1
        tr.until[worst] = now + fc.hold[worst]
        tr.reason[worst] = worst_reason
        tr.bump = max(tr.bump, fc.scale_bump[worst])
        tr.bump_t = now
        if worst == BEHAVIOUR and onset:
            tr.hyps = []           # find its lane and destinations again from scratch
            tr.anchor = None

    # --------------------------------------------------------------- modes
    def _near_ahead(self, me, kin: Kinematics) -> np.ndarray:
        """Indices into ``_others`` of the vehicles (and the ego) that could lead ``me``."""
        rc = self.config.rollout
        if not len(self._others):
            return np.zeros(0, dtype=int)
        d = self._others_xy - np.array([kin.x, kin.y])
        dist = np.hypot(d[:, 0], d[:, 1])
        ahead = d[:, 0] * math.cos(kin.yaw) + d[:, 1] * math.sin(kin.yaw)
        idx = np.nonzero((dist < rc.leader_range + 10.0) & (ahead > -2.0))[0]
        return np.array([j for j in idx if self._others[j][0] != me.id], dtype=int)

    def _leader(self, h: Hypothesis, me, near: np.ndarray) -> Leader | None:
        """The nearest vehicle (or the ego) ahead of ``me`` on ``h``'s path."""
        rc = self.config.rollout
        if not len(near):
            return None
        pts = self._others_xy[near]
        sj, ej = h.path.path.project_window_many(pts[:, 0], pts[:, 1], h.s, h.s + rc.leader_range)
        widths = np.array([self._others[j][7] for j in near])
        ok = (sj > h.s + 0.5) & (np.abs(ej) <= (me.width + widths) / 2.0 + 0.3)
        if not ok.any():
            return None
        cand = np.nonzero(ok)[0]
        heads = h.path.heading(sj[cand])
        yaws = np.array([self._others[near[i]][3] for i in cand])
        dyaw = np.abs(np.remainder(yaws - heads + math.pi, 2.0 * math.pi) - math.pi)
        cand = cand[dyaw <= math.radians(60.0)]
        if not len(cand):
            return None
        i = cand[int(np.argmin(sj[cand]))]
        q = self._others[near[i]]
        acc = q[5]
        tr_j = self.tracks.get(q[0])
        if tr_j is not None and tr_j.kin is not None:
            acc = tr_j.kin.accel
        return Leader(float(sj[i]), q[4], acc, (me.length + q[6]) / 2.0)

    def _modes(self, tr: _Track, kin: Kinematics, scale: float, active: dict, me) -> list[Mode]:
        cfg = self.config
        rc = cfg.rollout
        mem = self._errors(tr)
        if not tr.hyps:
            # no lane fits: constant turn rate and acceleration, pooled margin
            pts = ctra(kin.x, kin.y, kin.yaw, kin.v, kin.accel, kin.yaw_rate, rc)
            path = PathSampler(_polyline(pts, kin))
            margin, group = mem.margins(None, None, kin.v, scale, cfg.policy)
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            yaw = np.full(len(pts), kin.yaw)
            dest = Destination("unmapped", tr.lane or "", "unmapped", [], path.path)
            return [Mode(dest, 1.0, True, rc.times.copy(), pts, yaw, np.full(len(pts), kin.v), margin,
                         group, path, s, extra_margins=self._extra(None, None, kin.v, scale))]
        hyps = sorted(tr.hyps, key=lambda h: -h.prob)[: cfg.max_modes]
        near = self._near_ahead(me, kin)
        leaders = [self._leader(h, me, near) for h in hyps]
        rolls = self.model.predict(kin, tr.hist, hyps, rc, leaders)
        threshold = 1.0 - self.memory.beta_t
        widen = INTENT in active
        cum = 0.0
        modes = []
        for h, r in zip(hyps, rolls):
            plain = cum < threshold
            in_set = plain or (widen and h.prob >= 1e-3)
            cum += h.prob
            margin, group = mem.margins(h.dest.id, h.dest.move, kin.v, scale, cfg.policy)
            along = None
            if SPEED in active:
                lo_a, hi_a = cfg.failures.envelope_accel
                hold = replace(rc, accel_fade=1e9)        # keep braking / accelerating throughout
                s_lo, _ = speed_profile(h.path, h.s, kin.v, lo_a, hold)
                s_hi, _ = speed_profile(h.path, h.s, kin.v, hi_a, hold)
                along = np.column_stack([np.minimum(s_lo, r.s), np.maximum(s_hi, r.s)])
            modes.append(Mode(h.dest, h.prob, in_set, r.t, r.xy, r.yaw, r.v, margin, group, h.path, r.s,
                              along, self._extra(h.dest.id, h.dest.move, kin.v, scale), plain))
        return modes

    def _extra(self, dest_id, move, v, scale) -> dict:
        out = {}
        for name in self.config.extra_policies:
            pol = POLICIES[name] if isinstance(name, str) else name
            out[pol.name] = self.memory.margins(dest_id, move, v, scale, pol)[0]
        return out

    # -------------------------------------------------------------- learning
    def _learn(self, tr: _Track, now: float, final: bool = False) -> None:
        cfg = self.config
        if not (cfg.learn or cfg.record_outcomes) or not tr.pending:
            return
        rc = cfg.rollout
        horizon = rc.steps * rc.dt
        t_arr = np.fromiter(tr.obs_t, dtype=float, count=len(tr.obs_t))
        xy_arr = np.array(tr.obs_xy, dtype=float).reshape(-1, 2)
        while tr.pending:
            p = tr.pending[0]
            waited = now - p.t0
            if waited < horizon - 1e-6 and not final:
                break
            obs = observed_at(t_arr, xy_arr, p.t0 + rc.times[1:])
            exit_lane = next((to for t, frm, to in tr.exits if t > p.t0 and frm == p.anchor), None)
            latest = {h.dest.id: h.prob for h in tr.hyps} if tr.last_anchor == p.anchor else None
            out = resolve(tr.id, p, obs, exit_lane, final or waited >= cfg.label_timeout, latest)
            if out is None:
                break
            tr.pending.popleft()
            self._use(out, p, tr)

    def _errors(self, tr: _Track) -> TrafficMemory:
        """The memory a vehicle's margins come from: the shared one, or its own."""
        if self.config.share_errors:
            return self.memory
        if tr.memory is None:
            tr.memory = TrafficMemory(self.memory.config)
        return tr.memory

    def _use(self, out: Outcome, p: PendingPrediction, tr: _Track | None = None) -> None:
        shared = self.memory
        mem = shared if tr is None else self._errors(tr)
        self.counts["checked"] += 1
        if self.config.learn:
            seen = ~np.isnan(out.errors)
            if seen.any():
                r = out.realized
                if r is not None and r.dest.move != "unmapped":
                    mem.add(r.dest.id, r.dest.move, p.v0, out.errors, p.scale)
                    if out.how == "most likely":
                        # the vehicle drove a path several destinations share and was not seen
                        # choosing between them: every one of them is scored on what it did
                        K = len(out.errors)
                        for m in out.tie:
                            if m is not r:
                                err = np.linalg.norm(m.xy[1:K + 1] - out.observed, axis=1)
                                mem.add(m.dest.id, m.dest.move, p.v0, err, p.scale, pooled=False)
                    if r.group != "cold start":     # the level only means something for learned margins
                        mem.feedback(r.dest.move, float(np.mean(~out.covered[seen])))
                    if out.how in ("geometry", "exit lane"):     # only clear-cut cases teach the prior
                        shared.prior.observe(p.anchor, r.dest)
                else:
                    mem.add(None, None, p.v0, out.errors, p.scale)
                if out.how != "most likely":    # a guessed label would always look covered
                    shared.set_feedback(not out.in_set)
        if self.config.record_outcomes:
            self.outcomes.append(out)

    def _close(self, tr: _Track, now: float) -> None:
        """A vehicle left: check what can still be checked."""
        self._learn(tr, now, final=True)


def _centre_distance(m: PendingMode, k: int, x: float, y: float) -> float:
    """``mode_distance(...)[0]`` without projecting onto the path when it is not needed."""
    if m.along is None:
        return math.hypot(m.xy[k, 0] - x, m.xy[k, 1] - y)
    return mode_distance(m.xy, m.s, m.along, m.path, k, x, y)[0]


def _polyline(pts: np.ndarray, kin: Kinematics):
    from hpr.env.geometry import Path
    if np.linalg.norm(pts[-1] - pts[0]) < 0.5:     # standing still: a short stub ahead
        tip = pts[0] + np.array([math.cos(kin.yaw), math.sin(kin.yaw)])
        pts = np.vstack([pts[:1], tip])
    return Path(pts)


__all__ = ["PathFollowingModel", "Mode", "VehiclePrediction", "PredictionResult", "PredictionConfig",
           "Predictor"]
