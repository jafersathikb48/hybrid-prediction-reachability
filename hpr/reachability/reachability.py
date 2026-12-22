"""Adaptive reachability: the area every obstacle may occupy, and the safe region.

Called once per planning step, after screening and prediction::

    reach = Reachability(lane_map, ego_params=sim.model.params)
    result = reach.update(state, screening, prediction)
    report = result.check(trajectory)        # (K + 1, 3) ego poses on result.times

How big an obstacle's set is adapts to what is known about it:

=================  ==========================================================
Obstacle           Set
=================  ==========================================================
static object      its box, grown by the sensor error; stored and averaged
                   over sightings, so its noise shrinks over time
stopped vehicle    its box plus the stretch of lane it could pull away into
low-risk vehicle   worst case along its lanes (hard braking to full
                   acceleration, every lane it can reach in its direction)
                   for any change that starts within ``low_risk_window``
                   (1 s); after that it keeps doing what it does now, with a
                   margin. Screening re-checks it every step, so a change
                   that starts later makes it high-risk before it matters
high-risk vehicle  one set per destination in its destination set: the body
                   swept along that destination's trajectory, grown by the
                   destination's learned margin; plus the worst case along
                   its lanes (lane changes included) for the first
                   ``near_future`` seconds, which covers sudden braking or
                   moving across before prediction can notice it
speed failure      that destination's whole stretch of path from hard braking
                   to full acceleration (the prediction's along-path envelope)
behaviour failure  worst case off the lane map (a fan of arcs)
tracking failure,  worst case along its lanes, lane changes included
cold start
=================  ==========================================================

Limits (braking, acceleration, turning) depend on the vehicle type.

Every set is an interval set: set ``k`` holds every place the body may
touch between ``t_k`` and ``t_{k+1}``, so a check on the planning grid
cannot miss a conflict between two grid times.

Two baselines are built in for comparison: ``WORST_CASE`` (every moving
vehicle gets the worst case along its lanes with lane changes, no
prediction) and ``CONSTANT_VELOCITY`` (every moving vehicle keeps its
speed and heading, with a fixed margin that grows with time).

Vehicles behind the ego in its own lane must keep their distance (as in
responsibility-sensitive safety). Their sets are kept, but marked ``rear``
and left out of ``check`` unless asked for, otherwise any vehicle following
the ego would forbid braking.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from hpr.env.geometry import wrap_angle
from hpr.env.interface import WorldState
from hpr.env.lane_map import LaneMap
from hpr.env.vehicle import VehicleParams

from .geometry import (EMPTY, Polyline, body_cover, capsule_bounds, contains_points, point_segment_distance,
                       segment_distance, swept_capsules)
from .sets import (DEFAULT_LIMITS, LaneReach, MotionLimits, constant_velocity_sets, kinematic_fan, limits_for,
                   mode_sets, noise_pad, path_sets, static_set)

# kinds of set
STATIC = "static"            # fixed box
STOPPED = "stopped"          # stopped vehicle: box plus where it could pull away to
LANE = "lane"                # worst case along lanes
FREE = "free"                # worst case off the lane map
PREDICTED = "predicted"      # per destination, sized by the learned margins
ENVELOPE = "envelope"        # speed failure: along-path envelope
NEAR = "near_future"         # worst case along lanes for the first moments of a high-risk vehicle
CV = "constant_velocity"     # baseline
KINDS = (STATIC, STOPPED, LANE, FREE, PREDICTED, ENVELOPE, NEAR, CV)


@dataclass(frozen=True)
class ReachabilityPolicy:
    """Which set each kind of obstacle gets (the method, or a baseline)."""

    name: str = "hybrid"
    low_risk: str = LANE                 # LANE or CV
    high_risk: str = PREDICTED           # PREDICTED, LANE or CV
    lane_changes: bool = False           # worst case along lanes includes changing lanes
    near_future: float = 0.6             # s of worst case added to every high-risk vehicle (0 = off)
    failure_responses: bool = True       # react to the prediction's failure types
    cold_start_worst_case: bool = True   # no learned margin yet: worst case
    margin_policy: str | None = None     # margins from another prediction policy (``Mode.extra_margins``)
    lateral_clip: bool = True            # keep each destination's set inside the strip along its path
    low_risk_window: float | None = 1.0  # low-risk vehicles: worst case for changes that start this soon
                                         # (None: over the whole horizon)
    after_window: str = "sustained"      # then "sustained" (keep doing what it does now; a vehicle speeding
                                         # up may go on to the road's speed), "nominal" (its acceleration
                                         # fades over 1 s) or "hold" (keep the speed reached by the window end)
    cv_margin: tuple = (1.0, 0.5)        # constant velocity: margin a + b * t (m)


HYBRID = ReachabilityPolicy()
WORST_CASE = ReachabilityPolicy("worst_case", low_risk=LANE, high_risk=LANE, lane_changes=True, near_future=0.0,
                                failure_responses=False, cold_start_worst_case=False, low_risk_window=None)
CONSTANT_VELOCITY = ReachabilityPolicy("constant_velocity", low_risk=CV, high_risk=CV, near_future=0.0,
                                       failure_responses=False, cold_start_worst_case=False)
HYBRID_POOLED = replace(HYBRID, name="hybrid_pooled", margin_policy="pooled")
HYBRID_FIXED = replace(HYBRID, name="hybrid_fixed", margin_policy="fixed")
HYBRID_FULL_WORST = replace(HYBRID, name="hybrid_full_worst", low_risk_window=None)
POLICIES = {p.name: p for p in (HYBRID, WORST_CASE, CONSTANT_VELOCITY, HYBRID_POOLED, HYBRID_FIXED,
                                 HYBRID_FULL_WORST)}


@dataclass
class ReachabilityConfig:
    policy: ReachabilityPolicy = HYBRID
    horizon: float = 4.0                 # s, at most the prediction's
    dt: float = 0.2                      # s, the planning period
    sensor_margin: float = 0.3           # m added to sets built from raw observations
    static_margin: float = 0.15          # m added to static boxes after averaging
    heading_slack: float = 0.1           # rad of heading error allowed for predicted bodies
    lane_heading_slack: float = 0.03     # rad for vehicles following a lane (sensor noise)
    lane_slack: float = 0.3              # m a lane-following centre may stray past "body in its lane"
    max_radius: float | None = 1.0       # m; wider lane chains are split side by side, so their rounded
                                         # ends reach less far past the stretch they cover
    path_max_radius: float | None = None  # the same for destination sets (None: one chain, as their
                                         # rounded ends hold bodies just past the learned margin)
    speed_noise: float = 0.3             # m/s of error in a vehicle's measured speed
    mode_heading: str = "angle"          # destination sets: body turned by the predicted angle to the path
                                         # plus lane_heading_slack ("angle"), or by heading_slack ("flat")
    cover: float = 1.1                   # capsule radius / half width when covering a box
    stopped_pull_away: bool = True       # stopped vehicles may drive off along their lane
    rear_yield: bool = True              # vehicles behind the ego in its lane keep their distance
    coast: float = 0.6                   # s a vehicle the sensor briefly loses keeps its last sets,
                                         # moved on in time (0: drop it at once)
    rear_heading: float = math.radians(30.0)
    limits: dict = field(default_factory=lambda: dict(DEFAULT_LIMITS))
    ego_limits: MotionLimits | None = None   # default: from the ego's VehicleParams
    ego_reach: bool = True               # also work out where the ego itself could be (``safe_region``)
    fan_arcs: int = 9

    @property
    def steps(self) -> int:
        return int(round(self.horizon / self.dt))

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.steps + 1) * self.dt


# ------------------------------------------------------------------ outputs
@dataclass
class Occupancy:
    """Where one obstacle may be: ``sets[k]`` holds capsules (n, 5) for the interval ``[t_k, t_k+1]``."""

    id: str
    kind: str                    # main kind of set (see KINDS)
    label: str                   # screening label, or "unscreened"
    reason: str
    sets: list[np.ndarray]
    rear: bool = False           # behind the ego in its lane (keeps its distance; soft constraint)
    vtype: str = "car"
    kinds: list[str] = field(default_factory=list)   # kind of each part, for drawing

    def at(self, k: int) -> np.ndarray:
        return self.sets[k]


@dataclass
class CheckResult:
    """Collision check of one or more ego trajectories against the sets."""

    clearance: np.ndarray        # (C, K) smallest gap to any set in each interval (m; < 0 is a conflict)
    nearest: list                # (C, K) id of the obstacle with the smallest gap (None if none near)
    first_conflict: np.ndarray   # (C,) first interval with a conflict, -1 if none
    times: np.ndarray

    @property
    def safe(self) -> np.ndarray:
        return self.first_conflict < 0

    def time_to_conflict(self) -> np.ndarray:
        """(C,) start time of the first conflicting interval, ``inf`` if none."""
        out = np.full(len(self.first_conflict), math.inf)
        hit = self.first_conflict >= 0
        out[hit] = self.times[self.first_conflict[hit]]
        return out

    def conflict_with(self, c: int = 0) -> str | None:
        k = int(self.first_conflict[c])
        return None if k < 0 else self.nearest[c][k]


@dataclass
class SafeRegion:
    """Rasterised view of interval ``k``: the ego's reachable area, the occupied part and the rest."""

    origin: np.ndarray           # (x, y) of the lower-left cell corner
    res: float                   # cell size (m)
    reach: np.ndarray            # (H, W) bool: the ego could be here
    occupied: np.ndarray         # (H, W) bool: some obstacle may be here (anywhere in the window)

    @property
    def safe(self) -> np.ndarray:
        return self.reach & ~self.occupied

    def area(self, mask: np.ndarray) -> float:
        return float(mask.sum()) * self.res * self.res

    @property
    def extent(self) -> tuple[float, float, float, float]:
        h, w = self.reach.shape
        return (self.origin[0], self.origin[0] + w * self.res, self.origin[1], self.origin[1] + h * self.res)


@dataclass
class ReachabilityResult:
    time: float
    times: np.ndarray                    # (K + 1,) s from now
    occupancies: list[Occupancy]
    ego_reach: list[np.ndarray]          # ego's own reachable set per interval (capsules)
    ego_body: tuple[float, float]        # (half-length, radius) of the ego's capsule cover
    compute_time: float = 0.0
    policy: str = "hybrid"
    _stack: dict = field(default_factory=dict, repr=False)

    @property
    def steps(self) -> int:
        return len(self.times) - 1

    def get(self, obstacle_id: str) -> Occupancy | None:
        return next((o for o in self.occupancies if o.id == obstacle_id), None)

    # ------------------------------------------------------------ stacking
    def stacked(self, k: int, include_rear: bool = False, ignore: frozenset = frozenset()
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All capsules of interval ``k`` with their owner index and bounding boxes."""
        key = (k, include_rear, ignore)
        hit = self._stack.get(key)
        if hit is not None:
            return hit
        parts, owners = [], []
        for i, occ in enumerate(self.occupancies):
            if (occ.rear and not include_rear) or occ.id in ignore:
                continue
            caps = occ.sets[k]
            if len(caps):
                parts.append(caps)
                owners.append(np.full(len(caps), i))
        if parts:
            caps = np.vstack(parts)
            out = (caps, np.concatenate(owners), capsule_bounds(caps))
        else:
            out = (EMPTY, np.zeros(0, dtype=int), np.zeros((0, 4)))
        self._stack[key] = out
        return out

    # ------------------------------------------------------------ checking
    def ego_capsules(self, traj: np.ndarray) -> np.ndarray:
        """Swept ego capsules (C, K, 5) for trajectories (C, K + 1, 3) of x, y, yaw."""
        traj = np.asarray(traj, dtype=float)
        if traj.ndim == 2:
            traj = traj[None]
        if traj.shape[1] != len(self.times):
            raise ValueError(f"trajectories need {len(self.times)} poses (one per planning time), "
                             f"got {traj.shape[1]}")
        h, r = self.ego_body
        C, K = traj.shape[0], traj.shape[1] - 1
        a = traj[:, :-1].reshape(-1, 3)
        b = traj[:, 1:].reshape(-1, 3)
        caps = swept_capsules(a[:, :2], a[:, 2], b[:, :2], b[:, 2], h, r)
        return caps.reshape(C, K, 5)

    def check(self, traj: np.ndarray, include_rear: bool = False, ignore=(), buffer: float = 0.0,
              stop_at_conflict: bool = False) -> CheckResult:
        """Check ego trajectories against every set.

        ``traj`` is (K + 1, 3) or (C, K + 1, 3): x, y, yaw at ``self.times``.
        A trajectory is in conflict in interval ``k`` when its swept body comes
        closer than ``buffer`` to any set of that interval.
        """
        ego = self.ego_capsules(traj)
        C, K = ego.shape[0], ego.shape[1]
        ignore = frozenset(ignore)
        clearance = np.full((C, K), math.inf)
        nearest = [[None] * K for _ in range(C)]
        first = np.full(C, -1)
        alive = np.ones(C, dtype=bool)
        for k in range(K):
            caps, owners, bounds = self.stacked(k, include_rear, ignore)
            if not len(caps):
                continue
            rows = np.nonzero(alive)[0] if stop_at_conflict else np.arange(C)
            if not len(rows):
                break
            e = ego[rows, k]
            eb = capsule_bounds(e)
            lo, hi = eb[:, :2].min(axis=0), eb[:, 2:].max(axis=0)
            reach = 20.0 + buffer
            near = ((bounds[:, 0] <= hi[0] + reach) & (bounds[:, 2] >= lo[0] - reach) &
                    (bounds[:, 1] <= hi[1] + reach) & (bounds[:, 3] >= lo[1] - reach))
            if not near.any():
                continue
            cc, oo = caps[near], owners[near]
            gap = segment_distance(e[:, None, 0:2], e[:, None, 2:4], cc[None, :, 0:2], cc[None, :, 2:4]) \
                - e[:, None, 4] - cc[None, :, 4]
            j = np.argmin(gap, axis=1)
            g = gap[np.arange(len(rows)), j]
            clearance[rows, k] = g
            for q, row in enumerate(rows):
                nearest[row][k] = self.occupancies[oo[j[q]]].id
            new = (g < buffer) & (first[rows] < 0)
            first[rows[new]] = k
            if stop_at_conflict:
                alive[rows[new]] = False
        return CheckResult(clearance, nearest, first, self.times)

    # -------------------------------------------------------- safe region
    def safe_region(self, k: int, res: float = 0.5, include_rear: bool = True, window=None) -> SafeRegion:
        """Raster of interval ``k`` over the ego's reachable area (or ``window`` = x0, x1, y0, y1)."""
        reach_caps = self.ego_reach[k]
        if window is None:
            src = reach_caps if len(reach_caps) else np.vstack([c for c in self.ego_reach if len(c)] or [EMPTY])
            b = capsule_bounds(src)
            window = (b[:, 0].min(), b[:, 2].max(), b[:, 1].min(), b[:, 3].max()) if len(b) else (-1, 1, -1, 1)
        x0, x1, y0, y1 = window
        w = max(1, int(math.ceil((x1 - x0) / res)))
        h = max(1, int(math.ceil((y1 - y0) / res)))
        xs = x0 + (np.arange(w) + 0.5) * res
        ys = y0 + (np.arange(h) + 0.5) * res
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        reach = _inside(reach_caps, pts)
        caps, _, _ = self.stacked(k, include_rear)
        occ = np.zeros(len(pts), dtype=bool)
        if len(caps):
            occ = _inside(caps, pts)
        return SafeRegion(np.array([x0, y0]), res, reach.reshape(h, w), occ.reshape(h, w))

    def areas(self, steps=None, res: float = 1.0, include_rear: bool = True) -> dict:
        """Areas (m^2) per interval: the ego's reachable area, the part of it that is
        occupied by some set, and the safe rest. Only cells inside the ego's
        reachable area are evaluated, so this is cheap enough for evaluation."""
        steps = range(self.steps) if steps is None else steps
        out = {"k": [], "reach": [], "occupied": [], "safe": []}
        for k in steps:
            reach_caps = self.ego_reach[k]
            if not len(reach_caps):
                continue
            b = capsule_bounds(reach_caps)
            x0, x1, y0, y1 = b[:, 0].min(), b[:, 2].max(), b[:, 1].min(), b[:, 3].max()
            xs = np.arange(x0 + res / 2, x1, res)
            ys = np.arange(y0 + res / 2, y1, res)
            gx, gy = np.meshgrid(xs, ys)
            pts = np.column_stack([gx.ravel(), gy.ravel()])
            pts = pts[_inside(reach_caps, pts)]
            caps, _, bounds = self.stacked(k, include_rear)
            occ = 0
            if len(caps) and len(pts):
                near = ((bounds[:, 0] <= x1) & (bounds[:, 2] >= x0) & (bounds[:, 1] <= y1) & (bounds[:, 3] >= y0))
                if near.any():
                    occ = int(_inside(caps[near], pts).sum())
            cell = res * res
            out["k"].append(k)
            out["reach"].append(len(pts) * cell)
            out["occupied"].append(occ * cell)
            out["safe"].append((len(pts) - occ) * cell)
        return {key: np.asarray(v) for key, v in out.items()}


def _inside(caps: np.ndarray, pts: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Points inside a union of capsules, in chunks with bounding-box culling."""
    out = np.zeros(len(pts), dtype=bool)
    if not len(caps) or not len(pts):
        return out
    bounds = capsule_bounds(caps)
    for i in range(0, len(pts), chunk):
        p = pts[i:i + chunk]
        lo, hi = p.min(axis=0), p.max(axis=0)
        sel = (bounds[:, 0] <= hi[0]) & (bounds[:, 2] >= lo[0]) & (bounds[:, 1] <= hi[1]) & (bounds[:, 3] >= lo[1])
        if sel.any():
            out[i:i + chunk] = contains_points(caps[sel], p)
    return out


# ------------------------------------------------------------------ builder
class Reachability:
    """Builds every obstacle's set and the ego's reachable set, once per planning step."""

    def __init__(self, lane_map: LaneMap, config: ReachabilityConfig | None = None,
                 ego_params: VehicleParams | None = None):
        self.map = lane_map
        self.config = cfg = config or ReachabilityConfig()
        self.ego_params = ego_params or VehicleParams()
        self.lanes = LaneReach(lane_map, lane_slack=cfg.lane_slack, max_radius=cfg.max_radius,
                               speed_noise=cfg.speed_noise)
        self._static: dict[str, list] = {}       # id -> [n, sum x, sum y, sum cos, sum sin, last seen]
        self._line_cache: dict[int, object] = {}
        self._last: dict[str, tuple] = {}        # id -> (time, occupancy, speed, limits) when last seen

    def reset(self) -> None:
        self._static.clear()
        self._last.clear()

    # ------------------------------------------------------------ limits
    def ego_limits(self) -> MotionLimits:
        if self.config.ego_limits is not None:
            return self.config.ego_limits
        p = self.ego_params
        return MotionLimits(max_accel=p.max_accel, max_decel=p.max_decel, lat_accel=5.0, speed_factor=1.0,
                            min_radius=p.wheelbase / math.tan(p.max_steer))

    # ------------------------------------------------------------ update
    def update(self, state: WorldState, screening=None, prediction=None) -> ReachabilityResult:
        """Sets for every obstacle that screening kept (all obstacles without screening)."""
        t0 = time.perf_counter()
        cfg = self.config
        pol = cfg.policy
        times = cfg.times
        K = cfg.steps
        labels = screening.labels if screening is not None else None
        preds = prediction.vehicles if prediction is not None else {}
        ego = state.ego
        ego_lane = self.map.nearest_lane(ego.x, ego.y, ego.yaw)
        occs: list[Occupancy] = []
        seen_static = set()
        for o in state.obstacles:
            label = labels.get(o.id, "irrelevant") if labels is not None else "unscreened"
            if label == "irrelevant":
                continue
            lim = limits_for(o.vtype, cfg.limits)
            if o.kind == "static":
                seen_static.add(o.id)
                occs.append(self._static_occupancy(o, state.time, K))
                continue
            p = preds.get(o.id)
            kin = p.kinematics if p is not None and p.kinematics is not None else None
            x, y, yaw, v = (kin.x, kin.y, kin.yaw, kin.v) if kin is not None else (o.x, o.y, o.yaw, o.v)
            rear = cfg.rear_yield and self._behind(ego, ego_lane, x, y, yaw, o)
            if label == "static":
                occ = self._stopped(o, x, y, yaw, lim, times, p)
            elif label == "low_risk" or (label == "unscreened" and p is None):
                occ = self._worst_or_cv(o, x, y, yaw, v, lim, times, pol.low_risk, label, p,
                                        "low-risk", window=pol.low_risk_window)
            else:
                occ = self._high_risk(o, x, y, yaw, v, lim, times, label, p)
            occ.rear = rear
            occs.append(occ)
        self._forget_static(seen_static, state.time)
        occs += self._coast(state, occs)
        ego_reach = self._ego_reach(state, times, ego_lane) if cfg.ego_reach else [EMPTY] * K
        h, r = body_cover(ego.length, ego.width, cfg.cover)
        res = ReachabilityResult(state.time, times, occs, ego_reach, (h, r), policy=pol.name)
        res.compute_time = time.perf_counter() - t0
        return res

    def _coast(self, state: WorldState, occs: list[Occupancy]) -> list[Occupancy]:
        """Sets for vehicles the sensor missed this step. A detection can drop out for a step
        while the vehicle is still metres away, so for up to ``coast`` seconds the sets it had
        when last seen are kept, moved on in time: the set for the interval that has now begun
        is the one built for it then. The last intervals, which those sets did not reach, take
        the final set stretched the way the vehicle goes by how far it could still get."""
        cfg = self.config
        now = state.time
        fresh = {o.id for o in occs}
        present = {o.id for o in state.obstacles}
        kept: dict[str, tuple] = {}
        out = []
        for oid, rec in self._last.items():
            if oid in fresh or oid in present:
                continue
            t, occ, v, lim = rec
            shift = int(round((now - t) / cfg.dt))
            if shift < 1 or now - t > cfg.coast + 1e-6:
                continue
            K = len(occ.sets)
            sets = occ.sets[shift:]
            last = occ.sets[-1]
            axis = last[:, 2:4] - last[:, 0:2]
            length = np.hypot(axis[:, 0], axis[:, 1])
            along = length > 1e-6
            axis[along] /= length[along, None]
            for j in range(1, min(shift, K) + 1):
                # capsules run the way the vehicle goes: stretch each by how far it could still go
                d = j * cfg.dt * (v + lim.max_accel * cfg.horizon)
                tail = last.copy()
                tail[along, 2:4] += axis[along] * d
                tail[~along, 4] += d
                sets.append(tail)
            out.append(Occupancy(occ.id, occ.kind, occ.label, f"not seen for {now - t:.1f} s: {occ.reason}",
                                 sets[:K], rear=occ.rear, vtype=occ.vtype, kinds=list(occ.kinds)))
            kept[oid] = rec
        speed = {o.id: o.v for o in state.obstacles}
        for occ in occs:
            kept[occ.id] = (now, occ, speed.get(occ.id, 0.0), limits_for(occ.vtype, cfg.limits))
        self._last = kept
        return out

    # ----------------------------------------------------------- per kind
    def _static_occupancy(self, o, now: float, K: int) -> Occupancy:
        """Average the sightings of a static object (its noise shrinks), store, reuse."""
        cfg = self.config
        rec = self._static.get(o.id)
        if rec is None or math.hypot(o.x - rec[1] / rec[0], o.y - rec[2] / rec[0]) > 2.0:
            rec = self._static[o.id] = [0, 0.0, 0.0, 0.0, 0.0, now, None]
        rec[0] += 1
        rec[1] += o.x
        rec[2] += o.y
        rec[3] += math.cos(o.yaw)
        rec[4] += math.sin(o.yaw)
        rec[5] = now
        n = rec[0]
        # sensor error of the mean falls as 1/sqrt(n): re-make the box only while it changes
        grow = cfg.static_margin + cfg.sensor_margin / math.sqrt(n)
        if rec[6] is None or n <= 25:
            rec[6] = static_set(rec[1] / n, rec[2] / n, math.atan2(rec[4], rec[3]), o.length, o.width,
                                cfg.cover, grow)
        caps = rec[6]
        return Occupancy(o.id, STATIC, "static", f"static {o.vtype}: its box", [caps] * K, vtype=o.vtype,
                         kinds=[STATIC])

    def _forget_static(self, seen: set, now: float, after: float = 5.0) -> None:
        for sid in [s for s, rec in self._static.items() if s not in seen and now - rec[5] > after]:
            del self._static[sid]

    def _stopped(self, o, x, y, yaw, lim, times, p) -> Occupancy:
        cfg = self.config
        K = len(times) - 1
        box = static_set(x, y, yaw, o.length, o.width, cfg.cover, cfg.sensor_margin)
        sets = [box] * K
        reason = "stopped: its box"
        if cfg.stopped_pull_away:
            lane = self.lanes.sets(x, y, yaw, 0.0, o.length, o.width, lim, times, lane_changes=False,
                                   lane_id=p.lane if p is not None else None, grow=cfg.sensor_margin,
                                   heading_slack=cfg.lane_heading_slack, window=cfg.policy.low_risk_window,
                                   after=cfg.policy.after_window)
            if lane is not None:
                sets = [np.vstack([box, s]) if len(s) else box for s in lane]
                reason = "stopped: its box and where it could pull away to"
        return Occupancy(o.id, STOPPED, "static", reason, sets, vtype=o.vtype, kinds=[STOPPED])

    def _worst_or_cv(self, o, x, y, yaw, v, lim, times, how: str, label: str, p, why: str,
                     lane_changes: bool | None = None, window: float | None = None) -> Occupancy:
        cfg = self.config
        pol = cfg.policy
        if how == CV:
            a, b = pol.cv_margin
            sets = constant_velocity_sets(x, y, yaw, v, o.length, o.width, times, a + b * times)
            return Occupancy(o.id, CV, label, f"{why}: constant velocity, fixed margin", sets, vtype=o.vtype,
                             kinds=[CV])
        lc = pol.lane_changes if lane_changes is None else lane_changes
        accel = p.kinematics.accel if p is not None and p.kinematics is not None else o.accel
        sets = self.lanes.sets(x, y, yaw, v, o.length, o.width, lim, times, lane_changes=lc,
                               lane_id=p.lane if p is not None else None, grow=cfg.sensor_margin,
                               heading_slack=cfg.lane_heading_slack, window=window, after=pol.after_window,
                               accel=accel)
        if sets is not None:
            return Occupancy(o.id, LANE, label,
                             f"{why}: worst case along its lanes{' with lane changes' if lc else ''}",
                             sets, vtype=o.vtype, kinds=[LANE])
        sets = kinematic_fan(x, y, yaw, v, o.length, o.width, lim, times, cfg.fan_arcs, grow=cfg.sensor_margin)
        return Occupancy(o.id, FREE, label, f"{why}: worst case (not on a lane in its direction)", sets,
                         vtype=o.vtype, kinds=[FREE])

    def _high_risk(self, o, x, y, yaw, v, lim, times, label, p) -> Occupancy:
        cfg = self.config
        pol = cfg.policy
        K = len(times) - 1
        if pol.high_risk != PREDICTED or p is None or not p.modes:
            why = "high-risk" if label != "unscreened" else "unscreened"
            if pol.high_risk == PREDICTED and p is None:
                why += " (no prediction)"
            return self._worst_or_cv(o, x, y, yaw, v, lim, times, LANE if pol.high_risk == PREDICTED else
                                     pol.high_risk, label, p, why)
        failure = p.failure if pol.failure_responses else None
        if pol.failure_responses and p.fallback:
            if failure == "behaviour":
                occ = self._worst_or_cv(o, x, y, yaw, v, lim, times, LANE, label, p,
                                        f"behaviour failure ({p.failure_reason})", lane_changes=True)
                if occ.kind == LANE:      # unexplained motion: ignore the lanes
                    sets = kinematic_fan(x, y, yaw, v, o.length, o.width, lim, times, cfg.fan_arcs,
                                         grow=cfg.sensor_margin)
                    occ = Occupancy(o.id, FREE, label, f"behaviour failure ({p.failure_reason}): worst case",
                                    sets, vtype=o.vtype, kinds=[FREE])
                return occ
            return self._worst_or_cv(o, x, y, yaw, v, lim, times, LANE, label, p,
                                     f"{failure or 'tracking'} failure", lane_changes=True)
        modes = p.destination_set or p.modes[:1]
        if pol.cold_start_worst_case and any(m.group == "cold start" for m in modes):
            return self._worst_or_cv(o, x, y, yaw, v, lim, times, LANE, label, p, "no learned margin yet",
                                     lane_changes=True)
        start = int(math.ceil(pol.near_future / cfg.dt - 1e-9)) if pol.near_future > 0 else 0
        parts, kinds = self._mode_parts(o, modes, K)
        if start > 0:
            # hard braking, speeding up or moving across lanes before prediction can notice;
            # leaving the road altogether is a behaviour failure, handled above
            accel = p.kinematics.accel if p.kinematics is not None else o.accel
            near = self.lanes.sets(x, y, yaw, v, o.length, o.width, lim, times, lane_changes=True,
                                   lane_id=p.lane, grow=cfg.sensor_margin, heading_slack=cfg.lane_heading_slack,
                                   upto=start, accel=accel)
            if near is None:
                near = kinematic_fan(x, y, yaw, v, o.length, o.width, lim, times, cfg.fan_arcs,
                                     grow=cfg.sensor_margin, upto=start)
            for k in range(start):
                parts[k].append(near[k])
            kinds.append(NEAR)
        sets = [np.vstack(pk) if pk else EMPTY for pk in parts]
        n = len(modes)
        main = ENVELOPE if ENVELOPE in kinds else PREDICTED
        reason = f"high-risk: {n} destination{'s' if n != 1 else ''}"
        if failure in ("intent", "speed"):
            reason += f", {failure} failure"
        if pol.margin_policy:
            reason += f", {pol.margin_policy} margins"
        return Occupancy(o.id, main, label, reason, sets, vtype=o.vtype, kinds=kinds)

    def _mode_parts(self, o, modes, K: int) -> tuple[list, list]:
        """Per-destination sets of ``modes``: capsules per interval, and the kind of each mode's set."""
        cfg = self.config
        pol = cfg.policy
        parts = [[] for _ in range(K)]
        kinds = []
        if modes and len(modes[0].s) > K + 1:         # predicted further ahead than sets are needed
            modes = [_first_steps(m, K + 1) for m in modes]
        for m in modes:
            margin = m.margin
            if pol.margin_policy:
                margin = m.extra_margins.get(pol.margin_policy, margin)
            envelope = m.along is not None and pol.failure_responses
            disc = mode_sets(m.xy, m.yaw, margin, o.length, o.width, cfg.heading_slack)
            strip, e = self._strip(m, o.width) if pol.lateral_clip else (None, None)
            if envelope or strip is not None:
                line = self._line(m.path.path)
                if e is None:
                    e = self._offsets(m)
                lo, hi = (m.along[:, 0], m.along[:, 1]) if envelope else (m.s, m.s)
                angle = None
                if strip is not None and cfg.mode_heading == "angle":
                    # kept to its lanes: the body is turned to the path only as much as predicted
                    angle = np.abs((m.yaw - m.path.heading(m.s) + math.pi) % (2 * math.pi) - math.pi)
                pad = None
                if envelope:
                    # the envelope already runs from hard braking to full acceleration
                    lim = limits_for(o.vtype, cfg.limits)
                    pad = noise_pad(cfg.times, float(m.v[0]), lim.max_decel, cfg.sensor_margin, cfg.speed_noise)
                sets = path_sets(line, lo, hi, margin, strip, e, o.length, o.width,
                                 cfg.lane_heading_slack if angle is not None else cfg.heading_slack,
                                 fallback=disc, max_radius=cfg.path_max_radius, angle=angle,
                                 along_pad=pad, s_floor=float(m.s[0]) - cfg.sensor_margin)
            else:
                sets = disc
            kinds.append(ENVELOPE if envelope else PREDICTED)
            for k in range(K):
                if len(sets[k]):
                    parts[k].append(sets[k])
        return parts, kinds

    @staticmethod
    def _offsets(m) -> np.ndarray:
        """Sideways offset (+ = left) of each predicted position from the mode's path."""
        pts = m.path.xy(m.s)
        head = m.path.heading(m.s)
        d = m.xy - pts
        return np.cos(head) * d[:, 1] - np.sin(head) * d[:, 0]

    def _strip(self, m, width: float):
        """Sideways offsets ``(lo, hi)`` from its path that a vehicle taking destination ``m``
        keeps to (its lane, stretched to where it is now: both lanes during a lane
        change), and the predicted offsets; ``(None, None)`` when unknown."""
        if m.move == "unmapped" or not m.destination.lane_ids:
            return None, None
        lane = self.map.lanes.get(m.destination.lane_ids[-1] if m.move.startswith("lane_change")
                                  else m.destination.lane_ids[0])
        if lane is None:
            return None, None
        band = self.lanes.band(lane.id, width)
        e = self._offsets(m)
        slack = self.config.lane_slack
        return (min(-band, float(e[0]) - slack), max(band, float(e[0]) + slack)), e

    def _line(self, path):
        key = id(path)
        hit = self._line_cache.get(key)
        if hit is None or hit[0] is not path:
            if len(self._line_cache) > 2000:
                self._line_cache.clear()
            hit = self._line_cache[key] = (path, Polyline(path.points, path.s))
        return hit[1]

    # ------------------------------------------------------------- helpers
    def _behind(self, ego, ego_lane, x, y, yaw, o) -> bool:
        """Is this vehicle behind the ego, in the ego's lane, heading the same way?"""
        if ego_lane is None:
            return False
        lane = ego_lane[0]
        c, s = math.cos(ego.yaw), math.sin(ego.yaw)
        dx, dy = x - ego.x, y - ego.y
        along = dx * c + dy * s
        side = -dx * s + dy * c
        if along > -(ego.length + o.length) / 2.0:
            return False
        if abs(wrap_angle(yaw - ego.yaw)) > self.config.rear_heading:
            return False
        # same lane: its offset from the ego lane's centreline stays inside the lane
        _, d = lane.centerline.project(x, y)
        return abs(d) < lane.width / 2.0 and abs(side) < lane.width

    def _ego_reach(self, state: WorldState, times: np.ndarray, ego_lane) -> list[np.ndarray]:
        """Where the ego itself could be (lanes in its direction, lane changes allowed)."""
        e = state.ego
        lim = self.ego_limits()
        sets = None
        if ego_lane is not None:
            cap = min(self.ego_params.max_speed, max(ego_lane[0].speed_limit, e.v))
            sets = self.lanes.sets(e.x, e.y, e.yaw, e.v, e.length, e.width, lim, times, lane_changes=True,
                                   lane_id=ego_lane[0].id, heading_slack=0.0, speed_cap=cap)
        if sets is None:
            sets = kinematic_fan(e.x, e.y, e.yaw, e.v, e.length, e.width, lim, times, self.config.fan_arcs,
                                 v_max=self.ego_params.max_speed)
        return sets


def _first_steps(mode, n: int):
    """A prediction mode cut to its first ``n`` times."""
    return replace(mode, t=mode.t[:n], xy=mode.xy[:n], yaw=mode.yaw[:n], v=mode.v[:n], margin=mode.margin[:n],
                   s=mode.s[:n], along=None if mode.along is None else mode.along[:n],
                   extra_margins={k: q[:n] for k, q in mode.extra_margins.items()})


def point_in_sets(occ: Occupancy, k: int, pts: np.ndarray, slack: float = 0.0) -> np.ndarray:
    """Which points (m, 2) lie inside an obstacle's set for interval ``k``."""
    return contains_points(occ.sets[k], np.asarray(pts, dtype=float), slack)


__all__ = ["Reachability", "ReachabilityConfig", "ReachabilityPolicy", "ReachabilityResult", "Occupancy",
           "CheckResult", "SafeRegion", "POLICIES", "HYBRID", "WORST_CASE", "CONSTANT_VELOCITY",
           "HYBRID_POOLED", "HYBRID_FIXED", "HYBRID_FULL_WORST", "KINDS", "STATIC", "STOPPED", "LANE", "FREE", "PREDICTED",
           "ENVELOPE", "NEAR", "CV", "point_in_sets", "point_segment_distance"]
