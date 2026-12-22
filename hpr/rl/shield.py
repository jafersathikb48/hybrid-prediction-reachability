"""The safety shield: no action is taken before its next 2 seconds are known to be clear.

Every 0.2 s the agent proposes an action. The shield

1. rolls it out 2 s ahead with the same control law that will drive it
   (``motion.MotionModel.rollout``) and checks the swept body, interval by
   interval, against the reachable sets of every obstacle, and against the
   edges of the road;
2. lets it through when the whole rollout stays clear;
3. otherwise tries other speeds and places across the road, and takes the
   safe action **closest to the proposed one**;
4. when no action is safe, takes the **fail-safe**: of all those actions and
   the hardest braking on each line, the one that meets a set latest and
   stays clear, for longest and by most, of where every vehicle will *most
   likely* be. Once the ego is inside a set (a vehicle beside it does
   something unexplained and could be anywhere), the sets alone no longer
   tell a good way out from a bad one.

Two rules keep the check from freezing the ego:

* standing still is allowed even inside a set (a stopped car cannot drive into
  anything), and an action never counts as unsafe for coming no closer to a set
  than standing still would, so the ego can always move away from trouble. But
  a place to stop outside every set comes first, and where another vehicle is
  *likely* to run into the ego, standing or not, the shield looks for a way out;
* while an action keeps to the ego's own lane, vehicles beside or behind it
  in the next lanes, and other lanes' traffic, are taken to stay on their
  side of the line until they start to move over (the responsibility rules of
  ``hpr.planning``). Actions that leave the lane are checked against every
  set in full.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hpr.planning.paths import current_lane, lane_offsets
from hpr.planning.table import reach_band
from hpr.reachability.geometry import body_cover, segment_distance, swept_capsules

from .motion import Action, MotionModel, Rollout

PROPOSED = "proposed"            # the agent's action was safe
REPLACED = "replaced"            # the closest safe action was taken instead
FAILSAFE = "fail-safe"           # nothing was safe: the action most likely to stay clear longest


@dataclass
class ShieldConfig:
    horizon: float = 2.0             # s an action is rolled out
    dt: float = 0.2                  # interval of the reachable sets (s)
    buffer: float = 0.15             # m: closer than this to a set is a conflict
    speeds: tuple = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)    # target speeds tried (m/s)
    shares: tuple = (0.25, 0.5, 0.75)                        # ... and these shares of the proposed one
    offset_weight: float = 0.5       # a change of place against one of speed, in "closest" (both as shares
                                     # of their range)
    lane_slack: float = 0.6          # m off its centre at which an action still keeps to a lane
    merge_speed: float = 0.5         # m/s towards the ego's lane at which a vehicle beside it is moving over
    rest_speed: float = 0.05         # m/s below which the ego counts as standing
    road: bool = True                # also keep the body on the road, ...
    road_margin: float = 0.05        # ... this far from its edge (m)


@dataclass
class Check:
    """Actions against the sets: arrays over ``C`` actions and ``K`` intervals."""

    clearance: np.ndarray            # (C, K) smallest gap to any set (m; inf where nothing is near)
    conflict: np.ndarray             # (C, K) bool: touches a set while moving, or leaves the road
    exposed: np.ndarray              # (C, K) bool: the same, standing included
    nearest: np.ndarray              # (C, K) index of the closest obstacle, -1 for none or the road's edge
    off_road: np.ndarray             # (C, K) bool: over the edge of the road (also a conflict)
    body: np.ndarray                 # (C, K, 5) capsules swept by the ego
    rollout: Rollout

    @property
    def safe(self) -> np.ndarray:
        return ~self.conflict.any(axis=1)

    @property
    def clear(self) -> np.ndarray:
        """Safe, and not even standing inside a set."""
        return ~self.exposed.any(axis=1)

    @property
    def first(self) -> np.ndarray:
        """(C,) first interval in conflict, ``K`` if none."""
        return np.where(self.conflict.any(axis=1), np.argmax(self.conflict, axis=1), self.conflict.shape[1])


@dataclass
class Decision:
    """What the shield made of one proposed action."""

    action: Action                   # the action to take
    rollout: Rollout                 # where it leads (one row)
    kind: str                        # PROPOSED, REPLACED or FAILSAFE
    change: float                    # how far it is from the proposed action (0 = the same, 1 = opposite ends)
    clearance: float                 # smallest gap to any set over the rollout (m)
    proposed_safe: bool              # whether the proposed action was safe
    reason: str = ""                 # what the proposed action would have met

    @property
    def intervened(self) -> bool:
        return self.kind != PROPOSED


class SafetyShield:
    """Checks actions for one route. ``planner`` supplies the responsibility rules of its lanes."""

    def __init__(self, motion: MotionModel, planner, config: ShieldConfig | None = None, enabled: bool = True):
        self.motion = motion
        self.planner = planner
        self.config = config or ShieldConfig()
        self.enabled = enabled           # False: only reports what it would have done (for comparison)
        self.steps = int(round(self.config.horizon / self.config.dt))
        self.every = int(round(self.config.dt / motion.config.dt))

    # ------------------------------------------------------------ distance
    def distance(self, a: Action, b: Action) -> float:
        """How different two actions are, 0 to 1."""
        w = self.config.offset_weight
        dv = abs(a.speed - b.speed) / self.motion.config.max_speed
        dy = abs(a.offset - b.offset) / max(2.0 * self.motion.road.half_range, 1.0)
        return min(1.0, math.sqrt((dv * dv + w * dy * dy) / (1.0 + w)))

    # ----------------------------------------------------------- filtering
    def filter(self, action: Action, state, reach, predicted=None) -> Decision:
        """The action to take in ``state`` instead of ``action`` (often the same). ``predicted`` (the
        predictor's result) tells where vehicles are likely to go; without it they keep going as they are."""
        ctx = _Context(self, state, reach)
        first = self.check([action], state, reach, ctx)
        who, likely = ctx.likely_bodies(predicted)
        meets = self._likely_gaps(first, likely)[0]                  # (K, M)
        hit = bool((meets < 0.0).any())
        ok = bool(first.clear[0]) and not hit
        gap = float(first.clearance[0].min())
        why = "" if ok else self._why(first, reach) or self._why_likely(meets, who)
        if ok or not self.enabled:
            return Decision(action, first.rollout, PROPOSED, 0.0, gap, ok, why)
        tried = self._alternatives(action, ctx)
        res = self.check(tried, state, reach, ctx)
        gaps = self._likely_gaps(res, likely).min(axis=2, initial=np.inf)
        free = ~(gaps < 0.0).any(axis=1)
        for good in (res.clear & free, res.safe & free):
            if good.any():
                far = np.array([self.distance(action, a) for a in tried])
                i, kind = int(np.argmin(np.where(good, far, np.inf))), REPLACED
                break
        else:
            i, kind = self._least_bad(res, gaps), FAILSAFE
        if tried[i] == action:                                       # what was asked for is the best there is
            return Decision(action, first.rollout, PROPOSED, 0.0, gap, False, why)
        return Decision(tried[i], _row(res.rollout, i), kind, self.distance(action, tried[i]),
                        float(res.clearance[i].min()), False, why)

    def _alternatives(self, action: Action, ctx: "_Context") -> list[Action]:
        cfg, top = self.config, self.motion.config.max_speed
        lo, hi = ctx.limits
        places = [float(np.clip(action.offset, lo, hi)), float(np.clip(ctx.offset, lo, hi))]
        places += [c for c in self.motion.road.lane_centres(ctx.s) if lo - 0.3 <= c <= hi + 0.3]
        places += [lo, hi]                       # as far over as the road allows: past an obstacle beside the ego
        places = _distinct(places, 0.25)
        speeds = _distinct([action.speed, *(q * action.speed for q in cfg.shares),
                            *(v for v in cfg.speeds if v <= top)], 0.4)
        out = [Action(v, y) for y in places for v in speeds]
        return out + [Action(0.0, y, full_brake=True) for y in places]

    def _likely_gaps(self, check: Check, likely: np.ndarray) -> np.ndarray:
        """(C, K, M) gap between the ego and every obstacle in each interval, if the obstacles do what
        is most likely (``likely``: their capsules, (K, M, 5))."""
        e, o = check.body[:, :, None, :], likely[None, :check.body.shape[1]]
        return segment_distance(e[..., 0:2], e[..., 2:4], o[..., 0:2], o[..., 2:4]) - e[..., 4] - o[..., 4]

    def _least_bad(self, res: Check, gaps: np.ndarray) -> int:
        """Which of several unsafe actions to take, given the likely gaps (C, K) to the nearest obstacle."""
        dt = self.config.dt
        C, K = gaps.shape
        hit = (gaps < 0.0) | res.off_road
        contact = np.where(hit.any(axis=1), np.argmax(hit, axis=1), K)
        speed, rows = res.rollout.v[:, ::self.every], np.arange(C)
        impact = np.where(contact < K, speed[rows, contact], 0.0)
        return int(np.argmax(dt * (res.first + contact) + np.clip(gaps.min(axis=1), -1.0, 1.0)
                             - 0.05 * impact - 0.02 * speed[rows, res.first]))

    def _why(self, check: Check, reach) -> str:
        """What the first of the checked actions meets first."""
        if not check.exposed[0].any():
            return ""
        k = int(np.argmax(check.exposed[0]))
        j = int(check.nearest[0, k])
        what = reach.occupancies[j].id if j >= 0 and not check.off_road[0, k] else "the edge of the road"
        return f"{what} in {k * self.config.dt:.1f} s"

    def _why_likely(self, gaps: np.ndarray, who: list[str]) -> str:
        k, j = np.argwhere(gaps < 0.0)[0]
        return f"{who[j]} in {k * self.config.dt:.1f} s"

    # ------------------------------------------------------------ checking
    def check(self, actions: list[Action], state, reach, ctx: "_Context | None" = None) -> Check:
        """Roll the actions out and check them against the sets of ``reach`` and the road."""
        cfg = self.config
        ctx = ctx or _Context(self, state, reach)
        ro = self.motion.rollout(state.ego, actions, cfg.horizon)
        C, K = len(actions), min(self.steps, reach.steps)
        clearance = np.full((C, K), np.inf)
        nearest = np.full((C, K), -1)
        conflict = np.zeros((C, K), dtype=bool)
        poses = ro.poses(self.every)
        speed = ro.v[:, ::self.every]
        rest = (speed[:, :-1] <= cfg.rest_speed) & (speed[:, 1:] <= cfg.rest_speed)
        h, r = reach.ego_body
        a, b = poses[:, :-1].reshape(-1, 3), poses[:, 1:].reshape(-1, 3)
        caps = swept_capsules(a[:, :2], a[:, 2], b[:, :2], b[:, 2], h, r).reshape(C, K, 5)
        keeps = np.array([ctx.keeps_lane(act) for act in actions])
        for rows, stacks in ((np.nonzero(keeps)[0], ctx.lane_stacks if keeps.any() else None),
                             (np.nonzero(~keeps)[0], ctx.full_stacks if not keeps.all() else None)):
            if stacks is None:
                continue
            for k in range(K):
                self._interval(caps[rows, k], rows, k, stacks[k], ctx.standing, clearance, nearest, conflict)
        off_road = self._off_road(ro, K) if cfg.road else np.zeros_like(conflict)
        return Check(clearance, (conflict & ~rest) | off_road, conflict | off_road, nearest, off_road, caps, ro)

    def _interval(self, ego, rows, k, stack, standing, clearance, nearest, conflict) -> None:
        caps, owners, bounds = stack
        if not len(caps):
            return
        x0 = min(ego[:, 0].min(), ego[:, 2].min()) - 4.0
        x1 = max(ego[:, 0].max(), ego[:, 2].max()) + 4.0
        y0 = min(ego[:, 1].min(), ego[:, 3].min()) - 4.0
        y1 = max(ego[:, 1].max(), ego[:, 3].max()) + 4.0
        near = (bounds[:, 0] <= x1) & (bounds[:, 2] >= x0) & (bounds[:, 1] <= y1) & (bounds[:, 3] >= y0)
        if not near.any():
            return
        c, own = caps[near], owners[near]
        gap = segment_distance(ego[:, None, 0:2], ego[:, None, 2:4], c[None, :, 0:2], c[None, :, 2:4]) \
            - ego[:, None, 4] - c[None, :, 4]
        stand = segment_distance(standing[None, 0:2], standing[None, 2:4], c[:, 0:2], c[:, 2:4]) - standing[4] - c[:, 4]
        j = np.argmin(gap, axis=1)
        clearance[rows, k] = gap[np.arange(len(rows)), j]
        nearest[rows, k] = own[j]
        # closer than the buffer, and closer than the ego would be if it just stood where it is
        bad = gap < np.minimum(self.config.buffer, stand - 0.01)[None, :]
        hit = bad.any(axis=1)
        conflict[rows[hit], k] = True
        nearest[rows[hit], k] = own[np.argmax(bad[hit], axis=1)]

    def _off_road(self, ro: Rollout, n: int) -> np.ndarray:
        """(C, n) intervals in which a corner of the body would cross the edge of the road (one that
        already does may not get further out)."""
        road, p = self.motion.road, self.motion.params
        i = road.station(ro.s)
        rel = ro.yaw - road.heading[i]
        reach = 0.5 * p.length * np.abs(np.sin(rel)) + 0.5 * p.width * np.abs(np.cos(rel))
        over = np.maximum(ro.d + reach - road.left_edge[i], road.right_edge[i] - (ro.d - reach))
        out = over > np.maximum(-self.config.road_margin, over[:, :1] + 0.02)
        return out[:, 1:1 + n * self.every].reshape(len(out), n, self.every).any(axis=2)


class _Context:
    """What one planning step's checks share: the ego's place and the sets that count."""

    def __init__(self, shield: SafetyShield, state, reach):
        self.shield, self.state, self.reach = shield, state, reach
        motion, e = shield.motion, state.ego
        fr = motion.ref.locate(e.x, e.y, e.yaw, motion._s)
        self.fr, self.s = fr, fr.s
        self.offset = float(motion.road.to_offset(fr.s, fr.d))
        self.limits = motion.road.limits(fr.s)
        self.lane = current_lane(motion.ref, fr.s, fr.d)
        centre = lane_offsets(motion.ref, np.array([int(motion.ref.index(fr.s))]), self.lane)[0]
        self.lane_centre = float(motion.road.to_offset(fr.s, 0.0 if np.isnan(centre) else centre))
        h, r = reach.ego_body
        c, s = math.cos(e.yaw), math.sin(e.yaw)
        self.standing = np.array([e.x - h * c, e.y - h * s, e.x + h * c, e.y + h * s, r])
        self._full = self._lane = None

    def keeps_lane(self, action: Action) -> bool:
        slack = self.shield.config.lane_slack
        return abs(action.offset - self.lane_centre) <= slack and abs(self.offset - self.lane_centre) <= 2.0 * slack

    @property
    def full_stacks(self) -> list:
        """Per interval, every set but those of vehicles following the ego."""
        if self._full is None:
            rules = self.shield.planner
            self._behind = rules.followers(self.state, self.reach, self.fr)
            self._full = rules.held_stacks(self.reach, frozenset(), self._behind)
        return self._full

    @property
    def lane_stacks(self) -> list:
        """Per interval, the sets that count while the ego keeps to its lane."""
        if self._lane is None:
            rules, p, reach = self.shield.planner, self.shield.motion.params, self.reach
            full = self.full_stacks
            beside = rules.alongside(self.state, reach) - self._behind - self._moving_over()
            stacks = rules.held_stacks(reach, frozenset(), self._behind | beside) if beside else full
            v = max(self.state.ego.v, 0.0)
            band = reach_band(v, reach.times, p.max_accel, p.max_decel, max(self.shield.motion.config.max_speed, v))
            self._lane = rules.keeping_stacks(self.state, reach, stacks, self.s, self.lane, band)
        return self._lane

    def likely_bodies(self, predicted=None) -> tuple[list[str], np.ndarray]:
        """The obstacles' names and their capsules (K, M, 5) in each interval if they do what is most
        likely: follow the likeliest predicted path, or keep going as they are. Vehicles following the
        ego are left out."""
        shield = self.shield
        t = np.arange(shield.steps + 1) * shield.config.dt
        self.full_stacks                                 # finds the followers
        who, x0, y0, x1, y1, h0, h1, half, radius = ([] for _ in range(9))
        for o in self.state.obstacles:
            if o.id in self._behind:
                continue
            veh = predicted.get(o.id) if predicted is not None and o.kind != "static" else None
            if veh is not None and veh.modes:
                m = veh.modes[0]
                x, y = np.interp(t, m.t, m.xy[:, 0]), np.interp(t, m.t, m.xy[:, 1])
                yaw = np.interp(t, m.t, np.unwrap(m.yaw))
            else:
                v = 0.0 if o.kind == "static" else o.v
                x, y = o.x + v * t * math.cos(o.yaw), o.y + v * t * math.sin(o.yaw)
                yaw = np.full(len(t), o.yaw)
            h, r = body_cover(o.length, o.width)
            for out, value in zip((x0, y0, x1, y1, h0, h1), (x[:-1], y[:-1], x[1:], y[1:], yaw[:-1], yaw[1:])):
                out.append(value)
            who.append(o.id)
            half.append(h)
            radius.append(r)
        K, M = shield.steps, len(half)
        if not M:
            return who, np.zeros((K, 0, 5))
        x0, y0, x1, y1, h0, h1 = (np.concatenate(q) for q in (x0, y0, x1, y1, h0, h1))
        caps = swept_capsules(np.column_stack([x0, y0]), h0, np.column_stack([x1, y1]), h1,
                              np.repeat(half, K), np.repeat(radius, K))
        return who, caps.reshape(M, K, 5).transpose(1, 0, 2)

    def _moving_over(self) -> frozenset:
        """Vehicles whose sideways speed would bring them into the ego within the horizon."""
        cfg, e = self.shield.config, self.state.ego
        road = self.fr.heading_error                     # the ego's heading against the road's
        cy, sy = math.cos(e.yaw - road), math.sin(e.yaw - road)
        out = set()
        for o in self.state.obstacles:
            if o.kind == "static":
                continue
            side = -(o.x - e.x) * sy + (o.y - e.y) * cy
            towards = -math.copysign(1.0, side) * o.v * (math.sin(o.yaw) * cy - math.cos(o.yaw) * sy)
            room = abs(side) - (o.width + e.width) / 2.0 - cfg.buffer
            if towards > cfg.merge_speed and room < towards * cfg.horizon:
                out.add(o.id)
        return frozenset(out)


def _row(ro: Rollout, i: int) -> Rollout:
    return Rollout(ro.t, *(getattr(ro, n)[i:i + 1] for n in ("s", "d", "x", "y", "yaw", "v", "a")))


def _distinct(values, apart: float) -> list[float]:
    out: list[float] = []
    for v in values:
        if all(abs(v - q) >= apart for q in out):
            out.append(float(v))
    return out


__all__ = ["SafetyShield", "ShieldConfig", "Decision", "Check", "PROPOSED", "REPLACED", "FAILSAFE"]
