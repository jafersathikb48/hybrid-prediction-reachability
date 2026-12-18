"""Candidate paths: where the ego may steer over the next few seconds.

Each candidate is a smooth move, in route coordinates, from the ego's
current offset and heading to a target offset: the centre of the route
lane, of a lane beside it (a lane change), a little to one side of the
current lane (a nudge, to give a parked car or a two-wheeler room) or,
to pass a blocked lane, the oncoming lane. The move is a quintic
polynomial in the distance along the route, as in the Frenet-frame planner
of Werling et al. (2010): it starts at the ego's offset, heading and
curvature and settles on the target with zero slope and curvature, so the
path is smooth wherever the ego is. Past the move, the path follows the
target lane.

Each path is sampled every ``step`` metres and comes with what the speed
planner needs: arc length, heading, curvature, the speed limit along it
(curves, the lane's limit, the goal) and the stations the ego must not
enter (off the drivable corridor, or bends tighter than the ego can steer).
The route's end is a hard stop: the limit falls to zero there, so an ego
that arrives in the wrong lane waits at the end instead of rolling on. A
lane beside the route that runs out (at a junction, where the road narrows,
or at the route's end) does the same, early enough that the move back to
the route lane still fits after the stop: an ego that cannot find a gap to
return slows down in it, which lets the traffic beside it pass and opens
one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .reference import Frenet, RouteReference

# kinds of path
KEEP = "keep lane"
NUDGE_LEFT = "nudge left"
NUDGE_RIGHT = "nudge right"
CHANGE_LEFT = "lane change left"
CHANGE_RIGHT = "lane change right"
ONCOMING = "pass on the oncoming lane"


@dataclass
class PathConfig:
    step: float = 0.5                  # station spacing along the route (m)
    change_time: float = 3.0           # s over which a lane change or a return to the lane centre happens
    quick_change_time: float = 1.6     # s for a quick (evasive) lane change
    min_length: float = 10.0           # shortest manoeuvre (m), used at low speed
    max_length: float = 60.0
    plan_speed_share: float = 0.6      # a normal manoeuvre is sized for at least this share of the lane's
                                       # speed, so it does not get sharper (and slower) when the ego is slow
    nudge: float = 0.75                # sideways shift of a nudge (m)
    nudges: bool = True
    quick_changes: bool = True
    lat_accel: float = 2.5             # comfortable sideways acceleration in bends (m/s^2)
    max_curvature: float = 0.23        # 1/m; the ego can do about 0.26 at full lock
    corridor_slack: float = 0.3        # the body may reach this far past the corridor edge (m)
    junction_slack: float = 1.0        # ... and this far inside a junction, which is open paved area
    recover_length: float = 6.0        # shortest move back to the lane centre when the ego is off line (m)
    change_room_time: float = 8.0      # s of driving a lane away from the route lane must last, at least ...
    change_room: float = 40.0          # ... plus this (m), beyond the change itself, before it is offered
    oncoming_slack: float = 0.2
    cruise_speed: float = 16.7         # never plan faster than this (m/s)
    speed_limit_factor: float = 1.0    # share of each lane's speed limit used as the cruise speed
    goal_decel: float = 1.5            # comfortable braking towards the end of the route, or of a lane
                                       # beside it that runs out (m/s^2) ...
    end_margin: float = 1.0            # ... to stop with the body this far short of the end (m)
    rest_clearance: float = 1.0        # m kept between the ego body and a junction when stopping
    decel: float = 2.0                 # comfortable braking used to slow down before bends (m/s^2)
    junction_speed: float = 7.0        # m/s through junctions that other traffic crosses (about 25 km/h) ...
    junction_decel: float = 1.5        # ... reached with this gentle braking, so a car that turns up late
                                       # can still be stopped for before the junction


@dataclass
class CandidatePath:
    """One candidate path from the ego's current pose."""

    kind: str
    lane: int                     # target lane: 0 route lane, +1 first lane to the left, -1 to the right
    target: float                 # target offset at the end of the move (m)
    length: float                 # length of the move (m)
    s: np.ndarray                 # (n,) route stations
    d: np.ndarray                 # (n,) offsets from the route
    xy: np.ndarray                # (n, 2)
    yaw: np.ndarray               # (n,)
    sigma: np.ndarray             # (n,) distance from the ego along the path
    kappa: np.ndarray             # (n,) curvature (1/m, + = left)
    v_max: np.ndarray             # (n,) speed limit along the path: lane, bends, goal (m/s)
    v_lane: np.ndarray            # (n,) the lane's own limit (no bends), what "share of the limit" refers to
    blocked: np.ndarray           # (n,) True where the ego must not be
    no_rest: np.ndarray           # (n,) True where the ego should not come to rest: its body would be in a
                                  # junction or on the oncoming lane, or nearer a junction than ``rest_clearance``
    reasons: dict = field(default_factory=dict)   # why stations are blocked (for logs)
    room: float = math.inf        # distance until the target lane ends (it must be left before then)
    no_rest_strict: np.ndarray | None = None      # (n,) the same without the clearance: the body really
                                                  # is in the way there (what fail-safe stops must avoid)
    rest_line: float | None = None                # exact distance where the first no-rest stretch begins
    rest_line_strict: float | None = None         # (0 if the ego is in one, inf if there is none)
    end_stop: float = math.inf                    # distance to where the speed limit comes down to zero:
                                                  # the end of the route, or of the side lane the path keeps to

    def __post_init__(self):
        if self.no_rest_strict is None:
            self.no_rest_strict = self.no_rest
        for name, zone in (("rest_line", self.no_rest), ("rest_line_strict", self.no_rest_strict)):
            if getattr(self, name) is None:
                k = int(np.argmax(zone)) if zone.any() else -1
                setattr(self, name, math.inf if k < 0 else float(self.sigma[max(k - 1, 0)]) if k else 0.0)

    def rests_in(self, sigma, strict: bool = False) -> np.ndarray:
        """True for each rest place ``sigma`` where the ego must not stand (see ``no_rest``)."""
        zone = self.no_rest_strict if strict else self.no_rest
        line = self.rest_line_strict if strict else self.rest_line
        sg = np.asarray(sigma, dtype=float)
        if not zone.any():
            return np.zeros(sg.shape, dtype=bool)
        k = int(np.argmax(zone))
        inside = zone[self.station(sg)]
        return np.where(sg < line, False, np.where(sg < self.sigma[k], True, inside))

    def station(self, sigma) -> np.ndarray:
        """Index of the station nearest to each distance ``sigma``."""
        sg = np.asarray(sigma, dtype=float)
        i = np.clip(np.searchsorted(self.sigma, sg), 1, len(self.sigma) - 1)
        return np.where(sg - self.sigma[i - 1] < self.sigma[i] - sg, i - 1, i)

    def exit_distance(self, strict: bool = False) -> np.ndarray:
        """(n,) distance from each station to the end of the no-rest stretch it is in (0 outside)."""
        key = "_exit_strict" if strict else "_exit"
        hit = getattr(self, key, None)
        if hit is None:
            zone = self.no_rest_strict if strict else self.no_rest
            hit = np.zeros(len(self.sigma))
            nxt = self.sigma[-1] + 50.0          # past the end: assume the stretch goes on
            for i in range(len(self.sigma) - 1, -1, -1):
                if not zone[i]:
                    nxt = self.sigma[i]
                else:
                    hit[i] = nxt - self.sigma[i]
            setattr(self, key, hit)
        return hit

    @property
    def first_blocked(self) -> float:
        """Distance to the first station the ego must not enter (``inf`` if none)."""
        hit = np.nonzero(self.blocked)[0]
        return float(self.sigma[hit[0]]) if len(hit) else math.inf

    def at(self, sigma) -> tuple[np.ndarray, np.ndarray]:
        """Points (n, 2) and headings (n,) at distances ``sigma`` along the path."""
        sg = np.clip(np.asarray(sigma, dtype=float), 0.0, self.sigma[-1])
        x = np.interp(sg, self.sigma, self.xy[:, 0])
        y = np.interp(sg, self.sigma, self.xy[:, 1])
        h = np.interp(sg, self.sigma, np.unwrap(self.yaw))
        return np.column_stack([x, y]), h


def quintic(d0: float, d1: float, d2: float, target: float, length: float) -> np.ndarray:
    """Coefficients ``c0..c5`` of ``d(u)`` on ``[0, length]``: starts at offset ``d0``, slope
    ``d1`` and second derivative ``d2``; ends at ``target`` with zero slope and curvature."""
    L = max(length, 1e-3)
    c0, c1, c2 = d0, d1, d2 / 2.0
    A = np.array([[L**3, L**4, L**5],
                  [3 * L**2, 4 * L**3, 5 * L**4],
                  [6 * L, 12 * L**2, 20 * L**3]])
    b = np.array([target - (c0 + c1 * L + c2 * L * L), -(c1 + 2 * c2 * L), -2 * c2])
    c3, c4, c5 = np.linalg.solve(A, b)
    return np.array([c0, c1, c2, c3, c4, c5])


def _poly(c: np.ndarray, u: np.ndarray) -> np.ndarray:
    return c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * (c[4] + u * c[5]))))


def lane_offsets(ref: RouteReference, idx: np.ndarray, lane: int) -> np.ndarray:
    """Centre offset of lane ``lane`` (0 route lane, +k left, -k right) at stations ``idx``; NaN where missing."""
    if lane == 0:
        return np.zeros(len(idx))
    out = np.full(len(idx), np.nan)
    src = ref.left_offsets if lane > 0 else ref.right_offsets
    k = abs(lane) - 1
    for j, i in enumerate(idx):
        offs = src[i]
        if len(offs) > k:
            out[j] = offs[k]
    return out


def _stop_cap(rem: np.ndarray, decel: float) -> np.ndarray:
    """Speed limit that brings the ego to rest ``rem`` metres ahead with gentle braking."""
    return np.sqrt(2.0 * decel * np.maximum(np.asarray(rem, dtype=float), 0.0))


def lane_room(ref: RouteReference, s0: float, lane: int, horizon: float = 400.0) -> float:
    """Distance from ``s0`` until lane ``lane`` (relative to the route lane) stops running beside
    the route: at a junction, or where the road narrows. ``inf`` for the route lane itself."""
    if lane == 0:
        return math.inf
    i0 = int(ref.index(s0))
    i1 = int(ref.index(s0 + horizon))
    offs = lane_offsets(ref, np.arange(i0, i1 + 1), lane)
    miss = np.isnan(offs)
    if not miss.any():
        return math.inf if i1 >= len(ref.s) - 1 else horizon
    return max(0.0, float(ref.s[i0 + int(np.argmax(miss))]) - s0)


def current_lane(ref: RouteReference, s: float, d: float) -> int:
    """The lane (relative to the route lane) whose centre is closest to offset ``d``."""
    i = int(ref.index(s))
    best, lane = abs(d), 0
    for k, off in enumerate(ref.left_offsets[i]):
        if abs(d - off) < best:
            best, lane = abs(d - off), k + 1
    for k, off in enumerate(ref.right_offsets[i]):
        if abs(d - off) < best:
            best, lane = abs(d - off), -(k + 1)
    return lane


class PathGenerator:
    """Builds the candidate paths for one planning step."""

    def __init__(self, ref: RouteReference, config: PathConfig | None = None, ego_width: float = 1.8,
                 ego_length: float = 4.5):
        self.ref = ref
        self.config = config or PathConfig()
        self.ego_width = ego_width
        self.length = ego_length

    def length_needed(self, v: float, horizon: float = 4.0, max_accel: float = 3.0) -> float:
        """Path length that covers the furthest the ego can go in the horizon, and the
        6 s of route that screening looks along."""
        cap = self.config.cruise_speed
        t_acc = max(0.0, (cap - v) / max_accel)
        tt = min(horizon, t_acc)
        reach = v * tt + 0.5 * max_accel * tt * tt + max(v, min(cap, v + max_accel * tt)) * (horizon - tt)
        return max(reach + 12.0, 6.0 * v + 15.0, 30.0)

    def generate(self, fr: Frenet, v: float, d2: float = 0.0, allow_oncoming: bool = False,
                 extra_targets: tuple = ()) -> list[CandidatePath]:
        """Candidate paths from the ego at route coordinates ``fr`` and speed ``v``.

        ``d2`` is the second derivative of the offset carried over from the last plan
        (keeps the path smooth between replans). ``allow_oncoming`` adds a path into
        the oncoming lane (only when the planner has found the ego's lane blocked).
        """
        cfg = self.config
        ref = self.ref
        d1 = math.tan(max(-1.2, min(1.2, fr.heading_error)))
        lane_now = current_lane(ref, fr.s, fr.d)
        i0 = int(ref.index(fr.s))
        v_lane = min(cfg.cruise_speed, ref.speed_limit[i0] * cfg.speed_limit_factor)
        v_plan = max(v, cfg.plan_speed_share * v_lane)
        normal = min(cfg.max_length, max(cfg.min_length, v_plan * cfg.change_time))
        quick = min(cfg.max_length, max(cfg.min_length * 0.8, v * cfg.quick_change_time))
        specs: list[tuple[str, int, float, float]] = []      # kind, lane, extra offset, length
        specs.append((KEEP, lane_now, 0.0, normal))
        if lane_now != 0:
            specs.append((KEEP, 0, 0.0, normal))              # back towards the route lane
            if lane_room(ref, fr.s, lane_now) < 2.0 * normal + v * cfg.change_room_time:
                specs.append((KEEP, 0, 0.0, quick))           # ... and quickly, as its lane runs out
        # off line (after a stop mid-turn, or pushed aside): quicker ways back as well
        off_line = abs(fr.d - float(lane_offsets(ref, np.array([i0]), lane_now)[0]))
        if abs(fr.heading_error) > 0.08 or off_line > 0.3:
            for short in (max(cfg.recover_length, 0.5 * normal), cfg.recover_length):
                if short < normal - 1.0 and all(abs(short - x[3]) > 1.0 for x in specs if x[0] == KEEP):
                    specs.append((KEEP, lane_now, 0.0, short))
        for nb in (lane_now + 1, lane_now - 1):
            if nb == 0 and lane_now != 0:
                continue                                      # already added
            if not np.isnan(lane_offsets(ref, np.array([i0]), nb)[0]):
                away = abs(nb) > abs(lane_now) or nb * lane_now < 0
                if away and lane_room(ref, fr.s, nb) < normal + v * cfg.change_room_time + cfg.change_room:
                    continue                                  # no room to change there and back in time
                kind = CHANGE_LEFT if nb > lane_now else CHANGE_RIGHT
                specs.append((kind, nb, 0.0, normal))
                if cfg.quick_changes:
                    specs.append((kind, nb, 0.0, quick))
        # nudges are for passing within a lane; through a junction the ego keeps to its lane line
        ahead = ref.index(np.array([fr.s, fr.s + normal + self.length]))
        junction_near = bool(ref.in_junction[ahead[0]:ahead[1] + 1].any())
        if cfg.nudges and not junction_near:
            specs.append((NUDGE_LEFT, lane_now, cfg.nudge, normal))
            specs.append((NUDGE_RIGHT, lane_now, -cfg.nudge, normal))
        paths = [self._build(fr, v, d1, d2, kind, lane, extra, length)
                 for kind, lane, extra, length in specs]
        if allow_oncoming and not np.isnan(ref.oncoming[i0]):
            paths.append(self._build(fr, v, d1, d2, ONCOMING, 0, 0.0, normal, oncoming=True))
        for kind, lane, extra, length in extra_targets:
            paths.append(self._build(fr, v, d1, d2, kind, lane, extra, length))
        return [p for p in paths if p is not None]

    # ------------------------------------------------------------ one path
    def _build(self, fr: Frenet, v: float, d1: float, d2: float, kind: str, lane: int, extra: float,
               length: float, oncoming: bool = False) -> CandidatePath | None:
        cfg = self.config
        ref = self.ref
        need = self.length_needed(v)
        s_end = min(ref.s[-1], fr.s + need * 1.15 + length * 0.1)
        s = np.arange(fr.s, s_end, cfg.step)
        if len(s) < 4:
            return None
        idx = ref.index(s)
        if oncoming:
            tgt = ref.oncoming[idx].copy()
        else:
            tgt = lane_offsets(ref, idx, lane)
        tgt = tgt + extra
        # where the target lane is missing, hold its last known offset (the corridor check blocks it)
        valid = ~np.isnan(tgt)
        if not valid.any():
            return None
        first = int(np.argmax(valid))
        tgt[:first] = tgt[first]
        for j in range(first + 1, len(tgt)):
            if not valid[j]:
                tgt[j] = tgt[j - 1]
        u = s - fr.s
        j_end = min(len(s) - 1, int(round(length / cfg.step)))
        c = quintic(fr.d, d1, d2, float(tgt[j_end]), length)
        d = tgt.copy()
        move = u < length
        d[move] = _poly(c, u[move])
        # follow lane-offset changes after the move, and blend so the move joins smoothly
        if j_end + 1 < len(d):
            d[j_end + 1:] = tgt[j_end + 1:]
        xy, h = ref.pose(s, d)
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        sigma = np.concatenate([[0.0], np.cumsum(seg)])
        dx = np.gradient(xy[:, 0])
        dy = np.gradient(xy[:, 1])
        yaw = np.arctan2(dy, dx)
        yaw_u = np.unwrap(yaw)
        kappa = np.gradient(yaw_u) / np.maximum(np.gradient(sigma), 1e-6)
        kappa = np.convolve(np.pad(kappa, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
        blocked = np.zeros(len(s), dtype=bool)
        reasons = {}
        tight = np.abs(kappa) > cfg.max_curvature
        tight[sigma < 1.0] = False
        if tight.any():
            blocked |= tight
            reasons["too tight to steer"] = float(sigma[np.argmax(tight)])
        lo, hi = ref.corridor(s, allow_oncoming=oncoming)
        half = self.ego_width / 2.0
        slack = cfg.oncoming_slack if oncoming else cfg.corridor_slack
        slack = np.where(ref.in_junction[idx], max(slack, cfg.junction_slack), slack)
        over = np.maximum(lo - slack - (d - half), (d + half) - (hi + slack))   # > 0: past the corridor edge
        # an ego already past the edge may stay as far out while it comes back, never further
        off = over > max(float(over[0]), 0.0) + 0.05
        if kind == KEEP and lane == 0:
            off &= np.abs(d) > 0.5        # the route lane's centre is always drivable
        off[sigma < 2.0] = False          # where the ego already is
        if off.any():
            blocked |= off
            reasons["off the road"] = float(sigma[np.argmax(off)])
        v_lane, v_max = self._speed_limits(s, sigma, kappa)
        no_rest = self._no_rest(s, d, lo if oncoming else None)
        strict = self._no_rest(s, d, lo if oncoming else None, clearance=0.0)
        room = math.inf if oncoming else lane_room(ref, fr.s, lane)
        s_stop = ref.goal_s - 0.5 * self.length - cfg.end_margin
        if lane != 0 and math.isfinite(room):
            # a lane off the route that runs out: stop in it, if it comes to that, where the move
            # back to the route lane still fits before its end (the lane's own limit stays, so waiting
            # there costs what any stop does, and the way back wins as soon as it is safe)
            v_road = min(cfg.cruise_speed, float(ref.speed_limit[idx[0]]) * cfg.speed_limit_factor)
            back = min(cfg.max_length, max(cfg.min_length, cfg.plan_speed_share * v_road * cfg.change_time)) \
                + 0.5 * self.length + cfg.end_margin
            s_stop = min(s_stop, fr.s + room - back)
            v_max = np.minimum(v_max, _stop_cap(s_stop - s, cfg.goal_decel))
        end_stop = float(np.interp(s_stop, s, sigma)) if s_stop <= s[-1] else math.inf
        return CandidatePath(kind, lane, float(tgt[j_end]), float(length), s, d, xy, yaw, sigma, kappa,
                             v_max, v_lane, blocked, no_rest, reasons, room, strict,
                             self._rest_line(s, sigma, no_rest, cfg.rest_clearance),
                             self._rest_line(s, sigma, strict, 0.0), end_stop)

    def _rest_line(self, s: np.ndarray, sigma: np.ndarray, zone: np.ndarray, clearance: float) -> float:
        """Distance along the path where the first no-rest stretch begins, between stations: half a
        metre matters when stopping at a junction, replan after replan."""
        if not zone.any():
            return math.inf
        k = int(np.argmax(zone))
        if k == 0:
            return 0.0
        reach = 0.5 * self.length + clearance
        js = self.ref.s[self.ref.in_junction]
        j = int(np.searchsorted(js, s[k - 1] + reach, side="right"))
        if j < len(js) and s[k - 1] <= js[j] - reach <= s[k]:
            return float(np.interp(js[j] - reach, s, sigma))
        return float(sigma[k - 1])              # the oncoming lane: to the station

    def _no_rest(self, s: np.ndarray, d: np.ndarray, oncoming_edge: np.ndarray | None,
                 clearance: float | None = None) -> np.ndarray:
        """Stations where the ego body would overlap a junction (or the oncoming lane), or come nearer
        a junction than ``clearance`` (default ``rest_clearance``): a car stopped there blocks crossing
        traffic, so no plan may end at rest there."""
        ref = self.ref
        reach = 0.5 * self.length + (self.config.rest_clearance if clearance is None else clearance)
        junction = ref.in_junction
        if junction.any():
            # junction stations, grown by the body's half length on both sides
            js = ref.s[junction]
            lo = np.searchsorted(js, s - reach, side="left")
            hi = np.searchsorted(js, s + reach, side="right")
            out = hi > lo
        else:
            out = np.zeros(len(s), dtype=bool)
        if oncoming_edge is not None:
            normal_lo, normal_hi = ref.corridor(s)
            half = self.ego_width / 2.0
            out |= (d - half < normal_lo - 0.1) | (d + half > normal_hi + 0.1)
        return out

    def _speed_limits(self, s: np.ndarray, sigma: np.ndarray, kappa: np.ndarray) -> np.ndarray:
        cfg = self.config
        ref = self.ref
        idx = ref.index(s)
        lane = np.minimum(cfg.cruise_speed, ref.speed_limit[idx] * cfg.speed_limit_factor)
        # stop at the end of the route, the body a little short of it (the goal is reached before)
        lane = np.minimum(lane, _stop_cap(ref.goal_s - 0.5 * self.length - cfg.end_margin - s, cfg.goal_decel))
        v = np.minimum(lane, np.sqrt(cfg.lat_accel / np.maximum(np.abs(kappa), 1e-4)))
        # junctions other traffic crosses: approach and cross at a moderate speed
        if ref.crossing.any():
            cross_s = ref.s[ref.crossing]
            j = np.searchsorted(cross_s, s - 1e-6)
            nxt = np.where(j < len(cross_s), cross_s[np.minimum(j, len(cross_s) - 1)], np.inf)
            inside = ref.crossing[idx]
            gap = np.maximum(nxt - s - (0.5 * self.length + cfg.rest_clearance), 0.0)
            cap = np.where(inside, cfg.junction_speed,
                           np.sqrt(cfg.junction_speed ** 2 + 2.0 * cfg.junction_decel * gap))
            v = np.minimum(v, cap)
        # slow down for what comes next with comfortable braking (backward pass)
        ds = np.diff(sigma)
        for j in range(len(v) - 2, -1, -1):
            v[j] = min(v[j], math.sqrt(v[j + 1] ** 2 + 2.0 * cfg.decel * ds[j]))
        return lane, v


__all__ = ["PathConfig", "PathGenerator", "CandidatePath", "quintic", "lane_offsets", "lane_room", "current_lane",
           "KEEP", "NUDGE_LEFT", "NUDGE_RIGHT", "CHANGE_LEFT", "CHANGE_RIGHT", "ONCOMING"]
