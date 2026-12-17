"""Destination (intent) estimation with a recursive Bayesian filter.

For every tracked vehicle the filter keeps a probability for each
destination it could be heading for (straight on, left, right, U-turn,
lane change left or right; on real maps each route through the next
junction). Every planning step (0.2 s) it does

    prior step:  b-(d) = (1 - eps) * b(d) + eps * prior(d)        (drivers may change their mind)
    update step: b(d) proportional to b-(d) * L(z | d) ** temper

where ``z`` is what was just measured about the vehicle, and ``L`` scores
how well each destination explains it:

* **Lateral offset** from the destination's reference path. Drivers stay
  near the middle of their lane, so a route whose path has moved away from
  the vehicle (inside a junction, for example) loses probability fast.
* **Heading error.** A driver following a path aims at a point a little
  ahead on it, so the expected heading error is ``-atan(offset / lookahead)``.
  For a lane change the aim point is on the target lane, which is how a
  lane change shows up before the vehicle has crossed the line.
* **Speed for the bends ahead.** A vehicle that is going to turn has to slow
  down for the turn. If it would need to brake harder than it does to make
  the turn, that turn becomes less likely.

``temper`` (< 1) stops a run of strongly correlated measurements from
making the filter over-confident, and ``eps`` lets it recover when a
driver changes plan.

``DestinationPrior`` gives ``prior(d)``. It starts from a generic share per
move type and learns from passing traffic how often vehicles on each lane
actually take each destination (Dirichlet counts, pooled towards the
per-move-type share while a lane has little data).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hpr.env.geometry import wrap_angle
from hpr.env.lane_map import (LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, LEFT, MOVE_TYPES, RIGHT, STRAIGHT,
                              U_TURN, Destination)
from hpr.screening.history import MotionHistory

from .routes import LANE_CHANGES, PathSampler

BASE_SHARE = {STRAIGHT: 1.0, LEFT: 0.45, RIGHT: 0.45, U_TURN: 0.03,
              LANE_CHANGE_LEFT: 0.06, LANE_CHANGE_RIGHT: 0.06}


# ------------------------------------------------------------- kinematics
@dataclass
class Kinematics:
    """Smoothed estimate of a vehicle's motion from its recent history."""

    t: float
    x: float
    y: float
    yaw: float
    v: float
    accel: float
    yaw_rate: float
    raw_x: float
    raw_y: float
    history: float           # seconds of history available
    samples: int


def estimate_kinematics(hist: MotionHistory, pos_window: float = 0.6, yaw_window: float = 0.25,
                        accel_window: float = 0.6) -> Kinematics:
    """Position from a straight-line fit over ``pos_window`` (less sensor noise),
    speed and heading averaged over ``yaw_window``, acceleration over
    ``accel_window``, turn rate fitted over the history."""
    last = hist.last
    arr = hist.as_array()
    t_now = last.t
    sel = arr[arr[:, 0] >= t_now - pos_window - 1e-9]
    x, y = last.x, last.y
    if len(sel) >= 3:
        tt = sel[:, 0] - t_now
        A = np.column_stack([np.ones_like(tt), tt])
        coef, *_ = np.linalg.lstsq(A, sel[:, 1:3], rcond=None)
        x, y = float(coef[0, 0]), float(coef[0, 1])
    sel_y = arr[arr[:, 0] >= t_now - yaw_window - 1e-9]
    yaw = math.atan2(float(np.mean(np.sin(sel_y[:, 3]))), float(np.mean(np.cos(sel_y[:, 3]))))
    v = float(np.mean(sel_y[:, 4]))
    sel_a = arr[arr[:, 0] >= t_now - accel_window - 1e-9]
    accel = float(np.mean(sel_a[:, 5]))
    yaw_rate = hist.yaw_rate(0.6, fit=True)
    return Kinematics(t_now, x, y, yaw, v, accel, yaw_rate, last.x, last.y, hist.duration, len(arr))


# ------------------------------------------------------------------ prior
class DestinationPrior:
    """How likely a vehicle on a lane is to take each destination, learned from passing traffic.

    ``prior(lane, destinations)`` mixes the counts seen on that lane with the
    network-wide share of each move type, which itself is learned from all
    lanes and starts at ``BASE_SHARE``.
    """

    def __init__(self, lane_strength: float = 8.0, move_strength: float = 200.0):
        self.lane_strength = lane_strength
        self.move_strength = move_strength
        self.move_counts: dict[str, float] = dict.fromkeys(MOVE_TYPES, 0.0)
        self.dest_counts: dict[str, float] = {}
        self.lane_counts: dict[str, float] = {}

    def move_share(self, move: str) -> float:
        total = sum(self.move_counts.values())
        base_total = sum(BASE_SHARE.values())
        return ((self.move_counts.get(move, 0.0) + self.move_strength * BASE_SHARE.get(move, 0.05) / base_total)
                / (total + self.move_strength))

    def prior(self, lane_id: str | None, dests: list[Destination]) -> np.ndarray:
        if not dests:
            return np.zeros(0)
        per_move: dict[str, int] = {}
        for d in dests:
            per_move[d.move] = per_move.get(d.move, 0) + 1
        base = np.array([self.move_share(d.move) / per_move[d.move] for d in dests])
        base /= base.sum()
        if lane_id is None or self.lane_counts.get(lane_id, 0.0) <= 0.0:
            return base
        counts = np.array([self.dest_counts.get(d.id, 0.0) for d in dests])
        p = counts + self.lane_strength * base
        return p / p.sum()

    def observe(self, lane_id: str | None, dest: Destination, weight: float = 1.0) -> None:
        self.move_counts[dest.move] = self.move_counts.get(dest.move, 0.0) + weight
        if lane_id is not None:
            self.dest_counts[dest.id] = self.dest_counts.get(dest.id, 0.0) + weight
            self.lane_counts[lane_id] = self.lane_counts.get(lane_id, 0.0) + weight

    def to_dict(self) -> dict:
        return {"move_counts": self.move_counts, "dest_counts": self.dest_counts,
                "lane_counts": self.lane_counts}

    def load_dict(self, d: dict) -> None:
        self.move_counts.update(d.get("move_counts", {}))
        self.dest_counts.update(d.get("dest_counts", {}))
        self.lane_counts.update(d.get("lane_counts", {}))


# ----------------------------------------------------------------- filter
@dataclass
class IntentConfig:
    switch_rate: float = 0.02       # eps: chance per step of a change of plan (mixed with the prior)
    temper: float = 0.5             # likelihood exponent for correlated measurements
    lateral_std: float = 0.7        # how far drivers stray from the middle of the lane (m)
    heading_std: float = 0.06       # heading error spread (rad) at speed
    heading_std_slow: float = 0.3   # extra spread (rad m/s) that grows at low speed
    heading_span: float = 1.5       # path direction is measured over +- this (m)
    keep_lookahead: float = 1.2     # aim point ahead (s of travel) when keeping to a path
    min_keep_lookahead: float = 6.0
    lane_change_lookahead: float = 2.2     # aim point ahead (s) during a lane change
    min_lane_change_lookahead: float = 10.0
    lane_change_slack: float = 1.0  # a lane change path may be up to a lane width + this away (m)
    turn_lat_accel: float = 6.0     # bends are taken at no more than this (generous, m/s^2)
    turn_comfort_decel: float = 3.0     # drivers slow for bends at about this (m/s^2)
    turn_brake_slack: float = 3.0   # a driver not yet braking could still brake this hard (m/s^2)
    turn_braking: float = 1.0       # decelerating harder than this counts as braking (m/s^2)
    accel_std: float = 1.0
    free_brake: float = 1.0         # braking harder than this with no reason on the route ...
    free_brake_std: float = 2.5     # ... counts weakly against the route
    check_ahead: float = 35.0       # look this far ahead for bends (m)
    max_loglik: float = 12.5        # cap per term, so one wild measurement cannot zero a route
    floor: float = 1e-3             # no candidate destination drops below this probability


@dataclass
class Hypothesis:
    """One destination a tracked vehicle may be heading for."""

    dest: Destination
    path: PathSampler
    s: float = 0.0           # arc length of the vehicle on the reference path
    e: float = 0.0           # its lateral offset (m, + = left)
    prob: float = 0.0
    loglik: float = 0.0      # last measurement's log-likelihood (for explanations)
    terms: dict = field(default_factory=dict)

    @property
    def lane_change(self) -> bool:
        return self.dest.move in LANE_CHANGES


def project(h: Hypothesis, x: float, y: float, v: float, dt: float, fresh: bool,
            window: float | None = None) -> None:
    """Update the vehicle's place on ``h``'s path (windowed, so routes that loop back are safe)."""
    path = h.path.path
    if fresh:
        hi = window if window is not None else path.length
        s, e = path.project_window(x, y, 0.0, hi)
    else:
        s, e = path.project_window(x, y, h.s - 5.0, h.s + max(v, 2.0) * dt * 2.0 + 8.0)
    h.s, h.e = s, e


def log_likelihood(h: Hypothesis, kin: Kinematics, cfg: IntentConfig, leader_ahead: bool = False) -> float:
    """How well destination ``h`` explains the latest measurement (log, capped per term)."""
    cap = cfg.max_loglik
    v = max(kin.v, 0.0)
    terms = {}
    # lateral offset
    if h.lane_change:
        over = abs(h.e) - (3.5 + cfg.lane_change_slack)
        terms["lateral"] = -0.5 * min(cap * 2, (max(0.0, over) / cfg.lateral_std) ** 2)
    else:
        terms["lateral"] = -0.5 * min(cap * 2, (h.e / cfg.lateral_std) ** 2)
    # heading error against the aim point ahead on the path
    if h.lane_change:
        look = max(cfg.min_lane_change_lookahead, cfg.lane_change_lookahead * v)
    else:
        look = max(cfg.min_keep_lookahead, cfg.keep_lookahead * v)
    # path direction as the chord over a few metres: polyline corners (junction lanes
    # often have them) would make the tangent jump with tiny position errors
    p0, p1 = h.path.xy(np.array([h.s - cfg.heading_span, h.s + cfg.heading_span]))
    path_heading = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    q0, q1 = h.path.xy(np.array([h.s - 2.0 * cfg.heading_span, h.s]))
    q2, q3 = h.path.xy(np.array([h.s, h.s + 2.0 * cfg.heading_span]))
    bend = abs(wrap_angle(math.atan2(q3[1] - q2[1], q3[0] - q2[0]) - math.atan2(q1[1] - q0[1], q1[0] - q0[0])))
    expected = -math.atan2(h.e, look)
    err = wrap_angle(kin.yaw - path_heading - expected)
    std = cfg.heading_std + cfg.heading_std_slow / max(v, 1.0) + 0.5 * bend
    terms["heading"] = -0.5 * min(cap * 2, (err / std) ** 2)
    # speed for the bends ahead: a driver who is too fast to take this route's bends,
    # even braking comfortably from now on, and is not braking hard, is not taking it
    terms["speed"] = 0.0
    if v > 1.0 and not h.lane_change:
        grid, v_safe = h.path.curve_speed(cfg.turn_lat_accel, cfg.turn_comfort_decel)
        step = grid[1] - grid[0] if len(grid) > 1 else 1.0
        i0 = min(len(v_safe) - 1, int(round(h.s / step)))
        if v > v_safe[i0] + 0.5:
            _, v_k = h.path.bend_speed(cfg.turn_lat_accel)
            i1 = min(len(v_k), i0 + int(cfg.check_ahead / step) + 1)
            ds = np.maximum((np.arange(i0, i1) - i0) * step, 1.0)
            vk = v_k[i0:i1]
            need = np.where(np.isfinite(vk), (v * v - np.minimum(vk, v) ** 2) / (2.0 * ds), 0.0)
            a_req = float(np.max(need)) if len(need) else 0.0
            # a driver who is braking may be slowing for this bend, however late;
            # one who is not, yet would need hard braking to make it, is not turning here
            short = a_req - cfg.turn_brake_slack if kin.accel > -cfg.turn_braking else 0.0
            if short > 0.0:
                terms["speed"] = -0.5 * min(cap * 2, (short / cfg.accel_std) ** 2)
        elif kin.accel < -cfg.free_brake and not leader_ahead and not h.lane_change:
            # braking with nothing ahead and no bend on this route: weak evidence against it
            terms["speed"] = -0.5 * min(cap, ((kin.accel + cfg.free_brake) / cfg.free_brake_std) ** 2)
    h.terms = terms
    return max(-cap, sum(terms.values()))


def bayes_update(hyps: list[Hypothesis], prior: np.ndarray, kin: Kinematics, cfg: IntentConfig,
                 switch_rate: float | None = None, extra: np.ndarray | None = None,
                 leader_ahead: bool = False) -> None:
    """One prior + update step over ``hyps`` (probabilities updated in place).

    ``extra`` adds a log-likelihood per hypothesis from another model (the neural one)."""
    if not hyps:
        return
    eps = cfg.switch_rate if switch_rate is None else switch_rate
    b = np.array([h.prob for h in hyps])
    b = b / b.sum() if b.sum() > 0 else prior.copy()
    b = (1.0 - eps) * b + eps * prior
    ll = np.array([log_likelihood(h, kin, cfg, leader_ahead) for h in hyps])
    if extra is not None:
        ll = ll + np.asarray(extra, dtype=float)
    for h, l in zip(hyps, ll):
        h.loglik = float(l)
    logp = np.log(np.maximum(b, 1e-300)) + cfg.temper * ll
    logp -= logp.max()
    p = np.exp(logp)
    p /= p.sum()
    if cfg.floor > 0 and len(p) > 1:
        # keep every candidate alive, so a surprise is seen as a change of intent
        p = np.maximum(p, cfg.floor)
        p /= p.sum()
    for h, q in zip(hyps, p):
        h.prob = float(q)


__all__ = ["BASE_SHARE", "Kinematics", "estimate_kinematics", "DestinationPrior", "IntentConfig",
           "Hypothesis", "project", "log_likelihood", "bayes_update"]
