"""Trajectory roll-outs: where a vehicle will be if it heads for a given destination.

The statistical model follows the destination's reference path, the same
way a driver does:

* **Along the path** the speed starts at the measured speed, the measured
  acceleration fades out over ``accel_fade`` seconds, and the vehicle slows
  down ahead of bends so that it takes them at ``lat_accel`` or less.
* **Across the path** the lateral offset fades to zero (lane keeping, turns),
  or, for a lane change, moves across to the target lane with a smooth
  S-shaped profile over the rest of the manoeuvre.

All roll-outs use the same time grid (``horizon`` seconds every ``dt``),
which is also the grid of the safety margins. Any other trajectory model
(for example the neural one) only has to return points on this grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .routes import PathSampler


@dataclass(frozen=True)
class RolloutConfig:
    horizon: float = 4.0          # s
    dt: float = 0.2               # s, same as the planning period
    accel_fade: float = 1.0       # measured acceleration decays with this time constant (s)
    lateral_tau: float = 1.0      # lateral offset decays with this time constant (s)
    lane_change_time: float = 3.0     # typical duration of a full lane change (s)
    max_slip: float = 0.35        # rad: sideways motion is at most this steep against forward motion
    lane_width: float = 3.5
    lat_accel: float = 3.0        # bends are taken at no more than this lateral acceleration
    comfort_decel: float = 3.0    # braking used to slow for bends (m/s^2)
    max_accel: float = 3.0
    max_decel: float = 8.0
    max_speed: float = 25.0
    # following a vehicle ahead on the same path (Intelligent Driver Model)
    follow_accel: float = 2.0     # m/s^2
    follow_decel: float = 3.0     # comfortable braking (m/s^2)
    follow_headway: float = 1.2   # s
    follow_gap: float = 2.0       # standstill gap (m)
    leader_range: float = 60.0    # look this far ahead for a leader (m)
    pull_away_accel: float = 0.3  # speeding up harder than this, below the speed limit, carries on

    @property
    def steps(self) -> int:
        return int(round(self.horizon / self.dt))

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.steps + 1) * self.dt


@dataclass(frozen=True)
class Leader:
    """The vehicle ahead on a predicted path: where it is on that path and how it moves."""

    s: float              # arc length of its centre on the follower's path
    v: float
    accel: float
    half_lengths: float   # half the follower's length plus half the leader's


@dataclass
class Rollout:
    """One predicted trajectory on the common time grid (``K + 1`` points, the first is now)."""

    t: np.ndarray        # (K+1,)
    xy: np.ndarray       # (K+1, 2)
    yaw: np.ndarray      # (K+1,)
    v: np.ndarray        # (K+1,)
    s: np.ndarray        # (K+1,) arc length on the reference path
    e: np.ndarray        # (K+1,) lateral offset from the reference path (+ = left)


def speed_profile(path: PathSampler, s0: float, v0: float, a0: float, cfg: RolloutConfig,
                  accel_scale: float = 1.0, leader: Leader | None = None,
                  v_desired: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Arc length and speed on the time grid for a vehicle that keeps its
    current acceleration for a moment, then cruises, slowing for bends and,
    with a ``leader``, keeping a safe gap to it (Intelligent Driver Model).
    The leader keeps its own acceleration for a moment, then its speed.

    A vehicle that is speeding up below ``v_desired`` (the road's speed limit)
    keeps speeding up, more gently as it gets close to that speed, the way
    drivers pull away from a stop."""
    K, dt = cfg.steps, cfg.dt
    s = [0.0] * (K + 1)          # plain floats: this loop runs for every destination of every vehicle
    v = [0.0] * (K + 1)
    s[0], v[0] = float(s0), max(0.0, float(v0))
    a0 = max(-cfg.max_decel, min(cfg.max_accel, float(a0) * accel_scale))
    grid, v_lim = path.curve_speed_list(cfg.lat_accel, cfg.comfort_decel)
    step = grid[1] - grid[0] if len(grid) > 1 else 1.0
    n = len(v_lim) - 1
    fade = math.exp(-dt / cfg.accel_fade) if cfg.accel_fade > 0 else 0.0
    a = a0
    pull_away = v_desired is not None and a0 > cfg.pull_away_accel and v0 < v_desired - 0.5
    if pull_away:
        gain = a0 / max(0.2, 1.0 - (v0 / v_desired) ** 4)
    max_accel, max_decel, max_speed = cfg.max_accel, cfg.max_decel, cfg.max_speed
    if leader is not None:
        sl, vl, al = float(leader.s), max(0.0, float(leader.v)), float(leader.accel)
        half = leader.half_lengths
        root = 2.0 * math.sqrt(cfg.follow_accel * cfg.follow_decel)
        gap0, headway, f_accel = cfg.follow_gap, cfg.follow_headway, cfg.follow_accel
    for k in range(K):
        vk, sk = v[k], s[k]
        acc = a
        if pull_away:
            acc = min(max_accel, gain * max(0.0, 1.0 - (vk / v_desired) ** 4))
        if leader is not None:
            gap = sl - sk - half
            s_star = gap0 + max(0.0, vk * headway + vk * (vk - vl) / root)
            idm = f_accel * (1.0 - (s_star / max(gap, 0.1)) ** 2)
            if idm < acc:
                acc = max(-max_decel, idm)
            vl_new = max(0.0, vl + al * dt)
            sl += 0.5 * (vl + vl_new) * dt
            vl = vl_new
            al *= fade
        v_new = min(max_speed, max(0.0, vk + acc * dt))
        # bends ahead: do not go faster than the speed we can still slow down from
        lim = v_lim[min(n, int(round((sk + 0.5 * (vk + v_new) * dt) / step)))]
        if v_new > lim:
            v_new = max(lim, vk - max_decel * dt, 0.0)
        s[k + 1] = sk + 0.5 * (vk + v_new) * dt
        v[k + 1] = v_new
        a *= fade
    return np.array(s), np.array(v)


def lateral_profile(e0: float, cfg: RolloutConfig, lane_change: bool) -> np.ndarray:
    """Lateral offset from the reference path on the time grid."""
    t = cfg.times
    if not lane_change:
        return e0 * np.exp(-t / cfg.lateral_tau)
    # lane change: the reference path is the target lane; what is left of the
    # move takes a share of the full duration, along a smoothstep
    share = min(1.0, abs(e0) / cfg.lane_width)
    remaining = max(0.6, share * cfg.lane_change_time)
    u = np.clip(t / remaining, 0.0, 1.0)
    w = u * u * (3.0 - 2.0 * u)
    return e0 * (1.0 - w)


def slip_limited(e: np.ndarray, s: np.ndarray, max_slip: float) -> np.ndarray:
    """Lateral profile ``e`` with each step across the lane at most ``max_slip`` steep against the
    step along it (``s``): a vehicle cannot slide sideways, so a slow one moves across slowly."""
    if max_slip <= 0 or len(e) < 2:
        return e
    room = np.diff(s) * math.tan(max_slip)
    if not np.any(np.abs(np.diff(e)) > room):
        return e
    out = np.empty_like(e)
    out[0] = e[0]
    for k in range(len(room)):
        out[k + 1] = out[k] + max(-room[k], min(room[k], e[k + 1] - out[k]))
    return out


def rollout(path: PathSampler, s0: float, e0: float, v0: float, a0: float, cfg: RolloutConfig,
            lane_change: bool = False, accel_scale: float = 1.0, leader: Leader | None = None,
            v_desired: float | None = None) -> Rollout:
    """Predicted trajectory along ``path`` from arc length ``s0`` and lateral offset ``e0``."""
    s, v = speed_profile(path, s0, v0, a0, cfg, accel_scale, leader, v_desired)
    e = lateral_profile(e0, cfg, lane_change)
    moved = slip_limited(e, s, cfg.max_slip)
    if lane_change:
        e = moved           # a lane change needs forward motion: a stopped vehicle stays where it is
    # A small offset from the centre line is mostly sensor noise and lane-keeping wobble, so the
    # predicted position still eases back to the centre. The body, though, only turns as far as
    # the vehicle can really move sideways, so a stopped one keeps facing along its lane.
    xy, h = path.pose(s, e)
    de = np.gradient(moved, cfg.dt) if len(e) > 1 else np.zeros_like(e)
    yaw = h + np.arctan2(de, np.maximum(v, 0.5))
    return Rollout(cfg.times.copy(), xy, yaw, v, s, e)


def constant_velocity(x: float, y: float, yaw: float, v: float, cfg: RolloutConfig) -> np.ndarray:
    """Straight-line, constant-speed baseline: (K+1, 2) points."""
    t = cfg.times
    return np.column_stack([x + v * math.cos(yaw) * t, y + v * math.sin(yaw) * t])


def ctra(x: float, y: float, yaw: float, v: float, accel: float, yaw_rate: float,
         cfg: RolloutConfig, max_turn: float = math.pi / 2) -> np.ndarray:
    """Constant turn rate and acceleration baseline (what screening uses): (K+1, 2) points."""
    pts = [(x, y)]
    h0, h = yaw, yaw
    for _ in range(cfg.steps):
        v_new = max(0.0, v + accel * cfg.dt)
        vm = 0.5 * (v + v_new)
        hm = h + 0.5 * yaw_rate * cfg.dt
        x += vm * math.cos(hm) * cfg.dt
        y += vm * math.sin(hm) * cfg.dt
        if abs(h + yaw_rate * cfg.dt - h0) <= max_turn:
            h += yaw_rate * cfg.dt
        v = v_new
        pts.append((x, y))
    return np.asarray(pts)


__all__ = ["RolloutConfig", "Leader", "Rollout", "rollout", "speed_profile", "lateral_profile", "slip_limited",
           "constant_velocity", "ctra"]
