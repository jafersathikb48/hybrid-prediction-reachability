"""Control: follow the chosen trajectory with pure pursuit steering and PID speed control.

The planner hands over a path and a speed profile every 0.2 s; the
controller runs at every simulator step (0.05 s) in between.

**Pure pursuit** (Coulter 1992) steers the rear axle along a circular arc
through a point on the path a lookahead distance ahead::

    delta = atan(2 L sin(alpha) / l_d)

with ``L`` the wheelbase, ``alpha`` the angle between the car's heading and
the line from the rear axle to the target point, and ``l_d`` the length of
that line. The lookahead grows with speed (``lookahead_time``), within
limits, and shrinks in tight bends so the car does not cut corners.

**PID speed control** turns the profile into an acceleration command: the
profile's own acceleration as feedforward, plus proportional, integral and
derivative action on the speed error. The reference speed is corrected by
the distance the car has fallen behind or run ahead of the profile, so the
car stays where the plan expects it. The integral is clamped and only
integrates while the output is not saturated (anti-windup); the derivative
acts on the filtered measured speed, so a new plan with a different speed
does not kick the output. At standstill with a stop planned the brake is held.

On the built-in simulator, whose acceleration is applied exactly, the
feedforward does most of the work; the feedback matters on a simulator with
real powertrain and brake dynamics, such as MetaDrive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hpr.env.geometry import Path, wrap_angle
from hpr.env.vehicle import VehicleParams, VehicleState


@dataclass
class PurePursuitConfig:
    lookahead_time: float = 0.7      # s of travel
    min_lookahead: float = 3.0       # m
    max_lookahead: float = 18.0      # m
    curvature_scale: float = 1.0     # lookahead <= 1 / (curvature_scale * |curvature ahead|), in tight bends


@dataclass
class PIDConfig:
    kp: float = 1.0                  # (m/s^2) per (m/s)
    ki: float = 0.2
    kd: float = 0.05
    integral_limit: float = 1.0      # m/s^2 of integral action at most
    derivative_filter: float = 0.15  # s, low-pass on the measured speed for the derivative
    position_gain: float = 0.4       # 1/s: reference speed correction per metre behind the profile
    max_position_correction: float = 2.0   # m/s
    hold_brake: float = 2.0          # m/s^2 applied while stopped and a stop is planned


class PurePursuit:
    def __init__(self, params: VehicleParams | None = None, config: PurePursuitConfig | None = None):
        self.p = params or VehicleParams()
        self.config = config or PurePursuitConfig()

    def lookahead(self, v: float, path: Path | None = None, s: float = 0.0) -> float:
        cfg = self.config
        ld = min(cfg.max_lookahead, max(cfg.min_lookahead, v * cfg.lookahead_time + cfg.min_lookahead * 0.5))
        if path is not None and cfg.curvature_scale > 0:
            k = np.abs(path.curvature_many(np.array([s + 0.5 * ld, s + ld]), ds=1.5)).max()
            if k > 1e-3:
                ld = max(cfg.min_lookahead, min(ld, 1.0 / (cfg.curvature_scale * k)))
        return ld

    def steer(self, ego: VehicleState, path: Path, s: float) -> tuple[float, float]:
        """Front wheel angle towards the point ``lookahead`` ahead of arc length ``s`` on ``path``.
        Returns ``(steer, lookahead)``."""
        p = self.p
        ld = self.lookahead(ego.v, path, s)
        rx = ego.x - p.lr * math.cos(ego.yaw)
        ry = ego.y - p.lr * math.sin(ego.yaw)
        # the target point is ld from the rear axle; start from the centre's place on the path
        tx, ty = path.point_at(s + ld)
        alpha = wrap_angle(math.atan2(ty - ry, tx - rx) - ego.yaw)
        dist = max(math.hypot(tx - rx, ty - ry), 1e-3)
        delta = math.atan2(2.0 * p.wheelbase * math.sin(alpha), dist)
        return max(-p.max_steer, min(p.max_steer, delta)), ld


class SpeedPID:
    def __init__(self, params: VehicleParams | None = None, config: PIDConfig | None = None):
        self.p = params or VehicleParams()
        self.config = config or PIDConfig()
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.v_filt: float | None = None
        self.last_t: float | None = None

    def __call__(self, t: float, v: float, v_ref: float, a_ref: float, position_error: float = 0.0
                 ) -> float:
        """Acceleration command at time ``t`` for measured speed ``v``. ``position_error`` is how far
        the car is behind the profile (m, + = behind)."""
        cfg = self.config
        p = self.p
        dt = 0.05 if self.last_t is None else max(1e-3, t - self.last_t)
        self.last_t = t
        corr = max(-cfg.max_position_correction, min(cfg.max_position_correction, cfg.position_gain * position_error))
        target = max(0.0, v_ref + corr)
        if v_ref <= 0.05 and v <= 0.2 and a_ref <= 0.0:
            self.integral = 0.0
            self.v_filt = v
            return -cfg.hold_brake
        err = target - v
        # derivative on the filtered measurement (no kick when the reference jumps)
        if self.v_filt is None:
            self.v_filt = v
            dv = 0.0
        else:
            alpha = dt / (cfg.derivative_filter + dt)
            new = self.v_filt + alpha * (v - self.v_filt)
            dv = (new - self.v_filt) / dt
            self.v_filt = new
        raw = a_ref + cfg.kp * err + self.integral - cfg.kd * dv
        lo, hi = -p.max_decel, p.max_accel
        saturated = (raw >= hi and err > 0) or (raw <= lo and err < 0)
        if not saturated:
            self.integral += cfg.ki * err * dt
            self.integral = max(-cfg.integral_limit, min(cfg.integral_limit, self.integral))
        out = a_ref + cfg.kp * err + self.integral - cfg.kd * dv
        return max(lo, min(hi, out))


@dataclass
class TrackingSample:
    time: float
    cross_track: float               # m, + = ego left of the path
    heading_error: float             # rad
    speed_error: float               # m/s, measured minus reference
    position_error: float            # m along the path, + = behind
    steer: float
    accel: float
    speed: float = 0.0               # m/s, measured
    applied_accel: float = 0.0       # m/s^2 the car actually had over the last step
    lat_accel: float = 0.0           # m/s^2 sideways, from speed and the applied steering angle


class TrajectoryTracker:
    """Follows the latest plan: pure pursuit on its path, PID on its speed profile."""

    def __init__(self, params: VehicleParams | None = None, pursuit: PurePursuitConfig | None = None,
                 pid: PIDConfig | None = None, keep_log: bool = True):
        self.p = params or VehicleParams()
        self.pursuit = PurePursuit(self.p, pursuit)
        self.pid = SpeedPID(self.p, pid)
        self.plan = None
        self._path: Path | None = None
        self._s = 0.0
        self.keep_log = keep_log
        self.log: list[TrackingSample] = []

    def reset(self) -> None:
        self.plan = None
        self._path = None
        self._s = 0.0
        self.pid.reset()
        self.log.clear()

    def set_plan(self, plan) -> None:
        self.plan = plan
        self._path = Path(plan.path.xy)
        self._s = 0.0

    def __call__(self, ego: VehicleState, now: float) -> tuple[float, float]:
        if self.plan is None:
            return 0.0, -self.p.max_decel
        plan = self.plan
        path = self._path
        s, d = path.project_window(ego.x, ego.y, self._s - 2.0, self._s + 10.0 + ego.v)
        self._s = s
        t_rel = now - plan.time
        s_ref, v_ref, a_ref = plan.sample(t_rel)
        steer, _ = self.pursuit.steer(ego, path, s)
        accel = self.pid(now, ego.v, v_ref, a_ref, position_error=s_ref - s)
        if self.keep_log:
            self.log.append(TrackingSample(now, d, wrap_angle(ego.yaw - path.heading_at(s)), ego.v - v_ref,
                                           s_ref - s, steer, accel, ego.v, getattr(ego, "accel", 0.0),
                                           ego.v * ego.v * math.tan(getattr(ego, "steer", 0.0)) / self.p.wheelbase))
        return steer, accel


__all__ = ["PurePursuit", "PurePursuitConfig", "SpeedPID", "PIDConfig", "TrajectoryTracker", "TrackingSample"]
