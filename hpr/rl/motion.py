"""What an action does: from a target speed and a place across the road to steering and acceleration.

The agent acts every 0.2 s with two numbers: a **target speed** and a
**lateral offset**, where on the drivable road to be. ``MotionModel`` turns
them into steering and acceleration at every simulator step:

* *steering*: pure pursuit towards a point on the target offset a lookahead
  distance ahead. The point moves sideways by no more than what
  ``lat_accel`` allows at the current speed, so a far target gives a smooth
  lane change instead of a swerve;
* *speed*: the acceleration that approaches the target speed within
  ``response`` seconds, tracked by the PID speed controller of
  ``hpr.planning.control``. The target is capped by the speed the bends
  ahead allow.

The same law also runs ahead of time: ``rollout`` simulates it on a
kinematic bicycle for any number of actions at once. That is how the safety
shield knows where an action leads before it is taken.

Offsets are measured from the middle of the drivable road (``RoadFrame``),
so an action means the same thing whichever lane the route follows. Where the
route needs a certain lane (a junction whose lanes go different ways), the
drivable part narrows to it in good time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hpr.env.vehicle import VehicleParams, VehicleState
from hpr.planning.control import PIDConfig, SpeedPID
from hpr.planning.reference import RouteReference


@dataclass(frozen=True)
class Action:
    """What the ego should do until the next decision."""

    speed: float                     # target speed (m/s)
    offset: float                    # target place across the road: metres left of its middle
    full_brake: bool = False         # brake as hard as the car can (fail-safe only)


@dataclass
class MotionConfig:
    max_speed: float = 12.0          # m/s, the highest target speed (about 43 km/h)
    accel: float = 2.5               # m/s^2 at most when speeding up
    decel: float = 6.5               # m/s^2 at most when slowing down
    emergency_decel: float = 8.0     # m/s^2 of a fail-safe stop
    response: float = 0.8            # s in which the target speed is approached
    curve_accel: float = 3.0         # sideways acceleration allowed in bends (m/s^2)
    curve_decel: float = 2.0         # braking towards a bend (m/s^2)
    lat_accel: float = 3.5           # sideways acceleration of a lane change (m/s^2)
    lookahead_time: float = 0.6      # s of travel ...
    lookahead_base: float = 2.0      # ... plus this (m) is how far ahead the ego steers for
    min_lookahead: float = 3.5       # m
    max_lookahead: float = 14.0      # m
    max_angle: float = math.radians(40.0)    # steepest angle to the road when moving across it slowly
    edge_margin: float = 0.35        # m kept between the body and the edge of the road
    funnel: float = 0.12             # m sideways per metre: how early the road narrows before a lane ends
    dt: float = 0.1                  # rollout step (s)


class RoadFrame:
    """The drivable road along the ego's route: its middle, how far the ego's centre may be from
    it, and the speed its bends allow, for every metre of the route."""

    def __init__(self, ref: RouteReference, params: VehicleParams, config: MotionConfig):
        self.ref, self.config = ref, config
        half = params.width / 2.0 + config.edge_margin
        last = max(int(ref.index(ref.goal_s)) - 1, 0)
        lo, hi = ref.right_edge.copy(), ref.left_edge.copy()
        lo[last:], hi[last:] = lo[last], hi[last]            # past the goal the road goes on as it was
        self.right_edge, self.left_edge = lo, hi
        self.middle = _smooth(0.5 * (lo + hi), 10)
        # in a bend both ends of the body reach further towards the outer edge than its middle does
        bend = ref.curvature * params.length ** 2 / 8.0
        lo, hi = lo + half + np.maximum(bend, 0.0), hi - half - np.maximum(-bend, 0.0)
        tight = lo > hi
        lo[tight] = hi[tight] = (0.5 * (lo + hi))[tight]
        # move over in time where the road narrows further on
        for i in range(len(lo) - 2, -1, -1):
            lo[i] = max(lo[i], min(lo[i + 1] - config.funnel * ref.step, hi[i]))
            hi[i] = min(hi[i], max(hi[i + 1] + config.funnel * ref.step, lo[i]))
        self.lo, self.hi = lo, hi                            # limits of the ego's centre (route offsets)
        self.half_range = float(np.median(0.5 * (hi - lo))) if len(lo) else 1.0
        self.heading = np.unwrap(ref.heading)
        self.curvature = ref.curvature
        self.speed_cap = self._speed_cap()

    def _speed_cap(self) -> np.ndarray:
        """(n, m) speed the bends ahead allow at each station, for ``m`` places across the road."""
        cfg, ref = self.config, self.ref
        self.cap_offsets = np.arange(-10.5, 10.6, 1.75)
        # curvature of the line at each offset: tighter on the inside of a bend
        inner = np.clip(1.0 - self.curvature[:, None] * self.cap_offsets[None, :], 0.25, None)
        kappa = np.abs(self.curvature)[:, None] / inner
        kappa = np.maximum(kappa, 1e-4)
        v2 = cfg.curve_accel / kappa
        for i in range(len(v2) - 2, -1, -1):
            v2[i] = np.minimum(v2[i], v2[i + 1] + 2.0 * cfg.curve_decel * ref.step)
        return np.sqrt(v2)

    # -------------------------------------------------------------- queries
    def station(self, s) -> np.ndarray:
        return self.ref.index(s)

    def to_offset(self, s, d) -> np.ndarray:
        """Route offset ``d`` at ``s`` as metres left of the middle of the road."""
        return d - self.middle[self.ref.index(s)]

    def from_offset(self, s, y) -> np.ndarray:
        return y + self.middle[self.ref.index(s)]

    def limits(self, s: float) -> tuple[float, float]:
        """Drivable offsets (right, left) of the ego's centre at ``s``, from the middle of the road."""
        i = self.ref.index(s)
        return float(self.lo[i] - self.middle[i]), float(self.hi[i] - self.middle[i])

    def lane_centres(self, s: float) -> list[float]:
        """Middles of the lanes in the ego's direction at ``s``, from the middle of the road."""
        i = int(self.ref.index(min(s, self.ref.goal_s - 1.5)))
        lanes = [0.0, *self.ref.left_offsets[i], *self.ref.right_offsets[i]]
        return sorted(float(d - self.middle[i]) for d in lanes)

    def pose(self, s, d) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """x, y and the road's heading at route coordinates (arrays of any shape)."""
        ref = self.ref
        q = np.clip(s, 0.0, ref.s[-1])
        x = np.interp(q, ref.s, ref.xy[:, 0])
        y = np.interp(q, ref.s, ref.xy[:, 1])
        h = np.interp(q, ref.s, self.heading)
        return x - np.sin(h) * d, y + np.cos(h) * d, h


def _smooth(values: np.ndarray, reach: int) -> np.ndarray:
    if len(values) < 2 or np.ptp(values) < 1e-9:
        return values
    k = np.ones(2 * reach + 1) / (2 * reach + 1)
    return np.convolve(np.pad(values, reach, mode="edge"), k, mode="valid")


@dataclass
class Rollout:
    """Where each of ``C`` actions leads: arrays (C, T + 1) on the time grid ``t``."""

    t: np.ndarray
    s: np.ndarray                    # distance along the route
    d: np.ndarray                    # route offset
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    v: np.ndarray
    a: np.ndarray                    # acceleration from each time on

    def poses(self, every: int = 1) -> np.ndarray:
        """(C, K + 1, 3) x, y, yaw at every ``every``-th time."""
        return np.stack([self.x[:, ::every], self.y[:, ::every], self.yaw[:, ::every]], axis=2)


class MotionModel:
    """Steering and acceleration for an action, and the motion they lead to."""

    def __init__(self, ref: RouteReference, params: VehicleParams, config: MotionConfig | None = None,
                 pid: PIDConfig | None = None):
        self.config = config or MotionConfig()
        self.params = params
        self.ref = ref
        self.road = RoadFrame(ref, params, self.config)
        self.pid = SpeedPID(params, pid)
        self.reset()

    def reset(self) -> None:
        self.pid.reset()
        self.action: Action | None = None
        self.plan: Rollout | None = None
        self._t0 = 0.0
        self._s: float | None = None

    # --------------------------------------------------------- control law
    def _steer(self, s, d, x, y, yaw, v, target) -> np.ndarray:
        """Front wheel angles towards route offset ``target`` a lookahead distance ahead."""
        cfg, p, road = self.config, self.params, self.road
        ld = np.clip(cfg.lookahead_base + cfg.lookahead_time * v, cfg.min_lookahead, cfg.max_lookahead)
        i = road.station(s + ld)
        goal = np.clip(target, road.lo[i], road.hi[i])
        # sideways step that keeps the arc to the target point within the sideways acceleration
        most = np.minimum(cfg.lat_accel * ld * ld / (2.0 * np.maximum(v, 1.0) ** 2), ld * math.tan(cfg.max_angle))
        px, py, _ = road.pose(s + ld, d + np.clip(goal - d, -most, most))
        rx, ry = x - p.lr * np.cos(yaw), y - p.lr * np.sin(yaw)
        # tyres slip outwards in a bend: point the car that much further in
        alpha = np.arctan2(py - ry, px - rx) - yaw + p.side_slip * v * v * road.curvature[road.station(s)]
        dist = np.maximum(np.hypot(px - rx, py - ry), 1.0)
        return np.clip(np.arctan2(2.0 * p.wheelbase * np.sin(alpha), dist), -p.max_steer, p.max_steer)

    def _accelerate(self, s, d, v, speed, full) -> np.ndarray:
        """Accelerations towards the target speeds, or towards what the bends ahead allow."""
        cfg, road = self.config, self.road
        j = np.clip(np.rint((d + 10.5) / 1.75), 0, len(road.cap_offsets) - 1).astype(int)
        cap = road.speed_cap[road.station(s), j]
        a = np.clip((np.minimum(speed, cap) - v) / cfg.response, -cfg.decel, cfg.accel)
        return np.where(full, -cfg.emergency_decel, a)

    # ------------------------------------------------------------- rollout
    def rollout(self, ego: VehicleState, actions: list[Action], horizon: float) -> Rollout:
        """The motion of every action, held for ``horizon`` seconds from the ego's state."""
        cfg, p, ref = self.config, self.params, self.ref
        fr = ref.locate(ego.x, ego.y, ego.yaw, self._s)
        C, T, dt = len(actions), int(round(horizon / cfg.dt)), cfg.dt
        s, d = np.full(C, fr.s), np.full(C, fr.d)
        rel = np.full(C, fr.heading_error)                   # heading against the road
        v = np.full(C, max(ego.v, 0.0))
        steer = np.full(C, float(np.clip(ego.steer, -p.max_steer, p.max_steer)))
        speed = np.array([min(max(a.speed, 0.0), cfg.max_speed) for a in actions])
        target = self.road.from_offset(fr.s, np.array([a.offset for a in actions]))
        full = np.array([a.full_brake for a in actions])
        out = np.zeros((7, C, T + 1))
        turn = p.max_steer_rate * dt
        for k in range(T + 1):
            x, y, h = self.road.pose(s, d)
            yaw = h + rel
            a = self._accelerate(s, d, v, speed, full)
            v_next = np.maximum(v + a * dt, 0.0)
            out[:, :, k] = s, d, x, y, yaw, v, (v_next - v) / dt
            if k == T:
                break
            want = self._steer(s, d, x, y, yaw, v, target)
            steer = np.clip(want, steer - turn, steer + turn)
            mean = 0.5 * (v + v_next)
            slip = np.arctan(p.lr / p.wheelbase * np.tan(steer))
            rate = mean * np.cos(slip) * np.tan(steer) / p.wheelbase
            mid = rel + slip + 0.5 * rate * dt - p.side_slip * mean * rate
            kappa = self.road.curvature[self.road.station(s)]
            ds = mean * np.cos(mid) / np.clip(1.0 - kappa * d, 0.2, None) * dt
            d = d + mean * np.sin(mid) * dt
            s = s + ds
            rel = rel + rate * dt - kappa * ds
            v = v_next
        return Rollout(np.arange(T + 1) * dt, *out)

    # ------------------------------------------------------------- driving
    def start(self, action: Action, plan: Rollout, now: float) -> None:
        """Take ``action`` from now on; ``plan`` is its rollout (one row)."""
        self.action, self.plan, self._t0 = action, plan, now

    def control(self, ego: VehicleState, now: float) -> tuple[float, float]:
        """Steering angle and acceleration at this simulator step."""
        if self.action is None or self.plan is None:
            return 0.0, -self.params.max_decel
        fr = self.ref.locate(ego.x, ego.y, ego.yaw, self._s)
        self._s = fr.s
        target = self.road.from_offset(self.plan.s[0, 0], self.action.offset)
        one = np.ones(1)
        steer = self._steer(fr.s * one, fr.d * one, ego.x * one, ego.y * one, ego.yaw * one, max(ego.v, 0.0) * one,
                            target * one)
        t = min(max(now - self._t0, 0.0), self.plan.t[-1])
        v_ref = float(np.interp(t, self.plan.t, self.plan.v[0]))
        a_ref = float(self.plan.a[0, min(int(t / self.config.dt + 1e-6), len(self.plan.t) - 1)])
        if self.action.full_brake:
            return float(steer[0]), -self.params.max_decel
        return float(steer[0]), self.pid(now, ego.v, v_ref, a_ref)

    def intended_path(self, length: float = 60.0) -> np.ndarray:
        """Points the ego will pass if it keeps to its action: the rollout, then along the target offset."""
        plan = self.plan
        s_end, d_end = plan.s[0, -1], plan.d[0, -1]
        target = float(np.clip(self.road.from_offset(plan.s[0, 0], self.action.offset),
                               self.road.lo[self.road.station(s_end)], self.road.hi[self.road.station(s_end)]))
        u = np.arange(2.0, length, 2.0)
        x, y, _ = self.road.pose(s_end + u, target + (d_end - target) * np.exp(-u / 10.0))
        pts = np.column_stack([np.concatenate([plan.x[0], x]), np.concatenate([plan.y[0], y])])
        step = np.hypot(*np.diff(pts, axis=0).T)
        return pts[np.concatenate([[True], step > 0.05])]


__all__ = ["Action", "MotionConfig", "MotionModel", "RoadFrame", "Rollout"]
