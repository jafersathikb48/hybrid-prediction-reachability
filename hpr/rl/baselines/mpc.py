"""A model predictive controller over the agent's own actions.

Every 0.2 s the controller looks for the plan of the next few seconds that costs least: a target
speed and place across the road for the first second, and another pair for the rest. Plans are
simulated with ``motion.MotionModel``, the same bicycle model and control law that then drive the
car, on a coarse grid first and more finely around the best one. The cost of a plan:

* tracking: how far the speed is from the reference speed and the car from its route,
* effort: acceleration, its change, and changing the target place,
* safety: coming closer to a predicted obstacle than required, a predicted contact, and leaving
  the road. These are soft constraints with high weights, so there is always a plan, and it is
  the least dangerous one when none is safe.

Both MPC methods use it. ``SpeedReferenceMPC`` is the one of Rahmani et al. (2026): the learned
policy gives the reference speed, and other vehicles are predicted to keep their velocity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hpr.reachability.geometry import body_cover, segment_distance, swept_capsules

from ..motion import Action, MotionModel, Rollout


@dataclass
class MPCConfig:
    horizon: float = 3.2             # s
    dt: float = 0.2                  # interval of the predicted obstacles (s)
    switch: float = 1.0              # s after which a plan goes on to its second target
    speeds: tuple = (0.0, 0.35, 0.7, 1.0)     # first targets tried, as shares of the reference speed
    distance: float = 0.5            # m kept from predicted obstacles
    w_speed: float = 1.0             # squared shortfall from the reference speed, as a share of the highest speed
    w_lateral: float = 0.02          # squared metres off the route (at most 4)
    w_accel: float = 0.05            # squared acceleration, in units of 3 m/s^2
    w_rate: float = 0.02             # squared change of the acceleration, in the same units
    w_move: float = 0.05             # squared change of the target place, in units of 3 m
    w_near: float = 5.0              # per metre too close, for the worst moment
    w_contact: float = 50.0          # a predicted contact now; half as much at the end of the horizon
    near: float = 45.0               # m beyond which obstacles are left out


class TwoStageModel(MotionModel):
    """The motion model for plans that change their target once on the way."""

    def plans(self, ego, first: list[Action], then: list[Action], switch: float, horizon: float) -> Rollout:
        fr = self.ref.locate(ego.x, ego.y, ego.yaw, self._s)
        top = self.config.max_speed
        self._then = (np.array([min(max(a.speed, 0.0), top) for a in then]),
                      self.road.from_offset(fr.s, np.array([a.offset for a in then])),
                      np.array([a.full_brake for a in then]))
        self._left = int(round(switch / self.config.dt))
        try:
            return self.rollout(ego, first, horizon)
        finally:
            self._then = None

    _then = None

    def _accelerate(self, s, d, v, speed, full):
        """Called once at the start of every step of a rollout."""
        if self._then is not None:
            self._left -= 1
            if self._left < 0:
                speed, _, full = self._then
        return super()._accelerate(s, d, v, speed, full)

    def _steer(self, s, d, x, y, yaw, v, target):
        if self._then is not None and self._left < 0:
            target = self._then[1]
        return super()._steer(s, d, x, y, yaw, v, target)


class SamplingMPC:
    """``shield`` (switched off) supplies the check against the edges of the road."""

    def __init__(self, motion: MotionModel, shield, config: MPCConfig | None = None):
        self.motion, self.shield = motion, shield
        self.config = config or MPCConfig()
        self.model = TwoStageModel(motion.ref, motion.params, motion.config)
        self.steps = int(round(self.config.horizon / self.config.dt))
        self.every = int(round(self.config.dt / motion.config.dt))
        self._last: Action | None = None

    def solve(self, ego, speed: float, bodies: np.ndarray, need) -> tuple[Action, Rollout]:
        """The first action of the best plan and where the plan leads (one row). ``bodies`` are the
        capsules (K, M, 5) of the predicted obstacles in each interval, ``need`` (broadcast to (K, M))
        the distance to keep from each."""
        self.model._s = self.motion._s
        need = np.broadcast_to(np.asarray(need, dtype=float), bodies.shape[:2])
        close = np.hypot(bodies[..., 0] - ego.x, bodies[..., 1] - ego.y).min(axis=0, initial=np.inf) < self.config.near
        bodies, need = bodies[:, close], need[:, close]
        first, then = self._grid(ego, speed)
        cost, ro = self._cost(ego, speed, first, then, bodies, need)
        i = int(np.argmin(cost))
        fine = self._around(first[i], then[i], ego)
        cost2, ro2 = self._cost(ego, speed, *fine, bodies, need)
        j = int(np.argmin(cost2))
        if cost2[j] < cost[i]:
            first, ro, i = fine[0], ro2, j
        self._last = first[i]
        return first[i], _row(ro, i)

    # --------------------------------------------------------------- plans
    def _places(self, ego) -> tuple[float, float, list[float]]:
        road, fr = self.motion.road, self.motion.ref.locate(ego.x, ego.y, ego.yaw, self.motion._s)
        lo, hi = road.limits(fr.s)
        here = float(np.clip(road.to_offset(fr.s, fr.d), lo, hi))
        route = float(np.clip(road.to_offset(fr.s, 0.0), lo, hi))
        places = [route, here, *(c for c in road.lane_centres(fr.s) if lo - 0.3 <= c <= hi + 0.3), lo, hi]
        if self._last is not None:
            places.append(float(np.clip(self._last.offset, lo, hi)))
        out: list[float] = []
        for y in places:
            if all(abs(y - q) >= 0.4 for q in out):
                out.append(float(y))
        return route, here, out

    def _grid(self, ego, speed: float) -> tuple[list[Action], list[Action]]:
        route, _, places = self._places(ego)
        speeds = [q * speed for q in self.config.speeds]
        first, then = [], []
        for y in places:
            for v in speeds:
                for y2 in ({y, route} if abs(y - route) > 0.4 else {y}):
                    for v2 in (speed, 0.5 * speed, 0.0):
                        first.append(Action(v, y))
                        then.append(Action(v2, y2))
            first.append(Action(0.0, y, full_brake=True))
            then.append(Action(0.0, y, full_brake=True))
        return first, then

    def _around(self, a: Action, b: Action, ego) -> tuple[list[Action], list[Action]]:
        """Plans close to one plan."""
        if a.full_brake:
            return [a], [b]
        first, then = [], []
        for dv in (-1.5, 0.0, 1.5):
            for dy in (-0.8, -0.4, 0.0, 0.4, 0.8):
                for dv2 in (-2.0, 0.0, 2.0):
                    first.append(Action(max(a.speed + dv, 0.0), a.offset + dy))
                    then.append(Action(max(b.speed + dv2, 0.0), b.offset + dy))
        return first, then

    # ---------------------------------------------------------------- cost
    def _cost(self, ego, speed, first, then, bodies, need) -> tuple[np.ndarray, Rollout]:
        cfg, top = self.config, self.motion.config.max_speed
        ro = self.model.plans(ego, first, then, cfg.switch, cfg.horizon)
        a = ro.a[:, :-1] / 3.0
        cost = cfg.w_speed * np.mean(((ro.v - speed) / top) ** 2, axis=1)
        cost += cfg.w_lateral * np.mean(np.minimum(np.abs(ro.d), 4.0) ** 2, axis=1)
        cost += cfg.w_accel * np.mean(a * a, axis=1)
        cost += cfg.w_rate * ((a[:, 0] - ego.accel / 3.0) ** 2 + np.mean(np.diff(a, axis=1) ** 2, axis=1))
        if self._last is not None:
            cost += cfg.w_move * (np.array([q.offset - self._last.offset for q in first]) / 3.0) ** 2
        K = self.steps
        later = 1.0 - 0.5 * np.arange(K) / K                             # what comes first matters more
        cost += cfg.w_contact * (self.shield._off_road(ro, K) * later).max(axis=1)
        if bodies.shape[1]:
            gap = self._gaps(ro, bodies)
            cost += cfg.w_near * np.maximum(need - gap, 0.0).max(axis=(1, 2))
            cost += cfg.w_contact * ((gap < 0.0).any(axis=2) * later).max(axis=1)
        return cost, ro

    def _gaps(self, ro: Rollout, bodies: np.ndarray) -> np.ndarray:
        """(C, K, M) gap between the ego and every predicted obstacle during each interval."""
        poses = ro.poses(self.every)
        C, K = len(poses), self.steps
        h, r = body_cover(self.motion.params.length, self.motion.params.width)
        a, b = poses[:, :-1].reshape(-1, 3), poses[:, 1:].reshape(-1, 3)
        e = swept_capsules(a[:, :2], a[:, 2], b[:, :2], b[:, 2], h, r).reshape(C, K, 1, 5)
        o = bodies[None]
        return segment_distance(e[..., 0:2], e[..., 2:4], o[..., 0:2], o[..., 2:4]) - e[..., 4] - o[..., 4]


def moving_bodies(obstacles, xy: np.ndarray) -> np.ndarray:
    """Capsules (K, M, 5) of obstacles that pass through ``xy`` (M, K + 1, 2). They face the way they
    move, or as they do now while they stand."""
    M, K = len(obstacles), xy.shape[1] - 1
    if not M:
        return np.zeros((K, 0, 5))
    step = np.diff(xy, axis=1)
    yaw = np.empty((M, K + 1))
    yaw[:, 0] = [o.yaw for o in obstacles]
    for k in range(K):
        far = np.hypot(step[:, k, 0], step[:, k, 1]) > 0.15
        yaw[:, k + 1] = np.where(far, np.arctan2(step[:, k, 1], step[:, k, 0]), yaw[:, k])
    h, r = np.array([body_cover(o.length, o.width) for o in obstacles]).T
    a, b = xy[:, :-1].reshape(-1, 2), xy[:, 1:].reshape(-1, 2)
    caps = swept_capsules(a, yaw[:, :-1].ravel(), b, yaw[:, 1:].ravel(), np.repeat(h, K), np.repeat(r, K))
    return caps.reshape(M, K, 5).transpose(1, 0, 2)


def constant_velocity(obstacles, steps: int, dt: float) -> np.ndarray:
    """(M, steps + 1, 2) places of obstacles that keep their velocity."""
    t = dt * np.arange(steps + 1)
    out = np.zeros((len(obstacles), steps + 1, 2))
    for row, o in zip(out, obstacles):
        v = 0.0 if o.kind == "static" else o.v
        row[:, 0], row[:, 1] = o.x + v * t * math.cos(o.yaw), o.y + v * t * math.sin(o.yaw)
    return out


class SpeedReferenceMPC:
    """MPC + PPO: takes the place of the safety shield and drives at the speed the policy asks for,
    as far as vehicles that keep their velocity allow."""

    def __init__(self, shield, config: MPCConfig | None = None):
        self.shield = shield                             # switched off: it only reports the gap to the sets
        self.config, self.enabled = shield.config, False
        self.mpc = SamplingMPC(shield.motion, shield, config)

    def filter(self, wanted: Action, state, reach, predicted=None):
        mpc, cfg = self.mpc, self.mpc.config
        bodies = moving_bodies(state.obstacles, constant_velocity(state.obstacles, mpc.steps, cfg.dt))
        action, _ = mpc.solve(state.ego, wanted.speed, bodies, cfg.distance)
        return self.shield.filter(action, state, reach, predicted)


def _row(ro: Rollout, i: int) -> Rollout:
    return Rollout(ro.t, *(getattr(ro, n)[i:i + 1] for n in ("s", "d", "x", "y", "yaw", "v", "a")))


__all__ = ["MPCConfig", "SamplingMPC", "SpeedReferenceMPC", "TwoStageModel", "moving_bodies", "constant_velocity"]
