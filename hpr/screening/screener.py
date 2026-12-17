"""Obstacle screening.

Called once per planning loop (every 0.2 s) with the ``WorldState`` from
``get_state()``. Every obstacle is rechecked on every call, in three steps:

1. **Reach check.** Over the planning horizon the ego can travel at most
   ``d_ego`` and the obstacle at most ``d_obs`` (current speed, full
   acceleration, speed cap, any direction). If the gap between the two
   bodies now is larger than ``d_ego + d_obs + reach_buffer``, the two can
   not touch within the horizon and the obstacle is dropped.
2. **Static or dynamic.** Static objects are static. A vehicle whose recent
   speed has stayed below ``static_speed`` for ``static_window`` seconds is
   treated as static too (it can be relabelled on the next loop if it moves).
3. **Risk.** A dynamic obstacle is high-risk if any of these hold:

   * its time to collision with the ego is at most ``ttc_high``;
   * it is moving and closer than ``near_gap``;
   * it is within ``manoeuvre_range`` and its recent motion shows it is
     changing what it does: turning faster than ``turn_rate_high`` (lane
     change, turn at a junction) or braking harder than ``hard_brake``.

   Otherwise it is low-risk. Once high-risk it stays high-risk for
   ``high_risk_hold`` seconds, so prediction does not start and stop.

Time to collision assumes the ego holds its speed and current turn rate,
and the obstacle keeps its current acceleration and turn rate (measured from
its motion history). Both bodies are inflated by ``ttc_margin`` and the test
is sampled every ``ttc_step`` seconds up to ``ttc_horizon``.

A motion history is kept for every dynamic obstacle whatever its label,
including dropped ones, so prediction can start at once when one turns high-risk.

Outputs, as in the design's data table:

* ``result.for_prediction``: high-risk obstacles, each with its motion history
* ``result.for_reachability``: static and low-risk obstacles
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

from hpr.env import ObstacleState, VehicleParams, VehicleState, WorldState
from hpr.env.geometry import Path, box_corners, box_distance, boxes_overlap

from .history import MotionHistory

IRRELEVANT = "irrelevant"
STATIC = "static"
LOW_RISK = "low_risk"
HIGH_RISK = "high_risk"
LABELS = (IRRELEVANT, STATIC, LOW_RISK, HIGH_RISK)


@dataclass
class ScreeningConfig:
    """All thresholds used by the screener. Units are metres and seconds."""

    # reach check
    horizon: float = 4.0              # planning horizon used for the worst-case reach
    obstacle_max_accel: float = 4.0   # worst-case acceleration of any vehicle (m/s^2)
    obstacle_max_speed: float = 25.0  # speed cap for that worst case (m/s)
    reach_buffer: float = 2.0         # extra distance added to the reach check
    # static or dynamic
    static_speed: float = 0.3         # below this a vehicle counts as stopped (m/s)
    static_window: float = 2.0        # it must stay stopped this long to count as static
    stopped_vehicles_static: bool = True
    # risk
    ttc_high: float = 4.0             # time to collision at or below this is high-risk
    ttc_horizon: float = 6.0          # how far ahead time to collision is searched
    ttc_step: float = 0.1
    ttc_margin: float = 0.4           # each body grows by this on every side for the TTC test
    ttc_use_turn_rate: bool = True    # bend the TTC paths with the current turn rates
    ttc_use_accel: bool = True        # and with the current accelerations
    turn_rate_window: float = 0.6     # obstacle turn rate is measured over this much history
    turn_rate_fit: bool = True        # least-squares turn rate (robust to heading noise)
    accel_window: float = 0.0         # average acceleration over this much history (0 = latest)
    near_gap: float = 1.0             # a moving obstacle closer than this is high-risk
    closing_gap: float = 3.0          # one closer than this (m) that will be closer than
    closing_time: float = 2.0         # near_gap within this time (s) is high-risk too (0 = off)
    manoeuvre_range: float = 30.0     # a manoeuvring vehicle closer than this is high-risk
    turn_rate_high: float = 0.1       # turning faster than this counts as manoeuvring (rad/s)
    hard_brake: float = 3.5           # braking harder than this counts as manoeuvring (m/s^2)
    manoeuvre_gate: float | None = 3.0    # if set, a manoeuvre only counts when the bent paths
                                          # come within this distance (m) inside ttc_horizon,
    manoeuvre_near: float = 6.0           # or the vehicle is already this close (m)
    max_turn: float = 1.5708          # TTC paths stop turning after this heading change (rad)
    high_risk_hold: float = 0.6       # keep high-risk at least this long after it clears
    # motion history
    history_window: float = 3.0       # seconds of history kept per dynamic obstacle
    forget_after: float = 2.0         # drop a history this long after the obstacle disappears


@dataclass
class ScreenedObstacle:
    """One obstacle after screening."""

    state: ObstacleState
    label: str
    reason: str                 # short text: why it got this label
    gap: float                  # distance between the ego body and this body now (m)
    reach: float                # worst-case closing distance within the horizon (m)
    ttc: float | None = None    # time to collision (s), None if none within ttc_horizon
    recent_speed: float = 0.0   # highest speed over the static window (m/s)
    history: MotionHistory | None = None

    @property
    def id(self) -> str:
        return self.state.id


@dataclass
class ScreeningResult:
    time: float
    obstacles: list[ScreenedObstacle] = field(default_factory=list)
    compute_time: float = 0.0   # seconds spent in this call

    def with_label(self, label: str) -> list[ScreenedObstacle]:
        return [o for o in self.obstacles if o.label == label]

    @property
    def dropped(self) -> list[ScreenedObstacle]:
        return self.with_label(IRRELEVANT)

    @property
    def static(self) -> list[ScreenedObstacle]:
        return self.with_label(STATIC)

    @property
    def low_risk(self) -> list[ScreenedObstacle]:
        return self.with_label(LOW_RISK)

    @property
    def high_risk(self) -> list[ScreenedObstacle]:
        return self.with_label(HIGH_RISK)

    @property
    def for_prediction(self) -> list[ScreenedObstacle]:
        """High-risk obstacles with their motion history (input to prediction)."""
        return self.high_risk

    @property
    def for_reachability(self) -> list[ScreenedObstacle]:
        """Static and low-risk obstacles (input to reachability, no prediction)."""
        return [o for o in self.obstacles if o.label in (STATIC, LOW_RISK)]

    @property
    def labels(self) -> dict[str, str]:
        return {o.id: o.label for o in self.obstacles}

    def get(self, obstacle_id: str) -> ScreenedObstacle | None:
        return next((o for o in self.obstacles if o.id == obstacle_id), None)


# --------------------------------------------------------------- helpers
def reach_distance(v0: float, accel: float, v_max: float, t: float) -> float:
    """Furthest distance covered in ``t`` seconds from speed ``v0`` at full ``accel``,
    never going faster than ``v_max``."""
    v0 = max(0.0, v0)
    if v0 >= v_max or accel <= 0.0:
        return v0 * t
    t_cap = (v_max - v0) / accel
    if t_cap >= t:
        return v0 * t + 0.5 * accel * t * t
    return v0 * t_cap + 0.5 * accel * t_cap * t_cap + v_max * (t - t_cap)


def _trajectory(x: float, y: float, yaw: float, v: float, accel: float, yaw_rate: float,
                step: float, n: int, max_turn: float = math.pi / 2) -> list[tuple[float, float, float]]:
    """Poses at times 0, step, ..., n*step under constant turn rate and acceleration.

    Speed never goes below zero, so a braking vehicle stops and stays stopped.
    Turning stops once the heading has changed by ``max_turn`` (a turn ends).
    """
    poses = [(x, y, yaw)]
    yaw0 = yaw
    for _ in range(n):
        v_new = max(0.0, v + accel * step)
        v_mid = 0.5 * (v + v_new)
        if v_mid > 1e-3:
            yaw_mid = yaw + 0.5 * yaw_rate * step
            x += v_mid * math.cos(yaw_mid) * step
            y += v_mid * math.sin(yaw_mid) * step
            if abs(yaw + yaw_rate * step - yaw0) <= max_turn:
                yaw += yaw_rate * step
        v = v_new
        poses.append((x, y, yaw))
    return poses


def time_to_collision(ego: VehicleState, obs: ObstacleState, horizon: float = 6.0,
                      step: float = 0.1, margin: float = 0.4, ego_yaw_rate: float = 0.0,
                      obs_yaw_rate: float = 0.0, use_accel: bool = True,
                      max_turn: float = math.pi / 2,
                      ego_traj: list[tuple[float, float, float]] | None = None) -> float | None:
    """First time the two bodies overlap. The ego holds its speed and turn
    rate; the obstacle keeps its acceleration (if ``use_accel``) and turn
    rate. With both turn rates zero this is plain constant velocity.
    ``ego_traj`` replaces the ego's own path with given poses, one per
    ``step`` (for example its planned route at its current speed).

    Each body is inflated by ``margin`` on every side. Returns 0 if they
    overlap now and None if they do not overlap within ``horizon``.
    """
    el, ew = ego.length + 2 * margin, ego.width + 2 * margin
    ol, ow = obs.length + 2 * margin, obs.width + 2 * margin
    reach = 0.5 * (math.hypot(el, ew) + math.hypot(ol, ow))   # circles around the boxes
    n = int(round(horizon / step))
    ea = 0.0   # the ego is assumed to hold its speed: risk "if we do nothing"
    oa = obs.accel if use_accel else 0.0
    if ego_traj is None:
        ego_traj = _trajectory(ego.x, ego.y, ego.yaw, ego.v, ea, ego_yaw_rate, step, n, max_turn)
    obs_traj = _trajectory(obs.x, obs.y, obs.yaw, obs.v, oa, obs_yaw_rate, step, n, max_turn)
    for k, ((ex, ey, eyaw), (ox, oy, oyaw)) in enumerate(zip(ego_traj, obs_traj)):
        if math.hypot(ex - ox, ey - oy) > reach:
            continue
        if boxes_overlap(box_corners(ex, ey, eyaw, el, ew), box_corners(ox, oy, oyaw, ol, ow)):
            return round(k * step, 6)
    return None


def route_trajectory(ego: VehicleState, route: Path, step: float, n: int) -> list[tuple[float, float, float]]:
    """Ego poses along its planned ``route`` at its current speed, one per ``step``."""
    s0, _ = route.project(ego.x, ego.y)
    poses = []
    for k in range(n + 1):
        s = min(s0 + ego.v * k * step, route.length)
        x, y = route.point_at(s)
        poses.append((float(x), float(y), route.heading_at(s)))
    return poses


def _gap_soon(ego: VehicleState, o: ObstacleState, seconds: float, step: float = 0.25) -> float:
    """Smallest gap between the two bodies over the next ``seconds``, both moving straight on.

    A car overtaking in the next lane keeps a lane's width of gap, so it
    does not count as closing in, however fast it approaches from behind.
    """
    best = math.inf
    n = max(1, int(round(seconds / step)))
    for k in range(1, n + 1):
        dt = k * step
        ex = ego.x + ego.v * math.cos(ego.yaw) * dt
        ey = ego.y + ego.v * math.sin(ego.yaw) * dt
        ox = o.x + o.v * math.cos(o.yaw) * dt
        oy = o.y + o.v * math.sin(o.yaw) * dt
        best = min(best, box_distance(box_corners(ex, ey, ego.yaw, ego.length, ego.width),
                                      box_corners(ox, oy, o.yaw, o.length, o.width)))
    return best


def ego_yaw_rate(ego: VehicleState, params: VehicleParams) -> float:
    """Yaw rate of the kinematic bicycle at the currently applied steering angle."""
    beta = math.atan(params.lr / params.wheelbase * math.tan(ego.steer))
    return ego.v / params.lr * math.sin(beta)


# --------------------------------------------------------------- screener
class ObstacleScreener:
    """Labels every obstacle as irrelevant, static, low-risk or high-risk.

    Usage, once per planning loop::

        screener = ObstacleScreener(ego_params=sim.model.params)
        result = screener.update(sim.get_state())
        result.for_prediction     # high-risk obstacles + motion history
        result.for_reachability   # static + low-risk obstacles
    """

    def __init__(self, config: ScreeningConfig | None = None,
                 ego_params: VehicleParams | None = None):
        self.config = config or ScreeningConfig()
        self.ego_params = ego_params or VehicleParams()
        self.histories: dict[str, MotionHistory] = {}
        self._last_seen: dict[str, float] = {}
        self._high_until: dict[str, float] = {}

    def reset(self) -> None:
        self.histories.clear()
        self._last_seen.clear()
        self._high_until.clear()

    # -------------------------------------------------------------- main
    def update(self, state: WorldState, ego_route: Path | None = None) -> ScreeningResult:
        """Screen every obstacle in ``state``.

        ``ego_route`` is the path the ego intends to follow. When given, time
        to collision follows the ego along it at its current speed instead of
        extrapolating its current turn rate, which matters at junctions.
        """
        t0 = time.perf_counter()
        c = self.config
        now = state.time
        ego = state.ego
        ego_box = box_corners(ego.x, ego.y, ego.yaw, ego.length, ego.width)
        d_ego = reach_distance(ego.v, self.ego_params.max_accel, self.ego_params.max_speed, c.horizon)
        ego_traj = None
        if ego_route is not None:
            ego_traj = route_trajectory(ego, ego_route, c.ttc_step, int(round(c.ttc_horizon / c.ttc_step)))

        result = ScreeningResult(now)
        for o in state.obstacles:
            hist = None
            if o.kind != "static":
                hist = self.histories.get(o.id)
                if hist is None:
                    hist = self.histories[o.id] = MotionHistory(o.id, c.history_window)
                hist.add(now, o)
                self._last_seen[o.id] = now
            result.obstacles.append(self._screen(o, hist, now, ego, ego_box, d_ego, ego_traj))
        self._forget(now)
        result.compute_time = time.perf_counter() - t0
        return result

    def _screen(self, o: ObstacleState, hist: MotionHistory | None, now: float,
                ego: VehicleState, ego_box, d_ego: float, ego_traj=None) -> ScreenedObstacle:
        c = self.config
        gap = box_distance(ego_box, box_corners(o.x, o.y, o.yaw, o.length, o.width))

        # 1. worst-case reach
        if o.kind == "static":
            d_obs = 0.0
        else:
            d_obs = reach_distance(o.v, c.obstacle_max_accel, c.obstacle_max_speed, c.horizon)
        reach = d_ego + d_obs + c.reach_buffer
        if gap > reach:
            self._high_until.pop(o.id, None)
            return ScreenedObstacle(o, IRRELEVANT, f"gap {gap:.0f} m > reach {reach:.0f} m",
                                    gap, reach, history=hist)

        # 2. static or dynamic
        recent_speed = hist.max_speed(c.static_window) if hist else 0.0
        if o.kind == "static":
            return ScreenedObstacle(o, STATIC, "static object", gap, reach)
        stopped = (c.stopped_vehicles_static and hist.duration >= c.static_window - 1e-9
                   and recent_speed < c.static_speed)
        if stopped:
            self._high_until.pop(o.id, None)
            return ScreenedObstacle(o, STATIC, f"stopped for {c.static_window:.0f} s", gap, reach,
                                    recent_speed=recent_speed, history=hist)

        # 3. risk
        if c.ttc_use_turn_rate:
            e_rate = ego_yaw_rate(ego, self.ego_params)
            o_rate = hist.yaw_rate(c.turn_rate_window, c.turn_rate_fit)
        else:
            e_rate = o_rate = 0.0
        accel = hist.mean_accel(c.accel_window) if c.accel_window > 0 else o.accel
        o_eff = replace(o, accel=accel) if accel != o.accel else o
        ttc = time_to_collision(ego, o_eff, c.ttc_horizon, c.ttc_step, c.ttc_margin,
                                e_rate, o_rate, c.ttc_use_accel, c.max_turn, ego_traj)
        reasons = []
        if ttc is not None and ttc <= c.ttc_high:
            reasons.append(f"TTC {ttc:.1f} s")
        if gap < c.near_gap and o.v >= c.static_speed:
            reasons.append(f"close, {gap:.1f} m")
        elif (c.closing_time > 0 and gap < c.closing_gap and o.v >= c.static_speed
              and _gap_soon(ego, o, c.closing_time) < c.near_gap):
            reasons.append(f"closing in, {gap:.1f} m")
        if gap < c.manoeuvre_range:
            manoeuvres = []
            turn = hist.yaw_rate(c.turn_rate_window, c.turn_rate_fit)
            if abs(turn) > c.turn_rate_high and o.v >= c.static_speed:
                manoeuvres.append("turning")
            if accel < -c.hard_brake:
                manoeuvres.append("braking hard")
            if manoeuvres and c.manoeuvre_gate is not None and ttc is None and gap > c.manoeuvre_near:
                wide = time_to_collision(ego, o_eff, c.ttc_horizon, c.ttc_step, c.manoeuvre_gate / 2.0,
                                         e_rate, o_rate, c.ttc_use_accel, c.max_turn, ego_traj)
                if wide is None:
                    manoeuvres = []      # manoeuvring, but nowhere near the ego's path
            reasons.extend(manoeuvres)
        if reasons:
            self._high_until[o.id] = now + c.high_risk_hold
            label, reason = HIGH_RISK, ", ".join(reasons)
        elif now < self._high_until.get(o.id, -math.inf) - 1e-9:
            label, reason = HIGH_RISK, "held after recent risk"
        else:
            self._high_until.pop(o.id, None)
            label = LOW_RISK
            reason = "no conflict" if ttc is None else f"TTC {ttc:.1f} s"
        return ScreenedObstacle(o, label, reason, gap, reach, ttc, recent_speed, hist)

    def _forget(self, now: float) -> None:
        for oid in [k for k, t in self._last_seen.items() if now - t > self.config.forget_after]:
            self.histories.pop(oid, None)
            self._last_seen.pop(oid, None)
            self._high_until.pop(oid, None)
