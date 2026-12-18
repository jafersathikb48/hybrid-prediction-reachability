"""Scripted obstacles: static objects and dynamic vehicles that follow a path.

Dynamic vehicles move along a reference path (a lane or a destination route)
with a speed controller, and timed events change what they do:

* ``SuddenBrake`` - hard braking at a given time
* ``SpeedChange`` - new cruise speed
* ``LaneChange``  - move to another path, used for cut-ins

Turning at an intersection is simply a vehicle whose path is a turn
destination. Each vehicle remembers its true destination so that evaluation can score
the predictions later; this is ground truth and is not part of what the
planner observes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import Path, blend_paths


@dataclass
class ObstacleState:
    """What the planner observes about one obstacle."""

    id: str
    kind: str            # "static" or "vehicle"
    x: float
    y: float
    yaw: float
    v: float
    accel: float
    length: float
    width: float
    vtype: str = "car"   # car, two_wheeler, auto_rickshaw, bus, truck; label for static objects

    def copy(self) -> "ObstacleState":
        return replace(self)


# ------------------------------------------------------------------ events
@dataclass
class SuddenBrake:
    t: float
    decel: float = 7.0
    to_speed: float = 0.0


@dataclass
class SpeedChange:
    t: float
    speed: float


@dataclass
class LaneChange:
    t: float
    target: Path
    length: float = 25.0
    new_destination: str | None = None


# --------------------------------------------------------------- obstacles
class Obstacle:
    id: str
    active: bool = True

    def update(self, t: float, dt: float) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def state(self) -> ObstacleState:  # pragma: no cover - interface
        raise NotImplementedError


class StaticObstacle(Obstacle):
    """A parked car, roadworks barrier, debris and so on."""

    def __init__(self, id: str, x: float, y: float, yaw: float = 0.0,
                 length: float = 4.5, width: float = 1.8, label: str = "parked_car"):
        self.id, self.label = id, label
        self.x, self.y, self.yaw, self.length, self.width = x, y, yaw, length, width
        self.active = True

    def update(self, t: float, dt: float) -> None:
        pass

    def state(self) -> ObstacleState:
        return ObstacleState(self.id, "static", self.x, self.y, self.yaw, 0.0, 0.0,
                             self.length, self.width, self.label)


class ScriptedVehicle(Obstacle):
    """A vehicle that follows ``path`` with a speed controller and timed events."""

    def __init__(self, id: str, path: Path, speed: float, s0: float = 0.0,
                 cruise_speed: float | None = None, events: list | None = None,
                 length: float = 4.5, width: float = 1.8, true_destination: str | None = None,
                 max_accel: float = 2.0, comfort_decel: float = 3.0, max_lat_accel: float = 2.5,
                 keep_distance: bool = False):
        self.id = id
        self.path = path
        self.s = s0
        self.v = speed
        self.accel = 0.0
        self.cruise_speed = speed if cruise_speed is None else cruise_speed
        self.events = sorted(events or [], key=lambda e: e.t)
        self.length, self.width = length, width
        self.true_destination = true_destination
        self.max_accel, self.comfort_decel, self.max_lat_accel = max_accel, comfort_decel, max_lat_accel
        self.active = True
        self._brake: SuddenBrake | None = None
        self.log: list[str] = []
        # keep_distance: brake for the ego when it is ahead on this vehicle's path (a following
        # driver); the simulator hands over the ego state as ``self.ego`` before each update
        self.keep_distance = keep_distance
        self.ego = None

    def _curve_speed_limit(self) -> float:
        """Slow down ahead of tight curves (keeps turns at a realistic speed)."""
        horizon = max(10.0, self.v * 3.0)
        limit = math.inf
        for ds in np.arange(0.0, horizon, 2.0):
            k = abs(self.path.curvature_at(self.s + ds, ds=2.0))
            if k > 1e-3:
                v_k = math.sqrt(self.max_lat_accel / k)
                # speed we may have now and still brake down to v_k comfortably
                limit = min(limit, math.sqrt(v_k**2 + 2.0 * self.comfort_decel * ds))
        return limit

    def _fire_events(self, t: float) -> None:
        while self.events and self.events[0].t <= t + 1e-9:
            e = self.events.pop(0)
            if isinstance(e, SuddenBrake):
                self._brake = e
                self.log.append(f"{t:.2f}s sudden brake")
            elif isinstance(e, SpeedChange):
                self.cruise_speed = e.speed
                self._brake = None
                self.log.append(f"{t:.2f}s speed -> {e.speed}")
            elif isinstance(e, LaneChange):
                self.path = blend_paths(self.path, e.target, self.s, e.length)
                self.s, _ = self.path.project(*self._xy())
                if e.new_destination:
                    self.true_destination = e.new_destination
                self.log.append(f"{t:.2f}s lane change")

    def _xy(self) -> np.ndarray:
        return self.path.point_at(self.s)

    def _follow_accel(self, time_gap: float = 1.2, min_gap: float = 2.0, max_decel: float = 8.0) -> float:
        """Intelligent Driver Model braking towards the ego when the ego is ahead on the path."""
        e = self.ego
        s_e, d_e = self.path.project_window(e.x, e.y, self.s, self.s + 60.0)
        if s_e <= self.s or abs(d_e) > (self.width + e.width) / 2.0 + 0.3:
            return math.inf
        gap = max(s_e - self.s - (self.length + e.length) / 2.0, 0.1)
        b = self.comfort_decel
        s_star = min_gap + self.v * time_gap + self.v * (self.v - e.v) / (2.0 * math.sqrt(self.max_accel * b))
        return max(-max_decel, -self.max_accel * (max(s_star, 0.0) / gap) ** 2)

    def update(self, t: float, dt: float) -> None:
        if not self.active:
            return
        self._fire_events(t)
        if self._brake is not None:
            a = -self._brake.decel if self.v > self._brake.to_speed else 0.0
            if self.v <= self._brake.to_speed + 1e-6:
                self.v = self._brake.to_speed
        else:
            target = min(self.cruise_speed, self._curve_speed_limit())
            a = max(-self.comfort_decel * 1.5, min(self.max_accel, 1.5 * (target - self.v)))
        if self.keep_distance and self.ego is not None:
            a = min(a, self._follow_accel())
        v_new = max(0.0, self.v + a * dt)
        self.accel = (v_new - self.v) / dt
        self.s += 0.5 * (self.v + v_new) * dt
        self.v = v_new
        if self.s >= self.path.length:
            self.active = False   # left the map

    def state(self) -> ObstacleState:
        x, y = self._xy()
        return ObstacleState(self.id, "vehicle", float(x), float(y), self.path.heading_at(self.s),
                             self.v, self.accel, self.length, self.width)
