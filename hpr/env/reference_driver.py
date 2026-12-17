"""A deliberately simple driver used only to exercise and demo the environment.

It follows the ego route with pure pursuit and keeps a gap to whatever is in
its path with the Intelligent Driver Model. It does not predict, does not
use reachability and never swerves, so it is *not* the planner (see ``hpr.planning``).
It gives later modules a baseline to beat.
"""

from __future__ import annotations

import math

from .geometry import Path
from .interface import WorldState
from .vehicle import VehicleParams


class ReferenceDriver:
    def __init__(self, route: Path, cruise_speed: float = 12.0,
                 params: VehicleParams | None = None, time_gap: float = 1.5,
                 min_gap: float = 2.5, comfort_decel: float = 3.0, max_lat_accel: float = 2.5):
        self.route = route
        self.cruise_speed = cruise_speed
        self.p = params or VehicleParams()
        self.time_gap, self.min_gap = time_gap, min_gap
        self.comfort_decel, self.max_lat_accel = comfort_decel, max_lat_accel

    # ----------------------------------------------------------- steering
    def steer(self, state: WorldState) -> float:
        e = state.ego
        s, _ = self.route.project(e.x, e.y)
        lookahead = max(4.0, 0.8 * e.v + 2.0)
        tx, ty = self.route.point_at(s + lookahead)
        # pure pursuit on the rear axle
        rx = e.x - self.p.lr * math.cos(e.yaw)
        ry = e.y - self.p.lr * math.sin(e.yaw)
        alpha = math.atan2(ty - ry, tx - rx) - e.yaw
        ld = math.hypot(tx - rx, ty - ry)
        return math.atan2(2.0 * self.p.wheelbase * math.sin(alpha), max(ld, 1e-3))

    # -------------------------------------------------------------- speed
    def _desired_speed(self, s: float, v: float) -> float:
        v_des = self.cruise_speed
        for ds in range(0, int(max(15.0, v * 3.0)), 2):
            k = abs(self.route.curvature_at(s + ds, ds=2.0))
            if k > 1e-3:
                v_k = math.sqrt(self.max_lat_accel / k)
                v_des = min(v_des, math.sqrt(v_k**2 + 2.0 * self.comfort_decel * ds))
        # stop at the end of the route
        remaining = self.route.length - s
        v_des = min(v_des, math.sqrt(max(0.0, 2.0 * self.comfort_decel * (remaining - 1.0))))
        return max(v_des, 0.0)

    def lead_vehicle(self, state: WorldState, margin: float = 0.5):
        """Closest obstacle ahead that overlaps the route (with ``margin`` m to spare)."""
        e = state.ego
        s_e, _ = self.route.project(e.x, e.y)
        best = None
        for o in state.obstacles:
            s_o, d_o = self.route.project(o.x, o.y)
            if s_o <= s_e or abs(d_o) > (e.width + o.width) / 2.0 + margin:
                continue
            gap = s_o - s_e - (e.length + o.length) / 2.0
            if best is None or gap < best[0]:
                best = (gap, o)
        return best

    def accel(self, state: WorldState) -> float:
        e = state.ego
        s, _ = self.route.project(e.x, e.y)
        v0 = max(self._desired_speed(s, e.v), 0.1)
        a_max, b = self.p.max_accel, self.comfort_decel
        a = a_max * (1.0 - (e.v / v0) ** 4) if e.v <= v0 else -b * (1.0 - (v0 / e.v) ** 2)
        lead = self.lead_vehicle(state)
        if lead is not None:
            gap, o = lead
            dv = e.v - o.v
            s_star = self.min_gap + e.v * self.time_gap + e.v * dv / (2.0 * math.sqrt(a_max * b))
            a -= a_max * (max(s_star, 0.0) / max(gap, 0.1)) ** 2
        return max(-self.p.max_decel, min(self.p.max_accel, a))

    def __call__(self, state: WorldState) -> tuple[float, float]:
        return self.steer(state), self.accel(state)
