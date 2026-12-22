"""Ego vehicle: kinematic bicycle model."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .geometry import wrap_angle


@dataclass
class VehicleParams:
    """Physical limits of the ego vehicle (defaults roughly a compact car)."""

    length: float = 4.5          # body length (m)
    width: float = 1.8           # body width (m)
    wheelbase: float = 2.7       # front axle to rear axle (m)
    lr: float = 1.35             # centre of mass to rear axle (m)
    max_steer: float = math.radians(35.0)   # front wheel angle limit (rad)
    max_steer_rate: float = math.radians(60.0)  # rad/s, keeps steering physical
    max_accel: float = 3.0       # m/s^2
    max_decel: float = 8.0       # m/s^2 (positive number)
    max_speed: float = 25.0      # m/s
    side_slip: float = 0.0       # rad the car drifts outwards in a bend per m/s^2 sideways (0: tyres that never slip)

    @property
    def lf(self) -> float:
        return self.wheelbase - self.lr


@dataclass
class VehicleState:
    """State of a vehicle at the centre of its body.

    ``yaw`` is the heading in radians measured from the +x axis, ``v`` the
    forward speed in m/s. ``steer`` and ``accel`` are the values actually applied
    on the last step (after limits).
    """

    x: float
    y: float
    yaw: float
    v: float
    length: float = 4.5
    width: float = 1.8
    steer: float = 0.0
    accel: float = 0.0

    def copy(self) -> "VehicleState":
        return replace(self)


class KinematicBicycle:
    """Kinematic bicycle model referenced at the centre of mass.

    Equations (beta is the slip angle at the centre of mass)::

        beta  = atan(lr / L * tan(delta))
        x'    = v cos(yaw + beta)
        y'    = v sin(yaw + beta)
        yaw'  = v / lr * sin(beta)
        v'    = a

    Integrated with simple Euler sub-steps, which is accurate enough at the
    simulator's step size (0.05 s by default).
    """

    def __init__(self, params: VehicleParams | None = None):
        self.params = params or VehicleParams()

    def slip_angle(self, steer: float) -> float:
        p = self.params
        return math.atan(p.lr / p.wheelbase * math.tan(steer))

    def step(self, state: VehicleState, steer_cmd: float, accel_cmd: float, dt: float,
             substeps: int = 2) -> VehicleState:
        p = self.params
        # actuator limits
        steer_cmd = max(-p.max_steer, min(p.max_steer, steer_cmd))
        max_ds = p.max_steer_rate * dt
        steer = state.steer + max(-max_ds, min(max_ds, steer_cmd - state.steer))
        accel = max(-p.max_decel, min(p.max_accel, accel_cmd))

        x, y, yaw, v = state.x, state.y, state.yaw, state.v
        h = dt / substeps
        beta = self.slip_angle(steer)
        for _ in range(substeps):
            x += v * math.cos(yaw + beta) * h
            y += v * math.sin(yaw + beta) * h
            yaw += v / p.lr * math.sin(beta) * h
            v = min(p.max_speed, max(0.0, v + accel * h))   # no reversing
        if state.v + accel * dt < 0.0:
            accel = -state.v / dt   # report the decel that was actually possible
        return VehicleState(x, y, wrap_angle(yaw), v, state.length, state.width, steer, accel)
