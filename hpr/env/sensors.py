"""Sensor model: what the planner sees instead of perfect simulator truth.

Real perception is noisy and has limited range. ``SensorModel`` adds
Gaussian noise to obstacle positions, headings, speeds and accelerations,
drops obstacles beyond ``range`` and, optionally, misses a small share of
detections. With the defaults it changes nothing, so existing scenarios
behave as before. Noise comes from its own seeded generator, so runs are
repeatable.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from .obstacles import ObstacleState
from .vehicle import VehicleState


@dataclass
class SensorModel:
    pos_std: float = 0.0        # m, per axis
    yaw_std: float = 0.0        # rad
    speed_std: float = 0.0      # m/s
    accel_std: float = 0.0      # m/s^2
    range: float = math.inf     # obstacles further away than this are not reported (m)
    miss_rate: float = 0.0      # chance that an obstacle is missed on one reading
    seed: int = 0

    def __post_init__(self):
        self.reset()

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    @property
    def perfect(self) -> bool:
        return (self.pos_std == self.yaw_std == self.speed_std == self.accel_std == self.miss_rate == 0.0
                and math.isinf(self.range))

    def observe(self, ego: VehicleState, obstacles: list[ObstacleState]) -> list[ObstacleState]:
        if self.perfect:
            return obstacles
        g = self._rng.gauss
        out = []
        for o in obstacles:
            if math.hypot(o.x - ego.x, o.y - ego.y) > self.range:
                continue
            if self.miss_rate and self._rng.random() < self.miss_rate:
                continue
            if o.kind == "static":
                out.append(replace(o, x=o.x + g(0, self.pos_std), y=o.y + g(0, self.pos_std)))
                continue
            out.append(replace(o, x=o.x + g(0, self.pos_std), y=o.y + g(0, self.pos_std),
                               yaw=o.yaw + g(0, self.yaw_std), v=max(0.0, o.v + g(0, self.speed_std)),
                               accel=o.accel + g(0, self.accel_std)))
        return out


# a typical camera + radar setup: about 0.3 m position error, 80 m range
REALISTIC = dict(pos_std=0.3, yaw_std=0.03, speed_std=0.3, accel_std=0.5, range=80.0, miss_rate=0.02)
