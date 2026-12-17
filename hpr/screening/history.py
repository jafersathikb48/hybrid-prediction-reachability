"""Short motion history kept for every dynamic obstacle.

Screening records each vehicle on every screening call, whatever its label, so that
when a vehicle turns high-risk, prediction already has its recent track and can start
predicting at once instead of waiting to collect data.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from hpr.env import ObstacleState
from hpr.env.geometry import wrap_angle


@dataclass(frozen=True)
class MotionSample:
    t: float
    x: float
    y: float
    yaw: float
    v: float
    accel: float


class MotionHistory:
    """Samples of one obstacle over the last ``window`` seconds (oldest first)."""

    COLUMNS = ("t", "x", "y", "yaw", "v", "accel")

    def __init__(self, obstacle_id: str, window: float = 3.0):
        self.id = obstacle_id
        self.window = window
        self.samples: deque[MotionSample] = deque()

    def add(self, t: float, o: ObstacleState) -> None:
        if self.samples and t <= self.samples[-1].t + 1e-9:
            return   # same instant seen twice
        self.samples.append(MotionSample(t, o.x, o.y, o.yaw, o.v, o.accel))
        while self.samples and self.samples[0].t < t - self.window - 1e-9:
            self.samples.popleft()

    # ------------------------------------------------------------- queries
    def __len__(self) -> int:
        return len(self.samples)

    @property
    def last(self) -> MotionSample | None:
        return self.samples[-1] if self.samples else None

    @property
    def duration(self) -> float:
        """Time covered by the stored samples (s)."""
        return self.samples[-1].t - self.samples[0].t if len(self.samples) > 1 else 0.0

    def recent(self, seconds: float) -> list[MotionSample]:
        if not self.samples:
            return []
        t_end = self.samples[-1].t
        return [s for s in self.samples if s.t >= t_end - seconds - 1e-9]

    def max_speed(self, seconds: float) -> float:
        r = self.recent(seconds)
        return max(s.v for s in r) if r else 0.0

    def yaw_rate(self, seconds: float = 0.4, fit: bool = False) -> float:
        """Turn rate (rad/s) over the last ``seconds``; 0 with too little data.

        With ``fit`` the rate is the least-squares slope of the heading over
        all samples in the window, which is far less sensitive to heading
        noise from a real sensor than the end-to-end difference.
        """
        r = self.recent(seconds)
        if len(r) < 2 or r[-1].t - r[0].t < 1e-6:
            return 0.0
        if not fit or len(r) < 3:
            return wrap_angle(r[-1].yaw - r[0].yaw) / (r[-1].t - r[0].t)
        t = np.array([s.t for s in r])
        yaw = np.unwrap([s.yaw for s in r])
        t = t - t.mean()
        return float(np.dot(t, yaw - yaw.mean()) / np.dot(t, t))

    def mean_accel(self, seconds: float = 0.4) -> float:
        """Average reported acceleration over the last ``seconds`` (m/s^2)."""
        r = self.recent(seconds)
        return sum(s.accel for s in r) / len(r) if r else 0.0

    def as_array(self) -> np.ndarray:
        """``(N, 6)`` array with columns t, x, y, yaw, v, accel."""
        if not self.samples:
            return np.zeros((0, 6))
        return np.array([[s.t, s.x, s.y, s.yaw, s.v, s.accel] for s in self.samples])

    def copy(self) -> "MotionHistory":
        h = MotionHistory(self.id, self.window)
        h.samples = deque(self.samples)
        return h

    def __repr__(self) -> str:
        return f"MotionHistory({self.id!r}, {len(self)} samples, {self.duration:.1f} s)"
