"""M2 Obstacle screening: drops obstacles that cannot reach the ego within the
planning horizon, labels the rest static, low-risk or high-risk, and keeps a
short motion history for every dynamic obstacle.

High-risk obstacles and their history go to M3 (``result.to_m3``); static and
low-risk obstacles go to M4 (``result.to_m4``).
"""

from .history import MotionHistory, MotionSample
from .screener import (HIGH_RISK, IRRELEVANT, LABELS, LOW_RISK, STATIC, ObstacleScreener,
                       ScreenedObstacle, ScreeningConfig, ScreeningResult, reach_distance,
                       time_to_collision)

__all__ = [
    "MotionHistory", "MotionSample", "ObstacleScreener", "ScreenedObstacle", "ScreeningConfig",
    "ScreeningResult", "reach_distance", "time_to_collision", "IRRELEVANT", "STATIC", "LOW_RISK",
    "HIGH_RISK", "LABELS",
]
