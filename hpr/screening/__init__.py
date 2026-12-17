"""Obstacle screening: drops obstacles that cannot reach the ego within the
planning horizon, labels the rest static, low-risk or high-risk, and keeps a
short motion history for every dynamic obstacle.

High-risk obstacles and their history go to prediction (``result.for_prediction``); static and
low-risk obstacles go to reachability (``result.for_reachability``).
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
