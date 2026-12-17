"""M2 Obstacle screening. Drops obstacles that cannot matter and labels the rest static, low-risk or high-risk.

Work in progress: only the motion history is in place so far.
"""

from .history import MotionHistory, MotionSample

__all__ = ["MotionHistory", "MotionSample"]
