"""Adaptive reachability.

Turns screening and prediction into the areas the ego must avoid over the
planning horizon, one interval set per 0.2 s step, and checks ego
trajectories against them. How large each obstacle's set is adapts to its
risk label, its vehicle type, the learned margin of each of its likely
destinations and the prediction's failure state: static boxes, worst-case
sets along the lanes for low-risk vehicles, per-destination sets sized by
the learned margins for high-risk ones, and worst-case sets after
unexplained motion.

Entry point: ``Reachability.update(state, screening, prediction)``, then
``result.check(trajectories)`` and ``result.safe_region(k)``.
"""

from .geometry import body_cover, capsule_gap, segment_distance, swept_capsules
from .reachability import (CONSTANT_VELOCITY, CV, ENVELOPE, FREE, HYBRID, HYBRID_FIXED, HYBRID_FULL_WORST,
                           HYBRID_POOLED, KINDS, LANE, NEAR, POLICIES, PREDICTED, STATIC, STOPPED, WORST_CASE,
                           CheckResult, Occupancy, Reachability, ReachabilityConfig, ReachabilityPolicy,
                           ReachabilityResult, SafeRegion)
from .sets import DEFAULT_LIMITS, LaneReach, MotionLimits, kinematic_fan, limits_for

__all__ = [
    "Reachability", "ReachabilityConfig", "ReachabilityPolicy", "ReachabilityResult", "Occupancy", "CheckResult",
    "SafeRegion", "POLICIES", "HYBRID", "WORST_CASE", "CONSTANT_VELOCITY", "HYBRID_POOLED", "HYBRID_FIXED",
    "HYBRID_FULL_WORST", "KINDS", "STATIC", "STOPPED", "LANE", "FREE", "PREDICTED", "ENVELOPE", "NEAR", "CV",
    "MotionLimits", "DEFAULT_LIMITS", "limits_for", "LaneReach", "kinematic_fan", "body_cover", "capsule_gap",
    "segment_distance", "swept_capsules",
]
