"""Prediction failures: telling them apart, and a different response for each.

Every step, the vehicle's newly observed position is checked against the
predictions made for it ``check_lags`` steps ago. A prediction *misses*
when the vehicle is further than ``miss_slack`` metres outside a margin.
Margins are meant to be missed now and then (``alpha`` of the time), so a
failure is declared only when misses repeat (``persist`` of the last
``window`` checks) or one miss is gross (more than ``gross`` times the margin).
What kind of failure it is depends on which prediction still covers the
vehicle:

========== ================================================ =====================================
Type       What happened                                    Response
========== ================================================ =====================================
intent     outside the most likely destination's margin,    widen the destination set to every
           inside another destination's margin               candidate; let the Bayesian filter
                                                             switch faster; slightly larger
                                                             personal margin
speed      on one of the predicted paths, but braking or     stretch every mode along its path,
           speeding up unlike the prediction (sudden         from hard braking to full
           brake, sudden start): its measured speed is       acceleration (longitudinal envelope);
           off the predicted speed, or it is outside every   larger personal margin
           margin while still on a predicted path
behaviour  outside every margin and off every predicted     stop trusting prediction for this
           path: an unmapped manoeuvre, a swerve, wrong-     vehicle: reachability uses its full
           way driving, driving off the lane map            worst-case set; much larger personal
                                                             margin
tracking   too little history yet, or the track jumped      reachability's worst-case set until
           (sensor glitch, two vehicles swapped)             the history is long enough
========== ================================================ =====================================

Each response lasts ``hold`` seconds after the last miss of that type.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

INTENT = "intent"
SPEED = "speed"
BEHAVIOUR = "behaviour"
TRACKING = "tracking"
FAILURE_TYPES = (INTENT, SPEED, BEHAVIOUR, TRACKING)
SEVERITY = {None: 0, INTENT: 1, SPEED: 2, BEHAVIOUR: 3, TRACKING: 3}


@dataclass(frozen=True)
class FailureConfig:
    check_lags: tuple = (3, 6)       # check predictions made 0.6 s and 1.2 s ago
    speed_lags: tuple = (2, 3)       # and the speed predicted 0.4 s and 0.6 s ago
    speed_jump: float = 1.0          # m/s: speed off by more than this ...
    speed_jump_rate: float = 2.0     # ... plus this per second of lag counts as a speed miss
    miss_slack: float = 0.3          # m outside the margin before it counts as a miss
    persist: int = 2                 # misses of a type within the last ...
    window: int = 3                  # ... checks to declare a failure
    gross: float = 2.0               # a miss by more than this many margins counts at once
    on_path: float = 1.0             # sideways distance (m) that still counts as "on the path"
    hold: dict = None                # seconds each response lasts
    widen_switch_rate: float = 0.15  # filter switch rate during an intent failure
    scale_bump: dict = None          # personal margin factor applied at a failure
    bump_decay: float = 3.0          # s, time constant for the bump to fade
    min_history: float = 0.6         # s of track before prediction is trusted
    jump: float = 3.0                # m beyond what the speed explains: the track jumped
    envelope_accel: tuple = (-7.0, 2.5)   # m/s^2: along-path stretch for speed failures
    responses: bool = True           # False: detect only (for comparisons)

    def __post_init__(self):
        if self.hold is None:
            object.__setattr__(self, "hold", {INTENT: 2.0, SPEED: 2.0, BEHAVIOUR: 3.0, TRACKING: 0.0})
        if self.scale_bump is None:
            object.__setattr__(self, "scale_bump", {INTENT: 1.2, SPEED: 1.3, BEHAVIOUR: 2.0, TRACKING: 1.0})


def mode_distance(xy: np.ndarray, s_pred: np.ndarray, along: np.ndarray | None, path, k: int,
                  x: float, y: float) -> tuple[float, float]:
    """Distance from (x, y) to a predicted mode's centre at step ``k``, and its sideways
    distance from the mode's path. With ``along`` (an interval of arc length per
    step) the centre is the whole stretch of path between the two ends."""
    lo, hi = float(s_pred[k]) - 15.0, float(s_pred[k]) + 15.0
    if along is not None:
        lo = min(lo, float(along[k, 0]) - 5.0)
        hi = max(hi, float(along[k, 1]) + 5.0)
    s, e = path.path.project_window(x, y, lo, hi)
    if along is None:
        return float(np.hypot(xy[k, 0] - x, xy[k, 1] - y)), abs(e)
    a, b = along[k]
    ds = max(0.0, a - s, s - b)
    return float(np.hypot(ds, e)), abs(e)


def classify(top_d: float, top_m: float, set_hits: bool, any_hit: bool, near_path: bool) -> str | None:
    """Failure type of one check (None when the most likely mode covers the vehicle)."""
    if top_d <= top_m:
        return None
    if any_hit or set_hits:
        return INTENT
    return SPEED if near_path else BEHAVIOUR


__all__ = ["INTENT", "SPEED", "BEHAVIOUR", "TRACKING", "FAILURE_TYPES", "SEVERITY", "FailureConfig",
           "mode_distance", "classify"]
