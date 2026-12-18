"""Planning and control.

Every 0.2 s the planner builds candidate paths along the route (keep the
lane, nudge, change lanes, go back to the route lane, and, around a parked
car, the oncoming lane), gives each a family of speed profiles, and checks
every profile and its fail-safe braking branches against the reachable sets
on a station-time clearance table. The cheapest candidate of the safest tier
is chosen; when none is safe a fallback picks the option that meets a set
latest. At junctions it takes its turn by right of way and never stops with
its body inside the junction. While it keeps its lane, vehicles beside or
behind it in the next lanes, and the drifting room of traffic keeping to
other lanes, are theirs to manage (responsibility-sensitive safety).
Between planning steps, pure pursuit steers along the chosen path and a
PID controller tracks its speed.

Entry points: ``Planner.plan(state, reachability_result)``, and
``DrivingStack`` with ``drive(sim, stack)`` for the whole system.
"""

from .control import PIDConfig, PurePursuit, PurePursuitConfig, SpeedPID, TrajectoryTracker
from .paths import (CHANGE_LEFT, CHANGE_RIGHT, KEEP, NUDGE_LEFT, NUDGE_RIGHT, ONCOMING, CandidatePath, PathConfig,
                    PathGenerator, quintic)
from .planner import CLEAR, FAIL_SAFE, FALLBACK, HARD_BRAKE, STATUSES, CostWeights, Plan, Planner, PlannerConfig
from .reference import Frenet, RouteReference
from .speed import Profile, Profiles, SpeedConfig
from .stack import PLAN_PERIOD, DrivingStack, Episode, StepRecord, drive
from .table import ClearanceTable

__all__ = [
    "Planner", "PlannerConfig", "CostWeights", "Plan", "CLEAR", "FAIL_SAFE", "HARD_BRAKE", "FALLBACK", "STATUSES",
    "RouteReference", "Frenet", "PathGenerator", "PathConfig", "CandidatePath", "quintic",
    "KEEP", "NUDGE_LEFT", "NUDGE_RIGHT", "CHANGE_LEFT", "CHANGE_RIGHT", "ONCOMING",
    "Profile", "Profiles", "SpeedConfig", "ClearanceTable",
    "PurePursuit", "PurePursuitConfig", "SpeedPID", "PIDConfig", "TrajectoryTracker",
    "DrivingStack", "drive", "Episode", "StepRecord", "PLAN_PERIOD",
]
