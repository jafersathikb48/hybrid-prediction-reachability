"""Ready-made test scenarios.

Each function returns a configured ``Sim2D``. Get the list with
``SCENARIOS`` or build one by name with ``make_scenario(name)``.
"""

from __future__ import annotations

from typing import Callable

from .interface import Goal
from .lane_map import LaneMap
from .maps import four_way_intersection, straight_road
from .obstacles import LaneChange, ScriptedVehicle, SpeedChange, StaticObstacle, SuddenBrake
from .sim2d import Sim2D
from .vehicle import VehicleState


def state_on_lane(lane_map: LaneMap, lane_id: str, s: float, v: float) -> VehicleState:
    """A vehicle state placed on a lane centreline at arc length ``s``, facing along it."""
    lane = lane_map.lane(lane_id)
    x, y = lane.centerline.point_at(s)
    return VehicleState(float(x), float(y), lane.centerline.heading_at(s), v)


def _goal(lane_map: LaneMap, destination_id: str) -> Goal:
    path = lane_map.destinations[destination_id].path
    x, y = path.point_at(path.length - 2.0)
    return Goal(float(x), float(y), destination_id)


def _lane_change_id(lane_map: LaneMap, from_lane: str, to_lane: str) -> str:
    return next(d.id for d in lane_map.destinations_from(from_lane) if d.lane_ids[-1] == to_lane)


def ego_route(sim: Sim2D):
    """Reference path for the ego: the scenario's route, else its goal destination's path."""
    if getattr(sim, "route", None) is not None:
        return sim.route
    return sim.lane_map.destinations[sim.goal.destination_id].path


# ---------------------------------------------------------------- straight road
def straight_static(traffic_side: str = "left") -> Sim2D:
    """Parked car in the ego lane and a barrier in the next lane."""
    m = straight_road(traffic_side=traffic_side)
    ego = state_on_lane(m, "E_1", 10.0, 10.0)
    p1 = m.lane("E_1").centerline.point_at(90.0)
    p2 = m.lane("E_2").centerline.point_at(140.0)
    obstacles = [
        StaticObstacle("parked_car", float(p1[0]), float(p1[1]), 0.0),
        StaticObstacle("barrier", float(p2[0]), float(p2[1]), 0.0, length=1.0, width=2.0, label="barrier"),
        ScriptedVehicle("oncoming", m.lane("W_0").centerline, 11.0, s0=40.0,
                        true_destination="W_0:straight"),
    ]
    return Sim2D(m, ego, _goal(m, "E_1:straight"), obstacles, max_time=25.0, name="straight_static")


def straight_sudden_brake(traffic_side: str = "left") -> Sim2D:
    """Lead vehicle brakes hard (7 m/s^2) to a stop at t = 4 s, then drives off at t = 9 s."""
    m = straight_road(traffic_side=traffic_side)
    ego = state_on_lane(m, "E_1", 10.0, 12.0)
    obstacles = [
        ScriptedVehicle("lead", m.lane("E_1").centerline, 12.0, s0=40.0,
                        events=[SuddenBrake(t=4.0, decel=7.0), SpeedChange(t=9.0, speed=12.0)],
                        true_destination="E_1:straight"),
        ScriptedVehicle("side", m.lane("E_0").centerline, 13.0, s0=25.0,
                        true_destination="E_0:straight"),
        ScriptedVehicle("oncoming", m.lane("W_0").centerline, 12.0, s0=60.0,
                        true_destination="W_0:straight"),
    ]
    return Sim2D(m, ego, _goal(m, "E_1:straight"), obstacles, max_time=35.0, name="straight_sudden_brake")


def straight_cut_in(traffic_side: str = "left") -> Sim2D:
    """A slower vehicle in the next lane cuts into the ego lane at t = 2.5 s."""
    m = straight_road(traffic_side=traffic_side)
    ego = state_on_lane(m, "E_1", 10.0, 14.0)
    cut_dest = _lane_change_id(m, "E_0", "E_1")
    obstacles = [
        ScriptedVehicle("cutter", m.lane("E_0").centerline, 10.0, s0=45.0,
                        events=[LaneChange(t=2.5, target=m.lane("E_1").centerline, length=22.0,
                                           new_destination=cut_dest),
                                SpeedChange(t=6.0, speed=12.0)],
                        true_destination="E_0:straight"),
        ScriptedVehicle("far_lane", m.lane("E_2").centerline, 15.0, s0=0.0,
                        true_destination="E_2:straight"),
    ]
    return Sim2D(m, ego, _goal(m, "E_1:straight"), obstacles, max_time=30.0, name="straight_cut_in")


# ---------------------------------------------------------------- intersection
def intersection_turns(traffic_side: str = "left") -> Sim2D:
    """Ego goes straight through a 4-way junction while others turn and cross.

    With left-hand traffic the oncoming vehicle's right turn crosses the ego
    path; the east vehicle crosses straight ahead of the ego, and the west
    vehicle turns left without conflict. Timings are set so the simple
    reference driver gets through; the planner will be tested on harder variants.
    """
    m = four_way_intersection(traffic_side=traffic_side)
    turn_across = "right" if traffic_side == "left" else "left"
    turn_free = "left" if traffic_side == "left" else "right"
    ego = state_on_lane(m, "S_in_0", 5.0, 10.0)

    def route_vehicle(vid: str, dest: str, speed: float, s0: float, **kw) -> ScriptedVehicle:
        return ScriptedVehicle(vid, m.destinations[dest].path, speed, s0=s0, true_destination=dest, **kw)

    parked = m.lane("W_out_0").centerline.point_at(35.0)
    obstacles = [
        route_vehicle("cross_E", "E_in_0:straight", 10.0, s0=35.0),
        route_vehicle("oncoming_turn", f"N_in_0:{turn_across}", 7.0, s0=0.0),
        route_vehicle("west_turn", f"W_in_0:{turn_free}", 8.0, s0=30.0),
        route_vehicle("late_cross", "W_in_0:straight", 6.0, s0=0.0),
        StaticObstacle("parked_car", float(parked[0]), float(parked[1]),
                       m.lane("W_out_0").centerline.heading_at(35.0)),
    ]
    return Sim2D(m, ego, _goal(m, "S_in_0:straight"), obstacles, max_time=25.0, name="intersection_turns")


def intersection_ego_turn(traffic_side: str = "left") -> Sim2D:
    """Ego takes the turn across oncoming traffic; another vehicle follows it in (and brakes
    for the ego if it has to wait)."""
    m = four_way_intersection(traffic_side=traffic_side)
    turn_across = "right" if traffic_side == "left" else "left"
    ego = state_on_lane(m, "S_in_0", 15.0, 9.0)
    obstacles = [
        ScriptedVehicle("oncoming", m.destinations["N_in_0:straight"].path, 10.0, s0=0.0,
                        true_destination="N_in_0:straight"),
        ScriptedVehicle("follower", m.destinations["S_in_0:straight"].path, 9.0, s0=0.0,
                        true_destination="S_in_0:straight", events=[SpeedChange(t=0.0, speed=8.0)],
                        keep_distance=True),
    ]
    return Sim2D(m, ego, _goal(m, f"S_in_0:{turn_across}"), obstacles, max_time=25.0,
                 name="intersection_ego_turn")


SCENARIOS: dict[str, Callable[..., Sim2D]] = {
    "straight_static": straight_static,
    "straight_sudden_brake": straight_sudden_brake,
    "straight_cut_in": straight_cut_in,
    "intersection_turns": intersection_turns,
    "intersection_ego_turn": intersection_ego_turn,
}


def make_scenario(name: str, **kwargs) -> Sim2D:
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    return SCENARIOS[name](**kwargs)
