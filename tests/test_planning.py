"""Planning and control: paths, speed profiles, the clearance table, the planner, the controller,
and the whole stack driving the scripted scenarios."""

import math

import numpy as np
import pytest

from hpr.env import (SCENARIOS, Goal, VehicleState, WorldState, four_way_intersection, make_scenario,
                     straight_road)
from hpr.env.obstacles import ObstacleState, StaticObstacle
from hpr.env.sim2d import Sim2D
from hpr.planning import (CLEAR, FAIL_SAFE, FALLBACK, DrivingStack, PathConfig, PathGenerator, Planner, PlannerConfig,
                          RouteReference, drive)
from hpr.planning.control import PurePursuit, SpeedPID, TrajectoryTracker
from hpr.planning.paths import CHANGE_LEFT, KEEP, NUDGE_LEFT, current_lane, lane_room, quintic
from hpr.planning.reference import conflicts
from hpr.planning.speed import Profile, SpeedConfig, emergency_family, failsafe, integrate, profile_family
from hpr.planning.table import BLOCKED, ClearanceTable, reach_band
from hpr.reachability import Reachability


def straight_setup(lane="E_0"):
    m = straight_road()
    route = m.lane_path([lane])
    return m, route


def world(ego, obstacles=(), t=0.0):
    return WorldState(t, ego, list(obstacles), Goal(245.0, ego.y))


def car(vid, x, y, v=0.0, yaw=0.0, length=4.5, width=1.8, kind="vehicle", vtype="car"):
    return ObstacleState(vid, kind, x, y, yaw, v, 0.0, length, width, vtype)


# ------------------------------------------------------------------ paths
def test_quintic_meets_its_end_conditions():
    c = quintic(0.5, 0.1, 0.02, 3.5, 20.0)
    u = np.array([0.0, 20.0])
    d = c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * (c[4] + u * c[5]))))
    d1 = c[1] + u * (2 * c[2] + u * (3 * c[3] + u * (4 * c[4] + u * 5 * c[5])))
    d2 = 2 * c[2] + u * (6 * c[3] + u * (12 * c[4] + u * 20 * c[5]))
    assert d[0] == pytest.approx(0.5) and d[1] == pytest.approx(3.5)
    assert d1[0] == pytest.approx(0.1) and abs(d1[1]) < 1e-9
    assert d2[0] == pytest.approx(0.02) and abs(d2[1]) < 1e-9


def test_reference_locates_and_places_poses():
    m, route = straight_setup()
    ref = RouteReference(m, route, ["E_0"])
    fr = ref.locate(50.0, 1.75 + 1.2, 0.05)
    assert fr.s == pytest.approx(50.0, abs=0.2)
    assert fr.d == pytest.approx(1.2, abs=0.05)
    xy, _ = ref.pose(np.array([50.0]), np.array([1.2]))
    assert np.allclose(xy[0], [50.0, 2.95], atol=0.1)
    # E_1 and E_2 are to the left of E_0 (towards +y), the oncoming lane W_0 to the right
    i = int(ref.index(50.0))
    assert ref.left_offsets[i] == pytest.approx((3.5, 7.0))
    assert ref.oncoming[i] == pytest.approx(-3.5)
    assert current_lane(ref, 50.0, 3.4) == 1


@pytest.mark.parametrize("radius", [2.0, 3.0, 6.0])
def test_turns_drawn_too_tight_to_steer_are_widened_only_where_needed(radius):
    """Road networks draw junction turns as a few straight pieces, some tighter than the car can
    steer (it manages about 0.26 1/m). The route is smoothed more only around such a bend."""
    from hpr.env.geometry import Path
    from hpr.planning.reference import drivable_polyline, smooth_polyline
    a = np.linspace(0.0, math.pi / 2.0, 7)
    corner = np.column_stack([radius * np.sin(a), radius * (1.0 - np.cos(a))])        # a 90 degree turn
    pts = np.vstack([np.column_stack([np.linspace(-40.0, -1.0, 40), np.zeros(40)]), corner,
                     np.column_stack([np.full(40, radius), radius + np.linspace(1.0, 40.0, 40)])])
    out = drivable_polyline(pts, max_curvature=0.21)
    line = Path(out)
    s = np.linspace(0.0, line.length, len(out))
    kappa = np.abs(line.curvature_many(s, ds=2.0))
    assert kappa.max() <= 0.215
    base = smooth_polyline(pts, 1.5, 0.5)
    if (np.abs(Path(base).curvature_many(np.linspace(0.0, Path(base).length, len(base)), ds=2.0)) <= 0.21).all():
        assert np.allclose(out, base)                    # drivable already: left as it is
    far = np.hypot(*(out - np.array([0.0, 0.0])).T) > 25.0
    assert np.abs(out[far] - base[far]).max() < 1e-6     # the straights away from the bend are untouched


def test_lane_room_and_junction_crossings():
    m, route = straight_setup()
    ref = RouteReference(m, route, ["E_0"])
    assert math.isinf(lane_room(ref, 10.0, 0))
    assert lane_room(ref, 10.0, 1) > 200.0               # the lane beside runs to the end of the road
    j = four_way_intersection()
    assert all(conflicts(j, lid) for lid, lane in j.lanes.items() if lane.in_junction)
    lanes = ["S_in_0", "J_S_N_0", "N_out_0"]
    ref = RouteReference(j, j.lane_path(lanes), lanes)
    assert ref.crossing.any() and not ref.crossing[: int(ref.index(30.0))].any()


def test_paths_start_at_the_ego_and_reach_their_targets():
    m, route = straight_setup()
    ref = RouteReference(m, route, ["E_0"])
    gen = PathGenerator(ref)
    paths = gen.generate(ref.locate(30.0, 1.75 + 0.4, 0.0), 10.0)
    kinds = [p.kind for p in paths]
    assert KEEP in kinds and CHANGE_LEFT in kinds and NUDGE_LEFT in kinds
    for p in paths:
        assert p.d[0] == pytest.approx(0.4, abs=1e-6)
        assert p.d[-1] == pytest.approx(p.target, abs=1e-6)
        assert not p.blocked.any()
        assert np.all(np.diff(p.sigma) > 0)
    change = next(p for p in paths if p.kind == CHANGE_LEFT)
    assert change.target == pytest.approx(3.5)


def test_no_nudges_or_lane_changes_away_from_the_route_near_a_junction():
    j = four_way_intersection(lanes_per_direction=2)
    lanes = ["S_in_0", "J_S_N_0", "N_out_0"]
    ref = RouteReference(j, j.lane_path(lanes), lanes)
    gen = PathGenerator(ref)
    s_junction = float(ref.s[np.argmax(ref.in_junction)])
    paths = gen.generate(ref.locate(*ref.xy[int(ref.index(s_junction - 15.0))], ref.heading[0]), 8.0)
    assert all(p.kind not in (NUDGE_LEFT, CHANGE_LEFT) for p in paths)


def test_the_route_end_and_a_lane_beside_it_that_runs_out_are_hard_stops():
    m, route = straight_setup()
    ref = RouteReference(m, route, ["E_0"])
    gen = PathGenerator(ref)
    cfg = gen.config
    paths = gen.generate(ref.locate(200.0, 1.75 + 3.5, 0.0), 8.0)     # a lane left of the route, 50 m to go
    side = next(p for p in paths if p.kind == KEEP and p.lane == 1)
    home = next(p for p in paths if p.kind == KEEP and p.lane == 0)
    # the lane beside stops where the move back to the route lane still fits before the road ends ...
    v_road = min(cfg.cruise_speed, float(ref.speed_limit[0]))
    stop = ref.goal_s - (cfg.plan_speed_share * v_road * cfg.change_time + 0.5 * gen.length)
    assert side.v_max[side.s >= stop].max() == 0.0 and side.v_max[side.s < stop - 5.0].min() > 1.0
    assert np.allclose(side.v_lane, home.v_lane)        # ... but waiting there still costs like any stop
    # the route lane goes on to the end of the route, with the body still on the road
    end = ref.goal_s - 0.5 * gen.length
    assert home.v_max[home.s >= end].max() == 0.0 and home.v_max[home.s < end - 5.0].min() > 1.0


def test_offset_paths_are_slowed_for_junctions_that_traffic_crosses():
    j = four_way_intersection()
    lanes = ["S_in_0", "J_S_N_0", "N_out_0"]
    ref = RouteReference(j, j.lane_path(lanes), lanes)
    cfg = PathConfig()
    path = PathGenerator(ref, cfg).generate(ref.locate(*ref.xy[5], ref.heading[5]), 11.0)[0]
    inside = ref.crossing[ref.index(path.s)]
    assert inside.any()
    assert path.v_max[inside].max() <= cfg.junction_speed + 1e-6
    assert path.no_rest[inside].all()


def test_stop_line_is_exact_and_the_clearance_before_the_junction_is_soft():
    j = four_way_intersection()
    lanes = ["S_in_0", "J_S_N_0", "N_out_0"]
    ref = RouteReference(j, j.lane_path(lanes), lanes)
    cfg = PathConfig()
    path = PathGenerator(ref, cfg).generate(ref.locate(*ref.xy[20], ref.heading[20]), 8.0)[0]
    line, strict = path.rest_line, path.rest_line_strict
    assert 0.0 < line < strict and strict - line == pytest.approx(cfg.rest_clearance, abs=0.05)
    assert not path.rests_in(line - 0.05) and path.rests_in(line + 0.05)
    assert not path.rests_in(line + 0.5, strict=True) and path.rests_in(strict + 0.05, strict=True)


# ------------------------------------------------------------------ speed
def test_profiles_respect_limits_and_never_reverse():
    sigma = np.arange(0.0, 200.0, 0.5)
    vmax = np.where(sigma < 60.0, 12.0, 5.0)
    specs = [Profile("full", 1.0, 2.0, 3.5, 4.0), Profile("stop", 0.0, 2.0, 3.5, 4.0, relative=False),
             Profile("stop at 20", 1.0, 2.0, 3.5, 4.0, stop_at=20.0)]
    pr = integrate(10.0, 0.0, sigma, vmax, specs, 4.0, 0.05)
    assert (pr.v >= -1e-9).all() and (np.diff(pr.sigma, axis=1) >= -1e-9).all()
    assert pr.v[1, -1] == pytest.approx(0.0, abs=1e-6)
    assert pr.sigma[2, -1] <= 20.0 + 0.2 and pr.v[2, -1] == pytest.approx(0.0, abs=1e-6)
    lim = np.interp(pr.sigma[0], sigma, vmax)
    assert (pr.v[0] <= lim + 0.3).all()
    fs = failsafe(pr, 0.2, 6.5, 20.0)
    assert (fs.v[:, -1] <= 1e-6).all()
    assert (fs.sigma <= pr.sigma + 1e-9).all()
    # emergency braking brakes at its limit at once (no easing towards zero)
    hard = integrate(10.0, 0.0, sigma, vmax, emergency_family(SpeedConfig())[:1], 4.0, 0.05)
    assert hard.sigma[0, -1] < 10.0 ** 2 / (2 * 8.0) + 10.0 * 0.15


def test_profile_family_has_speeds_crawls_and_stops():
    fam = profile_family(SpeedConfig(), 5.0, stops=[12.0])
    names = {p.name for p in fam}
    assert "stop" in names and any("crawl" in n for n in names) and any("stop in" in n for n in names)
    assert "keep speed" in names


# ------------------------------------------------------------ clearance table
def test_table_ignores_sets_while_the_ego_rests_and_blocks_marked_stations():
    m, route = straight_setup()
    ref = RouteReference(m, route, ["E_0"])
    path = PathGenerator(ref).generate(ref.locate(20.0, 1.75, 0.0), 0.0)[0]
    ego = VehicleState(20.0, 1.75, 0.0, 0.0)
    state = world(ego, [car("lead", 27.0, 1.75)])
    reach = Reachability(m).update(state, None, None)
    band = reach_band(0.0, reach.times, 3.0, 8.0, 16.7)
    tab = ClearanceTable(path, reach, band)
    K = reach.steps
    still = np.zeros((1, K + 1))
    clear, _ = tab.evaluate(still, np.zeros((1, K + 1)))
    assert np.isinf(clear).all()                    # standing still: nothing counts
    go = np.linspace(0.0, 15.0, K + 1)[None]
    clear, _ = tab.evaluate(go, np.full((1, K + 1), 4.0))
    assert clear.min() < 0.0                        # driving into the stopped car
    path.blocked[path.sigma >= 10.0] = True            # e.g. the path leaves the road at 10 m
    tab = ClearanceTable(path, reach, band)
    clear, _ = tab.evaluate(go, np.full((1, K + 1), 4.0))
    assert clear.min() == BLOCKED
    parked = np.full((1, K + 1), 12.0)
    clear, _ = tab.evaluate(parked, np.zeros((1, K + 1)))
    assert (clear == BLOCKED).all()                     # resting on a blocked station still counts


# ---------------------------------------------------------------- planner
def plan_once(m, route, lanes, ego, obstacles=(), t=0.0, stack=None):
    stack = stack or DrivingStack(m, route, lanes)
    plan = stack.plan(world(ego, obstacles, t))
    return plan, stack


def test_empty_road_is_clear_and_speeds_up_to_the_limit():
    m, route = straight_setup()
    plan, _ = plan_once(m, route, ["E_0"], VehicleState(10.0, 1.75, 0.0, 5.0))
    assert plan.status == CLEAR
    assert plan.path.kind == KEEP
    assert plan.v[-1] > 10.0


def test_stops_behind_a_parked_car_or_passes_it():
    m, route = straight_setup()
    parked = car("parked", 40.0, 1.75, kind="static", vtype="parked")
    plan, _ = plan_once(m, route, ["E_0"], VehicleState(10.0, 1.75, 0.0, 8.0), [parked])
    assert plan.status != FALLBACK
    end = plan.poses(np.array([plan.t[-1]]))[0]
    passing = abs(end[1] - 1.75) > 2.0
    assert passing or end[0] < 40.0 - 4.5           # either changes lane or stays behind it


def test_waiting_vehicles_give_way_to_an_ego_inside_the_junction():
    j = four_way_intersection()
    lanes = ["S_in_0", "J_S_N_0", "N_out_0"]
    route = j.lane_path(lanes)
    stack = DrivingStack(j, route, lanes)
    ref = stack.planner.ref
    i = int(np.argmax(ref.in_junction)) + 4         # a few metres into the junction
    ego = VehicleState(float(ref.xy[i, 0]), float(ref.xy[i, 1]), float(ref.heading[i]), 3.0)
    # a car waiting at the east arm's mouth, facing west, right next to the crossing
    east = j.lanes["E_in_0"].centerline
    x, y = east.point_at(east.length - 4.0)
    waiting = car("waiting", float(x), float(y), v=0.0, yaw=math.pi)
    plan = stack.plan(world(ego, [waiting]))
    assert "waiting" in plan.gives_way
    assert plan.status != FALLBACK and plan.v[-1] > 1.0


@pytest.mark.parametrize("v", [0.0, 1.0])
def test_an_ego_caught_in_a_junction_behind_a_queue_waits_there_as_a_fail_safe(v):
    j = four_way_intersection()
    lanes = ["S_in_0", "J_S_N_0", "N_out_0"]
    route = j.lane_path(lanes)
    stack = DrivingStack(j, route, lanes)
    ref = stack.planner.ref
    i = int(np.argmax(ref.in_junction)) + 8         # well inside the junction
    ego = VehicleState(float(ref.xy[i, 0]), float(ref.xy[i, 1]), float(ref.heading[i]), v)
    k = int(np.searchsorted(ref.s, ref.s[i] + 8.0))  # a queue standing just past the exit
    queue = car("queue", float(ref.xy[k, 0]), float(ref.xy[k, 1]), yaw=float(ref.heading[k]))
    plan = stack.plan(world(ego, [queue]))
    # stopping in a junction is never planned from outside it, but once in it there is nowhere else:
    # the ego may close up to the queue, as long as its fail-safe stop stays behind it
    assert plan.status == FAIL_SAFE
    assert plan.branch_v[-1] < 0.05 and plan.branch_sigma[-1] < 8.0 - 4.5


def test_an_ego_that_cannot_get_back_to_the_route_lane_never_drives_past_the_end_of_the_road():
    # roadworks close the route lane and the lane beside it up to the end of the road, and the ego is
    # two lanes over: it cannot reach the goal, so it has to wait, on the road
    m, route = straight_setup()
    works = [StaticObstacle(f"works_{lane}_{k}", x, y, length=25.0, width=2.0, label="barrier")
             for lane, y in enumerate((1.75, 5.25)) for k, x in enumerate((162.5, 187.5, 212.5, 237.5))]
    ego = VehicleState(120.0, 1.75 + 7.0, 0.0, 11.0)
    end = route.point_at(route.length - 2.0)
    sim = Sim2D(m, ego, Goal(float(end[0]), float(end[1])), works, max_time=40.0, route=route)
    xs = []
    ep = drive(sim, DrivingStack(m, route, ["E_0"]), on_plan=lambda state, plan, stack: xs.append(state.ego.x))
    assert not ep.collisions and ep.outcome == "timeout"
    assert sim.get_ego_state().v < 0.1
    assert max(xs) < route.length - 4.5 / 2.0          # the body never leaves the end of the road


def test_keeps_a_time_gap_behind_a_slower_car():
    m, route = straight_setup()
    lead = car("lead", 32.0, 1.75, v=8.0)
    plan, stack = plan_once(m, route, ["E_0"], VehicleState(10.0, 1.75, 0.0, 12.0), [lead])
    d = stack.planner.debug
    rows = np.array([r[0] for r in d["rows"]])
    follow = stack.planner._following(world(VehicleState(10.0, 1.75, 0.0, 12.0), [lead]), plan.paths, d["nom"], rows)
    keep = [i for i, (j, _) in enumerate(d["rows"]) if plan.paths[j].kind == KEEP and plan.paths[j].lane == 0]
    names = {d["specs"][i].name: follow[i] for i in keep}
    assert names["100% of speed limit"] > names["40% of speed limit"] > 0.0
    if plan.path.lane == 0:                             # not overtaking: it drops back
        assert plan.v[-1] < 10.0



@pytest.mark.parametrize("x", [47.0, 49.0])
def test_a_car_level_with_or_behind_the_ego_in_the_next_lane_gives_way(x):
    m, route = straight_setup()
    ego = VehicleState(50.0, 1.75, 0.0, 3.0)
    state = world(ego, [car("next", x, 5.25, v=3.0)])
    reach = Reachability(m).update(state)          # unscreened: worst case, lane changes included
    results = {}
    for on in (True, False):                       # (lane keeping off: this rule on its own)
        planner = Planner(m, route, ["E_0"], PlannerConfig(alongside=on, lane_keeping=False))
        plan = planner.plan(state, reach)
        d = planner.debug
        keep = [i for i, (j, _) in enumerate(d["rows"]) if plan.paths[j].kind == KEEP and plan.paths[j].lane == 0]
        over = [i for i, (j, _) in enumerate(d["rows"]) if plan.paths[j].lane != 0]
        clear = (d["clear_n"] >= planner.config.buffer).all(axis=1)
        results[on] = (plan, clear[keep].sum(), clear[over].sum())
    plan, keep_clear, over_clear = results[True]
    assert plan.status == CLEAR and plan.path.lane == 0 and plan.v[-1] > 5.0
    assert keep_clear > 0 and over_clear == 0      # moving over into its lane still sees it
    assert results[False][1] == 0                  # without the rule its lane-change set holds the ego



def keep_clear(m, route, state, reach, **cfg):
    planner = Planner(m, route, ["E_0"], PlannerConfig(alongside=False, **cfg))
    plan = planner.plan(state, reach)
    d = planner.debug
    keep = [i for i, (j, _) in enumerate(d["rows"]) if plan.paths[j].kind == KEEP and plan.paths[j].lane == 0]
    return int((d["clear_n"][keep] >= planner.config.buffer).all(axis=1).sum()), len(keep)


@pytest.mark.parametrize("other", [car("slow", 62.0, 5.25, v=1.0),
                                   car("bus", 64.0, 5.25, length=11.0, width=2.6, vtype="bus")])
def test_traffic_keeping_to_the_next_lane_does_not_hold_a_lane_keeping_path(other):
    m, route = straight_setup()
    state = world(VehicleState(50.0, 1.75, 0.0, 8.0), [other])
    reach = Reachability(m).update(state)          # unscreened: worst case, room to drift over the line
    clear, n = keep_clear(m, route, state, reach)
    assert clear == n > 0                          # its drift room stops at the ego's lane line
    assert keep_clear(m, route, state, reach, lane_keeping=False)[0] == 0


@pytest.mark.parametrize("tilt, held", [(0.0, False), (0.12, False), (0.2, True)])
def test_oncoming_traffic_keeping_to_its_lane_does_not_hold_a_lane_keeping_path(tilt, held):
    # 0.12 rad: a heading off by three times the sensor noise; 0.2 rad: swerving towards the ego's lane
    m, route = straight_setup()
    oncoming = car("on", 75.0, -1.75, v=10.0, yaw=math.pi - tilt)
    state = world(VehicleState(50.0, 1.75, 0.0, 10.0), [oncoming])
    reach = Reachability(m).update(state)
    clear, n = keep_clear(m, route, state, reach)
    assert (clear == 0) if held else (clear == n > 0)
    assert keep_clear(m, route, state, reach, lane_keeping=False)[0] == 0


@pytest.mark.parametrize("along", [0.5, 0.8])
def test_lanes_are_measured_where_the_sets_are_while_the_ego_turns(along):
    # mid-way through a left turn, the stations of the ego's path point between the two roads;
    # oncoming traffic on the road it turns into still keeps to its own lane
    m = four_way_intersection()
    ids = ["S_in_0", "J_S_W_0", "W_out_0"]
    route = m.lane_path(ids)
    turn = m.lanes["J_S_W_0"].centerline
    x, y = turn.point_at(along * turn.length)
    ego = VehicleState(x, y, turn.heading_at(along * turn.length), 4.0)
    state = WorldState(0.0, ego, [car("on", -40.0, 1.8, v=8.0)], Goal(-60.0, -1.7))
    reach = Reachability(m).update(state)
    counts = {}
    for on in (True, False):
        planner = Planner(m, route, ids, PlannerConfig(alongside=False, lane_keeping=on))
        plan = planner.plan(state, reach)
        d = planner.debug
        keep = [i for i, (j, _) in enumerate(d["rows"]) if plan.paths[j].kind == KEEP and plan.paths[j].lane == 0]
        counts[on] = (d["clear_n"][keep] >= planner.config.buffer).all(axis=1).mean()
    assert counts[True] > 0.9 and counts[False] < 0.2


def test_a_car_cutting_in_still_counts_for_a_lane_keeping_path():
    m, route = straight_setup()
    cutting = car("cut", 62.0, 4.6, v=6.0, yaw=-0.25)            # already heading into the ego's lane
    state = world(VehicleState(50.0, 1.75, 0.0, 8.0), [cutting])
    reach = Reachability(m).update(state)
    assert keep_clear(m, route, state, reach)[0] == 0


# ---------------------------------------------------------------- control
def test_pure_pursuit_and_pid_follow_a_line():
    m, route = straight_setup()
    stack = DrivingStack(m, route, ["E_0"])
    sim_ego = VehicleState(5.0, 1.75 + 0.8, 0.0, 6.0)
    from hpr.env.vehicle import KinematicBicycle
    model = KinematicBicycle(stack.params)
    tracker: TrajectoryTracker = stack.tracker
    plan = stack.plan(world(sim_ego))
    for k in range(80):                              # 4 s at 0.05 s, replanning every 0.2 s
        if k % 4 == 0:
            plan = stack.plan(world(sim_ego, t=k * 0.05))
        steer, accel = tracker(sim_ego, k * 0.05)
        sim_ego = model.step(sim_ego, steer, accel, 0.05)
    assert abs(sim_ego.y - 1.75) < 0.25
    assert sim_ego.v > 7.0
    assert isinstance(PurePursuit(), PurePursuit) and isinstance(SpeedPID(), SpeedPID)


# --------------------------------------------------------- closed loop
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scripted_scenarios_reach_the_goal_without_collision(name):
    sim = make_scenario(name)
    ep = drive(sim, DrivingStack.for_sim(sim))
    assert ep.outcome == "goal", (name, ep.outcome, ep.collisions)
    assert not ep.collisions
    assert ep.share(FALLBACK) < 0.2
