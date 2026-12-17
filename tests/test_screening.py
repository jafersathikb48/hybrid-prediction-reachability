import math

import pytest

from hpr.env import (Goal, ObstacleState, ReferenceDriver, VehicleState, WorldState, ego_route,
                     make_scenario)
from hpr.screening import (HIGH_RISK, IRRELEVANT, LOW_RISK, STATIC, MotionHistory,
                           ObstacleScreener, ScreeningConfig, reach_distance, time_to_collision)


def car(id, x, y, yaw=0.0, v=0.0, accel=0.0, kind="vehicle"):
    return ObstacleState(id, kind, x, y, yaw, v, accel, 4.5, 1.8)


def world(t, obstacles, ego=None):
    ego = ego or VehicleState(0.0, 0.0, 0.0, 10.0)
    return WorldState(t, ego, obstacles, Goal(500.0, 0.0))


# ------------------------------------------------------------------ helpers
def test_reach_distance():
    assert reach_distance(10.0, 0.0, 25.0, 2.0) == pytest.approx(20.0)
    assert reach_distance(0.0, 2.0, 25.0, 3.0) == pytest.approx(9.0)
    # speed cap: 20 -> 25 m/s in 1 s, then 25 m/s for 1 s
    assert reach_distance(20.0, 5.0, 25.0, 2.0) == pytest.approx(22.5 + 25.0)
    assert reach_distance(30.0, 5.0, 25.0, 1.0) == pytest.approx(30.0)


def test_ttc_head_on():
    ego = VehicleState(0.0, 0.0, 0.0, 10.0)
    obs = car("o", 50.0, 0.0, yaw=math.pi, v=10.0)
    # bodies (4.5 m + 2 x 0.4 m margin each) touch when the centres are 5.3 m apart
    ttc = time_to_collision(ego, obs, horizon=6.0, step=0.1, margin=0.4)
    assert ttc == pytest.approx((50.0 - 5.3) / 20.0, abs=0.1)


def test_ttc_parallel_lanes_and_overlap():
    ego = VehicleState(0.0, 0.0, 0.0, 15.0)
    beside = car("o", 10.0, 3.5, v=10.0)
    assert time_to_collision(ego, beside) is None
    on_top = car("o", 1.0, 0.0, v=10.0)
    assert time_to_collision(ego, on_top) == 0.0


def test_ttc_uses_braking_and_turn_rate():
    ego = VehicleState(0.0, 0.0, 0.0, 12.0)
    lead = car("lead", 40.0, 0.0, v=12.0, accel=-7.0)
    assert time_to_collision(ego, lead, use_accel=False) is None
    assert time_to_collision(ego, lead, use_accel=True) is not None
    # a car in the next lane turning towards ours
    side = car("side", 15.0, 3.5, yaw=0.0, v=6.0)
    assert time_to_collision(ego, side, obs_yaw_rate=-0.3) is not None
    assert time_to_collision(ego, side, obs_yaw_rate=0.0) is None


# ------------------------------------------------------------------ labels
def test_far_obstacles_are_dropped_and_near_static_kept():
    s = ObstacleScreener()
    r = s.update(world(0.0, [car("far_static", 300.0, 0.0, kind="static"),
                             car("near_static", 40.0, 0.0, kind="static"),
                             car("far_car", 400.0, 0.0, yaw=math.pi, v=10.0)]))
    assert r.labels == {"far_static": IRRELEVANT, "near_static": STATIC, "far_car": IRRELEVANT}
    assert [o.id for o in r.dropped] == ["far_static", "far_car"]


def test_reach_check_is_worst_case():
    """An obstacle just inside the combined worst-case reach is kept, just outside dropped."""
    cfg = ScreeningConfig(horizon=4.0, reach_buffer=2.0, obstacle_max_accel=4.0)
    s = ObstacleScreener(cfg)
    ego = VehicleState(0.0, 0.0, 0.0, 10.0)
    reach = (reach_distance(10.0, s.ego_params.max_accel, s.ego_params.max_speed, 4.0)
             + reach_distance(5.0, 4.0, 25.0, 4.0) + 2.0)
    # centres 4.5 m further apart than the body gap
    inside = car("in", reach + 4.5 - 0.5, 0.0, yaw=math.pi, v=5.0)
    outside = car("out", -(reach + 4.5 + 0.5), 0.0, yaw=0.0, v=5.0)
    r = s.update(world(0.0, [inside, outside], ego))
    assert r.get("in").label != IRRELEVANT
    assert r.get("out").label == IRRELEVANT


def test_stopped_vehicle_becomes_static_then_dynamic_again():
    s = ObstacleScreener(ScreeningConfig(static_window=2.0))
    ego = VehicleState(0.0, 0.0, 0.0, 0.0)          # ego also stopped
    for k in range(11):                             # 0 .. 2.0 s
        r = s.update(world(k * 0.2, [car("stopped", 30.0, 3.5)], ego))
        if k < 10:
            assert r.get("stopped").label == LOW_RISK
    assert r.get("stopped").label == STATIC
    r = s.update(world(2.2, [car("stopped", 30.0, 3.5, v=1.0, accel=1.0)], ego))
    assert r.get("stopped").label == LOW_RISK


def test_following_is_low_risk_but_hard_braking_is_high_risk():
    s = ObstacleScreener()
    r = s.update(world(0.0, [car("lead", 25.0, 0.0, v=10.0)]))
    assert r.get("lead").label == LOW_RISK
    r = s.update(world(0.2, [car("lead", 27.0, 0.0, v=10.0, accel=-7.0)]))
    lead = r.get("lead")
    assert lead.label == HIGH_RISK and "braking hard" in lead.reason
    assert [o.id for o in r.for_prediction] == ["lead"] and r.for_reachability == []


def test_high_risk_is_held_for_a_while():
    s = ObstacleScreener(ScreeningConfig(high_risk_hold=1.0))
    s.update(world(0.0, [car("lead", 30.0, 0.0, v=10.0, accel=-7.0)]))
    r = s.update(world(0.6, [car("lead", 36.0, 0.0, v=10.0)]))
    assert r.get("lead").label == HIGH_RISK and r.get("lead").reason == "held after recent risk"
    r = s.update(world(1.2, [car("lead", 42.0, 0.0, v=10.0)]))
    assert r.get("lead").label == LOW_RISK


def test_every_obstacle_goes_to_exactly_one_place():
    s = ObstacleScreener()
    obstacles = [car("far", 500.0, 0.0, kind="static"), car("parked", 30.0, 3.5, kind="static"),
                 car("side", 20.0, 3.5, v=10.0), car("brake", 30.0, 0.0, v=10.0, accel=-6.0)]
    r = s.update(world(0.0, obstacles))
    ids_pred = {o.id for o in r.for_prediction}
    ids_reach = {o.id for o in r.for_reachability}
    ids_drop = {o.id for o in r.dropped}
    assert ids_pred == {"brake"} and ids_reach == {"parked", "side"} and ids_drop == {"far"}
    assert len(r.obstacles) == 4


# ----------------------------------------------------------------- history
def test_history_is_kept_for_every_dynamic_obstacle():
    s = ObstacleScreener(ScreeningConfig(history_window=1.0, forget_after=0.5))
    for k in range(10):
        t = k * 0.2
        r = s.update(world(t, [car("far_car", 400.0 + 10 * t, 0.0, v=10.0),
                               car("lead", 30.0 + 10 * t, 0.0, v=10.0),
                               car("parked", 30.0, 3.5, kind="static")]))
    assert r.get("far_car").label == IRRELEVANT
    h = r.get("far_car").history
    assert isinstance(h, MotionHistory) and h.duration == pytest.approx(1.0)
    assert len(h) == 6                               # 0.8 .. 1.8 s at 0.2 s
    assert r.get("parked").history is None and "parked" not in s.histories
    arr = r.get("lead").history.as_array()
    assert arr.shape == (6, 6) and arr[-1, 0] == pytest.approx(1.8)
    # forgotten once it has been gone longer than forget_after
    s.update(world(2.0, []))
    assert "lead" in s.histories
    s.update(world(2.6, []))
    assert s.histories == {}


def test_history_turn_rate():
    h = MotionHistory("o", window=2.0)
    for k in range(5):
        h.add(k * 0.1, car("o", k, 0.0, yaw=0.2 * k * 0.1, v=10.0))
    assert h.yaw_rate(0.4) == pytest.approx(0.2)
    h.add(0.4, car("o", 9, 9))                       # same instant is ignored
    assert len(h) == 5


# ---------------------------------------------------------------- scenarios
def screen_scenario(name, config=None):
    sim = make_scenario(name)
    driver = ReferenceDriver(ego_route(sim), cruise_speed=12.0, params=sim.model.params)
    screener = ObstacleScreener(config, ego_params=sim.model.params)
    log = []
    while not sim.done:
        state = sim.get_state()
        log.append(screener.update(state))
        sim.apply_control(*driver(state))
        for _ in range(sim.steps_per(0.2)):
            sim.step()
    return log


def first_time(log, obstacle_id, label):
    return next((r.time for r in log if r.labels.get(obstacle_id) == label), None)


def test_sudden_brake_scenario():
    log = screen_scenario("straight_sudden_brake")
    assert log[0].labels["lead"] == LOW_RISK
    t = first_time(log, "lead", HIGH_RISK)
    assert t is not None and 4.0 <= t <= 4.4          # the brake starts at 4 s
    assert first_time(log, "lead", STATIC) is not None  # stands still from about 5.7 s to 9 s
    assert first_time(log, "side", HIGH_RISK) is None   # next lane, same direction


def test_cut_in_scenario():
    log = screen_scenario("straight_cut_in")
    t = first_time(log, "cutter", HIGH_RISK)
    assert t is not None and 2.5 <= t <= 3.2          # the cut-in starts at 2.5 s
    assert first_time(log, "far_lane", HIGH_RISK) is None


def test_static_scenario_drops_far_objects_first():
    log = screen_scenario("straight_static")
    assert log[0].labels["barrier"] == IRRELEVANT
    assert log[0].labels["oncoming"] == IRRELEVANT
    assert first_time(log, "parked_car", STATIC) is not None
    # with a very long horizon nothing is dropped
    log = screen_scenario("straight_static", ScreeningConfig(horizon=20.0))
    assert all(not r.dropped for r in log)


@pytest.mark.parametrize("name", ["intersection_turns", "intersection_ego_turn"])
def test_intersection_scenarios_flag_crossing_traffic(name):
    log = screen_scenario(name)
    assert any(r.high_risk for r in log)
    assert max(r.compute_time for r in log) < 0.05


# ------------------------------------------------------- noise and junctions
def test_fitted_turn_rate_ignores_heading_noise():
    import random
    rng = random.Random(0)
    noisy, true = MotionHistory("n"), MotionHistory("t")
    for k in range(5):
        t = k * 0.2
        true.add(t, car("t", 10.0 * t, 0.0, yaw=0.3 * t, v=10.0))
        noisy.add(t, car("n", 10.0 * t, 0.0, yaw=rng.gauss(0.0, 0.03), v=10.0))
    assert true.yaw_rate(0.6, fit=True) == pytest.approx(0.3, abs=1e-6)
    errors = []
    for seed in range(200):
        rng = random.Random(seed)
        h = MotionHistory("n")
        for k in range(4):
            h.add(k * 0.2, car("n", 2.0 * k, 0.0, yaw=rng.gauss(0.0, 0.03), v=10.0))
        errors.append((abs(h.yaw_rate(0.6, fit=True)), abs(h.yaw_rate(0.4))))
    # 95th percentile of the turn rate a straight-driving car seems to have
    fitted = sorted(e[0] for e in errors)[int(0.95 * len(errors))]
    two_point = sorted(e[1] for e in errors)[int(0.95 * len(errors))]
    assert fitted < 0.7 * two_point


def test_turning_far_from_the_ego_path_is_not_high_risk():
    # a car turning away 20 m to the side never comes near the ego's path
    s = ObstacleScreener()
    for k in range(5):
        t = k * 0.2
        r = s.update(world(t, [car("away", 10.0, 20.0, yaw=math.pi / 2 + 0.4 * t, v=6.0)]))
    assert r.get("away").label == LOW_RISK
    basic = ObstacleScreener(ScreeningConfig(manoeuvre_gate=None))
    for k in range(5):
        t = k * 0.2
        r = basic.update(world(t, [car("away", 10.0, 20.0, yaw=math.pi / 2 + 0.4 * t, v=6.0)]))
    assert r.get("away").label == HIGH_RISK


def test_closing_in_from_the_side_is_high_risk_but_overtaking_is_not():
    ego = VehicleState(0.0, 0.0, 0.0, 3.0)
    only_closing = ScreeningConfig(ttc_high=0.0)        # switch the TTC rule off
    s = ObstacleScreener(only_closing)
    # a vehicle drifting into the side of the ego, 2 m away now
    r = s.update(world(0.0, [car("drift", 2.0, 4.0, yaw=-0.6, v=3.0)], ego))
    assert r.get("drift").label == HIGH_RISK and "closing in" in r.get("drift").reason
    # a car overtaking in the next lane, 1.7 m of side gap
    s = ObstacleScreener(only_closing)
    r = s.update(world(0.0, [car("pass", -3.0, 3.5, v=8.0)], ego))
    assert r.get("pass").label == LOW_RISK


def test_route_is_used_for_the_ego_path():
    from hpr.env.geometry import Path
    # the ego will turn left onto a road where a car is waiting; with only its
    # current heading the ego would seem to drive past it
    pts = [(x, 0.0) for x in range(0, 11)] + [(10.0, float(y)) for y in range(1, 31)]
    route = Path(pts)
    ego = VehicleState(0.0, 0.0, 0.0, 8.0)
    waiting = car("wait", 10.0, 22.0, yaw=-math.pi / 2, v=0.5)
    straight = ObstacleScreener().update(world(0.0, [waiting], ego))
    turning = ObstacleScreener().update(world(0.0, [waiting], ego), ego_route=route)
    assert straight.get("wait").ttc is None
    assert turning.get("wait").ttc is not None and turning.get("wait").label == HIGH_RISK
