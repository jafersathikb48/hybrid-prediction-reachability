import math

import pytest

from hpr.env import (SCENARIOS, Goal, LaneChange, ReferenceDriver, ScriptedVehicle, Sim2D,
                     SimulatorInterface, StaticObstacle, SuddenBrake, VehicleState, ego_route,
                     four_way_intersection, make_scenario, straight_road)


def drive(sim, driver=None, period=0.2):
    while not sim.done:
        if driver:
            sim.apply_control(*driver(sim.get_state()))
        for _ in range(sim.steps_per(period)):
            sim.step()
    return sim.last_result


def test_sim2d_implements_interface():
    sim = make_scenario("straight_static")
    assert isinstance(sim, SimulatorInterface)
    st = sim.get_state()
    assert st.time == 0.0 and st.ego.v > 0 and len(st.obstacles) == 3
    assert sim.get_map() is sim.lane_map
    assert sim.steps_per(0.2) == 4


def test_get_state_returns_copies():
    sim = make_scenario("straight_static")
    st = sim.get_state()
    st.ego.x += 100.0
    st.obstacles[0].x += 100.0
    st2 = sim.get_state()
    assert st2.ego.x != st.ego.x and st2.obstacles[0].x != st.obstacles[0].x


def test_apply_control_rejects_nan():
    sim = make_scenario("straight_static")
    with pytest.raises(ValueError):
        sim.apply_control(float("nan"), 0.0)


def test_collision_with_static_obstacle_is_detected():
    m = straight_road()
    y = m.lane("E_1").centerline.start[1]
    sim = Sim2D(m, VehicleState(0.0, y, 0.0, 10.0), Goal(200.0, y),
                [StaticObstacle("box", 30.0, y)])
    sim.apply_control(0.0, 0.0)
    r = drive(sim)
    assert r.collision and r.collided_with == ["box"]
    assert 2.0 < r.time < 3.0   # about 25.5 m at 10 m/s


def test_reset_restores_initial_state():
    sim = make_scenario("straight_sudden_brake")
    x0 = sim.get_state().ego.x
    for _ in range(50):
        sim.step()
    assert sim.get_state().ego.x > x0
    st = sim.reset()
    assert st.ego.x == x0 and st.time == 0.0 and len(sim.history) == 1


def test_sudden_brake_vehicle_stops():
    m = straight_road()
    v = ScriptedVehicle("lead", m.lane("E_1").centerline, 12.0, s0=0.0,
                        events=[SuddenBrake(t=1.0, decel=7.0)])
    t, dt, speeds = 0.0, 0.05, []
    while t < 4.0:
        v.update(t, dt)
        speeds.append(v.v)
        t += dt
    assert speeds[10] == pytest.approx(12.0, abs=0.01)      # before the event
    assert speeds[-1] == 0.0
    decels = [(a - b) / dt for a, b in zip(speeds, speeds[1:])]
    assert max(decels) <= 7.0 + 1e-6


def test_cut_in_ends_in_target_lane():
    m = straight_road()
    v = ScriptedVehicle("cut", m.lane("E_0").centerline, 10.0, s0=20.0,
                        events=[LaneChange(t=1.0, target=m.lane("E_1").centerline, length=20.0,
                                           new_destination="E_0:lane_change_left")])
    t = 0.0
    while t < 6.0:
        v.update(t, 0.05)
        t += 0.05
    st = v.state()
    target_y = m.lane("E_1").centerline.start[1]
    assert st.y == pytest.approx(target_y, abs=0.05)
    assert st.yaw == pytest.approx(0.0, abs=0.01)
    assert v.true_destination == "E_0:lane_change_left"


def test_turning_vehicle_follows_route_and_slows():
    m = four_way_intersection()
    dest = m.destinations["N_in_0:left"]      # tight turn in left-hand traffic
    v = ScriptedVehicle("turner", dest.path, 11.0, s0=0.0, true_destination=dest.id)
    t, min_speed = 0.0, 99.0
    while v.active and t < 30.0:
        v.update(t, 0.05)
        min_speed = min(min_speed, v.v)
        t += 0.05
    assert not v.active                         # reached the end of its route
    assert min_speed < 6.0                      # slowed down for the turn
    st = v.state()
    assert abs(st.yaw) < 0.05                   # N -> left -> heading east


@pytest.mark.parametrize("name", sorted(SCENARIOS))
@pytest.mark.parametrize("side", ["left", "right"])
def test_scenarios_run_with_reference_driver(name, side):
    sim = make_scenario(name, traffic_side=side)
    driver = ReferenceDriver(ego_route(sim), params=sim.model.params)
    r = drive(sim, driver)
    assert not r.collision, f"{name}: collided with {r.collided_with}"
    assert all(math.isfinite(f.ego.x) for f in sim.history)
    if name != "straight_static":                # blocked by a parked car: the planner must swerve
        assert r.goal_reached
    assert set(sim.ground_truth()) <= {o.id for o in sim.obstacles}
