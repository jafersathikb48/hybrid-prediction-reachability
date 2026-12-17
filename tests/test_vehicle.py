import math

import pytest

from hpr.env import KinematicBicycle, VehicleParams, VehicleState


def run(model, state, steer, accel, seconds, dt=0.05):
    for _ in range(round(seconds / dt)):
        state = model.step(state, steer, accel, dt)
    return state


def test_straight_line_constant_speed():
    m = KinematicBicycle()
    s = run(m, VehicleState(0, 0, 0, 10.0), 0.0, 0.0, 2.0)
    assert s.x == pytest.approx(20.0, abs=1e-6)
    assert s.y == pytest.approx(0.0, abs=1e-9)
    assert s.v == pytest.approx(10.0)


def test_heading_is_followed():
    m = KinematicBicycle()
    s = run(m, VehicleState(0, 0, math.pi / 2, 5.0), 0.0, 0.0, 2.0)
    assert s.x == pytest.approx(0.0, abs=1e-6)
    assert s.y == pytest.approx(10.0, abs=1e-6)


def test_constant_steer_gives_expected_yaw_rate():
    p = VehicleParams()
    m = KinematicBicycle(p)
    delta, v = math.radians(10.0), 5.0
    # start with the wheel already turned so the rate limit does not matter
    s0 = VehicleState(0, 0, 0, v, steer=delta)
    s = run(m, s0, delta, 0.0, 1.0)
    beta = math.atan(p.lr / p.wheelbase * math.tan(delta))
    expected = v / p.lr * math.sin(beta) * 1.0
    assert s.yaw == pytest.approx(expected, rel=1e-6)
    assert s.yaw > 0  # positive steer turns left


def test_circle_radius():
    p = VehicleParams()
    m = KinematicBicycle(p)
    delta, v = math.radians(15.0), 4.0
    beta = math.atan(p.lr / p.wheelbase * math.tan(delta))
    radius = p.lr / math.sin(beta)
    period = 2 * math.pi * radius / v
    s = run(m, VehicleState(0, 0, 0, v, steer=delta), delta, 0.0, period, dt=0.01)
    # back near the start after one full circle
    assert math.hypot(s.x, s.y) < 0.3


def test_limits_are_enforced():
    p = VehicleParams()
    m = KinematicBicycle(p)
    s = m.step(VehicleState(0, 0, 0, 10.0), 5.0, 100.0, 0.05)
    assert s.steer <= p.max_steer_rate * 0.05 + 1e-12      # rate limited
    assert s.accel == pytest.approx(p.max_accel)
    s = run(m, VehicleState(0, 0, 0, 10.0), 5.0, 0.0, 3.0)
    assert s.steer == pytest.approx(p.max_steer)


def test_no_reversing_when_braking():
    m = KinematicBicycle()
    s = run(m, VehicleState(0, 0, 0, 3.0), 0.0, -8.0, 2.0)
    assert s.v == 0.0
    assert s.x < 1.0


def test_speed_cap():
    p = VehicleParams(max_speed=20.0)
    s = run(KinematicBicycle(p), VehicleState(0, 0, 0, 19.0), 0.0, 3.0, 5.0)
    assert s.v == pytest.approx(20.0)
