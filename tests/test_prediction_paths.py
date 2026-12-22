"""Prediction: lane matching, reference paths, roll-outs and the destination prior."""

import math

import numpy as np
import pytest

from hpr.env import four_way_intersection
from hpr.env.geometry import Path, straight
from hpr.prediction import RolloutConfig, RouteIndex, rollout
from hpr.prediction.intent import DestinationPrior
from hpr.prediction.routes import PathSampler
from hpr.prediction.trajectory import Leader, lateral_profile


def test_lane_match_and_candidates():
    m = four_way_intersection()
    idx = RouteIndex(m)
    lane = m.lane("S_in_0")
    x, y = lane.centerline.point_at(20.0)
    match = idx.match(x, y, lane.centerline.heading_at(20.0))
    assert match.lane.id == "S_in_0" and abs(match.d) < 1e-6
    anchor, dests = idx.candidates(match, None)
    assert anchor == "S_in_0"
    assert {d.move for d in dests} >= {"straight", "left", "right"}
    # pointing the wrong way: no lane
    assert idx.match(x, y, lane.centerline.heading_at(20.0) + math.pi) is None

def test_paths_are_extended_for_the_horizon():
    m = four_way_intersection()
    idx = RouteIndex(m, extend=80.0)
    d = m.destinations["S_in_0:straight"]
    p = idx.path(d)
    assert p.length >= d.path.length + 79.0
    # the extension carries on in the same direction
    h_end = d.path.heading_at(d.path.length)
    assert abs(math.remainder(float(p.heading(np.array([p.length - 1.0]))[0]) - h_end, 2 * math.pi)) < 0.05

def test_rollout_constant_speed_and_bend():
    cfg = RolloutConfig()
    road = PathSampler(straight((0, 0), (200, 0)))
    r = rollout(road, 0.0, 0.0, 10.0, 0.0, cfg)
    assert r.xy[-1, 0] == pytest.approx(40.0, abs=0.01)
    assert np.allclose(r.xy[:, 1], 0.0)
    # a sharp turn ahead: the roll-out slows down for it
    m = four_way_intersection()
    turn = RouteIndex(m).path(m.destinations["S_in_0:right"])
    s0 = m.lane("S_in_0").length - 25.0
    slow = rollout(turn, s0, 0.0, 12.0, 0.0, cfg)
    assert slow.v.min() < 8.0

def test_rollout_follows_a_leader_and_lane_change_settles():
    cfg = RolloutConfig()
    road = PathSampler(straight((0, 0), (300, 0)))
    free = rollout(road, 0.0, 0.0, 12.0, 0.0, cfg)
    stuck = rollout(road, 0.0, 0.0, 12.0, 0.0, cfg, leader=Leader(30.0, 0.0, 0.0, 4.5))
    assert stuck.s[-1] < 30.0 - 4.5 and stuck.s[-1] < free.s[-1]
    e = lateral_profile(3.5, cfg, lane_change=True)
    assert e[0] == pytest.approx(3.5) and abs(e[-1]) < 1e-6
    assert np.all(np.diff(e) <= 1e-9)

@pytest.mark.parametrize("lane_change", [False, True])
def test_a_stopped_vehicle_does_not_turn_or_change_lanes_and_a_slow_one_turns_little(lane_change):
    cfg = RolloutConfig()
    road = PathSampler(straight((0, 0), (300, 0)))
    e0 = 3.0 if lane_change else 0.3                 # a lane over while changing lanes, or a little off centre
    stopped = rollout(road, 10.0, e0, 0.0, 0.0, cfg, lane_change=lane_change)
    assert np.allclose(stopped.xy[:, 0], 10.0, atol=1e-9)   # does not move on
    assert np.allclose(stopped.yaw, 0.0, atol=1e-9)         # and keeps facing along its lane
    if lane_change:
        assert np.allclose(stopped.xy[:, 1], e0, atol=1e-9)  # cannot change lanes without moving
    else:
        # a small offset is mostly sensor noise: the predicted position still eases back to the centre
        assert stopped.e[-1] < 0.1 * e0 and np.all(np.diff(stopped.e) <= 1e-12)
    slow = rollout(road, 10.0, e0, 0.3, 0.0, cfg, lane_change=lane_change)
    assert np.abs(slow.yaw).max() <= cfg.max_slip + 1e-9    # turns only as far as it can move across
    if lane_change:
        assert np.all(np.abs(np.diff(slow.e)) <= np.diff(slow.s) * math.tan(cfg.max_slip) + 1e-9)
    fast = rollout(road, 10.0, e0, 10.0, 0.0, cfg, lane_change=lane_change)
    assert np.array_equal(fast.e, lateral_profile(e0, cfg, lane_change))   # unchanged at normal speed


def test_prior_learns_from_traffic():
    m = four_way_intersection()
    prior = DestinationPrior(lane_strength=4.0)
    dests = m.destinations_from("S_in_0")
    p0 = dict(zip([d.id for d in dests], prior.prior("S_in_0", dests)))
    assert p0["S_in_0:straight"] > p0["S_in_0:left"]
    for _ in range(40):
        prior.observe("S_in_0", m.destinations["S_in_0:left"])
    p1 = dict(zip([d.id for d in dests], prior.prior("S_in_0", dests)))
    assert p1["S_in_0:left"] > 0.8


def test_a_search_window_past_the_end_of_a_path_finds_its_end():
    path = Path([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    assert path.project_window(25.0, 1.0, 40.0, 60.0)[0] == pytest.approx(20.0)
    s, _ = path.project_window_many([25.0, 30.0], [1.0, -1.0], 40.0, 60.0)
    np.testing.assert_allclose(s, 20.0)
