"""Reachability sets: worst-case bounds, sets along the lane graph and the kinematic fan."""

import math

import numpy as np
import pytest

from hpr.env import four_way_intersection, straight_road
from hpr.reachability import LaneReach, kinematic_fan, limits_for
from hpr.reachability.geometry import Polyline, contains_points
from hpr.reachability.sets import (along_bounds, noise_pad, path_sets, strip_extra, turn_reach,
                                   windowed_bounds)

TIMES = np.round(np.arange(0.0, 4.0 + 1e-9, 0.2), 6)
CAR = limits_for("car")


def covered(sets, k, x, y):
    return bool(contains_points(sets[k], np.array([[x, y]]))[0])


def covered_any(sets, x, y):
    return any(covered(sets, k, x, y) for k in range(len(sets)))


# ---------------------------------------------------------------- bounds
def test_along_bounds_brake_to_stop_and_cap_speed():
    lo, hi = along_bounds(10.0, TIMES, CAR, v_max=12.0)
    assert lo[-1] == pytest.approx(10.0 ** 2 / (2 * CAR.max_decel))       # stopped, never reverses
    assert np.all(np.diff(lo) >= -1e-9) and np.all(np.diff(hi) > 0)
    t_top = (12.0 - 10.0) / CAR.max_accel
    expect = 10.0 * t_top + 0.5 * CAR.max_accel * t_top ** 2 + 12.0 * (4.0 - t_top)
    assert hi[-1] == pytest.approx(expect)


@pytest.mark.parametrize("after", ["hold", "nominal"])
def test_windowed_bounds_match_worst_case_in_window_and_shrink_after(after):
    lo_w, hi_w = along_bounds(10.0, TIMES, CAR, 16.0)
    lo, hi = windowed_bounds(10.0, 0.0, TIMES, CAR, 16.0, window=1.0, after=after)
    early = TIMES <= 1.0
    assert np.allclose(lo[early], lo_w[early]) and np.allclose(hi[early], hi_w[early])
    assert np.all(lo >= lo_w - 1e-9) and np.all(hi <= hi_w + 1e-9)
    assert hi[-1] - lo[-1] < hi_w[-1] - lo_w[-1]
    # keeping the current speed always stays inside
    assert np.all(lo <= 10.0 * TIMES + 1e-9) and np.all(hi >= 10.0 * TIMES - 1e-9)


# ---------------------------------------------------------------- lane sets
def test_lane_sets_follow_the_lane_and_stay_out_of_the_next_one():
    m = straight_road()
    lr = LaneReach(m)
    y1 = m.lane("E_1").centerline.point_at(0.0)[1]
    y2 = m.lane("E_2").centerline.point_at(0.0)[1]
    sets = lr.sets(50.0, y1, 0.0, 10.0, 4.5, 1.8, CAR, TIMES)
    assert sets is not None and len(sets) == len(TIMES) - 1
    lo, hi = along_bounds(10.0, TIMES, CAR, 1.4 * m.lane("E_1").speed_limit)
    assert covered(sets, 19, 50.0 + lo[-1], y1) and covered(sets, 19, 50.0 + hi[-1] - 0.5, y1)
    assert not covered(sets, 19, 50.0 + hi[-1] + 6.0, y1)      # cannot get further (body reaches ~5 m past its centre)
    assert not covered_any(sets, 70.0, y2)                     # no lane change without a reason
    with_lc = lr.sets(50.0, y1, 0.0, 10.0, 4.5, 1.8, CAR, TIMES, lane_changes=True)
    assert covered(with_lc, 19, 80.0, y2)
    assert not covered(with_lc, 0, 52.0, y2)                   # it takes time to move across


def test_vehicle_already_moving_across_gets_lane_change_sets():
    m = straight_road()
    lr = LaneReach(m)
    y0 = m.lane("E_0").centerline.point_at(0.0)[1]
    y1 = m.lane("E_1").centerline.point_at(0.0)[1]
    drifting = lr.sets(50.0, y0 + 0.6, math.radians(5.0), 10.0, 4.5, 1.8, CAR, TIMES)
    assert covered(drifting, 19, 70.0, y1)
    straight = lr.sets(50.0, y0, 0.0, 10.0, 4.5, 1.8, CAR, TIMES)
    assert not covered_any(straight, 70.0, y1)


def test_lane_sets_branch_into_every_exit_of_a_junction():
    m = four_way_intersection()
    lr = LaneReach(m)
    lane = m.lane("S_in_0")
    s = lane.length - 15.0
    x, y = lane.centerline.point_at(s)
    sets = lr.sets(x, y, lane.centerline.heading_at(s), 10.0, 4.5, 1.8, CAR, TIMES)
    for move in ("left", "straight", "right"):
        path = m.destinations[f"S_in_0:{move}"].path
        # somewhere along each exit, past the junction entry
        far = path.point_at(min(path.length, (path.project(x, y)[0]) + 35.0))
        assert covered_any(sets, *far), move
    assert lr.sets(x, y, lane.centerline.heading_at(s) + math.pi, 5.0, 4.5, 1.8, CAR, TIMES) is None


def test_kinematic_fan_covers_turning_paths():
    fan = kinematic_fan(0.0, 0.0, 0.0, 8.0, 4.5, 1.8, CAR, TIMES)
    # a car turning at its comfortable limit: radius v^2 / a_lat
    r = 8.0 ** 2 / CAR.lat_accel * 1.2
    for side in (1.0, -1.0):
        ang = 8.0 * 2.0 / r
        assert covered(fan, 9, r * math.sin(ang), side * r * (1.0 - math.cos(ang)))
    assert covered(fan, 19, 30.0, 0.0)
    assert not covered_any(fan, -30.0, 0.0) and not covered_any(fan, 80.0, 0.0)


def test_sustained_bounds_keep_speeding_up_to_the_road_speed():
    nominal = windowed_bounds(5.0, 2.0, TIMES, CAR, 20.0, window=1.0, after="nominal")[1]
    sustained = windowed_bounds(5.0, 2.0, TIMES, CAR, 20.0, window=1.0, after="sustained", v_road=14.0)[1]
    # speeding up at 2 m/s^2 for the whole 4 s: 5 * 4 + 0.5 * 2 * 16 = 36 m
    assert sustained[-1] >= 36.0 > nominal[-1]
    assert np.all(sustained >= nominal - 1e-9)
    lo_w, hi_w = along_bounds(5.0, TIMES, CAR, 20.0)
    assert np.all(sustained <= hi_w + 1e-9)
    # braking or steady vehicles are unchanged
    for acc in (-2.0, 0.0):
        a = windowed_bounds(5.0, acc, TIMES, CAR, 20.0, window=1.0, after="nominal")
        b = windowed_bounds(5.0, acc, TIMES, CAR, 20.0, window=1.0, after="sustained", v_road=14.0)
        assert np.allclose(a, b)


def test_destination_sets_are_kept_to_their_strip():
    m = straight_road()
    line = LaneReach(m).line("E_1")
    y1 = m.lane("E_1").centerline.point_at(0.0)[1]
    s = 50.0 + 10.0 * TIMES
    margin = 0.5 + 1.0 * TIMES                                  # 4.5 m at 4 s
    e = np.zeros(len(TIMES))
    sets = path_sets(line, s, s, margin, (-1.0, 1.0), e, 4.5, 1.8, heading_slack=0.0)
    k = 19
    x_end = 50.0 + 10.0 * TIMES[-1]
    assert covered(sets, k, x_end + 4.0, y1)                      # along the path: the whole margin
    assert covered(sets, k, x_end, y1 + 1.0)                      # across: up to the strip edge (+ body)
    assert not covered(sets, k, x_end, y1 + 3.5)                  # but not the next lane
    free = path_sets(line, s, s, margin, None, e, 4.5, 1.8, heading_slack=0.0)
    assert covered(free, k, x_end, y1 + 3.5)                      # unclipped, the margin spills over
    # vectorised strip_extra matches one at a time
    mk, c, ek, hk = np.array([3.0, 1.0]), np.array([0.2, -0.5]), np.array([0.5, 0.0]), np.array([1.2, 0.8])
    one = [strip_extra(float(mk[i]), float(c[i]), float(ek[i]), float(hk[i])) for i in range(2)]
    assert np.allclose(strip_extra(mk, c, ek, hk), one)


def test_turning_limits_and_noise_allowance():
    # a slow vehicle cannot slide sideways: 1 m of travel at a 5 m radius moves it 0.1 m across
    assert turn_reach(np.array([1.0]), 0.0, 5.0)[0] == pytest.approx(5.0 * (1.0 - math.cos(0.2)))
    assert turn_reach(np.array([100.0]), 0.0, 5.0)[0] == pytest.approx(5.0 + 100.0 - 5.0 * math.pi / 2)
    behind, ahead = noise_pad(TIMES, 2.0, 8.0, 0.3, 0.3)
    assert behind[0] == ahead[0] == pytest.approx(0.3)
    assert behind[-1] == pytest.approx(0.3 + 0.3 * 0.25)          # a speed error stops mattering once stopped
    assert ahead[-1] == pytest.approx(0.3 + 0.3 * 4.0)


def test_stopped_vehicle_widens_only_as_fast_as_it_can_drive_sideways():
    m = straight_road()
    lr = LaneReach(m)
    y1 = m.lane("E_1").centerline.point_at(0.0)[1]
    sets = lr.sets(50.0, y1, 0.0, 0.0, 4.5, 1.8, CAR, TIMES)
    band = lr.band("E_1", 1.8)
    assert not covered(sets, 0, 50.0, y1 + 1.25)                # at first: its body, turned a little
    assert covered(sets, 19, 55.0, y1 + 0.9 + band - 0.05)      # later: anywhere in its lane
    assert covered(sets, 0, 50.0 + 2.25 + 0.25, y1)             # along: body plus sensor error


def test_envelope_sets_stay_behind_nothing_and_do_not_balloon_past_the_path():
    line = Polyline(np.array([[0.0, 0.0], [100.0, 0.0]]), np.array([0.0, 100.0]))
    s0 = 80.0
    lo, hi = np.full(len(TIMES), s0), s0 + 15.0 * TIMES          # from stopping at once to 15 m/s
    margin = np.full(len(TIMES), 20.0)                           # a huge learned margin
    pad = noise_pad(TIMES, 15.0, 8.0, 0.3, 0.3)
    disc = [np.array([[s0 + 15.0 * t, 0.0, s0 + 15.0 * t, 0.0, 21.6]]) for t in TIMES[1:]]
    sets = path_sets(line, lo, hi, margin, (-1.0, 1.0), np.zeros(len(TIMES)), 4.5, 1.8,
                     fallback=disc, max_radius=1.0, along_pad=pad, s_floor=s0 - 0.3)
    for caps in sets:
        assert np.min(np.minimum(caps[:, 0], caps[:, 2]) - caps[:, 4]) >= s0 - 2.25 - 0.3 - 1.05
        assert caps[:, 4].max() < 1.1                            # never the 21.6 m disc
    end = s0 + 60.0 + 2.25                                       # fastest centre at 4 s plus the body
    assert covered(sets, 19, end + 1.4, 0.0)                     # past the path's end: straight on
    assert not covered(sets, 19, end + 1.5 + 1.1, 0.0)           # only measurement error beyond that
    assert not covered(sets, 19, s0 + 60.0, 15.0)


@pytest.mark.parametrize("seed", range(6))
def test_split_destination_sets_hold_every_body_the_margin_allows(seed):
    rng = np.random.default_rng(seed)
    line = Polyline(np.array([[0.0, 0.0], [200.0, 0.0]]), np.array([0.0, 200.0]))
    s = 50.0 + 10.0 * TIMES
    m0, e0 = rng.uniform(0.5, 6.0), rng.uniform(-1.5, 1.5)
    margin = np.full(len(TIMES), m0)
    strip = (-1.2, 1.2)
    sets = path_sets(line, s, s, margin, strip, np.full(len(TIMES), e0), 4.5, 1.8, heading_slack=0.0,
                     max_radius=1.0)
    k = 10
    ang = rng.uniform(0.0, 2.0 * math.pi, 400)
    rad = m0 * np.sqrt(rng.uniform(0.0, 1.0, 400))
    cx, cy = s[k + 1] + rad * np.cos(ang), e0 + rad * np.sin(ang)
    keep = (cy >= strip[0]) & (cy <= strip[1])                  # a vehicle taking this destination stays in it
    for dx in (-2.25, 2.25):
        for dy in (-0.9, 0.9):
            pts = np.column_stack([cx[keep] + dx, cy[keep] + dy])
            assert contains_points(sets[k], pts).all()
