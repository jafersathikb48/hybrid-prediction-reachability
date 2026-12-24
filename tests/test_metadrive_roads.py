"""MetaDrive's car on a road network of our own. Skipped when MetaDrive is not installed."""

import math
import random

import numpy as np
import pytest

pytest.importorskip("metadrive", reason="MetaDrive is not installed")

from hpr.env.metadrive_roads import MIXES, RealRoadScenarios, from_degrees, join_junction_lanes  # noqa: E402
from hpr.env.places import PLACES, ROUTES  # noqa: E402
from hpr.env.lane_map import Lane, LaneMap  # noqa: E402
from hpr.env.geometry import Path  # noqa: E402
from hpr.rl.env import DrivingEnv  # noqa: E402

GRID = "maps/sample_grid.net.xml"


@pytest.fixture(scope="module")
def scenarios():
    s = RealRoadScenarios(GRID, length=120.0, lanes=1)
    yield s
    s.close()


@pytest.mark.parametrize("mix", list(MIXES))
def test_an_episode_starts_on_a_clear_road(scenarios, mix):
    sim = scenarios.start(3, mix)
    state = sim.get_state()
    s, d = sim.route.project(state.ego.x, state.ego.y)
    assert abs(d) < 0.1 and sim.route.length - s == pytest.approx(120.0, abs=2.0)
    kinds = {o.kind for o in sim.true_obstacles()}
    assert ("static" in kinds) == (mix != "only_dynamic")
    assert ("vehicle" in kinds) == (mix != "only_static")
    for o in sim.true_obstacles():
        if o.kind == "static":
            assert math.hypot(o.x - state.ego.x, o.y - state.ego.y) > 25.0


def test_the_car_has_metadrives_physics(scenarios):
    sim = scenarios.start(3, "only_static")
    before = sim.get_ego_state()
    for _ in range(10):
        sim.apply_control(0.0, 1.5)
        sim.step()
    after = sim.get_ego_state()
    assert 0.5 < after.v - before.v < 2.0                # it speeds up about as asked, through the engine
    moved = np.array([after.x - before.x, after.y - before.y])
    ahead = np.array([math.cos(before.yaw), math.sin(before.yaw)])
    assert moved @ ahead == pytest.approx(0.5 * (before.v + after.v), abs=0.5)
    assert abs(moved[0] * ahead[1] - moved[1] * ahead[0]) < 0.3


def test_an_episode_repeats_exactly(scenarios):
    def drive():
        env = DrivingEnv(scenarios)
        env.reset(options={"seed": 5, "mix": "mostly_dynamic"})
        for _ in range(10):
            env.step(np.array([0.5, 0.0]))
        e = env.state.ego
        return e.x, e.y, e.yaw, e.v

    assert drive() == drive()


def crossing():
    """A two-lane road through a junction, as converted networks describe it: the junction lanes stand alone."""
    m = LaneMap([
        Lane(f"{part}_{k}", Path(np.array([[x0, -3.2 * k], [x1, -3.2 * k]])), 3.2, in_junction=part == "mid",
             successors=[f"{after}_{k}"] if after else [])
        for part, x0, x1, after in (("in", 0.0, 50.0, "mid"), ("mid", 50.0, 65.0, "out"), ("out", 65.0, 120.0, ""))
        for k in (0, 1)], name="crossing")
    for part in ("in", "out"):
        m.lanes[f"{part}_0"].right_id, m.lanes[f"{part}_1"].left_id = f"{part}_1", f"{part}_0"
    return m


def test_a_road_keeps_its_lanes_through_a_junction():
    m = crossing()
    join_junction_lanes(m)
    assert m.lanes["mid_0"].right_id == "mid_1" and m.lanes["mid_1"].left_id == "mid_0"
    assert m.lanes["mid_0"].left_id is None and m.lanes["mid_1"].right_id is None


def test_a_busy_road_has_more_vehicles(scenarios):
    def vehicles(busy, mix):
        scenarios.busy = busy
        sim = scenarios.start(3, mix)
        scenarios.busy = 1.0
        return sum(o.kind == "vehicle" for o in sim.true_obstacles())
    assert vehicles(2.0, "only_dynamic") > vehicles(1.0, "only_dynamic")
    assert vehicles(2.0, "mostly_static") == vehicles(1.0, "mostly_static")     # stays mostly static


def test_stuck_traffic_is_taken_off_the_road_only_out_of_sight(scenarios):
    for behind in (True, False):
        sim = scenarios.start(3, "mostly_dynamic")
        ego, stuck = sim.get_ego_state(), sim.traffic.vehicles[0]
        far = -60.0 if behind else 60.0                  # stands on the ego's line, behind or in front of it
        at = np.array([ego.x + far * math.cos(ego.yaw), ego.y + far * math.sin(ego.yaw)])
        stuck.v, stuck.xy, stuck.update = 0.0, lambda at=at: at, lambda t, dt: None
        assert sim.seen(*at) != behind
        for k in range(120):
            sim.step()
            if k == 90:
                assert stuck.active
        assert stuck.active != behind


def test_every_route_comes_by_the_place_asked_for(scenarios):
    scenarios.start(0, "only_static")                    # loads the map
    lanes = scenarios._map
    middle = min((l for l in lanes.lanes.values() if not l.in_junction),
                 key=lambda l: math.hypot(*(l.centerline.point_at(l.length / 2.0) - (150.0, 100.0))))
    past = tuple(middle.centerline.point_at(middle.length / 2.0))
    s = RealRoadScenarios(GRID, length=120.0, lanes=1, past=past, past_within=5.0, _map=lanes)
    for seed in range(3):
        ids, begin = s._route(random.Random(seed))
        at, off = lanes.lane_path(ids).project(*past)
        assert abs(off) <= 5.0 and 30.0 <= at - begin <= 96.0


def test_degrees_become_places_of_the_network(tmp_path):
    pytest.importorskip("pyproj")
    net = tmp_path / "a.net.xml"
    net.write_text('<net><location netOffset="-700000.00,-1200000.00" projParameter="+proj=utm +zone=43 +ellps=WGS84 '
                   '+datum=WGS84 +units=m +no_defs"/></net>')
    a, b = from_degrees(net, [(77.0, 11.0), (77.0, 11.001)])
    assert math.dist(a, b) == pytest.approx(110.6, abs=0.3) and 0.0 < a[0] < 30000.0


def test_the_landmarks_of_a_route_are_close_to_it():
    for route in ROUTES.values():
        assert route.place in PLACES
        for _, lon, lat, height in route.landmarks:
            assert math.hypot((lon - route.past[0]) * 109300, (lat - route.past[1]) * 110600) < 700.0 and height > 0.0
