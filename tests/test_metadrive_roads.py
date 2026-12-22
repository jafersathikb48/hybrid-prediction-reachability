"""MetaDrive's car on a road network of our own. Skipped when MetaDrive is not installed."""

import math

import numpy as np
import pytest

pytest.importorskip("metadrive", reason="MetaDrive is not installed")

from hpr.env.metadrive_roads import MIXES, RealRoadScenarios, join_junction_lanes  # noqa: E402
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


def test_stuck_traffic_is_taken_off_the_road(scenarios):
    sim = scenarios.start(3, "mostly_dynamic")
    stuck = sim.traffic.vehicles[0]
    for k in range(120):
        stuck.v = 0.0
        stuck.update = lambda t, dt: None
        sim.step()
        if k == 90:
            assert stuck.active
    assert not stuck.active
