import math

import numpy as np
import pytest

from hpr.env import (LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, LEFT, RIGHT, STRAIGHT, LaneMap, Path,
                     four_way_intersection, load_map, straight_road)
from hpr.env.geometry import blend_paths, box_corners, box_distance, boxes_overlap, straight


def test_path_point_heading_and_projection():
    p = Path([[0, 0], [10, 0], [10, 10]])
    assert p.length == pytest.approx(20.0)
    assert np.allclose(p.point_at(15.0), [10, 5])
    assert p.heading_at(15.0) == pytest.approx(math.pi / 2)
    s, d = p.project(5.0, 2.0)
    assert s == pytest.approx(5.0) and d == pytest.approx(2.0)     # left of travel is +
    s, d = p.project(12.0, 5.0)
    assert s == pytest.approx(15.0) and d == pytest.approx(-2.0)


def test_blend_paths_ends_on_target():
    a, b = straight([0, 0], [100, 0]), straight([0, 3.5], [100, 3.5])
    c = blend_paths(a, b, 20.0, 25.0)
    assert np.allclose(c.point_at(10.0), [10, 0], atol=1e-6)
    assert c.end[1] == pytest.approx(3.5)
    assert c.project(60.0, 3.5)[1] == pytest.approx(0.0, abs=1e-6)


def test_box_overlap_and_distance():
    a = box_corners(0, 0, 0, 4, 2)
    assert boxes_overlap(a, box_corners(3, 0, 0, 4, 2))
    assert not boxes_overlap(a, box_corners(5, 0, 0, 4, 2))
    assert box_distance(a, box_corners(5, 0, 0, 4, 2)) == pytest.approx(1.0)
    assert boxes_overlap(a, box_corners(2.5, 1.5, math.radians(45), 4, 2))


@pytest.mark.parametrize("side", ["left", "right"])
def test_intersection_has_three_destinations_per_approach(side):
    m = four_way_intersection(traffic_side=side)
    for arm in "NESW":
        moves = sorted(d.move for d in m.destinations_from(f"{arm}_in_0"))
        assert moves == sorted([STRAIGHT, LEFT, RIGHT])
    assert len(m.destinations) == 12


@pytest.mark.parametrize("side,short_turn", [("left", LEFT), ("right", RIGHT)])
def test_turn_labels_follow_traffic_side(side, short_turn):
    """The turn that does not cross oncoming traffic is the short, tight one."""
    m = four_way_intersection(traffic_side=side)
    d = {x.move: x for x in m.destinations_from("S_in_0")}
    long_turn = RIGHT if short_turn == LEFT else LEFT
    assert d[short_turn].path.length < d[long_turn].path.length
    # ego heading north: a left turn ends heading west, a right turn heading east
    assert d[LEFT].path.heading_at(d[LEFT].path.length) == pytest.approx(math.pi, abs=0.05)
    assert d[RIGHT].path.heading_at(d[RIGHT].path.length) == pytest.approx(0.0, abs=0.05)
    # vehicles keep to the correct side: heading north, left side is x < 0
    x_start = m.lane("S_in_0").centerline.start[0]
    assert (x_start < 0) == (side == "left")


def test_intersection_routes_are_continuous():
    m = four_way_intersection()
    for d in m.destinations.values():
        pts = d.path.points
        assert np.max(np.linalg.norm(np.diff(pts, axis=0), axis=1)) < 2.0
        for a, b in zip(d.lane_ids, d.lane_ids[1:]):
            assert b in m.lane(a).successors


def test_straight_road_lane_changes():
    m = straight_road(lanes_per_direction=3, traffic_side="left")
    moves = {d.move for d in m.destinations_from("E_1")}
    assert moves == {STRAIGHT, LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT}
    assert len(m.destinations_from("E_0")) == 2
    assert len(m.destinations_from("E_2")) == 2
    # driving towards +x, "left" is +y, and the lane change goes to the left neighbour
    lc = next(d for d in m.destinations_from("E_1") if d.move == LANE_CHANGE_LEFT)
    assert m.lane(lc.lane_ids[1]).centerline.start[1] > m.lane("E_1").centerline.start[1]


def test_nearest_lane_respects_heading():
    m = straight_road()
    lane, s, d = m.nearest_lane(50.0, 0.3, yaw=0.0)
    assert lane.id == "E_0"
    lane, _, _ = m.nearest_lane(50.0, 0.3, yaw=math.pi)
    assert lane.id == "W_0"
    assert m.on_road(50.0, 5.0)
    assert not m.on_road(50.0, 30.0)


def test_json_round_trip(tmp_path):
    m = four_way_intersection()
    f = tmp_path / "map.json"
    m.save_json(str(f))
    m2 = load_map(str(f))
    assert isinstance(m2, LaneMap)
    assert set(m2.lanes) == set(m.lanes)
    assert set(m2.destinations) == set(m.destinations)
    assert m2.destinations["N_in_0:left"].path.length == pytest.approx(
        m.destinations["N_in_0:left"].path.length, rel=1e-3)


def test_map_loader_hook():
    assert load_map("straight_road").name == "straight_road"
    with pytest.raises(FileNotFoundError):
        load_map("missing_roads.net.xml")
    with pytest.raises(ValueError):
        load_map("roads.osm")


def test_check_gpu_runs_without_a_gpu(capsys):
    from hpr import check_gpu
    assert check_gpu.main() == 0
    out = capsys.readouterr().out
    assert "CPU cores" in out and "PyTorch" in out


def test_batch_projection_and_curvature_match_single_calls():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = Path(np.cumsum(rng.normal(size=(int(rng.integers(2, 30)), 2)) * 5.0, axis=0))
        xs, ys = rng.uniform(-40, 40, 8), rng.uniform(-40, 40, 8)
        lo = rng.uniform(-5.0, p.length)
        hi = lo + rng.uniform(0.0, 80.0)
        s_all, d_all = p.project_window_many(xs, ys, lo, hi)
        for x, y, s, d in zip(xs, ys, s_all, d_all):
            assert (s, d) == pytest.approx(p.project_window(x, y, lo, hi), abs=1e-9)
        q = rng.uniform(-3.0, p.length + 3.0, 10)
        assert np.allclose(p.curvature_many(q, 2.0), [p.curvature_at(v, 2.0) for v in q])
