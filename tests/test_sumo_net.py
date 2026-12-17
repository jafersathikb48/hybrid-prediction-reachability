import math
import os
import random
import shutil
import subprocess
import sys

import numpy as np
import pytest

from hpr.env import (LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, LEFT, MOVE_TYPES, RIGHT, STRAIGHT, U_TURN,
                     LaneMap, load_map)
from hpr.env.sumo_net import load_sumo_net

MAPS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "maps")
GRID = os.path.join(MAPS, "sample_grid.net.xml")     # netgenerate 3x3 grid, 2 lanes, left-hand
AREA = os.path.join(MAPS, "sample_area.net.xml")     # maps/sample_area.osm through netconvert


@pytest.fixture(scope="module")
def grid():
    return load_map(GRID)


@pytest.fixture(scope="module")
def area():
    return load_map(AREA)


def test_loads_lanes_and_traffic_side(grid, area):
    assert isinstance(grid, LaneMap) and grid.traffic_side == "left"
    assert len(grid.lanes) > 100 and len(grid.destinations) > 100
    assert any(l.in_junction for l in grid.lanes.values())
    assert area.traffic_side == "left" and area.name == "sample_area"
    assert load_sumo_net(GRID).traffic_side == "left"


def test_every_move_type_is_known_and_turns_exist(grid, area):
    for m in (grid, area):
        moves = {d.move for d in m.destinations.values()}
        assert moves <= set(MOVE_TYPES)
        assert {STRAIGHT, LEFT, RIGHT, LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT} <= moves
    assert U_TURN in {d.move for d in area.destinations.values()}   # netconvert adds turnarounds


def test_routes_are_connected(grid, area):
    for m in (grid, area):
        for d in m.destinations.values():
            if d.move in (LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT):
                continue
            for a, b in zip(d.lane_ids, d.lane_ids[1:]):
                assert b in m.lanes[a].successors
                gap = np.linalg.norm(m.lanes[a].centerline.end - m.lanes[b].centerline.start)
                assert gap < 1.0, (d.id, a, b, gap)
            assert not m.lanes[d.lane_ids[-1]].in_junction


def test_turn_labels_follow_left_hand_geometry(grid):
    """In left-hand traffic a left turn heads to the left of the approach and
    keeps to the outer side; the label must match the heading change."""
    for d in grid.destinations.values():
        if d.move not in (LEFT, RIGHT):
            continue
        first, last = grid.lanes[d.lane_ids[0]], grid.lanes[d.lane_ids[-1]]
        dh = math.degrees(math.remainder(last.centerline.heading_at(0) - first.centerline.heading_at(first.length),
                                         2 * math.pi))
        assert (dh > 45) if d.move == LEFT else (dh < -45), d.id


def test_neighbours_match_geometry(grid):
    checked = 0
    for lane in grid.lanes.values():
        for nb, sign in ((lane.left_id, 1), (lane.right_id, -1)):
            if nb is None:
                continue
            other = grid.lanes[nb]
            _, d = lane.centerline.project(*other.centerline.point_at(other.length / 2))
            assert math.copysign(1, d) == sign
            assert 2.0 < abs(d) < 5.0
            checked += 1
    assert checked > 20


def test_spatial_index_matches_full_scan(area):
    rng = random.Random(0)
    x0, x1, y0, y1 = area.bounds()
    for _ in range(200):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        brute = any(abs(l.centerline.project(x, y)[1]) <= l.width / 2 for l in area.lanes.values())
        assert area.on_road(x, y) == brute
        near = area.nearest_lane(x, y)
        best = min(area.lanes.values(), key=lambda l: abs(l.centerline.project(x, y)[1]))
        assert abs(abs(near[2]) - abs(best.centerline.project(x, y)[1])) < 1e-6


def test_json_round_trip(area, tmp_path):
    p = tmp_path / "area.json"
    area.save_json(str(p))
    back = load_map(str(p))
    assert set(back.lanes) == set(area.lanes) and set(back.destinations) == set(area.destinations)


def test_vclass_filter_drops_footpaths(tmp_path):
    net = tmp_path / "foot.net.xml"
    net.write_text(
        '<net version="1.20" lefthand="true">'
        '<edge id="e1" from="a" to="b"><lane id="e1_0" index="0" allow="pedestrian" speed="2" length="50"'
        ' shape="0,0 50,0"/><lane id="e1_1" index="1" speed="13" length="50" shape="0,3.2 50,3.2"/></edge>'
        '</net>')
    m = load_map(str(net))
    assert list(m.lanes) == ["e1_1"]
    assert [d.move for d in m.destinations.values()] == [STRAIGHT]


@pytest.mark.skipif(shutil.which("netconvert") is None and not os.environ.get("SUMO_HOME"),
                    reason="SUMO netconvert not installed")
def test_osm_to_net_script(tmp_path):
    script = os.path.join(os.path.dirname(MAPS), "scripts", "osm_to_net.py")
    r = subprocess.run([sys.executable, script, "--osm", os.path.join(MAPS, "sample_area.osm"),
                        "--out-dir", str(tmp_path), "--name", "converted"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = load_map(str(tmp_path / "converted.net.xml"))
    assert m.traffic_side == "left" and len(m.lanes) > 20
