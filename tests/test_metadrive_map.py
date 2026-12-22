"""Reading a MetaDrive road network, on a small hand-made one (MetaDrive is not needed here)."""

import math

import numpy as np
import pytest

from hpr.env.metadrive_map import lane_id, lane_map_from_road_network, route_lanes

W = 3.5


class StraightLane:
    """The part of a MetaDrive lane that the conversion reads."""

    metadrive_type = "LANE_SURFACE_STREET"

    def __init__(self, start, end, width=W):
        self.a, self.b, self.width = np.array(start, float), np.array(end, float), width
        self.length = float(np.linalg.norm(self.b - self.a))

    def position(self, s, lateral):
        u = (self.b - self.a) / self.length
        return self.a + u * s + lateral * np.array([-u[1], u[0]])

    def width_at(self, s):
        return self.width


class JunctionLane(StraightLane):
    metadrive_type = "LANE_SURFACE_UNSTRUCTURE"


class Network:
    def __init__(self, graph):
        self.graph = graph


def road(cls, start, end, lanes):
    """Parallel lanes, lane 0 leftmost, for a road that runs east."""
    return [cls((start[0], start[1] - k * W), (end[0], end[1] - k * W)) for k in range(lanes)]


@pytest.fixture
def network():
    """Two lanes from A to B, straight on through a junction to C and D, and an arm that turns off to E and F."""
    return Network({
        "A": {"B": road(StraightLane, (0, 0), (60, 0), 2)},
        "B": {"C": road(JunctionLane, (60, 0), (80, 0), 2),
              "E": [JunctionLane((60, -W), (70, -W - 2.0))]},
        "E": {"F": [StraightLane((70, -W - 2.0), (110, -W - 10.0))]},
        "C": {"D": road(StraightLane, (80, 0), (140, 0), 2)},
        "decoration": {"decoration_": road(StraightLane, (0, 9), (60, 9), 1)},
    })


def test_every_lane_is_read_with_its_neighbours(network):
    m = lane_map_from_road_network(network, speed_limit=11.0)
    assert set(m.lanes) == {"A|B|0", "A|B|1", "B|C|0", "B|C|1", "B|E|0", "E|F|0", "C|D|0", "C|D|1"}
    left, right = m.lanes["A|B|0"], m.lanes["A|B|1"]
    assert left.right_id == right.id and right.left_id == left.id
    assert left.left_id is None and right.right_id is None
    assert left.centerline.length == pytest.approx(60.0)
    assert left.speed_limit == 11.0 and left.width == W
    assert m.traffic_side == "right"


def test_lanes_lead_on_where_they_meet(network):
    m = lane_map_from_road_network(network)
    assert m.lanes["A|B|0"].successors == ["B|C|0"]
    assert sorted(m.lanes["A|B|1"].successors) == ["B|C|1", "B|E|0"]
    assert m.lanes["B|C|1"].successors == ["C|D|1"]
    assert m.lanes["B|C|0"].in_junction and not m.lanes["A|B|0"].in_junction


def test_ways_through_the_junction_become_destinations(network):
    m = lane_map_from_road_network(network)
    ways = {lane for d in m.destinations_from("A|B|1") for lane in d.lane_ids}
    assert {"C|D|1", "E|F|0"} <= ways


def test_the_route_keeps_to_connected_lanes(network):
    m = lane_map_from_road_network(network)
    assert route_lanes(m, ["A", "B", "C", "D"], 1) == ["A|B|1", "B|C|1", "C|D|1"]
    assert route_lanes(m, ["A", "B", "E"], 0) == ["A|B|1", "B|E|0"]      # only the right lane turns off
    with pytest.raises(ValueError):
        route_lanes(m, ["A", "C"], 0)
    path = m.lane_path(["A|B|1", "B|C|1", "C|D|1"])
    assert path.length == pytest.approx(140.0) and math.hypot(*(path.end - np.array([140.0, -W]))) < 1e-6


def test_lane_ids_name_the_road_and_the_lane():
    assert lane_id(("1X1_0_", "1X1_1_", 2)) == "1X1_0_|1X1_1_|2"


def test_lanes_beside_the_route_run_on_across_road_joints_and_junctions(network):
    from hpr.planning.reference import RouteReference
    m = lane_map_from_road_network(network)
    ids = ["A|B|0", "B|C|0", "C|D|0"]
    ref = RouteReference(m, m.lane_path(ids), ids)
    beside = [ref.right_offsets[i] for i in range(int(ref.goal_s))]
    assert all(len(b) == 1 and b[0] == pytest.approx(-W, abs=0.05) for b in beside)
    assert not any(ref.left_offsets)
