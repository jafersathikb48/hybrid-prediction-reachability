"""Tests for background traffic, the sensor model and the scenario generator."""

import dataclasses
import math

import numpy as np
import pytest

from hpr.env import ReferenceDriver, ego_route, load_map
from hpr.env.generator import ScenarioConfig, random_scenario, sample_map
from hpr.env.geometry import box_corners, boxes_overlap
from hpr.env.obstacles import ObstacleState, StaticObstacle
from hpr.env.sensors import REALISTIC, SensorModel
from hpr.env.traffic import INDIAN_MIX, VEHICLE_TYPES, TrafficConfig, TrafficManager
from hpr.env.vehicle import VehicleState


@pytest.fixture(scope="module")
def grid():
    return load_map(sample_map("sample_grid"))


def _run(manager, seconds, dt=0.05):
    t = 0.0
    for _ in range(int(seconds / dt)):
        t += dt
        manager.update(t, dt)
        yield t


def _overlaps(vehicles):
    pairs = []
    for i, a in enumerate(vehicles):
        for b in vehicles[i + 1:]:
            sa, sb = a.state(), b.state()
            if abs(sa.x - sb.x) > 15 or abs(sa.y - sb.y) > 15:
                continue
            if boxes_overlap(box_corners(sa.x, sa.y, sa.yaw, sa.length, sa.width),
                             box_corners(sb.x, sb.y, sb.yaw, sb.length, sb.width)):
                pairs.append((a.id, b.id))
    return pairs


def test_vehicle_mix_is_a_distribution():
    assert abs(sum(INDIAN_MIX.values()) - 1.0) < 1e-9
    assert set(INDIAN_MIX) <= set(VEHICLE_TYPES)
    assert VEHICLE_TYPES["bus"].length > VEHICLE_TYPES["car"].length > VEHICLE_TYPES["two_wheeler"].length


def test_density_sets_vehicle_count(grid):
    sparse = TrafficManager(grid, TrafficConfig(density=5), seed=1)
    dense = TrafficManager(grid, TrafficConfig(density=20), seed=1)
    assert 3 <= len(sparse.vehicles) < len(dense.vehicles)
    fixed = TrafficManager(grid, TrafficConfig(n_vehicles=7), seed=1)
    assert len(fixed.vehicles) == 7


def test_same_seed_same_traffic(grid):
    runs = []
    for _ in range(2):
        m = TrafficManager(grid, TrafficConfig(n_vehicles=10), seed=42)
        for _ in _run(m, 10.0):
            pass
        runs.append([(s.id, round(s.x, 6), round(s.y, 6), round(s.v, 6)) for s in m.states()])
    assert runs[0] == runs[1]
    other = TrafficManager(grid, TrafficConfig(n_vehicles=10), seed=43)
    for _ in _run(other, 10.0):
        pass
    assert [(s.id, round(s.x, 6)) for s in other.states()] != [(i, x) for i, x, _, _ in runs[0]]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_light_traffic_never_overlaps(grid, seed):
    m = TrafficManager(grid, TrafficConfig(n_vehicles=12), seed=seed)
    for _ in _run(m, 40.0):
        assert not _overlaps(m.vehicles)


def test_vehicles_keep_moving_and_follow_lanes(grid):
    m = TrafficManager(grid, TrafficConfig(n_vehicles=12, respawn=True), seed=3)
    moved = {v.id: 0.0 for v in m.vehicles}
    last = {v.id: v.xy().copy() for v in m.vehicles}
    for _ in _run(m, 30.0):
        for v in m.vehicles:
            if v.id in last:
                moved[v.id] = moved.get(v.id, 0.0) + float(math.hypot(*(v.xy() - last[v.id])))
            last[v.id] = v.xy().copy()
            # every vehicle stays on the road network
            lane, _, d = grid.nearest_lane(*v.xy())
            assert lane is not None and abs(d) < lane.width
    # no gridlock: most vehicles covered a real distance
    assert sum(d > 50.0 for d in moved.values()) >= 0.7 * len(moved)


def test_respawn_keeps_traffic_alive():
    # the sample area has roads that leave the map, so vehicles exit and new ones enter
    area = load_map(sample_map("sample_area"))
    m = TrafficManager(area, TrafficConfig(n_vehicles=10, respawn=True), seed=5)
    for _ in _run(m, 60.0):
        pass
    assert m.respawns > 0
    assert len(m.vehicles) >= 8


def test_lane_changes_happen(grid):
    m = TrafficManager(grid, TrafficConfig(n_vehicles=20), seed=7)
    for _ in _run(m, 60.0):
        pass
    assert m.lane_changes > 0


def test_traffic_yields_to_ego_on_its_lane(grid):
    m = TrafficManager(grid, TrafficConfig(n_vehicles=1, respawn=False, hard_brake_rate=0.0), seed=11)
    veh = m.vehicles[0]
    lane = grid.lanes[veh.lane_id]
    s = min(veh.s + 25.0, veh.path.length - 1.0)
    x, y = veh.path.point_at(s)
    ego = VehicleState(float(x), float(y), veh.path.heading_at(s), 0.0)   # stopped ego ahead
    t = 0.0
    for _ in range(int(20 / 0.05)):
        t += 0.05
        m.update(t, 0.05, ego)
    assert veh.active and lane is not None
    gap = math.hypot(*(veh.xy() - (ego.x, ego.y)))
    assert gap > (veh.length + ego.length) / 2.0
    assert veh.v < 0.5


@pytest.mark.parametrize("seed", [1, 3, 7])
def test_traffic_stops_for_an_ego_standing_at_an_angle(grid, seed):
    """An ego caught mid-turn stands across the lane edge: its centre is beside the lane but its rear
    corner is in it. A driver behind brakes for the corner, not just for a body centred in the lane."""
    m = TrafficManager(grid, TrafficConfig(n_vehicles=1, respawn=False, hard_brake_rate=0.0), seed=seed)
    veh = m.vehicles[0]
    s = veh.s + 15.0
    (x, y), h = veh.path.point_at(s), veh.path.heading_at(s)
    ego = VehicleState(float(x), float(y), h - math.radians(35.0), 0.0)      # turned away to the right
    off = (veh.width + ego.width) / 2.0 + 0.5      # centre too far right to count as a body in the lane
    ego.x, ego.y = ego.x + math.sin(h) * off, ego.y - math.cos(h) * off
    corners = box_corners(ego.x, ego.y, ego.yaw, ego.length, ego.width)
    t, hit = 0.0, False
    for _ in range(int(15 / 0.05)):
        t += 0.05
        m.update(t, 0.05, ego)
        st = veh.state()
        hit |= boxes_overlap(box_corners(st.x, st.y, st.yaw, st.length, st.width), corners)
    assert veh.active and not hit
    assert veh.v < 0.5


def test_a_long_vehicle_in_a_bend_keeps_room_for_its_swing(grid):
    """In a bend the ends of a bus or truck swing out past its lane, so it looks out for an ego
    standing where its body would sweep, although that is beyond the reach of a straight lane;
    on the straight the same ego is out of its way."""
    m = TrafficManager(grid, TrafficConfig(n_vehicles=30, respawn=False, hard_brake_rate=0.0), seed=2)
    veh, s = None, None
    for v in m.vehicles:
        ks = [(abs(v.path.curvature_at(v.s + q)), v.s + q) for q in range(15, 35) if v.s + q < v.path.length - 8.0]
        if ks and max(ks)[0] > 0.15 and max(abs(v.path.curvature_at(v.s + q)) for q in range(0, 12)) < 1e-3:
            veh, s = v, max(ks)[1]
            break
    m.vehicles = [veh]                                              # only the ego to look out for
    veh.length, veh.width = 11.0, 2.5                               # a bus
    path = veh.path
    ego = VehicleState(0.0, 0.0, 0.0, 0.0)
    m.ego = ego

    def stand(at, off):
        (x, y), h = path.point_at(at), path.heading_at(at)
        side = -1.0 if path.curvature_at(at) > 0 else 1.0           # outside of the bend
        ego.x, ego.y, ego.yaw = float(x) - side * math.sin(h) * off, float(y) + side * math.cos(h) * off, h
        m._snap_key = None                                          # positions are cached per step

    def sweeps():                                                   # the bus body anywhere along the bend
        box = box_corners(ego.x, ego.y, ego.yaw, ego.length, ego.width)
        for q in range(0, 40):
            c = s - 15.0 + 0.5 * q
            (cx, cy), ch = path.point_at(c), path.heading_at(c)
            if boxes_overlap(box_corners(float(cx), float(cy), ch, veh.length, veh.width), box):
                return True
        return False

    off = (veh.width + ego.width) / 2.0 + 0.3 + 0.5                 # beyond a straight lane's reach
    stand(s, off)
    assert sweeps()                                                 # ... but in the bus's way in the bend
    assert m.leader(veh)[0] is not None
    stand(veh.s + 8.0, off)                                         # the same place beside the straight
    assert m.leader(veh)[0] is None


def test_traffic_does_not_change_lanes_into_the_ego(grid):
    """A driver checks the mirror for the ego as for any car: not alongside, not close behind,
    and not if the ego would have to brake hard for it."""
    m = TrafficManager(grid, TrafficConfig(n_vehicles=20, respawn=False), seed=5)
    veh = next(v for v in m.vehicles if grid.lanes[v.lane_id].left_id or grid.lanes[v.lane_id].right_id)
    lane = grid.lanes[grid.lanes[veh.lane_id].left_id or grid.lanes[veh.lane_id].right_id]
    s_nb, _ = lane.centerline.project(*veh.xy())

    def ego_at(back, v):
        x, y = lane.centerline.point_at(s_nb - back)
        m.ego = VehicleState(float(x), float(y), lane.centerline.heading_at(s_nb - back), v)
        return veh.ego_allows_change(lane, s_nb, 3.5)

    assert not ego_at(1.0, veh.v)                   # alongside
    assert not ego_at(6.0, veh.v)                   # close behind
    assert not ego_at(20.0, veh.v + 12.0)           # further back but much faster
    assert ego_at(30.0, veh.v)                      # far enough back at the same speed
    assert ego_at(-30.0, veh.v)                     # ahead: the leader check's business


def test_destination_log_records_ground_truth(grid):
    m = TrafficManager(grid, TrafficConfig(n_vehicles=6), seed=2)
    for _ in _run(m, 20.0):
        pass
    for v in m.vehicles:
        assert v.destination_log
        assert v.true_destination in grid.destinations or v.true_destination is None
        times = [t for t, _ in v.destination_log]
        assert times == sorted(times)


def test_sensor_defaults_are_perfect():
    s = SensorModel()
    obs = [ObstacleState("a", "vehicle", 5.0, 1.0, 0.0, 3.0, 0.0, 4.4, 1.8)]
    assert s.perfect and s.observe(VehicleState(0, 0, 0, 0), obs) is obs


def test_sensor_noise_range_and_repeatability():
    ego = VehicleState(0.0, 0.0, 0.0, 5.0)
    obs = [ObstacleState(f"o{i}", "vehicle", 10.0 * i, 0.0, 0.0, 5.0, 0.0, 4.4, 1.8) for i in range(1, 13)]
    a = SensorModel(**REALISTIC, seed=3)
    b = SensorModel(**REALISTIC, seed=3)
    seen_a, seen_b = a.observe(ego, obs), b.observe(ego, obs)
    assert seen_a == seen_b
    assert all(math.hypot(o.x, o.y) <= 80.0 + 2.0 for o in seen_a)
    assert len(seen_a) <= 8
    errors = []
    noisy = SensorModel(pos_std=0.3, seed=0)
    for _ in range(400):
        o = noisy.observe(ego, obs[:1])[0]
        errors.append(o.x - 10.0)
    std = math.sqrt(sum(e * e for e in errors) / len(errors))
    assert 0.25 < std < 0.35
    a.reset()
    assert a.observe(ego, obs) == seen_a


def test_sensor_misses_some_detections():
    ego = VehicleState(0.0, 0.0, 0.0, 0.0)
    obs = [ObstacleState("a", "vehicle", 5.0, 0.0, 0.0, 0.0, 0.0, 4.4, 1.8)]
    s = SensorModel(miss_rate=0.2, seed=1)
    seen = sum(len(s.observe(ego, obs)) for _ in range(1000))
    assert 720 < seen < 880


def test_random_scenario_is_repeatable():
    cfg = ScenarioConfig(traffic=TrafficConfig(n_vehicles=8), duration=5.0)
    a = random_scenario(sample_map("sample_grid"), seed=4, config=cfg)
    b = random_scenario(sample_map("sample_grid"), seed=4, config=cfg)
    sa, sb = a.get_state(), b.get_state()
    assert (sa.ego.x, sa.ego.y) == (sb.ego.x, sb.ego.y)
    assert [o.id for o in sa.obstacles] == [o.id for o in sb.obstacles]
    c = random_scenario(sample_map("sample_grid"), seed=5, config=cfg)
    assert (c.get_state().ego.x, c.get_state().ego.y) != (sa.ego.x, sa.ego.y)


def test_random_scenario_runs_end_to_end():
    cfg = ScenarioConfig(traffic=TrafficConfig(n_vehicles=8), duration=20.0, sensor=REALISTIC)
    sim = random_scenario(sample_map("sample_area"), seed=1, config=cfg)
    route = ego_route(sim)
    assert route.length > 100.0
    drv = ReferenceDriver(route, 8.0, params=sim.model.params)
    while not sim.done:
        sim.apply_control(*drv(sim.get_state()))
        sim.step()
    truth = sim.ground_truth()
    assert truth and all(k.startswith(tuple(VEHICLE_TYPES)) for k in truth)
    # the planner sees noisy, range-limited obstacles while ground truth stays exact
    seen = sim.get_state().obstacles
    assert all(math.hypot(o.x - sim.ego.x, o.y - sim.ego.y) <= 82.0 for o in seen)
    assert {o.vtype for o in seen} <= set(VEHICLE_TYPES) | {"car"}


# ------------------------------------------------------------ large maps
@pytest.fixture(scope="module")
def area():
    return load_map(sample_map("sample_area"))


def test_road_rank_and_destination_index(area):
    for lid, lane in area.lanes.items():
        prio, width, speed = area.road_rank(lid)
        assert prio == lane.priority and 1 <= width <= 8 and speed == round(lane.speed_limit, 1)
        assert area.destinations_from(lid) == [d for d in area.destinations.values() if d.from_lane == lid]
    ranks = {area.road_rank(l) for l in area.lanes}
    assert len(ranks) > 1        # the map has bigger and smaller roads


def test_focus_keeps_traffic_near_the_route(area):
    from hpr.env.vehicle import VehicleState
    corner = (96.0, 175.0)            # the west end of the map
    cfg = TrafficConfig(n_vehicles=10, focus_radius=180.0)
    m = TrafficManager(area, cfg, seed=3, focus=[corner])
    r = cfg.focus_radius
    for lid in m._normal:
        lane = area.lanes[lid]
        p = lane.centerline.point_at(lane.length / 2.0)
        assert math.hypot(p[0] - corner[0], p[1] - corner[1]) <= r + 1e-6
    ego = VehicleState(corner[0], corner[1], 0.0, 0.0)
    t, dt = 0.0, 0.05
    for _ in range(int(40 / dt)):
        t += dt
        m.update(t, dt, ego)
        if int(round(t / dt)) % 20 == 1:       # just after each once-a-second check
            for v in m.vehicles:
                x, y = v.xy()
                assert math.hypot(x - corner[0], y - corner[1]) <= r + 50.0 + 25.0
    assert len(m.vehicles) >= 6
    assert len(m._normal) < len(TrafficManager(area, cfg, seed=3)._normal)
    # a focus that misses every road falls back to the whole map
    assert TrafficManager(area, cfg, seed=3, focus=[(5000.0, 5000.0)]).vehicles


def test_respawns_appear_away_from_the_ego(area):
    from hpr.env.vehicle import VehicleState
    cfg = TrafficConfig(n_vehicles=12, respawn_clearance=90.0)
    m = TrafficManager(area, cfg, seed=5)
    lane = next(iter(area.lanes.values()))
    x, y = lane.centerline.point_at(0.0)
    ego = VehicleState(float(x), float(y), 0.0, 0.0)
    m.ego = ego
    before = {v.id for v in m.vehicles}
    for v in list(m.vehicles)[:6]:
        m.vehicle_left(v)
    new = [v for v in m.vehicles if v.active and v.id not in before]
    assert new
    for v in new:
        vx, vy = v.xy()
        assert math.hypot(vx - ego.x, vy - ego.y) >= cfg.respawn_clearance - 1e-6


def test_scenarios_start_on_main_roads(area):
    ranks = sorted((area.road_rank(l) for l in area.lanes if not area.lanes[l].in_junction), reverse=True)
    for seed in range(5):
        sim = random_scenario(area, seed=seed, config=ScenarioConfig(traffic=TrafficConfig(n_vehicles=4)))
        first = sim.route_lanes[0]
        assert area.road_rank(first) >= ranks[len(ranks) // 2]


def test_ego_routes_leave_out_u_turns_too_tight_to_steer(area):
    from hpr.env.lane_map import U_TURN

    def tight_u_turns(sim):
        found = 0
        for a, b in zip(sim.route_lanes, sim.route_lanes[1:]):
            for d in area.destinations_from(a):
                if d.move == U_TURN and d.lane_ids[1] == b:
                    gap = area.lanes[d.lane_ids[-1]].centerline.points[0] - area.lanes[a].centerline.points[-1]
                    found += math.hypot(*gap) < 7.0
        return found

    cfg = ScenarioConfig(traffic=TrafficConfig(n_vehicles=2))
    seeds = range(100, 120)
    assert sum(tight_u_turns(random_scenario(area, seed=k, config=cfg)) for k in seeds) == 0
    # the map has them (turnarounds a lane wide): without the limit some routes take one
    loose = ScenarioConfig(traffic=TrafficConfig(n_vehicles=2), ego_turn_radius=0.0)
    assert sum(tight_u_turns(random_scenario(area, seed=k, config=loose)) for k in seeds) > 0


def test_one_path_through_a_junction_drawn_as_two_lanes_is_not_a_conflict(area):
    """Road networks split some paths through a junction into two lanes. The two pieces touch, but
    a driver on the first piece must not wait for one on the second: that is car following, and
    counting it as crossing traffic locked whole queues."""
    m = TrafficManager(area, TrafficConfig(n_vehicles=2, respawn=False), seed=1)
    chained = [(a, b) for a, lane in area.lanes.items() if lane.in_junction
               for b in lane.successors if area.lanes[b].in_junction]
    assert chained                                        # the map has such paths
    assert all(b not in m._conflicts.get(a, set()) for a, b in chained)


# ---------------------------------------------------------------- turn taking and rounded corners

FLOWING = TrafficConfig(n_vehicles=8, turn_taking=True, smoothing=4.0)


def test_turn_taking_and_rounding_are_off_unless_asked_for(grid):
    assert not TrafficConfig().turn_taking and TrafficConfig().smoothing == 0.0
    veh = TrafficManager(grid, TrafficConfig(n_vehicles=1), seed=1).vehicles[0]
    assert np.array_equal(veh.xy(), veh.path.point_at(veh.s))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_light_traffic_never_overlaps_when_it_takes_turns(grid, seed):
    m = TrafficManager(grid, FLOWING, seed=seed)
    for _ in _run(m, 40.0, dt=0.1):
        assert not _overlaps(m.vehicles)


def test_no_junction_stays_booked_by_a_driver_who_has_left_it(grid):
    m = TrafficManager(grid, FLOWING, seed=3)
    for _ in _run(m, 60.0, dt=0.1):
        for lane, holders in m.reservations.items():
            for v in holders:
                assert v.active and v._reserved and lane in v._reserved
                assert v.s - v.length / 2.0 <= v._reserved_end


def test_nothing_comes_or_goes_in_sight(area):
    focus = area.lanes[max(area.lanes, key=lambda i: area.lanes[i].length)].centerline.points
    m = TrafficManager(area, dataclasses.replace(FLOWING, n_vehicles=25, focus_radius=80.0), seed=4, focus=focus)
    m.seen = lambda x, y: True
    before = {v.id: v for v in m.vehicles}
    for _ in _run(m, 30.0, dt=0.1):
        now = {v.id for v in m.vehicles}
        for i in set(before) - now:                      # only where the road, and the map with it, ends
            assert before[i].path.length - before[i].s < 1.0
        assert not now - set(before)
        before = {v.id: v for v in m.vehicles}


def test_a_driver_steers_round_something_in_its_lane(grid):
    lane = next(l for l in grid.lanes.values() if not l.in_junction and (l.left_id or l.right_id) and l.length > 90.0)
    x, y = lane.centerline.point_at(60.0)
    block = StaticObstacle("block", x, y, lane.centerline.heading_at(60.0), length=2.0, width=1.8)
    m = TrafficManager(grid, dataclasses.replace(FLOWING, n_vehicles=0, respawn=False), seed=1, static=[block])
    veh = m._new_vehicle()
    veh.place(lane.id, 5.0, 5.0)
    m.vehicles.append(veh)
    box, passed = box_corners(x, y, block.yaw, 2.0, 1.8), False
    for _ in _run(m, 40.0, dt=0.1):
        if not veh.active:
            break
        s = veh.state()
        assert not boxes_overlap(box, box_corners(s.x, s.y, s.yaw, s.length, s.width))
        passed |= lane.centerline.project(s.x, s.y)[0] > 70.0 or veh.lane_id != lane.id and veh.s > 80.0
    assert passed


def test_rounded_corners_turn_little_by_little(grid):
    def sharpest(smoothing):
        worst = 0.0
        for v in TrafficManager(grid, TrafficConfig(n_vehicles=12, smoothing=smoothing), seed=6).vehicles:
            h = [v._heading(s) for s in np.arange(5.0, min(v.path.length, 200.0) - 5.0, 0.5)]
            worst = max(worst, max(abs(math.remainder(b - a, 2.0 * math.pi)) for a, b in zip(h, h[1:])))
        return worst
    assert sharpest(4.0) < math.radians(15.0) and sharpest(4.0) <= sharpest(0.0)
