"""Tests for background traffic, the sensor model and the scenario generator."""

import math

import pytest

from hpr.env import ReferenceDriver, ego_route, load_map
from hpr.env.generator import ScenarioConfig, random_scenario, sample_map
from hpr.env.geometry import box_corners, boxes_overlap
from hpr.env.obstacles import ObstacleState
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
