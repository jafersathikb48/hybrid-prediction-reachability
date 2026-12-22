"""MetaDrive behind the simulator interface. Skipped when MetaDrive is not installed."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("metadrive", reason="MetaDrive is not installed")

from hpr.env import SimulatorInterface  # noqa: E402
from hpr.env.metadrive_sim import MetaDriveConfig, MetaDriveSim  # noqa: E402
from hpr.env.metadrive_traffic import MIXES  # noqa: E402
from hpr.planning import DrivingStack  # noqa: E402
from hpr.rl.motion import Action, MotionModel  # noqa: E402
from hpr.rl.scenarios import MetaDriveScenarios  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    """MetaDrive allows one simulator per process, so all tests share it."""
    sim = MetaDriveSim(MetaDriveConfig(sensor=None))
    yield sim
    sim.close()


def run(sim, seconds, steer=0.0, accel=0.0):
    for _ in range(int(round(seconds / sim.dt))):
        sim.apply_control(steer, accel)
        sim.step()


def picture(sim):
    e = sim.get_ego_state()
    return np.array([[e.x, e.y, e.yaw, e.v]] + [[o.x, o.y, o.yaw, o.v] for o in sim.true_obstacles()])


def test_an_episode_starts_on_its_route(sim):
    state = sim.load(1, "mostly_dynamic")
    assert isinstance(sim, SimulatorInterface)
    assert state.time == 0.0 and state.obstacles
    assert state.ego.v == pytest.approx(sim.config.start_speed, abs=0.2)
    s, d = sim.route.project(state.ego.x, state.ego.y)
    assert abs(d) < 0.2 and s < 20.0
    assert sim.route.length > 100.0
    assert math.hypot(*(sim.route.end - np.array([sim.goal.x, sim.goal.y]))) < 1e-6
    assert sim.steps_per(0.2) == 2


@pytest.mark.parametrize("mix", list(MIXES))
def test_each_mix_has_its_share_of_static_obstacles(sim, mix):
    share = []
    for seed in range(6):
        kinds = [o.kind for o in sim.load(seed, mix).obstacles]
        share.append(np.mean([k == "static" for k in kinds]))
    if mix == "only_static":
        assert min(share) == 1.0
    elif mix == "only_dynamic":
        assert max(share) == 0.0
    elif mix == "mostly_static":
        assert np.mean(share) > 0.6
    else:
        assert 0.0 < np.mean(share) < 0.6        # one row of cones counts as three objects


def test_a_seed_always_gives_the_same_episode(sim):
    seen = []
    for _ in range(2):
        sim.load(4, "mostly_dynamic")
        start = picture(sim)
        run(sim, 4.0, accel=0.5)
        seen.append((start, picture(sim)))
        sim.load(9, "only_static")                 # something else in between
    np.testing.assert_allclose(seen[0][0], seen[1][0], atol=1e-6)
    np.testing.assert_allclose(seen[0][1], seen[1][1], atol=5e-3)         # the physics settles to a few mm


def test_obstacles_start_clear_of_the_ego_and_on_the_road(sim):
    for seed in range(4):
        state = sim.load(seed, "mostly_static")
        for o in state.obstacles:
            assert math.hypot(o.x - state.ego.x, o.y - state.ego.y) > 12.0
            assert sim.get_map().nearest_lane(o.x, o.y) is not None


@pytest.mark.parametrize("accel", [2.0, -2.0, -5.0])
def test_the_ego_accelerates_as_commanded(sim, accel):
    sim.load(0, "only_static")
    v0 = sim.get_ego_state().v
    run(sim, 0.8, accel=accel)
    assert (sim.get_ego_state().v - v0) / 0.8 == pytest.approx(accel, abs=0.35 * abs(accel))


def test_the_ego_turns_as_a_bicycle_would(sim):
    sim.load(0, "only_static")
    e0, steer = sim.get_ego_state(), math.radians(4.0)
    run(sim, 1.0, steer=steer)
    e1 = sim.get_ego_state()
    expected = 0.5 * (e0.v + e1.v) * math.tan(steer) / sim.model.params.wheelbase
    assert e1.yaw - e0.yaw == pytest.approx(expected, rel=0.35)          # the tyres answer a little late


def test_driving_into_an_obstacle_ends_the_episode(sim):
    sim.load(0, "only_static")
    path = sim.route
    while not sim.done:                 # follow the route and never brake
        e = sim.get_ego_state()
        s, _ = path.project(e.x, e.y)
        tx, ty = path.point_at(min(s + 8.0, path.length))
        bend = math.atan2(ty - e.y, tx - e.x) - e.yaw
        sim.apply_control(math.atan(2 * sim.model.params.wheelbase * math.sin(bend) / 8.0), 0.8 * (8.0 - e.v))
        sim.step()
    assert sim.last_result.collision and sim.collisions
    assert sim.collisions[0][1].startswith("static")
    before = sim.time
    assert sim.step() is sim.last_result and sim.time == before           # nothing moves after the end


def test_longer_routes_get_more_time(sim):
    limits = []
    for seed in (4, 9, 11):
        sim.load(seed, "only_static")
        limits.append(sim.max_time)
        assert sim.max_time == pytest.approx(max(100.0, sim.route.length / 4.0))
    assert max(limits) > 100.0


def test_the_agents_motion_model_fits_the_car_in_bends(sim):
    """The tyres slip outwards in a bend. The rollouts know that, so their errors do not add up to one side."""
    sim.load(4, "only_static")
    manager = sim.env.engine.obstacle_manager
    manager.clear_objects([o.id for o in manager.static])
    manager.static.clear()
    motion = MotionModel(DrivingStack.for_sim(sim).planner.ref, sim.model.params)
    outwards = []
    while not sim.done:
        ego = sim.get_ego_state()
        action = Action(9.0, 0.0)
        plan = motion.rollout(ego, [action], 1.0)
        motion.start(action, plan, sim.time)
        for _ in range(sim.steps_per(1.0)):
            sim.apply_control(*motion.control(sim.get_ego_state(), sim.time))
            sim.step()
        after = sim.get_ego_state()
        d = motion.ref.locate(after.x, after.y, after.yaw, motion._s).d
        bend = motion.road.curvature[motion.road.station(plan.s[0])].mean()
        if abs(bend) > 0.015:
            outwards.append(-np.sign(bend) * (d - plan.d[0, -1]))
    assert sim.last_result.goal_reached and len(outwards) >= 5
    assert abs(np.mean(outwards)) < 0.05


def test_leaving_the_road_ends_the_episode(sim):
    sim.load(0, "only_dynamic")
    for _ in range(100):
        if sim.done:
            break
        sim.apply_control(-0.25, 1.0)
        sim.step()
    assert sim.last_result.off_road and sim.done and not sim.last_result.goal_reached


def test_commands_must_be_finite(sim):
    sim.load(0, "only_static")
    with pytest.raises(ValueError):
        sim.apply_control(float("nan"), 0.0)


def test_the_driving_stack_runs_on_it(sim):
    sim.load(1, "mostly_dynamic")
    stack = DrivingStack.for_sim(sim)
    start = sim.route.project(sim.ego.x, sim.ego.y)[0]
    for _ in range(25):
        state = sim.get_state()
        stack.plan(state)
        for i in range(sim.steps_per(0.2)):
            sim.apply_control(*stack.control(sim.get_ego_state(), sim.time))
            sim.step()
    assert not sim.done
    s, d = sim.route.project(sim.ego.x, sim.ego.y)
    assert s - start > 20.0 and abs(d) < 5.0
    assert stack.last_screening is not None and stack.last_reach is not None


def test_side_lanes_continue_through_road_joints_and_junctions(sim):
    """The planner may change lanes anywhere MetaDrive's parallel lanes run, not only within one road piece."""
    sim.load(1, "only_static")
    ref = DrivingStack.for_sim(sim).planner.ref
    n = int(ref.goal_s) - 1
    lanes = [1 + len(ref.left_offsets[i]) + len(ref.right_offsets[i]) for i in range(n)]
    assert min(lanes) == sim.config.lanes


def test_traffic_looks_beside_itself_before_changing_lanes(sim):
    sim.load(4, "only_dynamic")
    driver = next(p for p in (sim.env.engine.get_policy(c.name) for c in sim.env.engine.obstacle_manager.asleep))
    car = driver.control_object
    lane = car.lane

    def other(ahead, speed=0.0, side=0.0):
        s, _ = lane.local_coordinates(car.position)
        return SimpleNamespace(position=lane.position(s + ahead, side), LENGTH=4.5, speed=speed)

    assert driver._room_beside([], lane)
    assert not driver._room_beside([other(1.0)], lane)
    assert not driver._room_beside([other(-10.0, speed=8.0)], lane)          # comes up from behind
    assert driver._room_beside([other(-10.0)], lane)
    assert driver._room_beside([other(1.0, side=5.0)], lane)                 # in yet another lane


def test_traffic_brakes_for_a_vehicle_that_only_reaches_into_its_path(sim):
    sim.load(4, "only_dynamic")
    driver = next(p for p in (sim.env.engine.get_policy(c.name) for c in sim.env.engine.obstacle_manager.asleep))
    car = driver.control_object
    lane = car.lane
    car.set_velocity(np.asarray(car.heading) * 8.0)
    s, _ = lane.local_coordinates(car.position)

    def across(side):
        """A car standing at a right angle to the lane, its middle ``side`` metres from the lane's."""
        return SimpleNamespace(position=lane.position(s + 12.0, side), heading_theta=lane.heading_theta_at(s) + math.pi / 2,
                               heading=(0.0, 0.0), LENGTH=4.5, WIDTH=1.85, speed=0.0, velocity=(0.0, 0.0))

    path = driver._road_ahead(lane)
    assert driver._keep_clear([across(3.0)], path, None) < -0.1              # its nose is in the way
    assert driver._keep_clear([across(4.5)], path, None) == 1.0


def test_traffic_keeps_its_lane_to_the_end_of_the_map(sim):
    """Drivers go on past their first destination, and slow down for bends they could not hold."""
    lost = {}
    for seed in (900005, 910006):                   # two roads with roundabouts
        sim.load(seed, "only_dynamic")
        manager = sim.env.engine.obstacle_manager
        for _ in range(300):
            run(sim, sim.dt, accel=0.6 if sim.get_ego_state().v < 5.0 else 0.0)
            for car in manager.driving:
                lane = sim.env.engine.get_policy(car.name).routing_target_lane
                if lane is not None and car.id not in manager.leaving:
                    s, lat = lane.local_coordinates(car.position)
                    lost[car.id] = max(lost.get(car.id, 0.0), s - lane.length, abs(lat))
            if sim.done:
                break
    assert len(lost) > 8 and max(lost.values()) < 4.5


def test_jammed_vehicles_are_taken_off_the_road(sim):
    sim.load(4, "only_dynamic")
    manager = sim.env.engine.obstacle_manager
    run(sim, 0.2, accel=0.5)
    car = manager.driving[0]
    name = manager.names[car.id]
    manager.stood[car.id] = manager.config.clear_after
    sim.env.engine.get_policy(car.name).act = lambda *a, **k: [0.0, -1.0]
    car.set_velocity([0.0, 0.0])
    run(sim, 0.2, accel=0.5)
    assert car not in manager.driving and name not in [o.id for o in sim.true_obstacles()]


def test_a_fresh_simulator_forgets_the_episodes_before(sim):
    sim.close()                                                  # room for the one below
    source = MetaDriveScenarios(MetaDriveConfig(sensor=None), fresh=True)
    after = []
    for others in ((), ((7, "only_dynamic"),)):
        for seed, mix in (*others, (0, "only_dynamic")):
            one = source.start(seed, mix)
            run(one, 15.0, accel=0.3)
        after.append(picture(one))
    source.close()
    assert np.array_equal(*after)
