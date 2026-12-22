"""The motion model behind the agent's actions, and the safety shield."""

import math

import numpy as np
import pytest

from hpr.env import Goal, ObstacleState, StaticObstacle, VehicleState, WorldState
from hpr.env.maps import straight_road
from hpr.env.sim2d import Sim2D
from hpr.planning import DrivingStack
from hpr.reachability import ReachabilityConfig
from hpr.rl.motion import Action, MotionModel
from hpr.rl.shield import FAILSAFE, PROPOSED, REPLACED, SafetyShield, _Context


class World:
    """An ego on a straight road with two lanes its way, and whatever stands or drives there."""

    def __init__(self, obstacles=(), v=8.0):
        self.map = straight_road()
        self.lane = max((lane for lane in self.map.lanes.values() if lane.left_id or lane.right_id),
                        key=lambda lane: lane.length)
        route = self.lane.centerline
        x, y = route.point_at(20.0)
        self.yaw = route.heading_at(20.0)
        self.ego = VehicleState(float(x), float(y), self.yaw, v)
        gx, gy = route.point_at(route.length - 5.0)
        self.sim = Sim2D(self.map, self.ego, Goal(float(gx), float(gy)), [], route=route)
        self.sim.route_lanes = [self.lane.id]
        self.stack = DrivingStack.for_sim(self.sim, reachability=ReachabilityConfig(horizon=2.0, ego_reach=False))
        self.motion = MotionModel(self.stack.planner.ref, self.sim.model.params)
        self.shield = SafetyShield(self.motion, self.stack.planner)
        self.obstacles = [self.at(**o) for o in obstacles]
        self.lane_offset = float(self.motion.road.to_offset(20.0, 0.0))        # the ego's lane, as an action's offset

    def at(self, ahead, side=0.0, v=0.0, kind="vehicle", turn=0.0, id="o1"):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return ObstacleState(id, kind, self.ego.x + ahead * c - side * s, self.ego.y + ahead * s + side * c,
                             self.yaw + turn, v, 0.0, 4.5, 1.8)

    def decide(self, action, steps=4):
        """The shield's decision after the obstacles have been seen for a few steps."""
        for i in range(steps, -1, -1):
            seen = [ObstacleState(o.id, o.kind, o.x - 0.2 * i * o.v * math.cos(o.yaw), o.y - 0.2 * i * o.v * math.sin(o.yaw),
                                  o.yaw, o.v, 0.0, o.length, o.width) for o in self.obstacles]
            state = WorldState(0.2 * (steps - i), self.ego.copy(), seen, self.sim.goal)
            _, _, reach = self.stack.perceive(state)
        return self.shield.filter(action, state, reach)


def test_the_rollout_reaches_the_target_speed_and_place():
    w = World()
    lo, hi = w.motion.road.limits(20.0)
    acts = [Action(12.0, w.lane_offset), Action(0.0, w.lane_offset), Action(8.0, hi), Action(8.0, lo)]
    ro = w.motion.rollout(w.ego, acts, 8.0)
    assert ro.v[0, -1] == pytest.approx(12.0, abs=0.5)
    assert ro.v[1, -1] < 0.1
    for i, target in ((2, hi), (3, lo)):
        assert w.motion.road.to_offset(ro.s[i, -1], ro.d[i, -1]) == pytest.approx(target, abs=0.3)
    assert np.all(np.diff(ro.s, axis=1) >= -1e-9)
    assert np.abs(np.diff(ro.v, axis=1)).max() <= 6.5 * 0.1 + 1e-6


def test_driving_an_action_follows_its_rollout():
    w = World()
    act = Action(10.0, w.motion.road.limits(20.0)[1])
    ro = w.motion.rollout(w.ego, [act], 2.0)
    w.motion.start(act, ro, 0.0)
    for _ in range(int(round(2.0 / w.sim.dt))):
        w.sim.apply_control(*w.motion.control(w.sim.get_ego_state(), w.sim.time))
        w.sim.step()
    e = w.sim.get_ego_state()
    assert math.hypot(e.x - ro.x[0, -1], e.y - ro.y[0, -1]) < 0.5
    assert e.v == pytest.approx(ro.v[0, -1], abs=0.4)


def test_the_body_reaches_further_out_in_a_bend():
    """Both ends of a straight body hang over the outer side of a curved road."""
    w = World()
    road = w.motion.road
    out = 0.5 * w.motion.params.width + 0.1                       # 0.1 m between the side of the body and the edge
    ro = w.motion.rollout(w.ego, [Action(8.0, w.lane_offset)] * 2, 0.4)
    ro.d[0], ro.d[1] = road.right_edge[0] + out, road.left_edge[0] - out
    ro.d[:, 0] = 0.0
    ro.yaw[:] = road.heading[0]
    assert not w.shield._off_road(ro, 1).any()
    road.curvature = np.full_like(road.curvature, 0.05)            # to the left with 20 m radius
    assert w.shield._off_road(ro, 1)[:, 0].tolist() == [True, False]


def test_a_free_road_leaves_the_action_alone():
    w = World()
    act = Action(12.0, w.lane_offset)
    d = w.shield.filter(act, *_clear(w))
    assert d.kind == PROPOSED and d.action is act and d.change == 0.0 and not d.intervened


def _clear(w):
    state = WorldState(0.0, w.ego, [], w.sim.goal)
    return state, w.stack.perceive(state)[2]


def test_driving_into_a_parked_car_is_replaced_by_something_close_and_safe():
    w = World([dict(ahead=16.0, kind="static")], v=8.0)
    act = Action(10.0, w.lane_offset)
    d = w.decide(act)
    assert d.kind == REPLACED and not d.proposed_safe and d.reason.startswith("o1")
    assert d.clearance >= 0.0 and 0.0 < d.change <= 1.0
    # nothing it also tried is safe and closer to what was asked for
    state = WorldState(0.8, w.ego, w.obstacles, w.sim.goal)
    faster = Action(d.action.speed + 2.5, d.action.offset)
    assert not w.shield.check([faster], state, w.stack.last_reach).safe[0] \
        or w.shield.distance(act, faster) >= w.shield.distance(act, d.action)


def test_no_way_out_brakes_as_hard_as_it_can():
    w = World([dict(ahead=8.5, side=s, kind="static", id=f"o{i}") for i, s in enumerate((-7.0, -3.5, 0.0, 3.5, 7.0))],
              v=11.0)
    d = w.decide(Action(12.0, w.lane_offset))
    assert d.kind == FAILSAFE
    assert d.rollout.v[0, 10] < 11.0 - 5.0


def test_beside_a_car_that_could_be_anywhere_the_fail_safe_keeps_away_from_it():
    left = 1.0 if World().lane.left_id else -1.0             # the side the ego's road goes on
    w = World([dict(ahead=1.0, side=3.0 * left, v=6.0)], v=6.0)
    into, beside, across = (Action(8.0, w.lane_offset + y * left) for y in (3.5, 0.0, 2.0))
    state = WorldState(0.0, w.ego, w.obstacles, w.sim.goal)
    reach = w.stack.perceive(state)[2]
    res = w.shield.check([into, across, beside], state, reach)
    res.conflict[:] = True                                   # inside its set from the start, whatever the ego does
    _, likely = _Context(w.shield, state, reach).likely_bodies()
    assert w.shield._least_bad(res, w.shield._likely_gaps(res, likely).min(axis=2)) == 2


def test_a_standing_ego_may_always_stay():
    w = World([dict(ahead=5.0, kind="static")], v=0.0)
    assert w.decide(Action(0.0, w.lane_offset)).kind == PROPOSED


def test_a_car_beside_the_ego_only_counts_when_it_moves_over():
    side = 3.5 if World().lane.left_id else -3.5
    beside = World([dict(ahead=1.0, side=side, v=8.0)])
    assert beside.decide(Action(8.0, beside.lane_offset)).kind == PROPOSED
    assert beside.decide(Action(8.0, beside.lane_offset + side)).intervened          # changing into it is not allowed
    merging = World([dict(ahead=3.0, side=0.8 * side, v=8.0, turn=-math.copysign(math.radians(15.0), side))])
    d = merging.decide(Action(10.0, merging.lane_offset))
    assert d.intervened and d.rollout.v[0, 10] < 8.0


def test_a_disabled_shield_only_reports():
    w = World([dict(ahead=14.0, kind="static")], v=9.0)
    w.shield.enabled = False
    act = Action(12.0, w.lane_offset)
    d = w.decide(act)
    assert d.action is act and not d.intervened and not d.proposed_safe


@pytest.mark.parametrize("v", [0.0, 6.0, 12.0])
def test_it_keeps_room_to_steer_round_what_stands_in_the_way(v):
    """The agent insists on driving straight at a parked car: the shield never lets it get stuck there."""
    w = World(v=v)
    left = 1.0 if w.lane.left_id else -1.0
    car = w.at(40.0, side=-0.5 * left, kind="static")
    ego = w.ego
    for k in range(60):
        state = WorldState(0.2 * k, ego, [car], w.sim.goal)
        reach = w.stack.perceive(state)[2]
        ro = w.shield.filter(Action(12.0, w.lane_offset), state, reach).rollout
        ego = VehicleState(ro.x[0, 2], ro.y[0, 2], ro.yaw[0, 2], ro.v[0, 2])
        past = (ego.x - car.x) * math.cos(w.yaw) + (ego.y - car.y) * math.sin(w.yaw)
        if past > 5.0:
            break
        assert np.hypot(ego.x - car.x, ego.y - car.y) > 1.85
    assert past > 5.0


def test_a_slow_ego_does_not_wait_for_what_never_moves():
    """Stopping would be the closest safe action, but a parked car will not drive away."""
    w = World([dict(ahead=11.0, kind="static")], v=0.0)
    lo, hi = w.motion.road.limits(20.0)
    blocked = w.decide(Action(3.0, w.lane_offset))
    assert blocked.kind == REPLACED
    assert blocked.rollout.s[0, -1] - blocked.rollout.s[0, 0] > 1.0
    assert abs(blocked.action.offset - w.lane_offset) > 0.5 and lo <= blocked.action.offset <= hi


def test_static_objects_need_less_buffer_at_walking_speed():
    """Passing a parked car 5 cm outside its set is fine at 1 m/s, but not at 8 m/s."""
    conflicts = []
    for v, ahead in ((1.0, 5.2), (8.0, 14.0)):
        w = World([dict(ahead=ahead, side=2.25, kind="static")], v=v)
        action = Action(v, w.lane_offset)
        w.decide(action, steps=30)                               # its place is known well by now
        state = WorldState(6.2, w.ego.copy(), w.obstacles, w.sim.goal)
        _, _, reach = w.stack.perceive(state)
        check = w.shield.check([action], state, reach)
        assert 0.0 < check.clearance[0].min() < w.shield.config.buffer
        conflicts.append(bool(check.exposed[0].any()))
    assert conflicts == [False, True]


def test_stopping_in_the_path_of_another_vehicle_is_the_second_choice():
    w = World([dict(ahead=30.0, side=20.0, v=6.0)], v=3.0)
    w.shield.config.rest_speed = 0.3                         # what counts as standing, wide for a clear case
    state = WorldState(0.0, w.ego, w.obstacles, w.sim.goal)
    reach = w.stack.perceive(state)[2]
    c, s = math.cos(w.yaw), math.sin(w.yaw)
    x, y = w.ego.x + 5.5 * c, w.ego.y + 5.5 * s              # something may cross just ahead after 1.8 s
    crossing = np.array([[x - 9.0 * s, y + 9.0 * c, x + 9.0 * s, y - 9.0 * c, 1.0]])
    reach.occupancies[0].sets = [np.zeros((0, 5)) if k < 9 else crossing for k in range(reach.steps)]
    gentle, hard = Action(0.0, w.lane_offset), Action(0.0, w.lane_offset, full_brake=True)
    stop = w.shield.check([gentle, hard], state, reach)
    assert stop.safe.all() and list(stop.clear) == [False, True]     # both stop in time, one with its nose in the way
    assert w.shield.filter(gentle, state, reach).clearance > 0.0
