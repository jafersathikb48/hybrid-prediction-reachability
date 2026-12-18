"""Reachability: the builder, the safety check, policies, and the sets of real scenario vehicles."""

import numpy as np
import pytest

from hpr.env import (Goal, ReferenceDriver, VehicleState, WorldState, ego_route, make_scenario,
                     straight_road)
from hpr.env.obstacles import ObstacleState
from hpr.prediction import Predictor, TrafficMemory
from hpr.reachability import CONSTANT_VELOCITY, HYBRID, WORST_CASE, Reachability, ReachabilityConfig
from hpr.reachability.evaluation import route_candidates, truth_conflicts
from hpr.reachability.geometry import contains_points
from hpr.reachability.reachability import point_in_sets
from hpr.screening import ObstacleScreener

TIMES = np.round(np.arange(0.0, 4.0 + 1e-9, 0.2), 6)


def covered(sets, k, x, y):
    return bool(contains_points(sets[k], np.array([[x, y]]))[0])


def covered_any(sets, x, y):
    return any(covered(sets, k, x, y) for k in range(len(sets)))


def vehicle(vid, x, y, yaw=0.0, v=10.0, vtype="car"):
    return ObstacleState(vid, "vehicle", x, y, yaw, v, 0.0, 4.5, 1.8, vtype)


def world(ego, obstacles, t=0.0):
    return WorldState(t, ego, obstacles, Goal(ego.x + 200.0, ego.y))


# ---------------------------------------------------------------- builder and check
def test_parked_car_blocks_driving_through_but_not_stopping():
    sim = make_scenario("straight_static")
    st = sim.get_state()
    res = Reachability(sim.get_map(), ego_params=sim.model.params).update(st)
    parked = res.get("parked_car")
    assert parked is not None and parked.kind == "static"
    route = ego_route(sim)
    # drive the ego right next to the parked car: through it, and stopping short of it
    s_car = route.project(*[(o.x, o.y) for o in st.obstacles if o.id == "parked_car"][0])[0]
    through = np.array([[*route.point_at(min(route.length, s_car - 20.0 + 10.0 * t)),
                         route.heading_at(s_car)] for t in res.times])
    short = np.array([[*route.point_at(s_car - 20.0 + min(10.0 * t, 8.0)), route.heading_at(s_car)]
                      for t in res.times])
    chk = res.check(np.stack([through, short]))
    assert not chk.safe[0] and chk.conflict_with(0) == "parked_car"
    assert chk.safe[1]
    assert chk.time_to_conflict()[0] < 2.0
    assert chk.clearance.shape == (2, len(res.times) - 1)


def test_vehicle_behind_in_ego_lane_is_rear_and_left_out_of_the_check():
    m = straight_road()
    y1 = m.lane("E_1").centerline.point_at(0.0)[1]
    ego = VehicleState(60.0, y1, 0.0, 10.0)
    st = world(ego, [vehicle("follower", 50.0, y1, v=12.0), vehicle("ahead", 90.0, y1, v=5.0)])
    res = Reachability(m).update(st)
    assert res.get("follower").rear and not res.get("ahead").rear
    stop = np.array([[60.0 + min(10.0 * t, 6.0), y1, 0.0] for t in res.times])[None]
    assert res.check(stop).safe[0]
    assert not res.check(stop, include_rear=True).safe[0]
    assert res.check(stop, ignore=("follower",), include_rear=True).safe[0]


def test_a_vehicle_the_sensor_misses_for_a_moment_keeps_its_sets_moved_on_in_time():
    m = straight_road()
    y0 = m.lane("E_0").centerline.point_at(0.0)[1]
    y1 = m.lane("E_1").centerline.point_at(0.0)[1]
    ego = VehicleState(30.0, y1, 0.0, 10.0)
    builder = Reachability(m)
    first = builder.update(world(ego, [vehicle("side", 50.0, y0, v=10.0)])).get("side")
    # the next step the detection drops out: the sets built 0.2 s ago carry on, one interval on
    lost = builder.update(world(ego, [], t=0.2)).get("side")
    assert lost is not None and lost.reason.startswith("not seen for 0.2 s")
    assert len(lost.sets) == len(first.sets)
    for k in range(len(first.sets) - 1):
        assert np.array_equal(lost.sets[k], first.sets[k + 1])
    # the last interval had no set yet: the final one, stretched on along the lane
    tail, end = lost.sets[-1], first.sets[-1]
    assert np.allclose(tail[:, [0, 1, 3, 4]], end[:, [0, 1, 3, 4]])
    assert np.all(tail[:, 2] > end[:, 2] + 4.0)        # 0.2 s at 10 m/s plus 4 s of speeding up
    assert builder.update(world(ego, [], t=0.4)).get("side") is not None
    assert builder.update(world(ego, [], t=0.6)).get("side") is not None
    assert builder.update(world(ego, [], t=0.8)).get("side") is None        # gone after 0.6 s
    # seen again, it gets fresh sets; a vehicle screening leaves out is not carried on
    back = builder.update(world(ego, [vehicle("side", 66.0, y0, v=10.0)], t=1.0)).get("side")
    assert back is not None and not back.reason.startswith("not seen")
    off = Reachability(m, ReachabilityConfig(coast=0.0))
    off.update(world(ego, [vehicle("side", 50.0, y0, v=10.0)]))
    assert off.update(world(ego, [], t=0.2)).get("side") is None


def test_constant_velocity_and_worst_case_policies():
    m = straight_road()
    y0 = m.lane("E_0").centerline.point_at(0.0)[1]
    y1 = m.lane("E_1").centerline.point_at(0.0)[1]
    ego = VehicleState(30.0, y1, 0.0, 10.0)
    st = world(ego, [vehicle("side", 50.0, y0, v=10.0)])
    cv = Reachability(m, ReachabilityConfig(policy=CONSTANT_VELOCITY)).update(st).get("side")
    wc = Reachability(m, ReachabilityConfig(policy=WORST_CASE)).update(st).get("side")
    assert cv.kind == "constant_velocity" and wc.kind == "lane"
    y2 = m.lane("E_2").centerline.point_at(0.0)[1]
    assert covered(cv.sets, 19, 90.0, y0) and not covered(cv.sets, 19, 90.0, y2)
    assert not covered(cv.sets, 19, 60.0, y0)                   # only where it is expected by then
    assert covered(wc.sets, 19, 85.0, y1) and covered(wc.sets, 19, 60.0, y0)   # lane changes, braking


def test_safe_region_is_inside_the_ego_reach():
    sim = make_scenario("straight_sudden_brake")
    st = sim.get_state()
    res = Reachability(sim.get_map(), ego_params=sim.model.params).update(st)
    areas = res.areas([4, 19])
    for k in (4, 19):
        reg = res.safe_region(k, res=1.0)
        assert (reg.safe & ~reg.reach).sum() == 0
        assert reg.area(reg.safe) <= reg.area(reg.reach)
    assert areas is not None


# ---------------------------------------------------------------- with prediction
def drive(name, until, policies=(HYBRID,)):
    sim = make_scenario(name)
    route = ego_route(sim)
    drv = ReferenceDriver(route, 10.0, params=sim.model.params)
    screener = ObstacleScreener(ego_params=sim.model.params)
    pred = Predictor(sim.get_map())
    builders = [Reachability(sim.get_map(), ReachabilityConfig(policy=p), sim.model.params) for p in policies]
    out = []
    while not sim.done and sim.time < until - 1e-9:
        st = sim.get_state()
        sc = screener.update(st, route)
        p = pred.update(st, sc)
        out.append((st, sc, p, [b.update(st, sc, p) for b in builders]))
        sim.apply_control(*drv(st))
        for _ in range(sim.steps_per(0.2)):
            if sim.step().done:
                break
    return sim, out


def test_cut_in_vehicle_set_reaches_the_ego_lane():
    sim, out = drive("straight_cut_in", 3.4)
    m = sim.get_map()
    st, sc, p, (res,) = out[-1]
    occ = res.get("cutter")
    assert occ is not None
    cutter = st.obstacle("cutter")
    s_e1, _ = m.lane("E_1").centerline.project(cutter.x, cutter.y)
    ahead = m.lane("E_1").centerline.point_at(s_e1 + 15.0)
    assert any(point_in_sets(occ, k, ahead[None])[0] for k in range(res.steps))


def test_sudden_brake_gets_the_speed_failure_envelope_and_holds_the_truth():
    sim, out = drive("straight_sudden_brake", 4.8)
    kinds = [set(r[3][0].get("lead").kinds) for r in out if r[3][0].get("lead") is not None and r[0].time > 4.0]
    assert any("envelope" in k or "lane" in k for k in kinds)
    # the lead's position now is inside every result's first interval
    for st, sc, p, (res,) in out[5:]:
        occ = res.get("lead")
        if occ is None:
            continue
        o = st.obstacle("lead")
        assert point_in_sets(occ, 0, np.array([[o.x, o.y]]))[0]


# ---------------------------------------------------------------- evaluation helpers
def test_route_candidates_and_truth_conflicts():
    m = straight_road()
    route = m.destinations["E_1:straight"].path
    y1 = m.lane("E_1").centerline.point_at(0.0)[1]
    cands, s0 = route_candidates(route, 20.0, y1, 10.0, TIMES, accels=(1.5, 0.0, -6.0))
    assert cands.shape == (3, len(TIMES), 3) and s0 == pytest.approx(20.0, abs=0.1)
    d = cands[:, -1, 0] - 20.0
    assert d[0] > d[1] > d[2] and d[2] == pytest.approx(10.0 ** 2 / 12.0, abs=0.05)
    # a car parked 40 m ahead: only the hard-braking candidate keeps clear
    truth = {"parked": np.tile([60.0, y1, 0.0], (len(TIMES), 1)),
             "behind": np.tile([5.0, y1, 0.0], (len(TIMES), 1))}
    sizes = {"parked": (4.5, 1.8), "behind": (4.5, 1.8)}
    hit, first = truth_conflicts(cands, (4.5, 1.8), truth, sizes, rear={"behind"})
    assert hit.tolist() == [True, True, False]
    assert first[0] <= first[1] and first[2] == -1


def test_high_risk_vehicle_gets_destination_sets_once_margins_are_learned():
    memory = TrafficMemory()
    for rep in range(2):
        sim = make_scenario("straight_cut_in")
        route = ego_route(sim)
        drv = ReferenceDriver(route, 10.0, params=sim.model.params)
        screener = ObstacleScreener(ego_params=sim.model.params)
        pred = Predictor(sim.get_map(), memory=memory)
        builder = Reachability(sim.get_map(), ego_params=sim.model.params)
        seen = []
        while not sim.done and sim.time < 8.0:          # the first run teaches the margins
            st = sim.get_state()
            sc = screener.update(st, route)
            res = builder.update(st, sc, pred.update(st, sc))
            occ = res.get("cutter")
            if occ is not None and occ.label == "high_risk":
                seen.append((st, occ))
            sim.apply_control(*drv(st))
            for _ in range(sim.steps_per(0.2)):
                if sim.step().done:
                    break
        pred.reset()
    m = sim.get_map()
    y2 = m.lane("E_2").centerline.point_at(0.0)[1]
    predicted = [(st, occ) for st, occ in seen if occ.kind == "predicted"]
    assert predicted, [occ.reason for _, occ in seen]
    for st, occ in predicted:
        o = st.obstacle("cutter")
        assert point_in_sets(occ, 0, np.array([[o.x, o.y]]))[0]
        # kept to the lanes it uses: never the far lane on the other side of the ego lane
        assert not any(point_in_sets(occ, k, np.array([[o.x + 10.0, y2]]))[0] for k in range(10))
