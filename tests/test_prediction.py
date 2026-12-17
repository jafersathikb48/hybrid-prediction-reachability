"""Prediction: the full predictor on simulated traffic (destinations, failures, learning)."""

import pytest

from hpr.env import (Goal, ObstacleState, ReferenceDriver, ScriptedVehicle, Sim2D, VehicleState,
                     WorldState, ego_route, four_way_intersection, make_scenario, straight_road)
from hpr.env.geometry import straight
from hpr.prediction import (BEHAVIOUR, SPEED, TRACKING, MemoryConfig, PredictionConfig, Predictor,
                            TrafficMemory)


def drive(sim, predictor, seconds=None, driver=True):
    """Run a scenario through the predictor every 0.2 s; returns the results."""
    out = []
    drv = ReferenceDriver(ego_route(sim), 10.0, params=sim.model.params) if driver else None
    while not sim.done and (seconds is None or sim.time < seconds - 1e-9):
        st = sim.get_state()
        out.append(predictor.update(st))
        if drv:
            sim.apply_control(*drv(st))
        for _ in range(sim.steps_per(0.2)):
            if sim.step().done:
                break
    return out

def test_turning_vehicle_is_predicted_to_turn():
    m = four_way_intersection()
    turn = "S_in_0:right"
    car = ScriptedVehicle("turner", m.destinations[turn].path, 9.0, s0=10.0, true_destination=turn)
    ego = VehicleState(*m.lane("N_in_0").centerline.point_at(5.0), m.lane("N_in_0").centerline.heading_at(5.0), 0.0)
    sim = Sim2D(m, ego, Goal(ego.x, ego.y + 1000.0), [car], max_time=12.0)
    pred = Predictor(m)
    res = drive(sim, pred, driver=False)
    probs = []
    for r in res:
        p = r.get("turner")
        if p is not None and p.lane and m.lanes[p.lane].in_junction:
            probs.append(p.probabilities().get(turn, 0.0))
    assert probs and max(probs) > 0.9
    assert probs[-1] > 0.9

def test_cut_in_is_seen_as_a_lane_change():
    sim = make_scenario("straight_cut_in")
    pred = Predictor(sim.get_map())
    res = drive(sim, pred, seconds=5.0)
    # the cut-in starts at 2.5 s; the lane change becomes the most likely destination soon after
    top = [(r.time, r.get("cutter").top.move) for r in res if r.get("cutter") is not None]
    lc = [t for t, mv in top if mv.startswith("lane_change")]
    assert lc and lc[0] < 3.6
    before = [mv for t, mv in top if 1.0 <= t < 2.4]
    assert before and all(mv == "straight" for mv in before)

def test_sudden_brake_is_a_speed_failure():
    sim = make_scenario("straight_sudden_brake")
    pred = Predictor(sim.get_map())
    res = drive(sim, pred, seconds=6.0)
    fails = [(r.time, r.get("lead").failure) for r in res if r.get("lead") is not None]
    speed = [t for t, f in fails if f == SPEED]
    assert speed and 4.0 < speed[0] < 5.2
    assert not any(f == SPEED for t, f in fails if t < 4.0)
    # the response stretches the prediction along the path
    p = next(r.get("lead") for r in res if r.time == pytest.approx(speed[0]))
    assert p.top.along is not None and not p.fallback

def test_wrong_way_vehicle_falls_back_to_reachability():
    m = straight_road()
    lane = m.lane("E_0").centerline
    reverse = straight(lane.end, lane.start)
    wrong_way = ScriptedVehicle("wrong_way", reverse, 6.0, s0=50.0, length=2.0, width=0.8)
    ego = VehicleState(*m.lane("E_1").centerline.point_at(5.0), 0.0, 5.0)
    sim = Sim2D(m, ego, Goal(240.0, ego.y), [wrong_way], max_time=8.0)
    pred = Predictor(m)
    res = drive(sim, pred, seconds=3.0, driver=False)
    last = res[-1].get("wrong_way")
    assert last.fallback and last.failure == BEHAVIOUR
    assert last.top.move == "unmapped"
    assert "wrong_way" in res[-1].fallback

def test_new_track_is_not_trusted_yet():
    m = straight_road()
    y = float(m.lane("E_0").centerline.point_at(0.0)[1])
    pred = Predictor(m)
    ego = VehicleState(10.0, y, 0.0, 10.0)
    o = ObstacleState("new", "vehicle", 40.0, y, 0.0, 10.0, 0.0, 4.5, 1.8)
    r = pred.update(WorldState(0.0, ego, [o], Goal(200.0, 0.0)))
    p = r.get("new")
    assert p.failure == TRACKING and p.fallback
    for k in range(1, 5):
        o = ObstacleState("new", "vehicle", 40.0 + 2.0 * k, y, 0.0, 10.0, 0.0, 4.5, 1.8)
        r = pred.update(WorldState(0.2 * k, ego, [o], Goal(200.0, 0.0)))
    assert not r.get("new").fallback

def test_margins_are_learned_from_passing_traffic():
    from hpr.env.generator import ScenarioConfig, random_scenario
    from hpr.env.sensors import REALISTIC
    sim = random_scenario("four_way_intersection", seed=3, config=ScenarioConfig(sensor=REALISTIC))
    pred = Predictor(sim.get_map(), PredictionConfig(record_outcomes=True),
                     memory=TrafficMemory(MemoryConfig(min_samples=20)))
    drive(sim, pred)
    pred.reset()
    assert pred.memory.checked > 50
    assert len(pred.outcomes) == pred.counts["checked"]
    learned = [g for g in pred.memory.groups if g[0] == "move"]
    assert learned
    # once learned, margins no longer come from the cold-start default
    some = pred.outcomes[-1]
    if some.realized is not None:
        _, group = pred.memory.margins(some.realized.dest.id, some.realized.dest.move, some.v0)
        assert group != "cold start"
