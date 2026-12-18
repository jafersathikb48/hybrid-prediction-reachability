"""Evaluation: the methods, one scored drive, the summaries and the report."""

import math

import numpy as np
import pytest

from hpr.env import make_scenario
from hpr.env.generator import ScenarioConfig
from hpr.evaluation import METHODS, paired, report, run_drive, summarise, summarise_all, wilson
from hpr.planning import DrivingStack, drive
from hpr.prediction import PredictionConfig, Predictor, TrafficMemory


def test_wilson_interval_contains_the_rate_and_stays_within_0_and_1():
    lo, hi = wilson(0, 100)
    assert lo == 0.0 and 0.0 < hi < 0.05
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi
    assert wilson(100, 100)[1] == pytest.approx(1.0)
    assert wilson(0, 0) == (0.0, 0.0)


def test_every_method_builds_its_configs():
    assert list(METHODS)[0] == "hybrid"
    for m in METHODS.values():
        assert m.prediction_config().record_outcomes
        assert m.reachability_config().policy.name == m.reachability
    assert not METHODS["no_sharing"].prediction_config().share_errors
    assert METHODS["shared_margin"].prediction_config().policy.name == "pooled"
    assert not METHODS["no_screening"].screening


def test_without_error_sharing_each_vehicle_learns_alone():
    sim = make_scenario("intersection_turns")
    shared = TrafficMemory()
    pred = Predictor(sim.get_map(), PredictionConfig(share_errors=False), memory=shared)
    while not sim.done and sim.time < 12.0:
        pred.update(sim.get_state())
        for _ in range(4):
            sim.step()
    pred.reset()
    assert pred.counts["checked"] > 0
    assert shared.checked == 0                          # no errors went into the shared memory
    assert not shared.groups


def test_the_stack_drives_without_screening():
    sim = make_scenario("straight_cut_in")
    stack = DrivingStack.for_sim(sim, use_screening=False)
    ep = drive(sim, stack)
    assert ep.outcome == "goal"
    assert stack.last_screening is None
    assert all(s.screening_ms < 1.0 for s in ep.steps)      # only the intended path is looked up


@pytest.mark.parametrize("method", ["hybrid", "worst_case"])
def test_one_scored_drive(method):
    res = run_drive("four_way_intersection", 200, method, ScenarioConfig(duration=20.0))
    assert res.method == method and res.outcome in ("goal", "collision", "timeout")
    assert res.steps > 50 and res.area_samples > 5
    assert all(o <= r + 1e-6 for o, r in zip(res.occupied_m2, res.reach_m2))
    assert set(res.compute_ms) == {"screening", "prediction", "reachability", "planning", "total"}
    if method == "hybrid":
        assert res.coverage_dest and res.coverage_move
        assert all(c <= o for c, o, _ in res.coverage_dest.values())
    else:                                                 # its sets do not use prediction margins
        assert not res.coverage_dest


def _row(method, seed, outcome, cov=None):
    return {"map": "m", "seed": seed, "method": method, "outcome": outcome, "completion": 1.0 if outcome == "goal"
            else 0.5, "collision_kind": "ego moving" if outcome == "collision" else "", "min_gap": 1.0,
            "mean_speed": 5.0, "stopped_share": 0.1, "hard_brakes": 1, "progress": 100.0, "rms_jerk": 1.0,
            "high_risk": 1.0, "status": {"clear": 1.0, "fallback": 0.0}, "steps": 10,
            "compute_ms": {k: [1.0, 2.0, 3.0]
                           for k in ("screening", "prediction", "reachability", "planning", "total")},
            "compute_samples": [4.0] * 10, "area_samples": 2, "reach_m2": [10.0] * 4, "occupied_m2": [2.0] * 4,
            "coverage_dest": cov or {}, "coverage_move": {"left": cov["d1"]} if cov else {},
            "coverage_step": [[1, 1]] * 20 if cov else [], "margin_m": [1.0, 2.0, 3.0, 4.0] if cov else [],
            "cold_start": [0, 5] if cov else [0, 0]}


def test_summaries_pairs_and_report():
    cov = {"d1": [95, 100, 30]}
    rows = [_row("hybrid", s, "goal", cov) for s in range(4)]
    rows += [_row("worst_case", 0, "collision"), _row("worst_case", 1, "goal"), _row("worst_case", 2, "timeout"),
             _row("worst_case", 3, "goal")]
    s = summarise([r for r in rows if r["method"] == "worst_case"])
    assert s["collision_rate"] == pytest.approx(0.25) and s["goal_rate"] == pytest.approx(0.5)
    assert s["occupied_share"]["4 s"] == pytest.approx(0.2)
    assert "coverage" not in s
    h = summarise([r for r in rows if r["method"] == "hybrid"])
    assert h["coverage"] == pytest.approx(0.95) and h["destinations"] == 1
    p = paired(rows, "worst_case")
    assert p["only_theirs_collided"] == 1 and p["only_ours_reached"] == 2
    full = summarise_all(rows)
    text = report(full, "test")
    assert "Hybrid (ours)" in text and "Worst case" in text and "Prediction coverage" in text
    assert not math.isnan(full["totals"]["hybrid"]["compute_ms"]["total"])
    assert np.isfinite(full["totals"]["worst_case"]["compute_p99_ms"])
