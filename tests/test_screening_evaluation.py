"""Tests for measuring screening against ground truth."""

import pytest

from hpr.env.generator import ScenarioConfig
from hpr.env.sensors import REALISTIC
from hpr.env.traffic import TrafficConfig
from hpr.screening import ScreeningConfig
from hpr.screening.evaluation import BASIC_CONFIG, evaluate, record_run, score_run


@pytest.fixture(scope="module")
def run():
    cfg = ScenarioConfig(traffic=TrafficConfig(density=40), duration=20.0, sensor=REALISTIC)
    return record_run("four_way_intersection", seed=1, scenario=cfg)


def test_recording_has_one_entry_per_planning_step(run):
    assert len(run.observed) == len(run.danger) == len(run.near) > 50
    assert run.route is not None and run.route.length > 50
    times = [s.time for s in run.observed]
    assert all(abs(b - a - 0.2) < 1e-6 for a, b in zip(times, times[1:]))
    for danger, near in zip(run.danger, run.near):
        assert set(danger) <= near
        assert all(0.0 <= t <= 4.0 + 1e-6 for t in danger.values())


def test_scores_are_consistent(run):
    sc = score_run(run)
    assert sc.steps == len(run.observed)
    assert sc.caught <= sc.handled <= sc.dangerous
    assert sc.false_alarms <= sc.high_risk
    assert len(sc.leads) == len(sc.moving)
    assert sc.unsafe_drops == 0


def test_tuned_screening_sends_less_to_prediction(run):
    basic, _ = evaluate([run], BASIC_CONFIG, use_route=False)
    tuned, _ = evaluate([run], ScreeningConfig(), use_route=True)
    assert tuned.high_risk_per_step <= basic.high_risk_per_step
    for s in (basic, tuned):
        assert 0.0 <= s.recall <= 1.0 and 0.0 <= s.false_alarm_rate <= 1.0
        assert s.dropped_share + s.reachability_share + s.prediction_share == pytest.approx(1.0)
