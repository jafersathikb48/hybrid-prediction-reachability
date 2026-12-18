"""Prediction: recording scenarios, scoring them and combining scores."""

import pickle

import pytest

from hpr.env.generator import ScenarioConfig
from hpr.env.sensors import REALISTIC
from hpr.prediction import PredictionConfig
from hpr.prediction.evaluation import Scores, cached_run, record_run, replay, summary


@pytest.fixture(scope="module")
def runs():
    cfg = ScenarioConfig(sensor=REALISTIC, duration=12.0)
    return [record_run("straight_road", seed, cfg) for seed in (1, 2)]


def test_replay_scores_every_part(runs):
    sc, memory = replay(runs, warmup=1)
    s = summary(sc)
    assert s["vehicle_steps"] > 50
    assert set(s["coverage"]) == {"full", "fixed", "pooled", "by_destination", "personal"}
    assert 0.0 <= s["coverage"]["full"] <= 1.0
    te = s["trajectory_error_m"]
    for name in ("constant velocity", "CTRA", "most likely destination"):
        errs = list(te[name].values())
        assert all(e == e for e in errs) and errs[0] < errs[-1]     # finite, and growing with time
    assert memory.checked > 0


def test_low_risk_vehicles_can_be_predicted_less_often(runs):
    every, _ = replay(runs[:1])
    third, memory = replay(runs[:1], config=PredictionConfig(background_every=3))
    assert third.vehicle_steps < 0.75 * every.vehicle_steps
    assert memory.checked > 0          # they still teach the memory


def test_scores_merge_and_survive_pickling(runs):
    a, _ = replay(runs[:1])
    b, _ = replay(runs[1:])
    total = pickle.loads(pickle.dumps(a))
    total.merge(b)
    assert total.vehicle_steps == a.vehicle_steps + b.vehicle_steps
    assert total.ade_n["CTRA"].sum() == a.ade_n["CTRA"].sum() + b.ade_n["CTRA"].sum()
    n = total.cov_n[("full", "all")]
    assert n.sum() == a.cov_n[("full", "all")].sum() + b.cov_n[("full", "all")].sum()
    assert isinstance(Scores().merge(total), Scores)


def test_recordings_are_cached(tmp_path):
    cfg = ScenarioConfig(sensor=REALISTIC, duration=4.0)
    first = cached_run("straight_road", 5, cfg, str(tmp_path))
    assert len(list(tmp_path.iterdir())) == 1
    again = cached_run("straight_road", 5, cfg, str(tmp_path))
    assert len(again.observed) == len(first.observed)
