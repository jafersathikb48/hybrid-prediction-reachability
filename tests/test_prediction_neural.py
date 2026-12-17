"""Prediction: the optional neural refinement (runs in NumPy, no PyTorch needed)."""

import numpy as np
import pytest

from hpr.env import four_way_intersection
from hpr.env.generator import ScenarioConfig
from hpr.env.sensors import REALISTIC
from hpr.prediction import PathFollowingModel, PredictionConfig, Predictor
from hpr.prediction.evaluation import record_run
from hpr.prediction.neural import (N_FEATURES, NeuralTrajectoryModel, RecordingModel, load_weights,
                                   save_weights, training_rows)


def tiny_weights(path, bias_along=0.0, steps=20):
    rng = np.random.default_rng(0)
    layers = [(rng.normal(0, 0.1, (N_FEATURES, 8)), np.zeros(8)),
              (np.zeros((8, 2 * steps)), np.concatenate([np.full(steps, bias_along), np.zeros(steps)]))]
    save_weights(str(path), layers, np.zeros(N_FEATURES), np.ones(N_FEATURES), np.ones(2 * steps), steps,
                 {"note": "test"})
    return str(path)


@pytest.fixture(scope="module")
def run():
    return record_run("four_way_intersection", 3, ScenarioConfig(sensor=REALISTIC, duration=10.0))


def replay(run, model_factory):
    from hpr.env.map_loader import load_map
    from hpr.prediction.evaluation import resolve_map
    lm = load_map(resolve_map(run.map_name))
    pred = Predictor(lm, PredictionConfig(), model=model_factory(lm))
    return [pred.update(st) for st in run.observed]


def test_weights_round_trip(tmp_path):
    w = load_weights(tiny_weights(tmp_path / "w.npz", 0.5))
    assert len(w.layers) == 2 and w.steps == 20 and w.meta["note"] == "test"


def test_zero_residual_keeps_the_statistical_trajectories(run, tmp_path):
    path = tiny_weights(tmp_path / "zero.npz", 0.0)
    plain = replay(run, lambda lm: PathFollowingModel(lm))
    neural = replay(run, lambda lm: NeuralTrajectoryModel(path, lm))
    a, b = plain[-1], neural[-1]
    assert a.vehicles.keys() == b.vehicles.keys() and a.vehicles
    for vid, p in a.vehicles.items():
        for m, n in zip(p.modes, b.vehicles[vid].modes):
            if m.move != "unmapped":
                np.testing.assert_allclose(m.xy, n.xy, atol=1e-6)


def test_residual_moves_trajectories_along_their_path(run, tmp_path):
    path = tiny_weights(tmp_path / "ahead.npz", 2.0)
    plain = replay(run, lambda lm: PathFollowingModel(lm))[-1]
    ahead = replay(run, lambda lm: NeuralTrajectoryModel(path, lm))[-1]
    moved = 0
    for vid, p in plain.vehicles.items():
        m, n = p.top, ahead.vehicles[vid].top
        if m is not None and m.move != "unmapped" and m.id == n.id:
            assert n.s[-1] >= m.s[-1] - 1e-6        # never behind, never backwards
            assert np.all(np.diff(n.s) >= -1e-9)
            moved += n.s[-1] > m.s[-1] + 1.0
    assert moved > 0


def test_training_rows_from_a_recording(run):
    rows = training_rows(run)
    assert rows["x"].shape[1] == N_FEATURES and len(rows["x"]) > 50
    assert rows["y"].shape == (len(rows["x"]), 40) and rows["mask"].shape == rows["y"].shape
    assert np.isfinite(rows["x"]).all() and np.isfinite(rows["y"]).all()
    # where the truth is seen, along-path shifts dominate sideways ones
    ok = rows["mask"]
    assert np.abs(rows["y"][:, :20][ok[:, :20]]).mean() > np.abs(rows["y"][:, 20:][ok[:, 20:]]).mean()


def test_recording_model_passes_trajectories_through():
    m = four_way_intersection()
    rec = RecordingModel(PathFollowingModel(m), m)
    assert rec.name == "statistical" and rec.rows == []
