"""The neural refinement of the predicted paths in the driving agent."""

import json

import numpy as np
import pytest

pytest.importorskip("gymnasium", reason="Gymnasium is not installed")

from hpr.prediction import TrafficMemory  # noqa: E402
from hpr.prediction.neural import N_FEATURES, NeuralTrajectoryModel, save_weights  # noqa: E402
from hpr.rl import methods  # noqa: E402
from hpr.rl.env import DrivingConfig, DrivingEnv  # noqa: E402
from hpr.rl.evaluation import Trained, find_agents, make_driver, run_episode  # noqa: E402
from hpr.rl.neural_paths import STEPS, drive_and_note, refine, rows_of  # noqa: E402
from hpr.rl.policy import Policy  # noqa: E402
from hpr.rl.scenarios import BuiltInScenarios  # noqa: E402

SOURCE = BuiltInScenarios(maps=("straight_road",))


def forward(obs):
    return np.array([0.2, 0.0])


@pytest.fixture
def ahead(tmp_path):
    """Weights of a 'network' that moves every path 1 m ahead at each step."""
    bias = np.concatenate([np.ones(STEPS), np.zeros(STEPS)])
    path = str(tmp_path / "ahead.npz")
    save_weights(path, [(np.zeros((N_FEATURES, 2 * STEPS)), bias)], np.zeros(N_FEATURES), np.ones(N_FEATURES),
                 np.ones(2 * STEPS), STEPS, {})
    return path


def test_the_network_moves_the_paths_the_agent_sees(ahead):
    plain, moved = DrivingEnv(SOURCE, DrivingConfig()), DrivingEnv(SOURCE, DrivingConfig(network=ahead))
    for env in (plain, moved):
        env.reset(options={"seed": 1001, "mix": "only_dynamic"})
        for _ in range(3):
            env.step(forward(None))
    assert isinstance(moved.stack.predictor.model, NeuralTrajectoryModel)
    pairs = [(plain.predicted.vehicles[k].top, moved.predicted.vehicles[k].top) for k in plain.predicted.vehicles
             if k in moved.predicted.vehicles]
    assert pairs
    for a, b in pairs:
        if a is not None and a.id == b.id and a.v[1:].min() > 1.0:
            assert b.s[5] - a.s[5] == pytest.approx(1.0, abs=0.3)


def test_rows_lead_from_the_roll_out_to_where_the_vehicle_was():
    env = DrivingEnv(SOURCE, DrivingConfig())
    calls, places = drive_and_note(env, forward, 1002, "only_dynamic")
    rows = rows_of(calls, places)
    assert len(rows["x"]) > 50 and rows["x"].shape[1] == N_FEATURES
    assert rows["y"].shape == rows["mask"].shape == (len(rows["x"]), 2 * STEPS)
    assert np.isfinite(rows["y"]).all() and rows["mask"].any(axis=1).all()
    first = np.abs(rows["y"][:, 0][rows["mask"][:, 0]])
    assert np.median(first) < 0.6                               # 0.2 s ahead the roll-out is nearly right


def test_a_refined_agent_keeps_its_policy_and_learns_new_margins(ahead, tmp_path, monkeypatch):
    monkeypatch.setattr(methods, "PATH_NETWORK", ahead)
    n = DrivingConfig().observation.size
    weights = {"log_std": np.zeros(2)}
    for name, out in (("actor", 2), ("critic", 1)):
        weights |= {f"{name}.w0": np.zeros((4, n)), f"{name}.b0": np.zeros(4), f"{name}.w1": np.zeros((out, 4)),
                    f"{name}.b1": np.zeros(out)}
    old = tmp_path / "hybrid" / "seed_3"
    old.mkdir(parents=True)
    Policy(weights).save(old / "policy.npz")
    TrafficMemory().save(str(old / "memory.npz"))
    refine(Trained("hybrid", 3, str(old)), SOURCE, tmp_path / "neural_paths" / "seed_3", range(1002, 1006))
    new = [a for a in find_agents(tmp_path) if a.method == "neural_paths"][0]
    assert new.seed == 3 and json.loads((tmp_path / "neural_paths" / "seed_3" / "settings.json").read_text())["policy"] == "hybrid/seed_3"
    assert (old / "policy.npz").read_bytes() == (tmp_path / "neural_paths" / "seed_3" / "policy.npz").read_bytes()
    env, driver = make_driver(new, SOURCE)
    assert env.memory.checked > 0 and env.config.network == ahead
    assert run_episode(env, driver, 1007, "only_static")["outcome"] in ("goal", "collision", "off_road", "timeout")
