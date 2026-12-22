"""The learning environment and the training on it. Runs in the built-in simulator."""

import json
import math
import sys

import numpy as np
import pytest

pytest.importorskip("gymnasium", reason="Gymnasium is not installed")

from hpr.prediction import TrafficMemory  # noqa: E402
from hpr.prediction.failures import FAILURE_TYPES  # noqa: E402
from hpr.rl.env import DrivingConfig, DrivingEnv  # noqa: E402
from hpr.rl.methods import RL_METHODS  # noqa: E402
from hpr.rl.observation import BASE_FEATURES, EGO_FEATURES, ObservationConfig, ray_distances  # noqa: E402
from hpr.rl.policy import Policy  # noqa: E402
from hpr.rl.reward import RewardConfig, step_reward  # noqa: E402
from hpr.rl.rollouts import RewardScale, full_speed  # noqa: E402
from hpr.rl.scenarios import BuiltInScenarios  # noqa: E402


def make(**config):
    return DrivingEnv(BuiltInScenarios(), DrivingConfig(**config))


def play(env, seed, mix, steps, action=(0.4, 0.0)):
    obs, _ = env.reset(options={"seed": seed, "mix": mix})
    seen, rewards, info = [obs], [], {}
    for _ in range(steps):
        obs, r, terminated, truncated, info = env.step(np.array(action))
        seen.append(obs)
        rewards.append(r)
        if terminated or truncated:
            break
    return np.array(seen), np.array(rewards), info


# --------------------------------------------------------------- pieces
def test_ray_distances():
    rays = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [math.cos(0.3), math.sin(0.3)]])
    caps = np.array([[10.0, -3.0, 10.0, 3.0, 1.0], [0.0, 20.0, 5.0, 20.0, 2.0]])
    d = ray_distances(np.zeros(2), rays, caps)
    assert d[0] == pytest.approx(9.0) and d[1] == pytest.approx(18.0) and np.isinf(d[2])
    # against marching along the ray
    t = np.arange(0.0, 40.0, 0.01)
    p = t[:, None] * rays[3]
    near = np.hypot(p[:, 0] - 10.0, p[:, 1] - np.clip(p[:, 1], -3.0, 3.0)) <= 1.0
    assert d[3] == pytest.approx(t[np.argmax(near)], abs=0.02)
    assert ray_distances(np.array([10.0, 1.0]), rays, caps).max() == 0.0          # inside a set


def test_reward_terms():
    cfg = RewardConfig()
    calm = step_reward(cfg, 2.0, False, False, 3.0, 0.0, 0.0, 0.0, 0.0, False)
    assert calm["progress"] == pytest.approx(0.2) and sum(calm.values()) == pytest.approx(0.2 + cfg.time)
    assert step_reward(cfg, 0.0, True, False, 3.0, 0.0, 0.0, 0.0, 0.0, False)["goal"] == cfg.goal
    crash = step_reward(cfg, 0.0, False, True, -1.0, -6.0, 0.0, 0.5, 0.4, True)
    assert crash["collision"] == cfg.collision and crash["margin"] == pytest.approx(cfg.margin)
    assert crash["shield"] == pytest.approx(cfg.shield + 0.4 * cfg.shield_distance)
    assert crash["jerk"] < 0.0 and crash["weave"] < 0.0


def test_a_new_map_drops_only_what_belongs_to_the_old_one():
    m = TrafficMemory()
    m.start_map("a")
    m.add("lane1:left", "left", 5.0, np.ones(20))
    m.prior.dest_counts["lane1:left"] = 3.0
    m.start_map("a")
    assert ("dest", "lane1:left", 1) in m.groups
    m.start_map("b")
    assert all(k[0] != "dest" for k in m.groups) and ("move", "left") in m.groups and not m.prior.dest_counts


# --------------------------------------------------------- environment
def test_it_is_a_gymnasium_environment():
    from gymnasium.utils.env_checker import check_env
    check_env(make(seeds=(0, 4), mixes=("only_static",)), skip_render_check=True)


def test_observation_layout():
    cfg = ObservationConfig()
    env = make()
    obs, _ = env.reset(options={"seed": 1, "mix": "only_dynamic"})
    assert obs.shape == (cfg.size,) == env.observation_space.shape
    per = BASE_FEATURES + 3 * len(cfg.times) + len(FAILURE_TYPES)
    rows = obs[EGO_FEATURES:EGO_FEATURES + cfg.obstacles * per].reshape(cfg.obstacles, per)
    count = int(rows[:, 0].sum())
    assert count > 0 and np.all(rows[:count, 0] == 1.0) and np.all(rows[count:] == 0.0)       # filled from the front
    assert np.all(rows[:count, 3] >= rows[:count, 2])                                    # left edge is left of right
    rays = obs[-len(cfg.rays):]
    assert np.all((rays >= 0.0) & (rays <= 1.0))
    plain = ObservationConfig(predictions=False, sets=False, screened=False)
    assert plain.size == EGO_FEATURES + cfg.obstacles * BASE_FEATURES


def test_episodes_repeat_and_mixes_differ():
    env = make(keep_memory=False)
    a, ra, _ = play(env, 2, "mostly_dynamic", 15)
    b, rb, _ = play(env, 2, "mostly_dynamic", 15)
    assert np.array_equal(a, b) and np.array_equal(ra, rb)
    c, _, _ = play(env, 2, "only_static", 15)
    assert not np.array_equal(a[:len(c)], c[:len(a)])


def test_an_episode_reaches_its_goal_and_sums_up():
    env = make(record=True)
    _, rewards, info = play(env, 0, "only_static", 500, action=(0.6, 0.0))
    out = info["outcome"]
    assert out["outcome"] == "goal" and out["progress"] == 1.0
    assert out["reward"] == pytest.approx(rewards.sum()) == pytest.approx(sum(out["terms"].values()))
    assert out["steps"] == len(rewards) and out["time"] == pytest.approx(0.2 * len(rewards), abs=0.21)
    assert out["length"] == pytest.approx(out["route"], rel=0.15)
    assert len(env.trace) == len(rewards) + 1


def test_a_stuck_episode_is_cut_off():
    env = make(stuck_after=4.0)
    _, _, info = play(env, 0, "only_static", 200, action=(-1.0, 0.0))
    assert info["outcome"]["outcome"] == "timeout" and info["outcome"]["time"] < 8.0


@pytest.mark.parametrize("name", [m.name for m in RL_METHODS.values() if not m.published])
def test_every_variant_runs(name):
    env = RL_METHODS[name].env(BuiltInScenarios())
    seen, rewards, _ = play(env, 2, "mostly_dynamic", 5)
    assert np.isfinite(seen).all() and np.isfinite(rewards).all()
    assert env.shield.enabled == (name != "no_shield")
    assert (env.stack.predictor.config.policy.name == "pooled") == (name == "shared_margin")


def test_training_saves_and_continues(tmp_path):
    pytest.importorskip("stable_baselines3", reason="Stable-Baselines3 is not installed")
    from hpr.rl.training import PPOSettings, train
    source = BuiltInScenarios(maps=("straight_road",))
    settings = PPOSettings(total_steps=64, simulators=1, rollout=64, batch=32, epochs=1, layers=(16,))
    train(source, tmp_path, "hybrid", 0, settings, verbose=False)
    first = (tmp_path / "agent.zip").read_bytes()
    assert {p.name for p in tmp_path.iterdir()} >= {"agent.zip", "policy.npz", "memory.npz", "settings.json"}
    train(source, tmp_path, "hybrid", 0, settings, verbose=False)              # finished: nothing left to do
    assert (tmp_path / "agent.zip").read_bytes() == first
    settings.total_steps = 128
    train(source, tmp_path, "hybrid", 0, settings, verbose=False)
    assert json.loads((tmp_path / "settings.json").read_text())["steps"] == 128

    # the saved policy is the network PyTorch trained
    import torch
    from stable_baselines3 import PPO
    policy, model = Policy.load(tmp_path / "policy.npz"), PPO.load(str(tmp_path / "agent.zip"), device="cpu")
    obs = np.random.default_rng(0).uniform(-1, 1, model.observation_space.shape).astype(np.float32)
    assert np.allclose(policy(obs), model.predict(obs, deterministic=True)[0], atol=1e-5)
    action, log_prob = policy.sample(obs, np.random.default_rng(1))
    value, log_prob_2, _ = model.policy.evaluate_actions(torch.as_tensor(obs[None]), torch.as_tensor(action[None]))
    assert policy.value(obs) == pytest.approx(value.item(), abs=1e-4)
    assert log_prob == pytest.approx(log_prob_2.item(), abs=1e-3)


def test_reward_scale_follows_the_spread_of_the_returns():
    rng = np.random.default_rng(0)
    scale = RewardScale(4, gamma=0.9)
    ends = np.zeros((500, 4), dtype=bool)
    out = [scale(rng.normal(0.0, 5.0, (500, 4)), ends) for _ in range(5)][-1]
    # discounted returns of rewards with spread 5 have spread 5 / sqrt(1 - 0.9^2)
    assert np.sqrt(scale.var) == pytest.approx(5.0 / math.sqrt(1.0 - 0.81), rel=0.05)
    assert out.std() == pytest.approx(math.sqrt(1.0 - 0.81), rel=0.1)


def test_asking_for_full_speed_only_concerns_windows():
    assert full_speed() == (sys.platform == "win32")
