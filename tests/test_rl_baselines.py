"""The published methods rebuilt for comparison: predictors, conformal radii, MPC, zonotopes, TD3."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gymnasium", reason="Gymnasium is not installed")

from hpr.env.geometry import box_corners, box_distance  # noqa: E402
from hpr.rl.baselines.conformal import HEAVY, LIGHT, OUT, collision_probability, radii  # noqa: E402
from hpr.rl.baselines.env import Remembered  # noqa: E402
from hpr.rl.baselines.mpc import TwoStageModel, constant_velocity, moving_bodies  # noqa: E402
from hpr.rl.baselines.networks import (SHAPES, TrackLog, TrajectoryNetwork, load_networks, save_networks,  # noqa: E402
                                       straight_on)
from hpr.rl.baselines.td3 import CompositeReplay, Replay  # noqa: E402
from hpr.rl.baselines.tracks import AHEAD, PAST, STEP, features, fill_past, windows  # noqa: E402
from hpr.rl.baselines.zonotopes import generators, meet  # noqa: E402
from hpr.rl.evaluation import Trained, make_driver, run_episode  # noqa: E402
from hpr.rl.methods import NO_LEARNING, RL_METHODS  # noqa: E402
from hpr.rl.motion import Action  # noqa: E402
from hpr.rl.policy import Actor, Policy, policy_from  # noqa: E402
from hpr.rl.scenarios import BuiltInScenarios  # noqa: E402

SOURCE = BuiltInScenarios(maps=("straight_road",))


def blank_network(shape: str) -> TrajectoryNetwork:
    """A network that corrects nothing: vehicles go straight on."""
    convs, lstms, denses = SHAPES[shape]
    w, size = {}, 5
    for i, (out, length) in enumerate(convs):
        w[f"conv.{i}.weight"], w[f"conv.{i}.bias"], size = np.zeros((out, size, length)), np.zeros(out), out
    for i, h in enumerate(lstms):
        w[f"lstm.{i}.weight_ih_l0"], w[f"lstm.{i}.weight_hh_l0"] = np.zeros((4 * h, size)), np.zeros((4 * h, h))
        w[f"lstm.{i}.bias_ih_l0"], w[f"lstm.{i}.bias_hh_l0"], size = np.zeros(4 * h), np.zeros(4 * h), h
    for i, out in enumerate((*denses, 2 * AHEAD)):
        w[f"dense.{i}.weight"], w[f"dense.{i}.bias"], size = np.zeros((out, size)), np.zeros(out), out
    return TrajectoryNetwork(w)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A run folder with (untrained) motion predictors for every method that needs them."""
    path = tmp_path_factory.mktemp("run")
    wide = np.random.default_rng(0).uniform(0.0, 1.0, (400, AHEAD)) * STEP * np.arange(1, AHEAD + 1)
    save_networks(path / "networks.npz", {k: blank_network(k) for k in SHAPES}, errors_heavy=0.5 * wide,
                  errors_light=wide)
    return path


def vehicle(name, x, y, yaw=0.0, v=0.0, kind="vehicle", length=4.5, width=1.8):
    from hpr.env.obstacles import ObstacleState
    return ObstacleState(name, kind, x, y, yaw, v, 0.0, length, width)


# ---------------------------------------------------------------- tracks
def test_windows_are_in_the_vehicles_own_frame():
    t = STEP * np.arange(60)
    yaw, v = 0.7, 6.0
    rows = np.column_stack([np.zeros(60), np.zeros(60), t, 3.0 + v * t * math.cos(yaw), v * t * math.sin(yaw),
                            np.full(60, yaw), np.full(60, v)])
    w = windows(rows, every=1)
    assert w["past"].shape[1:] == (PAST, 4) and w["ahead"].shape[1:] == (AHEAD, 2)
    assert np.allclose(w["ahead"], straight_on(w["past"]), atol=1e-9)              # it does go straight on
    x = features(w["past"])
    assert np.allclose(x[..., 1:3], 0.0, atol=1e-6) and np.allclose(x[:, -1, 0], 0.0)
    # vehicles seen only a moment ago are taken to have come at that speed
    assert np.allclose(features(w["past"][:1]), features(w["past"][-1:]), atol=1e-5)
    # a gap in the track gives no sample across it
    gap = np.delete(rows, 30, axis=0)
    assert len(windows(gap, every=1)["past"]) < len(w["past"])


def test_fill_past_bridges_missed_observations():
    t = np.array([0.0, 0.2, 0.8, 1.0])
    states = np.column_stack([5.0 * t, 0.0 * t, 0.0 * t, 0.0 * t + 5.0])
    out = fill_past(t, states, 1.0)
    assert np.allclose(out[:, 0], 5.0 * (1.0 - STEP * np.arange(PAST - 1, -1, -1)))


def test_track_log_forgets_what_is_gone():
    log = TrackLog()
    for k in range(5):
        log.update(SimpleNamespace(time=k * STEP, obstacles=[vehicle("a", k, 0.0, v=5.0), vehicle("s", 0, 9, kind="static")]))
    assert list(log.tracks) == ["a"] and log.past(["a"], 0.8).shape == (1, PAST, 4)
    log.update(SimpleNamespace(time=4.0, obstacles=[]))
    assert not log.tracks


def test_missed_obstacles_come_back_for_a_moment():
    from dataclasses import dataclass

    @dataclass
    class State:
        time: float
        obstacles: list
    keep = Remembered(0.6)
    keep(State(0.0, [vehicle("a", 0.0, 0.0, v=10.0), vehicle("s", 9.0, 0.0, kind="static")]))
    back = {o.id: o.x for o in keep(State(0.4, [])).obstacles}
    assert back == {"a": pytest.approx(4.0), "s": 9.0}
    assert keep(State(0.8, [])).obstacles == []


# -------------------------------------------------------------- networks
@pytest.mark.parametrize("shape", list(SHAPES))
def test_networks_run_as_pytorch_trained_them(shape, tmp_path):
    torch = pytest.importorskip("torch", reason="PyTorch is not installed")
    from hpr.rl.baselines.pretrain import build
    net = build(shape).eval()
    ours = TrajectoryNetwork({k: v.detach().numpy() for k, v in net.state_dict().items()})
    x = np.random.default_rng(0).normal(size=(3, PAST, 5)).astype(np.float32)
    assert np.allclose(ours.correction(x), net(torch.as_tensor(x)).detach().numpy(), atol=1e-5)
    save_networks(tmp_path / "n.npz", {shape: ours}, radius=np.arange(3))
    again, extra = load_networks(tmp_path / "n.npz")
    assert np.array_equal(again[shape].correction(x), ours.correction(x)) and extra["radius"].tolist() == [0, 1, 2]


def test_predictors_learn_and_are_calibrated_on_other_episodes(tmp_path):
    pytest.importorskip("torch", reason="PyTorch is not installed")
    from hpr.rl.baselines.pretrain import error_table, prepare, split
    rng = np.random.default_rng(0)
    rows = []
    for episode in range(30):                    # everyone brakes at 1.5 m/s^2
        v0 = rng.uniform(7.0, 11.0)
        t = STEP * np.arange(35)
        v = np.maximum(v0 - 1.5 * t, 0.0)
        x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * STEP)])
        rows.append(np.column_stack([np.full(35, episode), 0 * t, t, x, 0 * t, 0 * t, v]))
    np.savez(tmp_path / "tracks.npz", rows=np.vstack(rows))
    path = prepare(None, tmp_path / "run", ("light",), 0, tmp_path / "tracks.npz", verbose=False, epochs=150)
    nets, extra = load_networks(path)
    samples = windows(np.vstack(rows))
    parts = split(samples["episode"], 0)
    assert sum(p.sum() for p in parts) == len(samples["episode"])
    assert not set(samples["episode"][parts[0]]) & set(samples["episode"][parts[2]])
    table = error_table(samples, nets, parts[2])
    assert table["light"][-1] < 0.3 * table["straight_on"][-1]
    assert extra["errors_light"].shape == (parts[2].sum(), AHEAD)


# ------------------------------------------------------------- conformal
def test_radii_cover_whole_paths():
    rng = np.random.default_rng(0)
    draw = lambda n: np.abs(rng.normal(size=(n, 10))) * np.arange(1, 11)            # noqa: E731
    r = radii(draw(5000), 10, 0.05)
    assert np.all(np.diff(r) > 0.0)
    assert (draw(5000) <= r).all(axis=1).mean() >= 0.94
    assert np.allclose(radii(np.ones((5, 10)), 10), 1.0)                            # hardly any samples: the largest


def test_collision_probability_against_sampling():
    rng = np.random.default_rng(0)
    d, s = np.array([0.5, 3.0, 5.0, 9.0]), np.array([1.0, 1.5, 1.0, 4.0])
    noise = rng.normal(size=(200_000, 4, 2)) * s[:, None]
    hits = np.hypot(noise[..., 0] + d, noise[..., 1]) < 3.0
    assert np.allclose(collision_probability(d, s, 3.0), hits.mean(axis=0), atol=0.01)
    assert collision_probability(np.array([1.0, 50.0]), np.array([1e-3, 1e-3]), 3.0) == pytest.approx([1.0, 0.0])


def test_conformal_mpc_routes_by_risk(folder):
    env = RL_METHODS["conformal_mpc"].env(SOURCE, folder=folder)
    env.reset(options={"seed": 0, "mix": "only_static"})
    driver, ego = env.shield, env.state.ego
    ahead = lambda q, side=0.0: (ego.x + q * math.cos(ego.yaw) - side * math.sin(ego.yaw),          # noqa: E731
                                 ego.y + q * math.sin(ego.yaw) + side * math.cos(ego.yaw))
    env.state.obstacles[:] = [vehicle("near", *ahead(9.0), ego.yaw, 1.0), vehicle("far", *ahead(-70.0), ego.yaw, 1.0)]
    env.state.time += STEP
    driver.plan(env.state)
    assert driver.labels == {"near": HEAVY, "far": OUT} and driver.risks["near"] > driver.risks["far"]
    assert set(driver.radii) == {HEAVY, LIGHT} and np.all(driver.radii[HEAVY] < driver.radii[LIGHT])


# ------------------------------------------------------------------- MPC
def test_two_stage_plans():
    env = RL_METHODS["mpc_ppo"].env(SOURCE)
    env.reset(options={"seed": 0, "mix": "only_static"})
    motion, ego = env.motion, env.state.ego
    model = TwoStageModel(motion.ref, motion.params, motion.config)
    lane, other = motion.road.lane_centres(0.0)[0], motion.road.lane_centres(0.0)[-1]
    first, then = [Action(8.0, lane)], [Action(0.0, other)]
    plan, held = model.plans(ego, first, then, 1.0, 3.0), motion.rollout(ego, first, 3.0)
    assert np.allclose(plan.v[0, :11], held.v[0, :11]) and np.allclose(plan.d[0, :11], held.d[0, :11])
    assert plan.v[0, -1] < 0.5 * held.v[0, -1]
    assert np.allclose(model.rollout(ego, first, 3.0).d, held.d)                    # nothing is left behind


def test_predicted_bodies_follow_their_paths():
    cars = [vehicle("a", 0.0, 0.0, 0.0, 10.0), vehicle("s", 5.0, 5.0, 1.0, kind="static")]
    xy = constant_velocity(cars, 5, 0.2)
    assert xy[0, -1] == pytest.approx([10.0, 0.0]) and np.allclose(xy[1], 5.0)
    caps = moving_bodies(cars, xy)
    assert caps.shape == (5, 2, 5) and np.allclose(caps[0, 1], caps[-1, 1])
    assert caps[-1, 0, [0, 2]].min() < 10.0 < caps[-1, 0, [0, 2]].max()
    assert moving_bodies([], np.zeros((0, 6, 2))).shape == (5, 0, 5)


# ------------------------------------------------------------- zonotopes
def test_zonotopes_of_boxes_meet_when_the_boxes_do():
    rng = np.random.default_rng(1)
    n = 400
    x, y, yaw = rng.uniform(-6, 6, (2, n)), rng.uniform(-6, 6, (2, n)), rng.uniform(-3, 3, (2, n))
    c = np.stack([x, y], axis=-1)
    g = generators(yaw, 2.2, 0.9)
    got = meet(c[0], g[0], c[1], g[1])
    real = [box_distance(box_corners(x[0, i], y[0, i], yaw[0, i], 4.4, 1.8),
                         box_corners(x[1, i], y[1, i], yaw[1, i], 4.4, 1.8)) <= 0.0 for i in range(n)]
    assert np.array_equal(got, real) and 0.1 < np.mean(real) < 0.9
    # one more generator makes it reach further, along that generator only
    far = np.array([6.0, 0.0])
    base, wider = generators(np.array(0.0), 2.0, 1.0), np.vstack([generators(np.array(0.0), 2.0, 1.0), [[2.5, 0.0]]])
    assert not meet(np.zeros(2), base, far, base) and meet(np.zeros(2), wider, far, base)
    assert not meet(np.zeros(2), wider, far[::-1], base)


def test_zonotope_shield_stops_for_a_wall_and_remembers_what_it_did():
    env = RL_METHODS["td3_zonotope"].env(SOURCE)
    env.reset(options={"seed": 0, "mix": "only_static"})
    ego = env.state.ego
    clear = [o for o in env.state.obstacles if math.hypot(o.x - ego.x, o.y - ego.y) > 60.0]
    env.state.obstacles[:] = clear
    assert env.shield.filter(Action(4.0, 0.0), env.state, env.reach).kind == "proposed"
    gap = 0.8 * ego.v + 9.0
    wall = vehicle("wall", ego.x + gap * math.cos(ego.yaw), ego.y + gap * math.sin(ego.yaw), ego.yaw, kind="static",
                   length=1.0, width=30.0)
    env.state.obstacles[:] = [*clear, wall]
    _, _, _, _, info = env.step(np.array([1.0, 0.0]))
    assert env.decision.kind != "proposed" and env.decision.action.speed < 12.0
    assert info["taken"] == pytest.approx(env.from_action(env.decision.action)) and info["taken"][0] < 1.0


# --------------------------------------------------------------- the task
@pytest.mark.parametrize("name", [m.name for m in RL_METHODS.values() if m.published])
def test_published_methods_drive(name, folder):
    env = RL_METHODS[name].env(SOURCE, folder=folder, keep_memory=False)
    act = np.array([0.5] if name == "mpc_ppo" else [0.5, 0.0])
    assert env.action_space.shape == act.shape
    seen = []
    for _ in range(2):                           # the same twice, and nothing left over from the first time
        obs, _ = env.reset(options={"seed": 2, "mix": "mostly_dynamic"})
        row = [obs]
        for _ in range(6):
            obs, reward, *_ = env.step(act)
            assert np.isfinite(obs).all() and math.isfinite(reward) and obs.shape == env.observation_space.shape
            row.append(obs)
        seen.append(row)
    assert np.array_equal(*seen)
    assert env.stats["terms"]["shield"] == 0.0 or name == "td3_zonotope"


def test_methods_with_predictors_ask_for_them():
    with pytest.raises(ValueError, match="folder"):
        RL_METHODS["cls_td3"].env(SOURCE)


def test_a_method_without_learning_is_tested_like_the_others(folder):
    assert RL_METHODS["conformal_mpc"].algorithm == NO_LEARNING
    env, driver = make_driver(Trained("conformal_mpc", 0, str(folder)), SOURCE)
    row = run_episode(env, driver, 0, "only_static")
    assert row["outcome"] in ("goal", "timeout") and row["interventions"] == 0.0


# -------------------------------------------------------------------- TD3
def rollout(steps=4, sims=2, obs=3):
    rng = np.random.default_rng(0)
    data = {"observations": rng.normal(size=(steps, sims, obs)), "taken": rng.normal(size=(steps, sims, 2)),
            "rewards": np.arange(steps * sims, dtype=float).reshape(steps, sims), "episode_starts": np.zeros((steps, sims)),
            "last_observations": np.full((sims, obs), 9.0), "last_dones": np.array([False, False]), "episodes": []}
    data["episode_starts"][2, 0] = 1.0           # simulator 0 crashed at step 1 ...
    data["episode_starts"][3, 1] = 1.0           # ... and simulator 1 ran out of time at step 2
    data["episodes"] = [(1, 0, {"outcome": "collision"}), (2, 1, {"outcome": "timeout"})]
    return data


def test_replay_keeps_what_came_next(tmp_path):
    data, replay = rollout(), Replay(20, 3, 2)
    replay.add(data)
    assert replay.count == 7 and 5.0 not in replay.reward[:7]                       # the cut-off one is left out
    assert replay.end[:7].sum() == 1.0 and replay.end[np.argmax(replay.reward[:7] == 2.0)] == 1.0
    i = int(np.argmax(replay.reward[:7] == 6.0))
    assert np.all(replay.next_obs[i] == 9.0)
    assert np.allclose(replay.next_obs[0], data["observations"][1, 0], atol=1e-3)
    replay.save(tmp_path / "r.npz")
    again = Replay(20, 3, 2)
    again.load(tmp_path / "r.npz")
    assert again.count == 7 and np.array_equal(again.action, replay.action)


def test_composite_replay_prefers_errors_and_large_rewards():
    replay = CompositeReplay(100, 3, 2, alpha=1.0, mix=0.5)
    data = rollout(50, 2)
    data["rewards"][:] = 0.0
    data["rewards"][10, 0] = -15.0
    data["episodes"] = []
    replay.add(data)
    big = int(np.argmin(replay.reward))
    replay.learned(np.arange(100), np.where(np.arange(100) == 7, 1.0, 1e-3))
    rows, w = replay.draw(1, 4000, np.random.default_rng(0), 0.0)
    share = np.bincount(rows[0], minlength=100) / 4000
    assert share[7] == pytest.approx(0.5, abs=0.08) and share[big] == pytest.approx(0.5, abs=0.08)
    often = np.isin(rows[0], (7, big))
    assert 0 < (~often).sum() and w[0][often].max() < 0.2 * w[0][~often].min()      # drawn often: counts less


def test_td3_policy_stays_off_its_limits():
    torch = pytest.importorskip("torch", reason="PyTorch is not installed")
    from hpr.rl.baselines.td3 import TD3, TD3Settings
    rng = np.random.default_rng(0)
    replay = Replay(2000, 3, 2)
    replay.count = 2000
    replay.obs[:], replay.next_obs[:] = rng.normal(size=(2, 2000, 3))
    replay.action[:], replay.end[:] = rng.uniform(-1, 1, (2000, 2)), 1.0
    replay.reward[:] = 5.0 * replay.action[:, 0]                                    # more is always better
    largest = {}
    for penalty in (0.0, 0.01):
        learner = TD3(3, 2, TD3Settings(layers=(32, 32), learning_rate=3e-3, action_penalty=penalty), 0)
        for _ in range(1500):
            learner.update(replay, rng.integers(0, 2000, 64), np.ones(64, np.float32))
        with torch.no_grad():
            free = learner.actor(torch.as_tensor(replay.obs[:500].astype(np.float32)))[:, 0]
        largest[penalty] = float(free.median())
        assert np.tanh(largest[penalty]) > 0.9                                      # both learn to ask for more
    assert largest[0.01] < 4.0 < largest[0.0]


def test_actor_policy(tmp_path):
    rng = np.random.default_rng(0)
    w = {"noise": np.array(0.1), "relu.w0": rng.normal(size=(8, 3)), "relu.b0": np.zeros(8),
         "relu.w1": rng.normal(size=(2, 8)), "relu.b1": np.zeros(2)}
    actor = policy_from(w)
    assert isinstance(actor, Actor) and isinstance(policy_from({"log_std": np.zeros(2)}), Policy)
    obs = np.ones(3, dtype=np.float32)
    drawn = np.array([actor.sample(obs, rng)[0] for _ in range(300)])
    assert np.abs(drawn).max() <= 1.0 and 0.0 < drawn.std(axis=0).max() < 0.15
    even = policy_from({**w, "noise": np.array(-1.0)})
    assert np.array([even.sample(obs, rng)[0] for _ in range(500)]).std() == pytest.approx(1 / math.sqrt(3), abs=0.05)


@pytest.mark.parametrize("name", ["cls_td3", "td3_zonotope"])
def test_td3_trains_saves_and_continues(name, folder, tmp_path):
    torch = pytest.importorskip("torch", reason="PyTorch is not installed")
    from hpr.rl.baselines.td3 import TD3Settings
    from hpr.rl.training import train
    (tmp_path / "networks.npz").write_bytes((folder / "networks.npz").read_bytes())
    settings = TD3Settings(total_steps=64, simulators=1, rollout=16, random_steps=32, batch=8, layers=(16,))
    train(SOURCE, tmp_path, name, 0, settings, verbose=False, max_minutes=0.0)       # stops before it starts
    assert (tmp_path / "replay.npz").exists()
    train(SOURCE, tmp_path, name, 0, settings, verbose=False)
    assert json.loads((tmp_path / "settings.json").read_text())["steps"] == 64 and not (tmp_path / "replay.npz").exists()
    env, actor = make_driver(Trained(name, 0, str(tmp_path)), SOURCE)
    obs, _ = env.reset(options={"seed": 1, "mix": "only_dynamic"})
    state = torch.load(tmp_path / "agent.pt", weights_only=True)["actor"]
    x = np.maximum(state["0.weight"].numpy() @ obs + state["0.bias"].numpy(), 0.0)
    assert actor(obs) == pytest.approx(np.tanh(state["2.weight"].numpy() @ x + state["2.bias"].numpy()), abs=1e-5)


def test_mpc_ppo_trains_on_one_action(tmp_path):
    pytest.importorskip("stable_baselines3", reason="Stable-Baselines3 is not installed")
    from hpr.rl.training import PPOSettings, train
    settings = PPOSettings(total_steps=32, simulators=1, rollout=32, batch=16, epochs=1, layers=(16,))
    train(SOURCE, tmp_path, "mpc_ppo", 0, settings, verbose=False)
    env, policy = make_driver(Trained("mpc_ppo", 0, str(tmp_path)), SOURCE)
    obs, _ = env.reset(options={"seed": 1, "mix": "only_static"})
    assert policy(obs).shape == (1,)
    env.step(policy(obs))
