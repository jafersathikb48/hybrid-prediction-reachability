"""Testing agents and summing up: metrics, convergence, tables and figures."""

import importlib.util
import json
import queue
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium", reason="Gymnasium is not installed")

from hpr.prediction import TrafficMemory  # noqa: E402
from hpr.rl.env import DrivingConfig, DrivingEnv  # noqa: E402
from hpr.rl.evaluation import (convergence_step, evaluate, find_agents, learning_curve, load_rows, make_driver,  # noqa: E402
                               report, run_episode, summarise)
from hpr.rl.plots import plot_learning, plot_metrics, plot_trajectories  # noqa: E402
from hpr.rl.policy import Policy  # noqa: E402
from hpr.rl.rollouts import next_result  # noqa: E402
from hpr.rl.scenarios import MIX_NAMES, BuiltInScenarios  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCE = BuiltInScenarios(maps=("straight_road",))


def constant_policy(speed: float) -> Policy:
    """Always the same action: ``speed`` (scaled) in the middle of the road."""
    n = DrivingConfig().observation.size
    zero = {"log_std": np.zeros(2)}
    for name, out in (("actor", 2), ("critic", 1)):
        zero[f"{name}.w0"], zero[f"{name}.b0"] = np.zeros((4, n)), np.zeros(4)
        zero[f"{name}.w1"], zero[f"{name}.b1"] = np.zeros((out, 4)), np.zeros(out)
    zero["actor.b1"] = np.array([speed, 0.0])
    return Policy(zero)


@pytest.fixture(scope="module")
def agents(tmp_path_factory):
    """Two 'trained' agents of one method, with made-up learning curves."""
    root = tmp_path_factory.mktemp("agents")
    rng = np.random.default_rng(0)
    for seed, speed in ((0, 0.6), (1, 0.2)):
        folder = root / "hybrid" / f"seed_{seed}"
        folder.mkdir(parents=True)
        constant_policy(speed).save(folder / "policy.npz")
        TrafficMemory().save(str(folder / "memory.npz"))
        with open(folder / "episodes.jsonl", "w") as f:
            for i in range(600):
                level = 40.0 * min(i / 300.0, 1.0)
                f.write(json.dumps({"step": 200 * (i + 1), "outcome": "goal" if i > 100 else "timeout",
                                    "reward": level + rng.normal(0, 1.0) - 2.0, "terms": {"shield": -2.0}}) + "\n")
    return find_agents(root)


def test_agents_are_found_and_driven(agents):
    assert [(a.method, a.seed) for a in agents] == [("hybrid", 0), ("hybrid", 1)]
    env, driver = make_driver(agents[0], SOURCE)
    a, b = (run_episode(env, driver, 0, "only_static") for _ in range(2))
    assert a["outcome"] == "goal" and a["reward"] == b["reward"] and a["time"] == b["time"]     # always the same
    assert a["reward"] == pytest.approx(sum(v for k, v in a["terms"].items() if k != "shield"))


def test_parallel_evaluation_continues_where_it_stopped(agents, tmp_path, monkeypatch):
    out = tmp_path / "episodes.jsonl"
    rows = evaluate(agents, SOURCE, range(1), out, mixes=("only_static",), workers=2)
    assert len(rows) == 2 == len(load_rows(out))
    seen = []
    rows = evaluate(agents, SOURCE, range(1), out, mixes=("only_static", "mostly_static"), workers=1,
                    progress=lambda n, total, row: seen.append((total, row["mix"])))
    assert len(rows) == 4 and seen == [(2, "mostly_static")] * 2
    monkeypatch.setattr("hpr.rl.evaluation.EPISODES_PER_PROCESS", 1)              # a new process for each
    rows = evaluate(agents, SOURCE, range(2), out, mixes=("only_static",), workers=2)
    assert len(rows) == 6 == len({(r["train_seed"], r["seed"], r["mix"]) for r in rows})


class Lost:
    """A process that the system has ended."""
    exitcode = -9


def test_a_lost_process_is_noticed_and_its_last_results_count():
    results = queue.Queue()
    results.put("last")
    assert next_result(results, [Lost()], wait=0.01) == "last"
    with pytest.raises(RuntimeError, match="fewer workers"):
        next_result(results, [Lost()], wait=0.01)


def test_each_kind_of_test_has_a_folder_of_its_own():
    spec = importlib.util.spec_from_file_location("evaluate_agent", ROOT / "scripts" / "evaluate_agent.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    folders = [script.default_folder(*q) for q in ((None, False, False), (None, True, False), (None, False, True),
                                                   ("maps/rs_puram.net.xml", False, False))]
    assert folders == ["outputs/evaluation" + end for end in ("", "_dense", "_built_in", "_rs_puram")]


def fake(method, train_seed, mix, outcome, reward, gap=1.0):
    return {"method": method, "train_seed": train_seed, "seed": 0, "mix": mix, "outcome": outcome, "reward": reward,
            "length": 90.0, "route": 100.0, "time": 12.0, "min_gap": gap, "interventions": 0.1}


def test_summary_is_mean_and_spread_over_training_seeds():
    rows = [fake("hybrid", s, m, "goal", 10.0 + s) for s in range(2) for m in MIX_NAMES]
    rows += [fake("no_shield", 0, m, "collision", -5.0, gap=None) for m in MIX_NAMES]
    total = summarise(rows, {("hybrid", 0): 1000.0, ("hybrid", 1): 3000.0})
    assert list(total) == ["hybrid", "no_shield"]
    ours = total["hybrid"]["all"]
    assert ours["success"] == (1.0, 0.0) and ours["agents"] == 2 and ours["episodes"] == 8
    assert ours["reward"] == pytest.approx((10.5, np.std([10, 11], ddof=1)))
    assert ours["convergence"][0] == 2000.0 and ours["length_ratio"][0] == pytest.approx(0.9)
    other = total["no_shield"]["only_static"]
    assert other["collision"][0] == 1.0 and "time" not in other and other["min_gap"][0] == 10.0
    text = report(total, "header")
    assert "| Success rate (%) | 100.0 ± 0.0 | 0.0 |" in text and "± " in text and "–" in text


def test_convergence_step(agents):
    steps, reward, goal = learning_curve(agents[0].folder)
    assert reward[-1] == pytest.approx(40.0, abs=0.5) and goal[-1] == 1.0        # the shield term is left out
    # the smoothed reward passes 90 % of its final value a little after 90 % of the ramp
    assert convergence_step(steps, reward) == pytest.approx(200 * 325, rel=0.1)
    assert np.isnan(convergence_step(steps[:50], reward[:50]))
    assert np.isnan(convergence_step(steps, reward - 100.0))                     # never earned anything
    dip = reward.copy()
    dip[-150:-120] -= 10.0                                                       # a bad stretch later does not count
    assert convergence_step(steps, dip) == convergence_step(steps, reward)


def test_figures_are_drawn(agents, tmp_path):
    rows = [fake("hybrid", s, m, "goal", 10.0 + s) for s in range(2) for m in MIX_NAMES]
    env = DrivingEnv(SOURCE, DrivingConfig(record=True, keep_memory=False))
    out = run_episode(env, constant_policy(0.6), 0, "mostly_dynamic")
    panel = {"map": env.sim.get_map(), "route": np.asarray(env.stack.route.points), "title": "Mostly dynamic",
             "drives": {"hybrid": (env.trace, out), "no_shield": (env.trace[:40], {"outcome": "collision"})}}
    for path in (plot_learning(agents, tmp_path / "a.png"), plot_metrics(summarise(rows), tmp_path / "b.png"),
                 plot_trajectories([panel], tmp_path / "c.png")):
        assert open(path, "rb").read(4) == b"\x89PNG"


def test_learning_curve_of_a_continued_run(tmp_path):
    """Stopped at step 50, continued from the state saved at step 30."""
    steps = [10, 20, 30, 40, 50, 35, 45, 60]
    rows = [{"step": s, "reward": float(i), "terms": {}, "outcome": "goal"} for i, s in enumerate(steps)]
    (tmp_path / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    kept, reward, _ = learning_curve(tmp_path, window=1)
    assert list(kept) == [10, 20, 30, 35, 45, 60] and list(reward) == [0, 1, 2, 5, 6, 7]


def test_agent_in_the_repository_drives():
    """The trained agent in ``models/agents`` fits the current observation and drives the whole road without
    touching anything. Whether it ends in the goal's lane is not checked: MetaDrive, where it was
    trained, counts arrival in any lane, the built-in simulator only near the goal point."""
    agent, = find_agents(Path(__file__).resolve().parents[1] / "models" / "agents")
    env, policy = make_driver(agent, SOURCE)
    assert env.observation_space.shape == (policy.weights["actor.w0"].shape[1],)
    for seed in (0, 1, 2):
        row = run_episode(env, policy, seed, "only_static")
        assert row["outcome"] != "collision" and row["progress"] > 0.95
    steps, reward, goal = learning_curve(agent.folder)
    assert steps[-1] > 590_000 and goal[-1] > 0.9
