"""Prediction: the shared error memory (conformal margins) and checking predictions afterwards."""

import numpy as np
import pytest

from hpr.env import four_way_intersection
from hpr.prediction import POLICIES, MemoryConfig, RolloutConfig, RouteIndex, TrafficMemory, rollout
from hpr.prediction.outcomes import PendingMode, PendingPrediction, resolve


def _memory(**kw):
    return TrafficMemory(MemoryConfig(min_samples=30, **kw))

def test_conformal_margin_covers_new_errors():
    rng = np.random.default_rng(0)
    mem = _memory(alpha=0.1)
    K = mem.config.steps
    growth = np.linspace(0.2, 4.0, K)
    for _ in range(2000):
        mem.add("A:straight", "straight", 5.0, np.abs(rng.normal(0.0, 1.0, K)) * growth)
    margin, group = mem.margins("A:straight", "straight", 5.0, policy=POLICIES["by_destination"])
    assert group.startswith("dest/A:straight")
    test = np.abs(rng.normal(0.0, 1.0, (4000, K))) * growth
    coverage = np.mean(test <= margin[1:])
    assert 0.88 <= coverage <= 0.93
    assert np.all(np.diff(margin[1:]) >= -1e-9)

def test_groups_keep_their_own_margins_and_fall_back():
    rng = np.random.default_rng(1)
    mem = _memory()
    K = mem.config.steps
    for _ in range(500):
        mem.add("A:straight", "straight", 5.0, np.abs(rng.normal(0, 0.5, K)))
        mem.add("A:lane_change_left", "lane_change_left", 5.0, np.abs(rng.normal(0, 2.0, K)))
    m_s, _ = mem.margins("A:straight", "straight", 5.0, policy=POLICIES["by_destination"])
    m_l, _ = mem.margins("A:lane_change_left", "lane_change_left", 5.0, policy=POLICIES["by_destination"])
    assert m_l[5] > 2.5 * m_s[5]
    # an unseen destination of a known move type uses that move type's errors
    m_new, g = mem.margins("B:lane_change_left", "lane_change_left", 5.0, policy=POLICIES["by_destination"])
    assert g.startswith("move/lane_change_left") and m_new[5] == pytest.approx(m_l[5])
    # nothing learned yet: cold start margins
    _, g0 = _memory().margins("X", "left", 5.0)
    assert g0 == "cold start"

def test_personal_scale_and_adaptation():
    rng = np.random.default_rng(2)
    mem = _memory()
    K = mem.config.steps
    for _ in range(600):
        mem.add("A:left", "left", 5.0, np.abs(rng.normal(0, 1.0, K)), scale=1.0)
    m1, _ = mem.margins("A:left", "left", 5.0, scale=1.0)
    m2, _ = mem.margins("A:left", "left", 5.0, scale=2.0)
    assert m2[10] == pytest.approx(2.0 * m1[10])
    a0 = mem.alpha_t["left"]
    for _ in range(50):
        mem.feedback("left", 1.0)       # every step missed: the level tightens
    assert mem.alpha_t["left"] < a0
    tight, _ = mem.margins("A:left", "left", 5.0)
    assert tight[10] > m1[10]

def test_memory_save_and_load(tmp_path):
    rng = np.random.default_rng(3)
    mem = _memory()
    K = mem.config.steps
    for _ in range(100):
        mem.add("A:right", "right", 9.0, np.abs(rng.normal(0, 1.0, K)))
    mem.feedback("right", 0.5)
    path = str(tmp_path / "memory.npz")
    mem.save(path)
    back = TrafficMemory.load(path)
    assert back.alpha_t["right"] == pytest.approx(mem.alpha_t["right"])
    a, _ = mem.margins("A:right", "right", 9.0)
    b, _ = back.margins("A:right", "right", 9.0)
    assert np.allclose(a, b)

def test_outcome_waits_for_the_exit_lane_when_paths_coincide():
    m = four_way_intersection()
    idx = RouteIndex(m)
    cfg = RolloutConfig()
    modes = []
    for did in ("S_in_0:straight", "S_in_0:left"):
        d = m.destinations[did]
        r = rollout(idx.path(d), 5.0, 0.0, 8.0, 0.0, cfg)
        modes.append(PendingMode(d, 0.5, True, r.xy, r.s, np.full(len(r.t), 2.0), idx.path(d)))
    p = PendingPrediction(0.0, 8.0, 1.0, "S_in_0", modes)
    obs = modes[0].xy[1:].copy()           # still on the shared approach lane
    assert resolve("v", p, obs, None, final=False) is None
    out = resolve("v", p, obs, m.destinations["S_in_0:left"].lane_ids[-1], final=False)
    assert out is not None and out.realized.dest.id == "S_in_0:left" and out.how == "exit lane"
    assert out.in_set and out.covered.all()
