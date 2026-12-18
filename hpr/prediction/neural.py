"""Optional neural refinement of the predicted trajectories.

The statistical model (``trajectory.py``) rolls each destination out with
simple physics: hold the current acceleration for a moment, slow for bends,
follow the vehicle ahead. Real drivers deviate from that in ways that repeat:
they slow down before junctions, pull away from a stop faster or slower than
the model, cut bends a little. A small neural network learns those
deviations from recorded traffic.

For every destination the network sees the vehicle's motion, the shape of
the path ahead, the vehicle it follows, and the physics roll-out itself, and
predicts how far the real vehicle will be ahead of or behind the roll-out
along the path, and how far to the side, at each step of the horizon. The
corrected trajectory is the roll-out plus that residual.

What the network does not change:

* destination probabilities stay with the Bayesian filter (``intent.py``),
  which can explain every probability it gives;
* safety margins are still learned from passing traffic (``memory.py``):
  the memory simply sees the smaller errors of the refined trajectories, so
  the conformal coverage guarantee does not depend on the network being
  right.

Training (PyTorch, on a GPU when there is one) is in
``scripts/train_neural_predictor.py``. The weights are saved as a plain
``.npz`` and run here in NumPy, so driving does not need PyTorch.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from hpr.env.lane_map import MOVE_TYPES, LaneMap
from hpr.screening.history import MotionHistory

from .intent import Hypothesis, Kinematics
from .trajectory import Leader, Rollout, RolloutConfig

LOOKAHEAD = (5.0, 10.0, 20.0, 30.0, 45.0, 60.0)        # m ahead for the path's curvature
BEND_WINDOWS = (20.0, 40.0, 60.0)                      # m ahead for the slowest bend
HISTORY_LAGS = (0.5, 1.0, 1.5, 2.0)                    # s back for the speed history
ROLLOUT_STEPS = (5, 10, 15, 20)                        # horizon steps of the roll-out given as input
FAR = 2.0                                              # value for "nothing within range"

FEATURE_NAMES = (
    ["speed", "accel", "yaw_rate", "offset", "heading_error", "speed_limit", "speed_share"]
    + [f"curvature_{int(d)}m" for d in LOOKAHEAD]
    + [f"bend_speed_{int(d)}m" for d in BEND_WINDOWS]
    + ["junction_ahead", "in_junction"]
    + ["leader", "leader_gap", "leader_speed", "closing_speed", "leader_accel"]
    + [f"move_{m}" for m in MOVE_TYPES]
    + [f"speed_change_{lag}s" for lag in HISTORY_LAGS]
    + ["history"]
    + [f"rollout_ahead_{k}" for k in ROLLOUT_STEPS]
    + [f"rollout_speed_{k}" for k in ROLLOUT_STEPS]
)
N_FEATURES = len(FEATURE_NAMES)


def _junction_distances(lane_map: LaneMap, h: Hypothesis) -> tuple[float, float]:
    """Arc length from the vehicle to the first junction on ``h``'s path, and whether it is in one."""
    start = 0.0
    for lid in h.dest.lane_ids:
        lane = lane_map.lanes.get(lid)
        if lane is None:
            break
        end = start + lane.length
        if lane.in_junction:
            if start <= h.s <= end:
                return 0.0, 1.0
            if start > h.s:
                return start - h.s, 0.0
        start = end
    return math.inf, 0.0


def features(kin: Kinematics, hist: MotionHistory, h: Hypothesis, roll: Rollout,
             leader: Leader | None, lane_map: LaneMap) -> np.ndarray:
    """The network's input for one destination of one vehicle (``N_FEATURES`` values)."""
    f = np.empty(N_FEATURES, dtype=np.float32)
    lane = lane_map.lanes.get(h.dest.lane_ids[0]) if h.dest.lane_ids else None
    limit = lane.speed_limit if lane is not None else 13.9
    path = h.path
    head = float(path.heading(np.array([h.s]))[0])
    i = 0
    f[i:i + 7] = (kin.v / 10.0, kin.accel / 3.0, kin.yaw_rate,
                  h.e / 3.5, math.remainder(kin.yaw - head, 2.0 * math.pi),
                  limit / 15.0, min(FAR, kin.v / max(limit, 1.0)))
    i += 7
    f[i:i + len(LOOKAHEAD)] = 10.0 * path.path.curvature_many(h.s + np.array(LOOKAHEAD), ds=2.0)
    i += len(LOOKAHEAD)
    grid, v_k = path.bend_speed(3.0)
    step = grid[1] - grid[0] if len(grid) > 1 else 1.0
    j0 = int(h.s / step)
    for w in BEND_WINDOWS:
        seg = v_k[j0: j0 + int(w / step) + 1]
        f[i] = min(FAR, float(seg.min()) / 15.0) if len(seg) else FAR
        i += 1
    dj, inside = _junction_distances(lane_map, h)
    f[i:i + 2] = (min(FAR, dj / 50.0), inside)
    i += 2
    if leader is not None:
        gap = leader.s - h.s - leader.half_lengths
        f[i:i + 5] = (1.0, min(FAR, max(-0.2, gap / 50.0)), leader.v / 10.0, (kin.v - leader.v) / 10.0,
                      leader.accel / 3.0)
    else:
        f[i:i + 5] = (0.0, FAR, kin.v / 10.0, 0.0, 0.0)
    i += 5
    f[i:i + len(MOVE_TYPES)] = [float(h.dest.move == m) for m in MOVE_TYPES]
    i += len(MOVE_TYPES)
    samples = hist.samples
    t_now = samples[-1].t if samples else kin.t
    for lag in HISTORY_LAGS:
        v_then = kin.v
        for smp in reversed(samples):
            if smp.t <= t_now - lag + 1e-6:
                v_then = smp.v
                break
        f[i] = (kin.v - v_then) / 5.0
        i += 1
    f[i] = min(1.0, hist.duration / 3.0)
    i += 1
    for k in ROLLOUT_STEPS:
        f[i] = (roll.s[k] - roll.s[0]) / 40.0
        i += 1
    for k in ROLLOUT_STEPS:
        f[i] = roll.v[k] / 10.0
        i += 1
    return f


def apply_residual(h: Hypothesis, roll: Rollout, ds: np.ndarray, de: np.ndarray,
                   cfg: RolloutConfig) -> Rollout:
    """The roll-out moved by ``ds`` along and ``de`` across the path at each horizon step."""
    s = roll.s.copy()
    e = roll.e.copy()
    s[1:] += ds
    e[1:] += de
    # a vehicle does not drive backwards along its path or faster than the speed cap
    s = np.maximum.accumulate(np.maximum(s, s[0]))
    step = np.minimum(np.diff(s), cfg.max_speed * cfg.dt)
    s = np.concatenate([[s[0]], s[0] + np.cumsum(step)])
    xy, head = h.path.pose(s, e)
    v = np.empty_like(s)
    v[0] = roll.v[0]
    v[1:] = step / cfg.dt           # mean speed over each step
    d_e = np.gradient(e, cfg.dt) if len(e) > 1 else np.zeros_like(e)
    yaw = head + np.arctan2(d_e, np.maximum(v, 0.5))
    return Rollout(roll.t.copy(), xy, yaw, v, s, e)


@dataclass
class NetworkWeights:
    layers: list            # [(W, b), ...]
    x_mean: np.ndarray
    x_std: np.ndarray
    out_scale: np.ndarray   # (2K,) residual = output * out_scale
    steps: int
    meta: dict


def _silu(x: np.ndarray) -> np.ndarray:
    # x * sigmoid(x), written with tanh so large inputs do not overflow
    return x * (0.5 + 0.5 * np.tanh(0.5 * x))


def load_weights(path: str) -> NetworkWeights:
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    n = int(meta["layers"])
    layers = [(data[f"W{j}"].astype(np.float32), data[f"b{j}"].astype(np.float32)) for j in range(n)]
    if list(meta.get("features", FEATURE_NAMES)) != list(FEATURE_NAMES):
        raise ValueError(f"{path} was trained on other input features; train it again")
    return NetworkWeights(layers, data["x_mean"].astype(np.float32), data["x_std"].astype(np.float32),
                          data["out_scale"].astype(np.float32), int(meta["steps"]), meta)


def save_weights(path: str, layers: list, x_mean, x_std, out_scale, steps: int, meta: dict) -> None:
    arrays = {"x_mean": np.asarray(x_mean, np.float32), "x_std": np.asarray(x_std, np.float32),
              "out_scale": np.asarray(out_scale, np.float32)}
    for j, (W, b) in enumerate(layers):
        arrays[f"W{j}"] = np.asarray(W, np.float32)
        arrays[f"b{j}"] = np.asarray(b, np.float32)
    meta = dict(meta, layers=len(layers), steps=steps, features=list(FEATURE_NAMES))
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def forward(w: NetworkWeights, x: np.ndarray) -> np.ndarray:
    """Residuals (n, 2K): along-path shifts for steps 1..K, then sideways shifts."""
    z = (x - w.x_mean) / w.x_std
    last = len(w.layers) - 1
    for j, (W, b) in enumerate(w.layers):
        z = z @ W + b
        if j < last:
            z = _silu(z)
    return z * w.out_scale


class NeuralTrajectoryModel:
    """The statistical roll-outs, corrected by the trained network. Drop-in for
    ``PathFollowingModel`` in ``Predictor(..., model=...)``."""

    name = "statistical + neural"

    def __init__(self, weights: str | NetworkWeights, lane_map: LaneMap, base=None,
                 max_shift: tuple[float, float] = (25.0, 3.0)):
        from .predictor import PathFollowingModel
        self.weights = load_weights(weights) if isinstance(weights, str) else weights
        self.lane_map = lane_map
        self.base = base or PathFollowingModel(lane_map)
        self.max_shift = max_shift

    def predict(self, kin: Kinematics, hist: MotionHistory, hyps: list[Hypothesis],
                cfg: RolloutConfig, leaders: list | None = None) -> list[Rollout]:
        leaders = leaders or [None] * len(hyps)
        rolls = self.base.predict(kin, hist, hyps, cfg, leaders)
        if not hyps:
            return rolls
        K = cfg.steps
        if K != self.weights.steps:
            raise ValueError("the network was trained for another horizon")
        x = np.stack([features(kin, hist, h, r, ld, self.lane_map) for h, r, ld in zip(hyps, rolls, leaders)])
        out = forward(self.weights, x)
        ds = np.clip(out[:, :K], -self.max_shift[0], self.max_shift[0])
        de = np.clip(out[:, K:], -self.max_shift[1], self.max_shift[1])
        return [apply_residual(h, r, ds[j], de[j], cfg) for j, (h, r) in enumerate(zip(hyps, rolls))]

    def intent_loglik(self, kin, hist, hyps):
        return None


class RecordingModel:
    """Wraps a trajectory model and keeps, for every prediction it makes, the network's input
    and the roll-out, so training targets can be added from the recorded ground truth later."""

    def __init__(self, base, lane_map: LaneMap):
        self.base = base
        self.lane_map = lane_map
        self.rows: list[tuple] = []     # (vehicle, t, dest id, features, s (K+1), e (K+1), path, s0)

    @property
    def name(self) -> str:
        return self.base.name

    def predict(self, kin, hist, hyps, cfg, leaders=None):
        leaders = leaders or [None] * len(hyps)
        rolls = self.base.predict(kin, hist, hyps, cfg, leaders)
        for h, r, ld in zip(hyps, rolls, leaders):
            self.rows.append((hist.id, round(kin.t, 3), h.dest.id,
                              features(kin, hist, h, r, ld, self.lane_map), r.s, r.e, h.path))
        return rolls

    def intent_loglik(self, kin, hist, hyps):
        return self.base.intent_loglik(kin, hist, hyps)


def training_rows(run, config=None, max_offset: float = 4.0) -> dict[str, np.ndarray]:
    """Network inputs and targets from one recording (``evaluation.record_run``).

    The run is replayed through the statistical predictor. For every prediction
    towards the destination the vehicle really took (simulator truth, used here
    for training only), the target is where the vehicle really was at each
    horizon step, as along-path and sideways shifts from the roll-out.
    Steps where the vehicle is no longer seen, and vehicles that left the
    path, are masked out.
    """
    from hpr.env.map_loader import load_map

    from .evaluation import resolve_map
    from .predictor import PathFollowingModel, PredictionConfig, Predictor

    lm = load_map(resolve_map(run.map_name))
    cfg = config or PredictionConfig()
    K = cfg.rollout.steps
    rec = RecordingModel(PathFollowingModel(lm), lm)
    pred = Predictor(lm, cfg, model=rec)
    index = {}
    for i, state in enumerate(run.observed):
        index[round(state.time, 3)] = i
        pred.update(state)
    X, Y, M = [], [], []
    n_steps = len(run.truth)
    for vid, t, dest_id, f, s, e, path in rec.rows:
        i = index.get(t)
        now = run.truth[i].get(vid) if i is not None else None
        if now is None or now[5] != dest_id:
            continue
        fut = np.full((K, 2), np.nan)
        for k in range(1, K + 1):
            q = run.truth[i + k].get(vid) if i + k < n_steps else None
            if q is not None:
                fut[k - 1] = q[0], q[1]
        ok = ~np.isnan(fut[:, 0])
        if ok.sum() < K // 4:
            continue
        s_true, e_true = path.path.project_window_many(fut[ok, 0], fut[ok, 1], s[0] - 5.0, s[0] + 140.0)
        if np.any(np.abs(e_true) > max_offset):
            continue
        y = np.full(2 * K, np.nan, dtype=np.float32)
        y[:K][ok] = s_true - s[1:][ok]
        y[K:][ok] = e_true - e[1:][ok]
        X.append(f)
        Y.append(np.nan_to_num(y))
        M.append(np.concatenate([ok, ok]))
    if not X:
        return {"x": np.zeros((0, N_FEATURES), np.float32), "y": np.zeros((0, 2 * K), np.float32),
                "mask": np.zeros((0, 2 * K), bool)}
    return {"x": np.stack(X).astype(np.float32), "y": np.stack(Y).astype(np.float32),
            "mask": np.stack(M)}


__all__ = ["FEATURE_NAMES", "N_FEATURES", "features", "apply_residual", "NetworkWeights", "load_weights",
           "save_weights", "forward", "NeuralTrajectoryModel", "RecordingModel", "training_rows"]
