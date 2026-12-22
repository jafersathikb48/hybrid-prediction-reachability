"""The compared methods' own motion predictors: small LSTM networks, run in plain NumPy.

=========  ============================================================  =========================
``cm``     CM-LSTM: two convolutions and max-pooling over the last 4 s,  ``cls_td3``
           LSTM layers of 128, 64 and 32, dense layers of 16 and 8
``heavy``  LSTM, two layers of 128                                       ``conformal_mpc``
``light``  LSTM, one layer of 32                                         ``conformal_mpc``
=========  ============================================================  =========================

All see a vehicle's last 4 s in its own frame (``tracks.features``) and give its place every
0.2 s of the next 4 s, as a correction to going straight on at the present speed. ``pretrain``
trains them with PyTorch.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .tracks import AHEAD, PAST, STEP, features, fill_past

#        convolutions (channels, length), LSTM layers, dense layers
SHAPES = {"cm": (((32, 3), (32, 5)), (128, 64, 32), (16, 8)),
          "heavy": ((), (128, 128), ()),
          "light": ((), (32,), ())}
CORRECTION = 10.0 * np.arange(1, AHEAD + 1) / AHEAD              # m a network output of 1 stands for


class TrajectoryNetwork:
    """One trained network. ``weights`` are named as in ``pretrain.build``."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        count = lambda name: len({k.split(".")[1] for k in self.weights if k.startswith(name)})      # noqa: E731
        self.convs, self.lstms, self.denses = count("conv."), count("lstm."), count("dense.")

    def correction(self, x: np.ndarray) -> np.ndarray:
        """The raw output (N, AHEAD, 2) for features (N, PAST, 5)."""
        w = self.weights
        for i in range(self.convs):
            kernel, bias = w[f"conv.{i}.weight"], w[f"conv.{i}.bias"]            # (out, in, length)
            seen = np.lib.stride_tricks.sliding_window_view(x, kernel.shape[2], axis=1)      # (N, T', in, length)
            x = np.maximum(np.tensordot(seen, kernel, axes=((2, 3), (1, 2))) + bias, 0.0)
        if self.convs:
            half = x.shape[1] // 2
            x = np.maximum(x[:, 0:2 * half:2], x[:, 1:2 * half:2])
        for i in range(self.lstms):
            x = _lstm(x, w[f"lstm.{i}.weight_ih_l0"], w[f"lstm.{i}.weight_hh_l0"],
                      w[f"lstm.{i}.bias_ih_l0"] + w[f"lstm.{i}.bias_hh_l0"])
        x = x[:, -1]
        for i in range(self.denses):
            x = x @ w[f"dense.{i}.weight"].T + w[f"dense.{i}.bias"]
            if i < self.denses - 1:
                x = np.maximum(x, 0.0)
        return x.reshape(len(x), AHEAD, 2)

    def __call__(self, past: np.ndarray) -> np.ndarray:
        """World positions (N, AHEAD, 2) for the last states (N, PAST, 4) of N vehicles."""
        if not len(past):
            return np.zeros((0, AHEAD, 2))
        local = straight_on(past) + self.correction(features(past)) * CORRECTION[:, None]
        x, y, yaw = past[:, -1, 0], past[:, -1, 1], past[:, -1, 2]
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        return np.stack([x[:, None] + local[..., 0] * c - local[..., 1] * s,
                         y[:, None] + local[..., 0] * s + local[..., 1] * c], axis=-1)


def straight_on(past: np.ndarray) -> np.ndarray:
    """(N, AHEAD, 2) places in the vehicles' own frames if they keep their speed and heading."""
    along = past[:, -1, 3][:, None] * STEP * np.arange(1, AHEAD + 1)
    return np.stack([along, np.zeros_like(along)], axis=-1)


def _lstm(x: np.ndarray, from_input: np.ndarray, from_state: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """All outputs (N, T, H) of an LSTM layer that starts empty (PyTorch's order of gates)."""
    n, steps, _ = x.shape
    size = from_state.shape[1]
    h = c = np.zeros((n, size), dtype=np.float32)
    drive = x @ from_input.T + bias
    out = np.empty((n, steps, size), dtype=np.float32)
    for k in range(steps):
        z = drive[:, k] + h @ from_state.T
        gates = 1.0 / (1.0 + np.exp(-z))
        keep, new = gates[:, size:2 * size], gates[:, :size]
        c = keep * c + new * np.tanh(z[:, 2 * size:3 * size])
        h = gates[:, 3 * size:] * np.tanh(c)
        out[:, k] = h
    return out


class TrackLog:
    """The last 4 s of every moving vehicle the ego sees."""

    def __init__(self):
        self.tracks: dict[str, deque] = {}

    def update(self, state) -> list[str]:
        """Take in one observation; returns the moving vehicles in it."""
        seen = [o for o in state.obstacles if o.kind != "static"]
        for o in seen:
            track = self.tracks.setdefault(o.id, deque(maxlen=PAST + 5))
            if track and state.time - track[-1][0] > 2.0:
                track.clear()                            # out of sight for long: start again
            if not track or state.time > track[-1][0]:
                track.append((state.time, o.x, o.y, o.yaw, o.v))
        for name in [k for k, q in self.tracks.items() if state.time - q[-1][0] > 2.0]:
            del self.tracks[name]
        return [o.id for o in seen]

    def past(self, names: list[str], now: float) -> np.ndarray:
        """(len(names), PAST, 4) their last states on the predictors' time grid."""
        out = np.zeros((len(names), PAST, 4))
        for row, name in zip(out, names):
            q = np.array(self.tracks[name])
            row[:] = fill_past(q[:, 0], q[:, 1:], now)
        return out


def save_networks(path, networks: dict[str, TrajectoryNetwork], **extra) -> None:
    """Several networks, and other arrays that belong to them, in one ``.npz``."""
    np.savez_compressed(path, **extra, **{f"{name}/{k}": v for name, net in networks.items()
                                          for k, v in net.weights.items()})


def load_networks(path) -> tuple[dict[str, TrajectoryNetwork], dict[str, np.ndarray]]:
    parts: dict[str, dict] = {}
    extra = {}
    with np.load(path) as f:
        for key in f.files:
            name, _, k = key.partition("/")
            if k:
                parts.setdefault(name, {})[k] = f[key]
            else:
                extra[key] = f[key]
    return {name: TrajectoryNetwork(w) for name, w in parts.items()}, extra


__all__ = ["TrajectoryNetwork", "TrackLog", "SHAPES", "CORRECTION", "straight_on", "save_networks", "load_networks"]
