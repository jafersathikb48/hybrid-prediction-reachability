"""The trained policy in plain NumPy: two layers of a small network per call.

Training uses PyTorch; driving does not need it. The simulators' processes
use this class while collecting experience, and ``policy.npz`` in a run's
folder is all it takes to drive with a trained agent.
"""

from __future__ import annotations

import math

import numpy as np


class Policy:
    """A Gaussian policy and its value estimate: two separate networks with tanh layers."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self._actor, self._critic = self._layers("actor"), self._layers("critic")
        self.log_std = self.weights["log_std"]
        self._std = np.exp(self.log_std)

    def _layers(self, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
        n = sum(k.startswith(f"{name}.w") for k in self.weights)
        return [(self.weights[f"{name}.w{i}"], self.weights[f"{name}.b{i}"]) for i in range(n)]

    @staticmethod
    def _run(layers, x: np.ndarray) -> np.ndarray:
        for w, b in layers[:-1]:
            x = np.tanh(w @ x + b)
        w, b = layers[-1]
        return w @ x + b

    @classmethod
    def from_model(cls, model) -> "Policy":
        """Copy the networks of a Stable-Baselines3 ``MlpPolicy``."""
        state = {k: v.detach().cpu().numpy().copy() for k, v in model.policy.state_dict().items()}
        out = {"log_std": state["log_std"]}
        for name, inner, last in (("actor", "policy_net", "action_net"), ("critic", "value_net", "value_net")):
            keys = sorted((int(k.split(".")[2]) for k in state if k.startswith(f"mlp_extractor.{inner}.")
                           and k.endswith(".weight")))
            layers = [f"mlp_extractor.{inner}.{i}" for i in keys] + [last]
            for i, layer in enumerate(layers):
                out[f"{name}.w{i}"], out[f"{name}.b{i}"] = state[f"{layer}.weight"], state[f"{layer}.bias"]
        return cls(out)

    # --------------------------------------------------------------- using
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """The action without exploration, from -1 to 1."""
        return np.clip(self._run(self._actor, obs), -1.0, 1.0)

    def value(self, obs: np.ndarray) -> float:
        return float(self._run(self._critic, obs)[0])

    def sample(self, obs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        """A random action of the policy (not clipped) and the log of its probability density."""
        noise = rng.standard_normal(len(self._std)).astype(np.float32)
        action = self._run(self._actor, obs) + self._std * noise
        return action, float(-0.5 * noise @ noise - self.log_std.sum() - 0.5 * len(noise) * math.log(2.0 * math.pi))

    # -------------------------------------------------------------- storing
    def save(self, path) -> None:
        np.savez_compressed(path, **self.weights)

    @classmethod
    def load(cls, path) -> "Policy":
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})


__all__ = ["Policy"]
