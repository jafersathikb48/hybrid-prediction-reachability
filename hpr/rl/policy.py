"""The trained policy in plain NumPy: two layers of a small network per call.

Training uses PyTorch; driving does not need it. ``Policy`` is what PPO trains, ``Actor`` what TD3
trains. The simulators' processes use these classes while collecting experience;
to drive, a trained agent needs ``policy.npz`` and, for its margins, ``memory.npz``.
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


class Actor:
    """The policy TD3 trains: one network with rectified layers and a tanh at the end, and Gaussian
    noise of a fixed spread while it explores. Its weights carry ``noise``; a negative one stands
    for actions drawn evenly from the whole range."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        n = sum(k.startswith("relu.w") for k in self.weights)
        self._layers = [(self.weights[f"relu.w{i}"], self.weights[f"relu.b{i}"]) for i in range(n)]
        self.noise = float(self.weights["noise"])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = obs
        for w, b in self._layers[:-1]:
            x = np.maximum(w @ x + b, 0.0)
        w, b = self._layers[-1]
        return np.tanh(w @ x + b)

    def value(self, obs: np.ndarray) -> float:
        return 0.0                               # TD3's critics judge actions; they stay with the training

    def sample(self, obs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        size = len(self._layers[-1][1])
        if self.noise < 0.0:
            return rng.uniform(-1.0, 1.0, size).astype(np.float32), 0.0
        noise = self.noise * rng.standard_normal(size).astype(np.float32)
        return np.clip(self(obs) + noise, -1.0, 1.0), 0.0

    def save(self, path) -> None:
        np.savez_compressed(path, **self.weights)


def policy_from(weights: dict[str, np.ndarray]):
    """The policy that ``weights`` belong to."""
    return Actor(weights) if "relu.w0" in weights else Policy(weights)


def load_policy(path):
    """A trained policy of either kind."""
    with np.load(path) as f:
        return policy_from({k: f[k] for k in f.files})


__all__ = ["Policy", "Actor", "policy_from", "load_policy"]
