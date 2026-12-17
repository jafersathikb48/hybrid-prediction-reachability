"""Prediction and confidence.

For every tracked vehicle: where it is heading (Bayesian destination
probabilities), the trajectory towards each likely destination, and a
safety margin around each trajectory. Margins are conformal quantiles of
past prediction errors, learned from passing traffic in a memory shared by
all vehicles and grouped by destination and move type, then scaled to each
vehicle. Prediction failures are told apart by type (intent, speed,
behaviour, tracking) and each type gets its own response.
"""

from .intent import DestinationPrior, Hypothesis, IntentConfig, Kinematics, estimate_kinematics
from .routes import PathSampler, RouteIndex
from .trajectory import Rollout, RolloutConfig, constant_velocity, ctra, rollout

__all__ = [
    "DestinationPrior", "Hypothesis", "IntentConfig", "Kinematics", "estimate_kinematics",
    "RouteIndex", "PathSampler", "RolloutConfig", "Rollout", "rollout", "constant_velocity", "ctra",
]
