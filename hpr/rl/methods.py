"""The methods that are compared, all on the same driving task.

===================  =========================================================
``hybrid``           the full method: predictions and learned margins in what
                     the agent sees, and the reachability shield
-------------------  ---------------------------------------------------------
``no_shield``        the same agent without the shield
``shared_margin``    one margin for all vehicles instead of one per destination
``no_screening``     every obstacle is predicted and none is given priority
``neural_paths``     the trained full method with predicted paths refined by a neural
                     network; not trained again, made by ``neural_paths.refine``
-------------------  ---------------------------------------------------------
``ppo``              PPO that sees where obstacles are and how they move now
``cls_td3``          TD3 with trajectories predicted by a CM-LSTM and composite
                     prioritised replay
``mpc_ppo``          PPO sets the speed that a model predictive controller drives at
``td3_zonotope``     TD3 behind a reachable-zonotope shield
``conformal_mpc``    model predictive control outside conformal prediction regions
===================  =========================================================

The last five are published methods, rebuilt in ``hpr.rl.baselines``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .env import DrivingConfig, DrivingEnv
from .observation import ObservationConfig

PPO, TD3, NO_LEARNING = "ppo", "td3", "none"
NETWORKS = "networks.npz"            # a run's own motion predictors, in its folder
PATH_NETWORK = str(Path(__file__).resolve().parents[2] / "models" / "driving_predictor.npz")


@dataclass(frozen=True)
class RLMethod:
    name: str
    label: str
    description: str
    algorithm: str = PPO
    networks: tuple = ()             # motion predictors it needs (``baselines.networks.SHAPES``)
    published: bool = False          # rebuilt from a paper, not a variant of the proposed method
    prioritised: bool = False        # TD3 only: composite prioritised replay

    def config(self, folder=None, **changes) -> DrivingConfig:
        """The task as this method sees it. ``folder`` is the run's, for methods with ``networks``."""
        if self.published:
            return self._published(folder, changes)
        cfg = DrivingConfig(**changes)
        if self.name == "no_shield":
            cfg.shield = False
        elif self.name == "shared_margin":
            cfg.margins = "pooled"
        elif self.name == "no_screening":
            cfg.screening = False
            cfg.observation = ObservationConfig(screened=False)
        elif self.name == "neural_paths":
            cfg.network = PATH_NETWORK
        return cfg

    def _published(self, folder, changes) -> DrivingConfig:
        from .baselines.env import CONFORMAL, MPC, SHIELD, ZONOTOPE, ComparedConfig, PathObservationConfig
        plain = ObservationConfig(predictions=False, sets=False, screened=False)
        cfg = ComparedConfig(shield=False, observation=plain)
        cfg.driver = {"mpc_ppo": MPC, "td3_zonotope": ZONOTOPE, "conformal_mpc": CONFORMAL}.get(self.name, SHIELD)
        if self.name == "cls_td3":
            cfg.observation = PathObservationConfig(sets=False, screened=False)
        if self.networks:
            if folder is None:
                raise ValueError(f"{self.name} needs the folder with its motion predictors")
            cfg.networks = str(Path(folder) / NETWORKS)
        return replace(cfg, **changes)

    def env(self, scenarios, memory=None, folder=None, **changes) -> DrivingEnv:
        """The environment of this method."""
        cfg = self.config(folder, **changes)
        if self.published:
            from .baselines.env import ComparedEnv
            return ComparedEnv(scenarios, cfg, memory)
        return DrivingEnv(scenarios, cfg, memory)


RL_METHODS = {m.name: m for m in (
    RLMethod("hybrid", "Hybrid RL (proposed)", "PPO with predictions, per-destination margins and the reachability shield"),
    RLMethod("no_shield", "No shield", "the same agent without the shield"),
    RLMethod("shared_margin", "Shared margin", "one learned margin for all vehicles and moves"),
    RLMethod("no_screening", "No screening", "all obstacles predicted, none given priority"),
    RLMethod("ppo", "PPO", "PPO on the present places and speeds of the obstacles", published=True),
    RLMethod("cls_td3", "CLS-TD3", "TD3 with CM-LSTM predictions and composite prioritised replay", TD3, ("cm",),
             published=True, prioritised=True),
    RLMethod("mpc_ppo", "MPC + PPO", "PPO sets the reference speed of a model predictive controller", published=True),
    RLMethod("td3_zonotope", "TD3 + zonotope shield", "TD3 behind a shield of reachable zonotopes", TD3,
             published=True),
    RLMethod("conformal_mpc", "Conformal MPC", "risk-aware MPC with conformal prediction regions", NO_LEARNING,
             ("heavy", "light"), published=True),
    RLMethod("neural_paths", "Neural paths", "the trained full method with paths refined by a neural network"),
)}


__all__ = ["RLMethod", "RL_METHODS", "PPO", "TD3", "NO_LEARNING", "NETWORKS", "PATH_NETWORK"]
