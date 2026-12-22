"""The learning methods that are compared, as settings of the same driving task.

===================  =========================================================
``hybrid``           the full method: predictions and learned margins in what
                     the agent sees, and the reachability shield
``no_shield``        the same agent without the shield
``shared_margin``    one margin for all vehicles instead of one per destination
``no_screening``     every obstacle is predicted and none is given priority
===================  =========================================================
"""

from __future__ import annotations

from dataclasses import dataclass

from .env import DrivingConfig
from .observation import ObservationConfig


@dataclass(frozen=True)
class RLMethod:
    name: str
    label: str
    description: str

    def config(self, **changes) -> DrivingConfig:
        """The task as this method sees it."""
        cfg = DrivingConfig(**changes)
        if self.name == "no_shield":
            cfg.shield = False
        elif self.name == "shared_margin":
            cfg.margins = "pooled"
        elif self.name == "no_screening":
            cfg.screening = False
            cfg.observation = ObservationConfig(screened=False)
        return cfg


RL_METHODS = {m.name: m for m in (
    RLMethod("hybrid", "Hybrid RL (proposed)", "PPO with predictions, per-destination margins and the reachability shield"),
    RLMethod("no_shield", "No shield", "the same agent without the shield"),
    RLMethod("shared_margin", "Shared margin", "one learned margin for all vehicles and moves"),
    RLMethod("no_screening", "No screening", "all obstacles predicted, none given priority"),
)}


__all__ = ["RLMethod", "RL_METHODS"]
