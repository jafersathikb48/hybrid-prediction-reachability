"""Conformal risk-aware MPC (Yang, Lee and Han, 2025).

Two predictors of different size say where every vehicle will be; split conformal prediction
says how far off each may be. The controller keeps the ego that far away:

1. **Radii.** For each predictor and each step ahead, the error that all but a share
   ``delta / H`` of the calibration samples stay below (``radii``), so that a whole path of ``H``
   steps stays inside with probability ``1 - delta``.
2. **Risk.** The prediction error is taken as a Gaussian with the same quantile. The probability
   that a vehicle comes within ``reach`` metres of the ego's planned place, summed over the steps,
   is its collision risk.
3. **Routing.** Vehicles of high risk get the large predictor, others the small one, and those
   whose risk is negligible are left out.
4. **Control.** ``mpc.SamplingMPC`` drives at full speed where it can, and at least the radius
   away from every predicted body.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .mpc import MPCConfig, SamplingMPC, moving_bodies
from .networks import TrackLog, TrajectoryNetwork
from .tracks import STEP

HEAVY, LIGHT, OUT = "heavy", "light", "left out"


@dataclass
class ConformalConfig:
    delta: float = 0.05              # allowed share of paths that leave their regions
    negligible: float = 0.01         # risk below which a vehicle is left out
    high: float = 0.2                # risk from which the large predictor is used
    reach: float = 3.0               # m between centres that counts as a collision in the risk
    static: float = 0.5              # m kept from standing obstacles
    mpc: MPCConfig = field(default_factory=lambda: MPCConfig(horizon=3.0))


def radii(errors: np.ndarray, steps: int, delta: float = 0.05) -> np.ndarray:
    """(steps,) conformal radius per step from calibration ``errors`` (N, at least steps)."""
    n = len(errors)
    rank = min(math.ceil((n + 1) * (1.0 - delta / steps)), n)            # too few samples: the largest error
    return np.sort(errors[:, :steps], axis=0)[rank - 1]


def collision_probability(distance: np.ndarray, sigma: np.ndarray, reach: float) -> np.ndarray:
    """Probability that a place spread around ``distance`` metres away with ``sigma`` in both
    directions is within ``reach``: the noncentral chi-square distribution with two degrees of
    freedom, in Sankaran's approximation."""
    x, lam, k = (reach / sigma) ** 2, (distance / sigma) ** 2, 2.0
    h = 1.0 - 2.0 * (k + lam) * (k + 3.0 * lam) / (3.0 * (k + 2.0 * lam) ** 2)
    p = (k + 2.0 * lam) / (k + lam) ** 2
    m = (h - 1.0) * (1.0 - 3.0 * h)
    z = ((x / (k + lam)) ** h - (1.0 + h * p * (h - 1.0 - 0.5 * (2.0 - h) * m * p))) / (
        h * np.sqrt(2.0 * p) * (1.0 + 0.5 * m * p))
    z = np.clip(z, -8.0, 8.0)
    return np.array([0.5 * math.erfc(-q / math.sqrt(2.0)) for q in z.ravel()]).reshape(z.shape)


class ConformalMPC:
    """Takes the place of agent and shield: the action asked for is not looked at."""

    def __init__(self, shield, networks: dict[str, TrajectoryNetwork], calibration: dict[str, np.ndarray],
                 config: ConformalConfig | None = None):
        self.shield = shield                             # switched off: it only reports the gap to the sets
        self.config, self.enabled = shield.config, False
        self.settings = cfg = config or ConformalConfig()
        self.mpc = SamplingMPC(shield.motion, shield, cfg.mpc)
        self.networks = networks
        K = self.mpc.steps
        if abs(cfg.mpc.dt - STEP) > 1e-9:
            raise ValueError("the predictors and the controller must use the same time step")
        self.radii = {name: radii(calibration[f"errors_{name}"], K, cfg.delta) for name in (HEAVY, LIGHT)}
        spread = math.sqrt(-2.0 * math.log(cfg.delta / K))               # that quantile, in standard deviations
        self.sigma = {name: np.maximum(r / spread, 1e-3) for name, r in self.radii.items()}
        self.log = TrackLog()
        self.labels: dict[str, str] = {}
        self._plan: np.ndarray | None = None

    def filter(self, wanted, state, reach, predicted=None):
        action, _ = self.plan(state)
        return self.shield.filter(action, state, reach, predicted)

    def plan(self, state):
        """The action to take and where the plan behind it leads."""
        names = self.log.update(state)
        K = self.mpc.steps
        paths = self._route(names, state)
        obstacles, xy, need = [], [], []
        for o in state.obstacles:
            if o.kind == "static":
                obstacles.append(o)
                xy.append(np.tile([o.x, o.y], (K + 1, 1)))
                need.append(np.full(K, self.settings.static))
            elif self.labels[o.id] != OUT:
                obstacles.append(o)
                xy.append(np.vstack([[o.x, o.y], paths[o.id]]))
                need.append(self.radii[self.labels[o.id]])
        bodies = moving_bodies(obstacles, np.array(xy).reshape(-1, K + 1, 2))
        action, ro = self.mpc.solve(state.ego, self.mpc.motion.config.max_speed, bodies,
                                    np.array(need).reshape(-1, K).T)
        every = self.mpc.every
        here = np.column_stack([ro.x[0, ::every], ro.y[0, ::every]])
        self._plan = np.vstack([here[2:], here[-1:]])                    # where the ego will be, one step on
        return action, ro

    def _route(self, names: list[str], state) -> dict[str, np.ndarray]:
        """Give each vehicle its predictor and return the predicted places (K, 2)."""
        cfg, K = self.settings, self.mpc.steps
        past = self.log.past(names, state.time)
        before = [self.labels.get(n, LIGHT) for n in names]
        before = [LIGHT if q == OUT else q for q in before]
        paths = self._predict(names, past, before)
        e = state.ego
        ego = self._plan
        if ego is None:
            t = STEP * np.arange(1, K + 1)
            ego = np.column_stack([e.x + e.v * t * math.cos(e.yaw), e.y + e.v * t * math.sin(e.yaw)])
        self.labels = {}
        self.risks = {}
        if names:
            far = np.array([np.hypot(*(paths[n] - ego).T) for n in names])
            risk = collision_probability(far, np.array([self.sigma[q] for q in before]), cfg.reach).sum(axis=1)
            for n, q in zip(names, risk):
                self.labels[n] = HEAVY if q >= cfg.high else LIGHT if q >= cfg.negligible else OUT
                self.risks[n] = float(q)
        moved = [i for i, n in enumerate(names) if self.labels[n] not in (OUT, before[i])]
        if moved:
            who = [names[i] for i in moved]
            paths.update(self._predict(who, past[moved], [self.labels[n] for n in who]))
        return paths

    def _predict(self, names, past, labels) -> dict[str, np.ndarray]:
        out = {}
        for label in (HEAVY, LIGHT):
            rows = [i for i, q in enumerate(labels) if q == label]
            if rows:
                xy = self.networks[label](past[rows])[:, :self.mpc.steps]
                out.update((names[i], q) for i, q in zip(rows, xy))
        return out


__all__ = ["ConformalMPC", "ConformalConfig", "radii", "collision_probability"]
