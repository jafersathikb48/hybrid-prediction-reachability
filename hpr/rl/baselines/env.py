"""The driving task with parts of the published methods in it.

Roads, traffic, reward and the controllers that turn an action into steering and acceleration are
those of ``DrivingEnv``. What changes is what stands between the agent's action and the car
(``driver``) and whether the agent sees trajectories predicted by a CM-LSTM (``networks``).

The sensor misses an obstacle now and then. The proposed method's reachable sets outlast that; to be
fair, the methods here get a missed obstacle back for the same time, moved on at its last velocity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import gymnasium
import numpy as np

from ..env import DrivingConfig, DrivingEnv
from ..motion import Action
from ..observation import BASE_FEATURES, ObservationConfig, Observer, _across
from .networks import TrackLog, load_networks
from .tracks import STEP

SHIELD, ZONOTOPE, MPC, CONFORMAL = "shield", "zonotope", "mpc", "conformal"


@dataclass
class ComparedConfig(DrivingConfig):
    driver: str = SHIELD             # "shield" (used when ``shield`` is set), "zonotope", "mpc" or "conformal"
    networks: str | None = None      # file with the method's own motion predictors


@dataclass
class PathObservationConfig(ObservationConfig):
    """Obstacles with their predicted places, without margins and failure flags."""

    @property
    def obstacle_features(self) -> int:
        return BASE_FEATURES + 2 * len(self.times)


class PathObserver(Observer):
    """Takes the predicted places from ``paths`` instead of from the prediction module."""

    paths: dict = {}

    def _prediction(self, row, it, fr, predicted, lo, hi) -> None:
        times = np.array(self.config.times)
        path = None if it["still"] else self.paths.get(it["id"])
        if path is not None:
            xy = path[np.rint(times / STEP).astype(int) - 1]
            s, d = self.ref.path.project_window_many(xy[:, 0], xy[:, 1], lo, hi)
            y = d - self.road.middle[self.road.station(s)]
        else:                                    # stands still, or was never seen before
            s, y = it["s"] + it["vs"] * times, 0.5 * (it["left"] + it["right"]) + it["vd"] * times
        b, n = BASE_FEATURES, len(times)
        row[b:b + n] = (s - fr.s) / 40.0
        row[b + n:b + 2 * n] = _across(y)


class Remembered:
    """Obstacles the sensor missed for a moment."""

    def __init__(self, keep: float = 0.6):
        self.keep = keep                         # s, as long as ``hpr.reachability`` keeps a missed vehicle's sets
        self.seen: dict = {}

    def __call__(self, state):
        """``state`` with the missing obstacles put back."""
        here = {o.id for o in state.obstacles}
        self.seen = {k: q for k, q in self.seen.items() if state.time - q[0] <= self.keep + 1e-6}
        missed = []
        for name, (t, o) in self.seen.items():
            if name not in here:
                far = 0.0 if o.kind == "static" else o.v * (state.time - t)
                missed.append(replace(o, x=o.x + far * math.cos(o.yaw), y=o.y + far * math.sin(o.yaw)))
        self.seen.update((o.id, (state.time, o)) for o in state.obstacles)
        return replace(state, obstacles=[*state.obstacles, *missed]) if missed else state


class ComparedEnv(DrivingEnv):
    def __init__(self, scenarios, config: ComparedConfig, memory=None):
        super().__init__(scenarios, config, memory)
        self.networks, self.calibration = load_networks(config.networks) if config.networks else ({}, {})
        if config.driver == MPC:                 # the policy only sets the speed; the MPC steers
            self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def to_action(self, a) -> Action:
        a = np.asarray(a, dtype=float).ravel()
        return super().to_action(a if len(a) > 1 else (a[0], 0.0))

    def step(self, a):
        obs, reward, terminated, truncated, info = super().step(a)
        info["taken"] = np.array(self._last, dtype=np.float32)       # what was really done, for the replay memory
        return obs, reward, terminated, truncated, info

    def _perceive(self, intended) -> None:
        if intended is None:                     # a new episode: everything of ours starts afresh
            self._set_up()
        super()._perceive(intended)
        self.state = self.remembered(self.state)
        if "cm" in self.networks:
            near = self.log.update(self.state)
            paths = self.networks["cm"](self.log.past(near, self.state.time))
            self.observer.paths = dict(zip(near, paths))

    def _set_up(self) -> None:
        cfg = self.config
        self.remembered = Remembered()
        if cfg.driver == ZONOTOPE:
            from .zonotopes import ZonotopeShield
            self.shield = ZonotopeShield(self.shield)
        elif cfg.driver == MPC:
            from .mpc import SpeedReferenceMPC
            self.shield = SpeedReferenceMPC(self.shield)
        elif cfg.driver == CONFORMAL:
            from .conformal import ConformalMPC
            self.shield = ConformalMPC(self.shield, self.networks, self.calibration)
        if "cm" in self.networks:
            self.log = TrackLog()
            self.observer = PathObserver(self.motion, cfg.observation)


__all__ = ["ComparedConfig", "ComparedEnv", "PathObservationConfig", "PathObserver",
           "SHIELD", "ZONOTOPE", "MPC", "CONFORMAL"]
