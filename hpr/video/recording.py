"""Everything a video needs to know about one drive.

``record_drive`` drives an episode with a trained agent, exactly as a test does, and notes at
every decision (0.2 s) where everything is and what the agent, the shield, the prediction and
the reachable sets said. Filming happens afterwards, from this record, so the pictures can take
as long as they like without touching the drive, and one drive can be filmed again from another
place or by several processes at once.
"""

from __future__ import annotations

import gzip
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hpr.rl.shield import PROPOSED

SHOWN = 60.0                         # m from the ego within which sets and predictions are kept


@dataclass
class Moment:
    """One decision and the scene it was made in."""

    time: float
    ego: tuple                       # x, y, yaw, v, steering angle
    obstacles: dict                  # id -> (x, y, yaw, v)
    sets: dict = field(default_factory=dict)         # id -> (label, capsules of the shield's horizon (n, 5))
    paths: dict = field(default_factory=dict)        # id -> [(probability, places (k, 2), margins (k,)), ...]
    failures: dict = field(default_factory=dict)     # id -> kind of prediction failure
    events: dict = field(default_factory=dict)       # id -> what the vehicle is doing: sudden_brake, cut_in
    chosen: np.ndarray | None = None                 # path of the action taken over the horizon (n, 2)
    asked: np.ndarray | None = None                  # ... and of the agent's action, if the shield changed it
    target: float = 0.0                              # target speed taken (m/s)
    shield: str = PROPOSED                           # what the shield did, see ``hpr.rl.shield``


@dataclass
class Drive:
    """A recorded episode."""

    seed: int
    mix: str
    moments: list[Moment]
    outcome: dict                    # the summary of ``hpr.rl.evaluation.run_episode``
    sizes: dict                      # id -> (kind, length, width) of every obstacle, "ego" included
    route: np.ndarray                # (n, 2) the way from source to destination

    @property
    def times(self) -> np.ndarray:
        return np.array([m.time for m in self.moments])

    @property
    def duration(self) -> float:
        return self.moments[-1].time - self.moments[0].time

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "Drive":
        """Read a drive saved by ``save``. Only for files of your own: they are pickles."""
        with gzip.open(path, "rb") as f:
            return pickle.load(f)


def record_drive(env, driver, seed: int, mix: str) -> Drive:
    """Drive the episode of ``seed`` and ``mix`` with ``driver(observation) -> action`` and record it."""
    obs, _ = env.reset(options={"seed": seed, "mix": mix})
    moments, sizes = [], {}
    while True:
        moment = _look(env, sizes)
        action = driver(obs)
        asked = env.motion.rollout(env.state.ego, [env.to_action(action)], env.config.shield_config.horizon)
        obs, _, terminated, truncated, info = env.step(action)
        decision = env.decision
        moment.chosen = _track(env, decision.rollout)
        moment.target = float(decision.action.speed)
        moment.shield = decision.kind
        if decision.intervened:
            moment.asked = _track(env, asked)
        moments.append(moment)
        if terminated or truncated:
            last = _look(env, sizes, seen=False)
            last.target, last.shield = moment.target, moment.shield
            moments.append(last)
            outcome = dict(info["outcome"])
            outcome["reward"] -= outcome["terms"].get("shield", 0.0)
            route = env.stack.route                      # from where the ego started: a route may begin before it
            begin = route.project(*moments[0].ego[:2])[0]
            way = np.array([route.point_at(s) for s in np.append(np.arange(begin, route.length, 1.0), route.length)])
            return Drive(seed, mix, moments, outcome, sizes, way)


def _look(env, sizes: dict, seen: bool = True) -> Moment:
    """The scene as it is, and (``seen``) what the perception made of it."""
    ego = env.sim.get_ego_state()
    sizes["ego"] = ("ego", ego.length, ego.width)
    obstacles = {}
    for o in env.sim.true_obstacles():
        obstacles[o.id] = (o.x, o.y, o.yaw, o.v)
        sizes[o.id] = (o.kind if o.kind == "vehicle" else o.vtype, o.length, o.width)
    out = Moment(env.sim.time, (ego.x, ego.y, ego.yaw, ego.v, ego.steer), obstacles)
    if not seen:
        return out
    near = {i for i, p in obstacles.items() if np.hypot(p[0] - ego.x, p[1] - ego.y) < SHOWN}
    active = getattr(env.sim, "active_events", dict)()
    out.events = {i: e for i, e in active.items() if i in near}
    steps = env.shield.steps
    for occ in env.reach.occupancies:
        if occ.id in near and not occ.rear:
            caps = [c for c in occ.sets[:steps] if len(c)]
            if caps:
                out.sets[occ.id] = (occ.label, np.unique(np.concatenate(caps), axis=0))
    for p in env.predicted.for_planning:
        if p.id in near:
            out.paths[p.id] = [(float(m.probability), m.xy.copy(), m.margin.copy()) for m in p.destination_set]
            if p.failure:
                out.failures[p.id] = p.failure
    return out


def _track(env, rollout) -> np.ndarray:
    return np.asarray(rollout.poses()[0, :, :2], dtype=float)


__all__ = ["Moment", "Drive", "record_drive"]
