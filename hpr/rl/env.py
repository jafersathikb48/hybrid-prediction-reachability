"""The driving task as a Gymnasium environment.

One step is one decision, every 0.2 s::

    action --> safety shield --> steering and acceleration --> simulator
                                                                   |
    observation <-- screening, prediction, reachable sets <--------+

The action is two numbers from -1 to 1: the target speed (0 to the highest)
and the place across the road (right edge to left edge). The episode ends at
the destination, at a collision or when the ego leaves the road; when time
runs out, or the ego has not moved on for a while in training, it is cut off.

Options switch single parts off for comparisons: the shield, the predictions
in the observation, the margins per destination, the screening. All of them
get the same reward, scenarios and low-level controller.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import gymnasium
import numpy as np

from hpr.env.geometry import Path, box_corners, box_distance
from hpr.planning.stack import DrivingStack
from hpr.prediction import PredictionConfig, TrafficMemory
from hpr.prediction.memory import POLICIES as MARGIN_POLICIES
from hpr.prediction.neural import NeuralTrajectoryModel, load_weights
from hpr.reachability import ReachabilityConfig

from .motion import Action, MotionConfig, MotionModel
from .observation import ObservationConfig, Observer
from .reward import RewardConfig, step_reward
from .scenarios import MIX_NAMES
from .shield import FAILSAFE, SafetyShield, ShieldConfig

GOAL, COLLISION, OFF_ROAD, TIMEOUT = "goal", "collision", "off_road", "timeout"


@dataclass
class DrivingConfig:
    """Everything about the task but the scenarios."""

    period: float = 0.2                  # s per decision
    mixes: tuple = MIX_NAMES             # one is drawn per episode
    seeds: tuple = (1000, 1_000_000)     # range the episode seeds are drawn from
    shield: bool = True
    margins: str = "full"                # margin policy: "full" (per destination) or "pooled" (one for all)
    screening: bool = True
    network: str | None = None           # weights that refine the predicted paths (``hpr.prediction.neural``)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    shield_config: ShieldConfig = field(default_factory=ShieldConfig)
    stuck_after: float | None = None     # s without moving on after which the episode is cut off
    keep_memory: bool = True             # go on learning the margins from one episode to the next
    record: bool = False                 # keep the motion of everything for plots


class DrivingEnv(gymnasium.Env):
    """``scenarios`` starts the simulator for a seed and a mix (see ``hpr.rl.scenarios``);
    ``memory`` holds the prediction errors the margins start from."""

    metadata = {"render_modes": []}

    def __init__(self, scenarios, config: DrivingConfig | None = None, memory: TrafficMemory | None = None):
        self.scenarios = scenarios
        self.config = cfg = config or DrivingConfig()
        self.memory = memory or TrafficMemory()
        self._start_memory = None if cfg.keep_memory else self.memory
        self.observation_space = gymnasium.spaces.Box(-2.0, 2.0, (cfg.observation.size,), np.float32)
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.sim = None
        self._network = load_weights(cfg.network) if cfg.network else None

    # ------------------------------------------------------------- actions
    def to_action(self, a) -> Action:
        a = np.clip(np.asarray(a, dtype=float).ravel(), -1.0, 1.0)
        return Action(0.5 * (a[0] + 1.0) * self.motion.config.max_speed, a[1] * self.motion.road.half_range)

    def from_action(self, action: Action) -> tuple[float, float]:
        return (2.0 * action.speed / self.motion.config.max_speed - 1.0,
                float(np.clip(action.offset / self.motion.road.half_range, -1.0, 1.0)))

    # ------------------------------------------------------------ episodes
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """``options`` may name the episode: ``{"seed": 7, "mix": "only_static"}``."""
        super().reset(seed=seed)
        options, cfg = options or {}, self.config
        self.seed = int(options.get("seed", self.np_random.integers(*cfg.seeds)))
        self.mix = str(options.get("mix", cfg.mixes[int(self.np_random.integers(len(cfg.mixes)))]))
        self.sim = sim = self.scenarios.start(self.seed, self.mix)
        if self._start_memory is not None:
            self.memory = copy.deepcopy(self._start_memory)
        self.memory.start_map(sim.get_map().name)
        self.stack = DrivingStack.for_sim(
            sim, memory=self.memory, use_screening=cfg.screening,
            model=NeuralTrajectoryModel(self._network, sim.get_map()) if self._network else None,
            prediction=PredictionConfig(policy=MARGIN_POLICIES[cfg.margins]),
            reachability=ReachabilityConfig(horizon=cfg.shield_config.horizon, ego_reach=False))
        self.motion = MotionModel(self.stack.planner.ref, sim.model.params, cfg.motion)
        self.shield = SafetyShield(self.motion, self.stack.planner, cfg.shield_config, enabled=cfg.shield)
        self.observer = Observer(self.motion, cfg.observation)
        ego = sim.get_ego_state()
        fr = self.motion.ref.locate(ego.x, ego.y, ego.yaw)
        self._s = self._far = fr.s
        self._far_time = 0.0
        self._accel = 0.0
        self._last = self.from_action(Action(ego.v, float(self.motion.road.to_offset(fr.s, fr.d))))
        self._changed = 0.0
        self.stats = {"steps": 0, "interventions": 0, "failsafes": 0, "length": 0.0, "min_gap": math.inf,
                      "reward": 0.0, "terms": {}}
        self.trace = []
        self._perceive(None)
        self._record(None)
        return self._observe(), {"seed": self.seed, "mix": self.mix}

    def step(self, a):
        cfg, sim = self.config, self.sim
        wanted = self.to_action(a)
        decision = self.shield.filter(wanted, self.state, self.reach, self.predicted)
        self.decision = decision
        self.motion.start(decision.action, decision.rollout, self.state.time)
        self._drive()
        ego, result = sim.get_ego_state(), sim.last_result
        fr = self.motion.ref.locate(ego.x, ego.y, ego.yaw, self.motion._s)
        now = sim.time
        if fr.s > self._far + 1.0:
            self._far, self._far_time = fr.s, now
        off_road = bool(getattr(result, "off_road", False))
        goal = bool(result.goal_reached) and not result.collision
        crashed = bool(result.collision) or (off_road and not goal)
        stuck = cfg.stuck_after is not None and now - self._far_time > cfg.stuck_after
        terminated = goal or crashed
        truncated = not terminated and (bool(result.timed_out) or stuck)

        taken = self.from_action(decision.action)
        terms = step_reward(cfg.reward, float(np.clip(fr.s - self._s, -1.0, 5.0)), goal, crashed, decision.clearance,
                            ego.accel, self._accel, 0.5 * abs(taken[1] - self._last[1]), decision.change,
                            decision.intervened, cfg.period)
        reward = float(sum(terms.values()))
        self._s, self._accel, self._last, self._changed = fr.s, ego.accel, taken, decision.change
        st = self.stats
        st["steps"] += 1
        st["interventions"] += decision.intervened
        st["failsafes"] += decision.kind == FAILSAFE
        st["reward"] += reward
        for name, value in terms.items():
            st["terms"][name] = st["terms"].get(name, 0.0) + value

        info = {}
        if terminated or truncated:
            outcome = GOAL if goal else COLLISION if result.collision else OFF_ROAD if off_road else TIMEOUT
            info["outcome"] = self._summary(outcome, fr.s)
        else:
            self._perceive(Path(self.motion.intended_path()))
        self._record(decision)
        return self._observe(), reward, terminated, truncated, info

    def save_memory(self, path: str) -> None:
        self.memory.save(path)

    def close(self) -> None:
        self.scenarios.close()

    # ------------------------------------------------------------- helpers
    def _drive(self) -> None:
        """Hold the action for one period."""
        sim, st = self.sim, self.stats
        before = sim.get_ego_state()
        for _ in range(sim.steps_per(self.config.period)):
            sim.apply_control(*self.motion.control(sim.get_ego_state(), sim.time))
            sim.step()
            ego = sim.get_ego_state()
            st["length"] += math.hypot(ego.x - before.x, ego.y - before.y)
            st["min_gap"] = min(st["min_gap"], _gap(ego, sim.true_obstacles()))
            before = ego
            if sim.done or getattr(sim.last_result, "off_road", False):
                break
        if sim.last_result.collision:
            st["min_gap"] = 0.0

    def _perceive(self, intended) -> None:
        self.state = self.sim.get_state()
        self.screened, self.predicted, self.reach = self.stack.perceive(self.state, intended)

    def _observe(self) -> np.ndarray:
        return self.observer(self.state, self.screened, self.predicted, self.reach, self._last, self._changed)

    def _summary(self, outcome: str, s: float) -> dict:
        st = self.stats
        route = self.motion.ref.goal_s
        return {"seed": self.seed, "mix": self.mix, "outcome": outcome, "time": self.sim.time,
                "length": st["length"], "progress": min(1.0, max(0.0, s / route)) if outcome != GOAL else 1.0,
                "route": route, "min_gap": st["min_gap"], "reward": st["reward"], "steps": st["steps"],
                "interventions": st["interventions"] / st["steps"], "failsafes": st["failsafes"] / st["steps"],
                "terms": dict(st["terms"])}

    def _record(self, decision) -> None:
        if self.config.record:
            e = self.sim.get_ego_state()
            self.trace.append({"t": self.sim.time, "ego": (e.x, e.y, e.yaw, e.v), "kind": decision and decision.kind,
                               "obstacles": [(o.id, o.kind, o.x, o.y, o.yaw, o.length, o.width)
                                             for o in self.sim.true_obstacles()]})


def _gap(ego, obstacles, near: float = 10.0) -> float:
    """Smallest gap between the ego's body and any obstacle's (m), ``inf`` when none is within ``near``."""
    own = 0.5 * math.hypot(ego.length, ego.width)
    around = sorted(((math.hypot(o.x - ego.x, o.y - ego.y) - own - 0.5 * math.hypot(o.length, o.width), i)
                     for i, o in enumerate(obstacles)))
    best, box = math.inf, None
    for at_least, i in around:
        if at_least > min(best, near):
            break
        if box is None:
            box = box_corners(ego.x, ego.y, ego.yaw, ego.length, ego.width)
        o = obstacles[i]
        best = min(best, box_distance(box, box_corners(o.x, o.y, o.yaw, o.length, o.width)))
    return best


__all__ = ["DrivingConfig", "DrivingEnv", "GOAL", "COLLISION", "OFF_ROAD", "TIMEOUT"]
