"""The safety shield made of reachable zonotopes (Raeesi, Khosravi and Sarhadi, 2025).

A zonotope is a centre plus any mix, from -1 to 1 each, of a few generator vectors. For every
0.2 s of the next 2 s the shield compares

* where the ego's body can be: the planned motion, its body, and the tracking error between the
  planned and the driven motion, measured beforehand (``TRACKING``), added as generators, and
* where every obstacle can be: its body, grown by a fixed buffer, moving on at its velocity.

An action is safe when no ego zonotope meets an obstacle's and the car stays on the road. If the
agent's action is not safe, the others are gone through from the most to the least similar and the
first safe one is taken. The paper assumes there always is one; here, when there is none, the
action that stays clear longest is taken. Unlike the shield of the proposed method, this one knows
nothing of destinations, learned margins or prediction failures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..motion import Action, Rollout
from ..shield import FAILSAFE, PROPOSED, REPLACED, Decision, SafetyShield, _Context, _row

# m along and across the road that the driven motion is off the planned one after 0.2, 0.4 ... 2 s of
# holding an action, in 99 % of cases (``tracking_errors`` on training roads in MetaDrive)
TRACKING = np.array([[0.14, 0.08], [0.17, 0.13], [0.27, 0.21], [0.37, 0.28], [0.48, 0.32],
                     [0.59, 0.36], [0.70, 0.40], [0.79, 0.44], [0.86, 0.47], [0.89, 0.51]])


@dataclass
class ZonotopeConfig:
    buffer: float = 0.3              # m around every obstacle
    near: float = 60.0               # m beyond which obstacles are left out


def generators(yaw: np.ndarray, along, across) -> np.ndarray:
    """Two generators (..., 2, 2) of a box: half its length along ``yaw`` and half its width across."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([np.stack([along * c, along * s], axis=-1), np.stack([-across * s, across * c], axis=-1)], axis=-2)


def meet(ca: np.ndarray, ga: np.ndarray, cb: np.ndarray, gb: np.ndarray) -> np.ndarray:
    """Do plane zonotopes overlap? Centres (..., 2) and generators (..., n, 2), broadcast.

    Exact: two convex shapes are apart when some line separates them, and for zonotopes one along
    a generator of either is enough."""
    shape = np.broadcast_shapes(ga.shape[:-2], gb.shape[:-2])
    both = np.concatenate([np.broadcast_to(ga, (*shape, *ga.shape[-2:])), np.broadcast_to(gb, (*shape, *gb.shape[-2:]))],
                          axis=-2)
    normals = np.stack([-both[..., 1], both[..., 0]], axis=-1)
    apart = np.abs(np.einsum("...ni,...i->...n", normals, np.broadcast_to(ca - cb, (*shape, 2))))
    reach = np.abs(np.einsum("...ni,...mi->...nm", normals, both)).sum(axis=-1)
    return ~(apart > reach + 1e-9).any(axis=-1)


class ZonotopeShield(SafetyShield):
    """Same alternatives and the same measure of similarity as ``SafetyShield``, another check."""

    def __init__(self, base: SafetyShield, config: ZonotopeConfig | None = None, tracking: np.ndarray = TRACKING):
        super().__init__(base.motion, base.planner, base.config, enabled=True)
        self.zonotopes = config or ZonotopeConfig()
        self.tracking = np.vstack([np.zeros(2), tracking])[:self.steps + 1]
        if len(self.tracking) <= self.steps:
            raise ValueError("no tracking error known that far ahead")

    def filter(self, action: Action, state, reach, predicted=None) -> Decision:
        ro = self.motion.rollout(state.ego, [action], self.config.horizon)
        ok = not self.conflicts(ro, state).any()
        chosen, kind, change = action, PROPOSED, 0.0
        if not ok:
            tried = self._alternatives(action, _Context(self, state, reach))
            many = self.motion.rollout(state.ego, tried, self.config.horizon)
            hit = self.conflicts(many, state)
            far = np.array([self.distance(action, a) for a in tried])
            safe = ~hit.any(axis=1)
            if safe.any():
                i, kind = int(np.argmin(np.where(safe, far, np.inf))), REPLACED
            else:
                first = np.argmax(hit, axis=1)
                i, kind = int(np.lexsort((many.v[:, -1], -first))[0]), FAILSAFE
            if tried[i] == action:
                kind = PROPOSED
            else:
                chosen, ro, change = tried[i], _row(many, i), self.distance(action, tried[i])
        gap = float(self.check([chosen], state, reach).clearance[0].min())       # to the sets, for the reward
        return Decision(chosen, ro, kind, change, gap, ok, "" if ok else "zonotopes meet")

    def conflicts(self, ro: Rollout, state) -> np.ndarray:
        """(C, K) intervals in which an action's zonotope meets an obstacle's or leaves the road."""
        K = self.steps
        hit = self._off_road(ro, K)
        e = state.ego
        near = [o for o in state.obstacles if math.hypot(o.x - e.x, o.y - e.y) < self.zonotopes.near]
        if near:
            (ca, ga), (cb, gb) = self._ego(ro), self._obstacles(near)
            hit |= meet(ca[:, :, None], ga[:, :, None], cb[None], gb[None]).any(axis=2)
        return hit

    def _ego(self, ro: Rollout) -> tuple[np.ndarray, np.ndarray]:
        """Centres (C, K, 2) and generators (C, K, 6, 2) of each action in each interval."""
        p = self.motion.params
        pose = ro.poses(self.every)[:, :self.steps + 1]
        a, b = pose[:, :-1], pose[:, 1:]
        yaw = 0.5 * (a[..., 2] + b[..., 2])
        turn = 0.5 * np.abs(b[..., 2] - a[..., 2])
        moved = 0.5 * (b[..., :2] - a[..., :2])
        road = self.motion.road.heading[self.motion.road.station(ro.s[:, self.every::self.every][:, :self.steps])]
        err = np.maximum(self.tracking[:-1], self.tracking[1:])
        body = generators(yaw, 0.5 * p.length + 0.5 * p.width * turn, 0.5 * p.width + 0.5 * p.length * turn)
        off = generators(road, err[None, :, 0], err[None, :, 1])
        return 0.5 * (a[..., :2] + b[..., :2]), np.concatenate([body, moved[..., None, :], off], axis=-2)

    def _obstacles(self, obstacles) -> tuple[np.ndarray, np.ndarray]:
        """Centres (K, M, 2) and generators (K, M, 3, 2)."""
        grow, dt = self.zonotopes.buffer, self.config.dt
        x, y, yaw, length, width = np.array([(o.x, o.y, o.yaw, o.length, o.width) for o in obstacles]).T
        v = np.array([0.0 if o.kind == "static" else o.v for o in obstacles])
        way = np.column_stack([v * np.cos(yaw), v * np.sin(yaw)])
        t = dt * (np.arange(self.steps) + 0.5)
        centres = np.column_stack([x, y])[None] + t[:, None, None] * way[None]
        body = generators(yaw, 0.5 * length + grow, 0.5 * width + grow)
        gens = np.concatenate([body, 0.5 * dt * way[:, None, :]], axis=1)
        return centres, np.broadcast_to(gens, (self.steps, *gens.shape))


def tracking_errors(scenarios, seeds, holds: int = 10) -> np.ndarray:
    """(N, holds, 2) metres along and across the road between planned and driven motion after each
    0.2 s of holding an action, from random actions held on the roads of ``seeds``."""
    from ..env import DrivingConfig, DrivingEnv
    env = DrivingEnv(scenarios, DrivingConfig(shield=False))
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        env.reset(options={"seed": int(seed), "mix": "only_static"})
        done = False
        while not done:
            action = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)])
            plan, rows = None, []
            for k in range(holds):
                _, _, terminated, truncated, _ = env.step(action)
                plan = plan or env.decision.rollout
                done = terminated or truncated
                if done:
                    break
                e = env.sim.get_ego_state()
                i = (k + 1) * env.shield.every
                h = env.motion.road.heading[env.motion.road.station(plan.s[0, i])]
                dx, dy = e.x - plan.x[0, i], e.y - plan.y[0, i]
                rows.append((dx * math.cos(h) + dy * math.sin(h), -dx * math.sin(h) + dy * math.cos(h)))
            if len(rows) == holds:
                out.append(rows)
    return np.abs(np.array(out))


__all__ = ["ZonotopeShield", "ZonotopeConfig", "TRACKING", "generators", "meet", "tracking_errors"]
