"""The reward of one step (0.2 s), as a sum of named terms.

=============  ================================================================
``progress``   metres covered along the route
``goal``       reaching the destination
``collision``  hitting an obstacle, or leaving the road
``margin``     how far the driven motion of the next 2 s comes into the zone of
               ``comfort`` metres around the reachable sets (their size is the
               learned margin, so the agent is paid to respect it)
``jerk``       changing the acceleration abruptly, and braking hard
``weave``      moving the target place across the road back and forth
``time``       every step costs a little
``shield``     the safety shield had to change the action, more the further
=============  ================================================================
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardConfig:
    progress: float = 0.1            # per metre
    goal: float = 10.0
    collision: float = -15.0
    margin: float = -0.1             # per metre of depth, at ``comfort`` metres depth at most
    comfort: float = 0.5             # m
    jerk: float = -0.004             # per m/s^3
    max_jerk: float = 15.0           # m/s^3: counted up to here
    hard_brake: float = -0.02        # per m/s^2 of braking beyond ``gentle``
    gentle: float = 3.0              # m/s^2
    weave: float = -0.05             # per share of the road's width the target moves
    time: float = -0.02
    shield: float = -0.05            # whenever the shield changes the action ...
    shield_distance: float = -0.1    # ... plus this times how far (0 to 1)


def step_reward(cfg: RewardConfig, progress: float, goal: bool, crashed: bool, clearance: float, accel: float,
                last_accel: float, moved: float, changed: float, replaced: bool, dt: float = 0.2) -> dict[str, float]:
    """The terms of one step. ``clearance`` is the smallest gap between the ego and any reachable
    set over the next 2 s (m), ``moved`` how far the target place moved (share of the road) and
    ``changed`` how far the shield moved the action."""
    depth = min(max(cfg.comfort - clearance, 0.0), cfg.comfort)
    jerk = min(abs(accel - last_accel) / dt, cfg.max_jerk)
    return {
        "progress": cfg.progress * progress,
        "goal": cfg.goal if goal else 0.0,
        "collision": cfg.collision if crashed else 0.0,
        "margin": cfg.margin * depth / cfg.comfort,
        "jerk": cfg.jerk * jerk + cfg.hard_brake * max(-accel - cfg.gentle, 0.0),
        "weave": cfg.weave * moved,
        "time": cfg.time,
        "shield": (cfg.shield + cfg.shield_distance * changed) if replaced else 0.0,
    }


__all__ = ["RewardConfig", "step_reward"]
