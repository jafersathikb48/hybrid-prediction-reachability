"""Candidate speed profiles along a path, and the fail-safe braking branch of each.

The path and the speed are planned separately (path-velocity
decomposition, Kant and Zucker 1986): every candidate path gets the same
family of speed profiles, and a profile is just distance against time, so
all of them can be checked at once against the path's station-time
clearance table (``table.py``).

Each profile drives towards a target speed (a share of the path's speed
limit, the current speed, a slow crawl, or a stop) with given acceleration, braking and jerk
limits, never faster than the path's speed limit at the place it has
reached. Some profiles also stop at a given distance, braking smoothly
before it: in front of the first place the path is blocked, for example.

**Fail-safe branch.** For every profile, the same motion until
``commit`` seconds, then hard braking to a stop. The planner only executes
the first planning period of a profile, so a profile is safe to start as
long as its fail-safe branch stays clear: if the next plan finds nothing
better, braking from then on is still possible (fail-safe planning, as in
Magdici and Althoff 2016; Pek and Althoff 2020).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Profile:
    """Settings of one speed profile."""

    name: str
    target: float                 # target speed (m/s); fraction of the path limit when ``relative``
    accel: float                  # acceleration limit (m/s^2)
    decel: float                  # braking limit (m/s^2, positive)
    jerk: float = 4.0             # m/s^3
    relative: bool = True
    stop_at: float = math.inf     # stop before this distance along the path (m)
    stop_decel: float = 2.5       # comfortable braking towards ``stop_at``
    full_brake: bool = False      # brake at ``decel`` right away instead of easing towards the target


@dataclass
class SpeedConfig:
    horizon: float = 4.0
    dt: float = 0.05                  # integration step (s)
    shares: tuple = (1.0, 0.8, 0.6, 0.4, 0.2)      # targets as shares of the path's speed limit
    crawl: tuple = (1.0, 2.0)         # slow absolute targets (m/s): creeping forward
    levels: tuple = ((1.0, 2.0, 2.0), (2.0, 3.5, 4.0), (3.0, 6.0, 10.0))   # (accel, decel, jerk)
    stop_decels: tuple = (2.0, 4.0, 6.0)
    commit: float = 0.2               # s of a profile that must stay clear before braking can start: one
                                      # planning period, so each plan's branch starts where the next plan
                                      # takes over (a longer commit lets every replan push braking later)
    failsafe_decel: float = 6.5       # braking of the fail-safe branch (m/s^2; the car can do 8)
    failsafe_jerk: float = 20.0
    comfort_decel: float = 3.0        # braking of the comfortable branch (a cost, not a constraint)
    comfort_jerk: float = 4.0
    emergency_decel: float = 8.0
    stop_margin: float = 1.0          # stop this far before a blocked place (m)


@dataclass
class Profiles:
    """Speed profiles on the fine time grid ``t`` (one row per profile)."""

    t: np.ndarray                 # (F + 1,)
    sigma: np.ndarray             # (P, F + 1) distance along the path
    v: np.ndarray                 # (P, F + 1)
    a: np.ndarray                 # (P, F + 1) acceleration applied from each time on
    specs: list[Profile]

    def __len__(self) -> int:
        return len(self.specs)

    def at_steps(self, every: int) -> tuple[np.ndarray, np.ndarray]:
        """Distances and speeds at every ``every``-th time (the planning grid)."""
        return self.sigma[:, ::every], self.v[:, ::every]


def integrate(v0: float, a0: float, path_sigma: np.ndarray, path_vmax: np.ndarray, specs: list[Profile],
              horizon: float, dt: float, sigma0: np.ndarray | float = 0.0, start_v=None, start_a=None,
              t_start: float = 0.0, path_vlane: np.ndarray | None = None) -> Profiles:
    """Roll out every profile from speed ``v0`` and acceleration ``a0``.

    Vectorised over the profiles. The speed limit along the path is read at the
    distance each profile has reached, and also looked ahead: a profile starts
    braking (at its own braking limit) early enough to respect the limit
    where it is going and to stop before ``stop_at``.
    """
    if path_vlane is None:
        path_vlane = path_vmax
    P = len(specs)
    F = int(round((horizon - t_start) / dt))
    t = t_start + np.arange(F + 1) * dt
    sig = np.zeros((P, F + 1))
    vel = np.zeros((P, F + 1))
    acc = np.zeros((P, F + 1))
    sig[:, 0] = sigma0
    vel[:, 0] = v0 if start_v is None else start_v
    a_prev = np.full(P, a0) if start_a is None else np.asarray(start_a, dtype=float).copy()
    acc_lim = np.array([p.accel for p in specs])
    dec_lim = np.array([p.decel for p in specs])
    jerk = np.array([p.jerk for p in specs])
    stop_at = np.array([p.stop_at for p in specs])
    stop_dec = np.array([max(p.stop_decel, 0.1) for p in specs])
    relative = np.array([p.relative for p in specs])
    full = np.array([p.full_brake for p in specs])
    tgt = np.array([p.target for p in specs])
    end = path_sigma[-1]
    # how far ahead the limit is looked at: a stopping distance at the profile's braking limit
    for f in range(F):
        s_now, v_now = sig[:, f], vel[:, f]
        look = np.minimum(end, s_now + v_now * v_now / (2.0 * dec_lim) + v_now * dt + 0.5)
        lim_here = np.interp(s_now, path_sigma, path_vmax)
        lim_ahead = np.interp(look, path_sigma, path_vmax)
        dist_ahead = np.maximum(look - s_now, 0.0)
        # speed from which the profile can still get down to the limit ahead at its braking limit
        cap = np.minimum(lim_here, np.sqrt(lim_ahead * lim_ahead + 2.0 * dec_lim * dist_ahead))
        lane_here = np.interp(s_now, path_sigma, path_vlane)
        target = np.where(relative, tgt * lane_here, tgt)
        target = np.minimum(target, cap)
        # first-order approach to the target speed within the limits
        want = np.clip((target - v_now) / 0.6, -dec_lim, acc_lim)
        want = np.where(full & (v_now > target), -dec_lim, want)
        # the speed limit ahead is a hard limit: brake as much as it takes (within the profile's limit)
        need = (lim_ahead * lim_ahead - v_now * v_now) / (2.0 * np.maximum(dist_ahead, 0.05))
        want = np.where(v_now > cap + 0.05, np.maximum(np.minimum(want, need), -dec_lim), want)
        if np.isfinite(stop_at).any():
            gap = np.maximum(stop_at - s_now - v_now * dt, 0.0)
            v_ok = np.sqrt(2.0 * stop_dec * gap)
            stop_need = -v_now * v_now / (2.0 * np.maximum(gap, 0.05))
            want = np.where(v_now > v_ok, np.maximum(np.minimum(want, stop_need), -dec_lim),
                            np.minimum(want, np.clip((v_ok - v_now) / 0.6, -dec_lim, acc_lim)))
            want = np.where(gap <= 0.0, -dec_lim, want)
        # come to a full stop instead of creeping towards zero
        stopping = (target <= 0.05) & (v_now < 0.5)
        want = np.where(stopping, np.maximum(-v_now / dt, -dec_lim), want)
        step = jerk * dt
        a = np.clip(want, a_prev - step, a_prev + step)
        a = np.where(stopping, want, a)
        a = np.clip(a, -dec_lim, acc_lim)
        v_next = np.maximum(v_now + a * dt, 0.0)
        a = np.where(v_next <= 0.0, -v_now / dt, a)            # no reversing
        sig[:, f + 1] = s_now + 0.5 * (v_now + v_next) * dt
        vel[:, f + 1] = v_next
        acc[:, f] = a
        a_prev = np.where(v_next <= 0.0, 0.0, a)
    acc[:, F] = acc[:, F - 1] if F > 0 else 0.0
    return Profiles(t, sig, vel, acc, specs)


def failsafe(pr: Profiles, commit: float, decel: float, jerk: float) -> Profiles:
    """Each profile until ``commit`` seconds, then braking at ``decel`` to a stop."""
    dt = pr.t[1] - pr.t[0]
    fc = int(round(commit / dt))
    F = len(pr.t) - 1
    sig = pr.sigma.copy()
    vel = pr.v.copy()
    acc = pr.a.copy()
    a = acc[:, fc - 1].copy() if fc > 0 else np.zeros(len(pr.specs))
    for f in range(fc, F):
        a = np.maximum(a - jerk * dt, -decel)
        v_now = vel[:, f]
        v_next = np.maximum(v_now + a * dt, 0.0)
        a_used = np.where(v_next <= 0.0, -v_now / dt, a)
        sig[:, f + 1] = sig[:, f] + 0.5 * (v_now + v_next) * dt
        vel[:, f + 1] = v_next
        acc[:, f] = a_used
    return Profiles(pr.t, sig, vel, acc, pr.specs)


def profile_family(cfg: SpeedConfig, v0: float, stops: list[float] = ()) -> list[Profile]:
    """The speed profiles tried on every path."""
    out = []
    for acc, dec, jerk in cfg.levels:
        for share in cfg.shares:
            out.append(Profile(f"{share:.0%} of speed limit", share, acc, dec, jerk))
        out.append(Profile("stop", 0.0, acc, dec, jerk, relative=False))
    out.append(Profile("keep speed", 1.0, 0.0, 2.0, 2.0))
    for c in cfg.crawl:
        out.append(Profile(f"crawl {c:.0f} m/s", c, 1.0, 3.0, 3.0, relative=False))
    for s in stops:
        for dec in cfg.stop_decels:
            out.append(Profile(f"stop in {s:.1f} m", 1.0, 2.0, max(dec, 1.0), 6.0, stop_at=s, stop_decel=dec))
    return out


def emergency_family(cfg: SpeedConfig) -> list[Profile]:
    """Hard braking now, and keeping speed or speeding up to get out of the way (fallback only)."""
    return [Profile("emergency stop", 0.0, 0.0, cfg.emergency_decel, 40.0, relative=False, full_brake=True),
            Profile("brake hard", 0.0, 0.0, 5.0, 20.0, relative=False, full_brake=True),
            Profile("keep speed", 1.0, 0.0, 0.5, 2.0),
            Profile("speed up", 1.0, 3.0, 2.0, 10.0)]


def stopping_distance(v: float, decel: float, delay: float = 0.0) -> float:
    return v * delay + v * v / (2.0 * max(decel, 1e-3))


__all__ = ["Profile", "SpeedConfig", "Profiles", "integrate", "failsafe", "profile_family", "emergency_family",
           "stopping_distance"]
