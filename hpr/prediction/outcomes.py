"""Checking predictions against what the vehicle really did, without any ground truth.

Every prediction is kept until the horizon has passed. Then it is decided
which of the predicted destinations the vehicle actually took, using only
what the ego itself observed:

1. **Geometry over the horizon.** The observed track is compared with each
   predicted destination's path (mean sideways distance). Destinations whose
   paths fit as well as the best one (within ``tie_gap``) are the candidates.
2. **Where the vehicle came out.** Paths often coincide for a while (on the
   approach to a junction every route looks the same), so when several fit
   equally, the prediction waits until the vehicle leaves its lane: the
   lane it comes out on names the destination it took.
3. If nothing fits (``unexplained_gap``), the vehicle did something no
   destination explains; that counts against the destination set and its
   errors go to the pooled group only.

The resulting ``Outcome`` holds the observed error at every horizon step for
the destination taken. ``Predictor`` feeds it to the shared memory, which
is how margins are learned from passing traffic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hpr.env.lane_map import Destination

from .routes import PathSampler


@dataclass
class PendingMode:
    dest: Destination
    prob: float
    in_set: bool
    xy: np.ndarray            # (K+1, 2) predicted positions
    s: np.ndarray             # (K+1,) arc length on the path
    margin: np.ndarray        # (K+1,) margin used
    path: PathSampler
    along: np.ndarray | None = None     # (K+1, 2) along-path interval (speed-failure response)
    v: np.ndarray | None = None         # (K+1,) predicted speed
    extra_margins: dict = field(default_factory=dict)    # policy name -> (K+1,) margins
    group: str = ""                     # memory group the margin came from


@dataclass
class PendingPrediction:
    t0: float
    v0: float
    scale: float
    anchor: str | None
    modes: list[PendingMode]
    fit: np.ndarray | None = None       # mean sideways distance of the track to each mode's path
    failure: str | None = None          # failure type active when the prediction was made


@dataclass
class Outcome:
    """One checked prediction."""

    vehicle: str
    t0: float
    v0: float
    scale: float
    realized: PendingMode | None        # None: unexplained
    tie: list[PendingMode]              # modes that fit as well as the realized one
    errors: np.ndarray                  # (K,) observed error of the realized mode, NaN if unseen
    covered: np.ndarray                 # (K,) error <= margin
    in_set: bool                        # the destination taken was in the destination set
    how: str                            # "geometry", "exit lane", "most likely", "unexplained"
    pending: PendingPrediction
    observed: np.ndarray | None = None  # (K, 2) observed positions on the horizon grid


def observed_at(track_t: np.ndarray, track_xy: np.ndarray, times: np.ndarray,
                max_gap: float = 0.45) -> np.ndarray:
    """Observed positions at ``times`` (linear interpolation), NaN where the track has a gap."""
    out = np.full((len(times), 2), np.nan)
    if len(track_t) == 0:
        return out
    idx = np.searchsorted(track_t, times)
    for j, (t, i) in enumerate(zip(times, idx)):
        if i < len(track_t) and abs(track_t[i] - t) < 1e-6:
            out[j] = track_xy[i]
            continue
        if i == 0 or i >= len(track_t):
            continue
        t0, t1 = track_t[i - 1], track_t[i]
        if t1 - t0 > max_gap:
            continue
        w = (t - t0) / (t1 - t0)
        out[j] = (1 - w) * track_xy[i - 1] + w * track_xy[i]
    return out


def path_fit(p: PendingPrediction, obs: np.ndarray) -> np.ndarray:
    """Mean sideways distance of the observed points to each mode's path."""
    ok = ~np.isnan(obs[:, 0])
    pts = obs[ok]
    fit = np.full(len(p.modes), np.inf)
    if len(pts) == 0:
        return fit
    for i, m in enumerate(p.modes):
        lo = float(m.s[0]) - 5.0
        hi = float(m.s[-1]) + 25.0
        _, e = m.path.path.project_window_many(pts[:, 0], pts[:, 1], lo, hi)
        fit[i] = float(np.mean(np.abs(e)))
    return fit


def resolve(vehicle: str, p: PendingPrediction, obs: np.ndarray, exit_lane: str | None,
            final: bool, latest: dict | None = None, tie_gap: float = 0.5,
            unexplained_gap: float = 2.0) -> Outcome | None:
    """Decide which destination the vehicle took. ``obs`` are the observed positions on
    the horizon grid after ``t0`` (``K`` rows). Returns None while undecided.

    ``exit_lane`` is the lane the vehicle came out on after leaving the lane it
    was on at ``t0`` (None while it is still there); ``final`` means no more
    evidence will come (the track ended or waited too long). Then a tie is
    settled by the destination probabilities the filter had last (``latest``),
    which have seen more of the vehicle than those at ``t0``.
    """
    if p.fit is None:
        p.fit = path_fit(p, obs)
    fit = p.fit
    best = float(np.min(fit)) if len(fit) else np.inf
    if not np.isfinite(best) or best > unexplained_gap:
        if not np.isfinite(best) and not final:
            return None
        realized, tie, how = None, [], "unexplained"
    else:
        tie = [m for m, f in zip(p.modes, fit) if f <= best + tie_gap]
        ids = {m.dest.id for m in tie}
        if len(ids) == 1:
            realized, how = tie[0], "geometry"
        elif exit_lane is not None and any(m.dest.lane_ids[-1] == exit_lane for m in tie):
            realized, how = next(m for m in tie if m.dest.lane_ids[-1] == exit_lane), "exit lane"
        elif exit_lane is not None or final:
            latest = latest or {}
            realized, how = max(tie, key=lambda m: (latest.get(m.dest.id, -1.0), m.prob)), "most likely"
        else:
            return None
    K = len(obs)
    if realized is not None:
        err = np.linalg.norm(realized.xy[1:K + 1] - obs, axis=1)
        covered = err <= realized.margin[1:K + 1]
        in_set = any(m.in_set for m in tie)
    else:
        # nothing fits: score the closest mode, so the pooled group still sees the miss
        if p.modes and np.isfinite(best):
            closest = p.modes[int(np.argmin(fit))]
            err = np.linalg.norm(closest.xy[1:K + 1] - obs, axis=1)
            covered = err <= closest.margin[1:K + 1]
        else:
            err = np.full(K, np.nan)
            covered = np.zeros(K, dtype=bool)
        in_set = False
    covered = np.where(np.isnan(err), False, covered)
    return Outcome(vehicle, p.t0, p.v0, p.scale, realized, tie, err, covered, in_set, how, p, obs)


__all__ = ["PendingMode", "PendingPrediction", "Outcome", "observed_at", "path_fit", "resolve"]
