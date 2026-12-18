"""Station-time clearance table: how close the ego would come to the avoid-sets.

For one candidate path, the table holds, for every station along the path
and every 0.2 s interval of the horizon, the smallest gap between the ego's
body placed at that station and the reachable sets of that interval
(``hpr.reachability``). A speed profile is a distance for every time, so
it is checked by reading the table: in interval ``k`` the ego passes the
stations between where it is at ``t_k`` and at ``t_k+1``, and the
profile's clearance in that interval is the smallest gap over them. One
table serves every speed profile of the path, so checking hundreds of
profiles costs about as much as checking one.

Only the stations the ego can physically reach in each interval (between
hard braking and full acceleration) are computed, and only the sets near
them are measured. Station spacing is half a metre; the range of stations
read for an interval is rounded outwards, so the check errs on the safe side.

While the ego is at rest for a whole interval, no set counts (passive
safety: a car standing still where it may stand cannot cause a crash). Where
it may *not* stand (inside a junction, on the oncoming lane) is the
planner's business: profiles that come to rest there are rejected.

For a path that keeps to the ego's lane, traffic running alongside in the
other lanes is taken to keep to its own lane (``LaneKeeping``): where a set
lies wholly in another lane, the part of it that spills over the ego's lane
line (the room reachability leaves for drifting, a turned body and
measurement error) is trimmed at that line (or where its body already is,
if that is further over). Lanes are measured across the route at each
capsule's own place, so the rule holds in bends and while the ego turns.
Only sets of road users heading the same or the opposite way are trimmed
(not crossing traffic, not static objects), and sets that reach into the
ego's lane themselves (a lane change, a turn across it) count in full.
Traffic heading the other way has no lane to change into across the ego's
line, so while it heads along its lane (within 10 degrees) its lane sets are
trimmed even where a side-by-side chain of a wide set has its axis a little
inside the ego's lane (at most one chain radius); its turns, U-turns (whose
sets lie deeper in the ego's lane), swerves and its worst case off the lane
map count in full.
"""

from __future__ import annotations

import math

import numpy as np

from hpr.reachability.geometry import capsule_bounds, segment_distance

from .paths import CandidatePath, lane_offsets

BLOCKED = -1.0e3       # clearance of a station the ego must not enter
PARALLEL = math.sin(math.radians(30.0))


class LaneKeeping:
    """Trims other lanes' sets at the ego lane's lines, for paths that keep to that lane.

    ``ref`` is the route, ``lane`` the ego's lane (relative to the route lane). Per
    occupancy: ``over``, how far its body already reaches over the ego's lane line now
    (a wide vehicle in a narrow lane: never trimmed below that), its ``yaw``, whether
    it may be trimmed at all (``movable``: static objects keep their whole set) and
    whether its set is the worst case off the lane map (``off_map``).
    """

    def __init__(self, ref, lane: int, over: np.ndarray, yaw: np.ndarray, movable: np.ndarray,
                 off_map: np.ndarray | None = None, allowance: float = 0.1, oncoming_depth: float = 1.0,
                 oncoming_heading: float = math.radians(10.0), reach: float = 8.0):
        self.ref, self.lane = ref, lane
        self.over, self.yaw, self.movable = over, yaw, movable
        self.off_map = np.zeros(len(yaw), dtype=bool) if off_map is None else off_map
        self.allowance = allowance
        self.oncoming_depth = oncoming_depth      # widest side-by-side chain of a lane set (m)
        self.oncoming_heading = oncoming_heading  # heading off the lane that still counts as keeping to it
        self.reach = reach                        # m around the route stretch in which sets are looked at

    def trim(self, caps: np.ndarray, owners: np.ndarray, s_lo: float, s_hi: float) -> np.ndarray:
        """Radii (C,) of ``caps`` for a lane-keeping path whose stations lie between ``s_lo`` and
        ``s_hi`` along the route. Capsules outside that stretch keep their radius."""
        r = caps[:, 4].copy()
        ref = self.ref
        s_lo, s_hi = max(s_lo, 0.0), min(s_hi, float(ref.s[-1]))
        if not len(caps) or s_hi <= s_lo:
            return r
        i0, i1 = int(ref.index(s_lo)), int(ref.index(s_hi))
        xy = ref.xy[i0:i1 + 1]
        lo, hi = xy.min(axis=0) - self.reach, xy.max(axis=0) + self.reach
        ax, ay, bx, by = caps[:, 0], caps[:, 1], caps[:, 2], caps[:, 3]
        cand = (self.movable[owners] & (np.minimum(ax, bx) <= hi[0]) & (np.maximum(ax, bx) >= lo[0])
                & (np.minimum(ay, by) <= hi[1]) & (np.maximum(ay, by) >= lo[1]))
        if not cand.any():
            return r
        c, own = caps[cand], owners[cand]
        # each capsule is measured across the route at its own place (the station nearest its middle)
        mid = 0.5 * (c[:, 0:2] + c[:, 2:4])
        idx = ref.nearest_station(mid[:, 0], mid[:, 1], reach=self.reach + 4.0)
        inside = (idx >= 0) & (ref.s[idx] > s_lo) & (ref.s[idx] < s_hi)
        idx = np.maximum(idx, 0)
        head = ref.heading[idx]
        ch, sh = np.cos(head), np.sin(head)
        px, py = ref.xy[idx, 0], ref.xy[idx, 1]
        l_a = (c[:, 0] - px) * -sh + (c[:, 1] - py) * ch
        l_b = (c[:, 2] - px) * -sh + (c[:, 3] - py) * ch
        centre = lane_offsets(ref, idx, self.lane)
        half = ref.width[idx] / 2.0
        with np.errstate(invalid="ignore"):
            out = np.maximum(np.minimum(l_a, l_b) - (centre + half),          # > 0: the whole axis past a line
                             (centre - half) - np.maximum(l_a, l_b))
        seg = c[:, 2:4] - c[:, 0:2]
        length = np.hypot(seg[:, 0], seg[:, 1])
        along = np.abs(ch * seg[:, 1] - sh * seg[:, 0]) <= PARALLEL * length + 0.25
        rel = self.yaw[own] - head
        heading = np.abs(np.sin(rel)) <= PARALLEL                                   # same or opposite way
        # a wide lane set of oncoming traffic is split into side-by-side chains, and the one nearest the
        # ego may have its axis a little inside the ego's lane although the vehicle keeps to its own lane
        # (heading along it, give or take sensor noise; one that swerves or follows no lane counts in full)
        oncoming = (np.cos(rel) < -math.cos(self.oncoming_heading)) & ~self.off_map[own]
        with np.errstate(invalid="ignore"):
            beyond = (out > 0.0) | (oncoming & (out > -self.oncoming_depth))
        trim = inside & along & heading & beyond & np.isfinite(out)
        cut = out + np.maximum(self.allowance, self.over[own])
        rc = r[cand]
        rc[trim] = np.minimum(rc[trim], cut[trim])
        r[cand] = rc
        return r


class ClearanceTable:
    """Clearance of the ego body at every station of ``path`` to the sets of every interval.

    Parameters
    ----------
    path:      the candidate path
    result:    ``ReachabilityResult`` of this planning step
    band:      (K, 2) distances along the path the ego can reach in each interval
    stacks:    per interval ``(capsules, owners, bounds)`` to use instead of ``result.stacked(k)``
               (for a path that stays in the ego's lane: trimmed by ``LaneKeeping``)
    """

    def __init__(self, path: CandidatePath, result, band: np.ndarray, reach: float = 6.0,
                 stacks: list | None = None):
        self.path = path
        K = result.steps
        n = len(path.sigma)
        self.clear = np.full((K, n), math.inf)
        self.rest = np.where(path.blocked, BLOCKED, math.inf)      # (n,) what counts while at rest
        self.owner = np.full((K, n), -1, dtype=int)
        h, r = result.ego_body
        c, s = np.cos(path.yaw), np.sin(path.yaw)
        a = path.xy - h * np.column_stack([c, s])
        b = path.xy + h * np.column_stack([c, s])
        lo_i = np.searchsorted(path.sigma, band[:, 0], side="right") - 1
        hi_i = np.searchsorted(path.sigma, band[:, 1], side="left") + 1
        self.pairs = 0
        for k in range(K):
            i0, i1 = max(0, int(lo_i[k])), min(n, int(hi_i[k]))
            if i1 <= i0:
                continue
            caps, owners, bounds = stacks[k] if stacks is not None else result.stacked(k)
            if not len(caps):
                continue
            seg_a, seg_b = a[i0:i1], b[i0:i1]
            x_lo = min(seg_a[:, 0].min(), seg_b[:, 0].min()) - r - reach
            x_hi = max(seg_a[:, 0].max(), seg_b[:, 0].max()) + r + reach
            y_lo = min(seg_a[:, 1].min(), seg_b[:, 1].min()) - r - reach
            y_hi = max(seg_a[:, 1].max(), seg_b[:, 1].max()) + r + reach
            near = (bounds[:, 0] <= x_hi) & (bounds[:, 2] >= x_lo) & (bounds[:, 1] <= y_hi) & (bounds[:, 3] >= y_lo)
            if not near.any():
                continue
            cc, oo = caps[near], owners[near]
            rad = cc[None, :, 4]
            gap = segment_distance(seg_a[:, None, :], seg_b[:, None, :], cc[None, :, 0:2], cc[None, :, 2:4]) \
                - r - rad
            self.pairs += gap.size
            j = np.argmin(gap, axis=1)
            rows = np.arange(i1 - i0)
            self.clear[k, i0:i1] = gap[rows, j]
            self.owner[k, i0:i1] = oo[j]
        if path.blocked.any():
            self.clear[:, path.blocked] = BLOCKED

    def evaluate(self, sigma: np.ndarray, v: np.ndarray, rest_speed: float = 0.05
                 ) -> tuple[np.ndarray, np.ndarray]:
        """Clearance (P, K) of profiles given by distances ``sigma`` and speeds ``v`` at the
        planning times (P, K + 1), and the owner index closest in each interval.

        While the ego is at rest for a whole interval, no set counts (see the module notes)."""
        st = self.path.sigma
        n = len(st)
        lo = np.searchsorted(st, sigma[:, :-1], side="right") - 1          # (P, K)
        hi = np.searchsorted(st, sigma[:, 1:], side="left")                 # inclusive upper index
        lo = np.clip(lo, 0, n - 1)
        hi = np.clip(hi, 0, n - 1)
        rest = (v[:, :-1] <= rest_speed) & (v[:, 1:] <= rest_speed)
        idx = np.arange(n)
        mask = (idx[None, None, :] >= lo[:, :, None]) & (idx[None, None, :] <= hi[:, :, None])   # (P, K, n)
        src = np.where(rest[:, :, None], self.rest[None, None, :], self.clear[None, :, :])
        vals = np.where(mask, src, math.inf)
        j = np.argmin(vals, axis=2)
        out = np.take_along_axis(vals, j[:, :, None], axis=2)[:, :, 0]
        who = self.owner[np.arange(self.owner.shape[0])[None, :], j]
        return out, who


def reach_band(v0: float, times: np.ndarray, max_accel: float, max_decel: float, v_max: float,
               pad: float = 1.0) -> np.ndarray:
    """(K, 2): distances the ego can be at during each interval, from hard braking to full acceleration."""
    t = np.asarray(times, dtype=float)
    t_stop = v0 / max_decel
    tb = np.minimum(t, t_stop)
    low = v0 * tb - 0.5 * max_decel * tb * tb
    t_cap = max(0.0, (v_max - v0) / max_accel)
    ta = np.minimum(t, t_cap)
    high = v0 * ta + 0.5 * max_accel * ta * ta + max(v0, v_max if t_cap > 0 else v0) * (t - ta)
    return np.column_stack([np.maximum(low[:-1] - pad, 0.0), high[1:] + pad])


__all__ = ["ClearanceTable", "LaneKeeping", "reach_band", "BLOCKED"]
