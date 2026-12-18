"""Building the sets of places an obstacle may occupy over the horizon.

All sets are built on the planning time grid ``t_0 = 0, t_1, ..., t_K``
(0.2 s steps, 4 s ahead) and are *interval* sets: set ``k`` holds every
place the obstacle's body may touch at any time between ``t_k`` and
``t_{k+1}``, so nothing slips through between two grid times. Each set is
a union of capsules (see ``geometry.py``).

Four builders, from the cheapest and widest to the tightest:

* ``static_set``: a fixed box, the same for every interval.
* ``LaneReach``: worst case along the lanes. The obstacle stays on the
  lanes it can reach in its direction of travel (every successor at a
  junction, neighbouring lanes too when lane changes are allowed), between
  hard braking to a stop (no reversing) and full acceleration up to a speed
  cap. Limits depend on the vehicle type.
* ``kinematic_fan``: worst case off the lane map. A fan of constant-curvature
  arcs bounded by the lateral acceleration, again between hard braking and
  full acceleration. Used when an obstacle is not on any lane in its
  direction, after unexplained motion, and for the first moments of every
  high-risk vehicle.
* ``prediction_sets``: one set per destination in the destination set:
  the vehicle body swept along that destination's trajectory, grown by the
  destination's learned margin (or, after a speed failure, along the whole
  stretch of path between hard braking and full acceleration).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from hpr.env.geometry import wrap_angle
from hpr.env.lane_map import LaneMap

from .geometry import (EMPTY, Polyline, PolylineSet, body_cover, box_capsule, capsules, seam_reach, split_count,
                       swept_capsules)


# --------------------------------------------------------------- limits
@dataclass(frozen=True)
class MotionLimits:
    """Physical worst case for one kind of vehicle (m/s^2, m/s)."""

    max_accel: float = 3.0        # strongest acceleration
    max_decel: float = 8.0        # hardest braking (positive)
    lat_accel: float = 5.0        # strongest sideways acceleration in a turn or swerve
    lateral_accel: float = 3.0    # sideways acceleration when moving across lanes
    lateral_speed: float = 2.5    # fastest sideways speed when moving across lanes
    speed_factor: float = 1.4     # worst-case top speed as a share of the lane's limit
    min_radius: float = 5.0       # tightest turning radius (m)


# Worst cases are a little beyond what the simulated traffic does (cars there accelerate at
# 2 m/s^2 and brake at up to 8 m/s^2), because real drivers vary.
DEFAULT_LIMITS = {
    "car": MotionLimits(),
    "two_wheeler": MotionLimits(max_accel=3.5, max_decel=7.0, lat_accel=5.0, lateral_speed=3.0,
                                speed_factor=1.5, min_radius=3.0),
    "auto_rickshaw": MotionLimits(max_accel=2.0, max_decel=6.0, lat_accel=4.0, speed_factor=1.3,
                                  min_radius=4.0),
    "bus": MotionLimits(max_accel=1.5, max_decel=6.0, lat_accel=3.0, lateral_speed=1.5, speed_factor=1.3,
                        min_radius=10.0),
    "truck": MotionLimits(max_accel=1.2, max_decel=6.0, lat_accel=3.0, lateral_speed=1.5, speed_factor=1.3,
                          min_radius=10.0),
}


def limits_for(vtype: str, table: dict | None = None) -> MotionLimits:
    table = table or DEFAULT_LIMITS
    return table.get(vtype, table.get("car", MotionLimits()))


def along_bounds(v: float, times: np.ndarray, lim: MotionLimits, v_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Distance travelled by ``times`` (arrays): hardest braking to a stop, and full
    acceleration up to ``v_max`` (or keeping the current speed if already faster)."""
    t = np.asarray(times, dtype=float)
    b = lim.max_decel
    t_stop = v / b if b > 0 else math.inf
    lo = np.where(t < t_stop, v * t - 0.5 * b * t * t, 0.5 * v * v / max(b, 1e-9))
    a = lim.max_accel
    if v >= v_max or a <= 0:
        hi = v * t
    else:
        t_top = (v_max - v) / a
        hi = np.where(t < t_top, v * t + 0.5 * a * t * t, v * t_top + 0.5 * a * t_top ** 2 + v_max * (t - t_top))
    return lo, hi


def windowed_bounds(v: float, accel: float, times: np.ndarray, lim: MotionLimits, v_max: float, window: float,
                    after: str = "hold", spread: tuple = (1.0, 0.5), v_road: float | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Along-lane bounds that are the worst case only for the first ``window`` seconds.

    ``after = "hold"``: any change of speed must start within the window, then the
    speed is held. ``after = "nominal"``: after the window the vehicle keeps doing
    what it does now (its current acceleration fading over 1 s, never reversing),
    within ``spread = (a, b)`` metres (``a + b * t``) of that. ``after =
    "sustained"``: as nominal, but a vehicle that is speeding up may keep its
    acceleration until it reaches ``v_road`` (the lane's speed limit), as traffic
    pulling away from a stop or a junction does.
    Screening re-checks every vehicle every step, so a change that starts later
    makes the vehicle high-risk before it can matter.
    """
    t = np.asarray(times, dtype=float)
    lo_w, hi_w = along_bounds(v, t, lim, v_max)
    if window is None or window >= t[-1]:
        return lo_w, hi_w
    late = t > window
    tw = np.array([window])
    lo_T, hi_T = (float(x[0]) for x in along_bounds(v, tw, lim, v_max))
    v_lo = max(0.0, v - lim.max_decel * window)
    v_hi = min(max(v, v_max), v + lim.max_accel * window)
    if after == "hold":
        lo = np.where(late, lo_T + v_lo * (t - window), lo_w)
        hi = np.where(late, hi_T + v_hi * (t - window), hi_w)
        return lo, hi
    # nominal: current acceleration fading over 1 s, speed kept within 0 and v_max
    dt = 0.05
    grid = np.arange(0.0, t[-1] + 1e-9, dt)
    acc = accel * np.exp(-grid / 1.0)
    vel = np.clip(v + np.concatenate([[0.0], np.cumsum(acc[:-1] * dt)]), 0.0, max(v, v_max))
    pos = np.concatenate([[0.0], np.cumsum(0.5 * (vel[1:] + vel[:-1]) * dt)])
    nom = np.interp(t, grid, pos)
    nom_hi = nom
    if after == "sustained" and accel > 0.0:
        # a vehicle speeding up may keep doing so until it reaches the road's speed
        cap = max(v, v_road if v_road is not None else v_max)
        vel_hi = np.minimum(v + accel * grid, cap)
        pos_hi = np.concatenate([[0.0], np.cumsum(0.5 * (vel_hi[1:] + vel_hi[:-1]) * dt)])
        nom_hi = np.maximum(nom, np.interp(t, grid, pos_hi))
    a, b = spread
    lo = np.where(late, nom - (a + b * t), lo_w)
    hi = np.where(late, nom_hi + a + b * t, hi_w)
    # the set never shrinks behind what the window already allowed at its end
    lo = np.where(late, np.maximum(np.minimum(lo, lo_T), 0.0), lo)
    hi = np.where(late, np.maximum(hi, hi_T), hi)
    # and never goes beyond what is physically possible
    return np.maximum(lo, lo_w), np.minimum(hi, hi_w)


def lateral_reach(times: np.ndarray, lim: MotionLimits, v_lat0: float = 0.0) -> np.ndarray:
    """How far sideways the centre can move by ``times`` when moving across lanes."""
    t = np.asarray(times, dtype=float)
    a, vmax = lim.lateral_accel, max(lim.lateral_speed, abs(v_lat0))
    v0 = abs(v_lat0)
    t_top = (vmax - v0) / a if a > 0 else 0.0
    return np.where(t < t_top, v0 * t + 0.5 * a * t * t, v0 * t_top + 0.5 * a * t_top ** 2 + vmax * (t - t_top))


def turn_reach(travel: np.ndarray, heading: float, radius: float) -> np.ndarray:
    """How far sideways a vehicle can get while covering ``travel`` metres, starting at
    ``heading`` (rad) to its lane and turning no tighter than ``radius``: a slow
    vehicle cannot slide sideways, it has to drive there."""
    s = np.asarray(travel, dtype=float)
    psi0 = min(abs(heading), math.pi / 2)
    s_cap = radius * (math.pi / 2 - psi0)        # beyond this it already points straight across
    s1 = np.minimum(s, s_cap)
    return radius * (math.cos(psi0) - np.cos(psi0 + s1 / radius)) + np.maximum(s - s_cap, 0.0)


def noise_pad(times: np.ndarray, v: float, max_decel: float, position_noise: float,
              speed_noise: float) -> tuple[np.ndarray, np.ndarray]:
    """Along-path allowance for measurement error, behind and ahead, at each time: the
    position error plus what an error in the measured speed does to the slowest
    (braking to a stop: no more once stopped) and fastest positions."""
    t = np.asarray(times, dtype=float)
    t_stop = v / max_decel if max_decel > 0 else math.inf
    behind = position_noise + speed_noise * np.minimum(t, t_stop)
    ahead = position_noise + speed_noise * t
    return behind, ahead


# --------------------------------------------------------------- static
def static_set(x: float, y: float, yaw: float, length: float, width: float, cover: float = 1.1,
               grow: float = 0.0) -> np.ndarray:
    """A fixed box: one capsule, used for every interval."""
    return box_capsule(x, y, yaw, length, width, cover, grow)


# ----------------------------------------------------------- along lanes
@dataclass
class LaneNode:
    lane_id: str
    s0_min: float           # distance along the obstacle's way at which this lane starts (nearest route)
    s0_max: float           # ... and by the longest route found
    lat_need: float         # sideways distance the centre must cover to be in this lane (m)


@dataclass
class LaneReachCache:
    lines: dict = field(default_factory=dict)       # lane id -> Polyline
    index: dict = field(default_factory=dict)       # lane id -> its index in ``joined``
    joined: PolylineSet = field(default_factory=PolylineSet)


class LaneReach:
    """Worst-case sets along the lane graph.

    One instance per map; the simplified centreline of every lane is built on
    first use and reused on every later call.
    """

    def __init__(self, lane_map: LaneMap, tol: float = 0.15, max_lanes: int = 250,
                 lane_slack: float = 0.3, max_radius: float | None = 1.0, speed_noise: float = 0.3):
        self.map = lane_map
        self.tol = tol
        self.max_lanes = max_lanes
        self.lane_slack = lane_slack        # the centre may stray this far past "body inside the lane"
        self.max_radius = max_radius        # wider chains are split side by side (tighter ends)
        self.speed_noise = speed_noise      # m/s of error in a measured speed
        self.cache = LaneReachCache()

    def line(self, lane_id: str) -> Polyline:
        pl = self.cache.lines.get(lane_id)
        if pl is None:
            c = self.map.lanes[lane_id].centerline
            pl = self.cache.lines[lane_id] = Polyline(c.points, c.s, self.tol)
            self.cache.index[lane_id] = self.cache.joined.add(pl)
        return pl

    def line_index(self, lane_id: str) -> int:
        """Index of the lane's centreline among all the lines built so far (``cache.joined``)."""
        idx = self.cache.index.get(lane_id)
        if idx is None:
            self.line(lane_id)
            idx = self.cache.index[lane_id]
        return idx

    def band(self, lane_id: str, width: float) -> float:
        """Half-width of the strip the centre of a vehicle of this width keeps to inside a lane."""
        lane = self.map.lanes[lane_id]
        return max(0.0, lane.width / 2.0 - width / 2.0) + self.lane_slack

    # ----------------------------------------------------------- lane graph
    def tree(self, lane_id: str, s: float, d: float, x: float, y: float, reach: float, width: float,
             lane_changes: bool) -> list[LaneNode]:
        """Lanes reachable within ``reach`` metres of travel, nearest first."""
        lanes = self.map.lanes
        nodes: dict[str, LaneNode] = {}
        heap: list[tuple[float, float, int, str]] = []
        count = 0

        def push(lid: str, s0: float, need: float) -> None:
            nonlocal count
            n = nodes.get(lid)
            if n is not None:
                n.s0_max = max(n.s0_max, s0)
                if s0 < n.s0_min - 1e-6 or need < n.lat_need - 1e-6:
                    n.s0_min, n.lat_need = min(n.s0_min, s0), min(n.lat_need, need)
                    count += 1
                    heapq.heappush(heap, (n.s0_min, n.lat_need, count, lid))
                return
            nodes[lid] = LaneNode(lid, s0, s0, need)
            count += 1
            heapq.heappush(heap, (s0, need, count, lid))

        push(lane_id, -s, 0.0)
        if lane_changes:
            # neighbours of the starting lane, at the vehicle's position along them
            for attr in ("left_id", "right_id"):
                other = lanes[lane_id]
                while getattr(other, attr):
                    other = lanes[getattr(other, attr)]
                    sn, dn = other.centerline.project(x, y)
                    push(other.id, -sn, max(0.0, abs(dn) - self.band(other.id, width)))
        expanded: set[tuple[str, float, float]] = set()
        while heap and len(expanded) < self.max_lanes:
            s0, need, _, lid = heapq.heappop(heap)
            n = nodes[lid]
            if s0 > n.s0_min + 1e-6 or need > n.lat_need + 1e-6:
                continue                                   # stale entry
            key = (lid, round(s0, 2), round(need, 2))
            if key in expanded:
                continue
            expanded.add(key)
            lane = lanes[lid]
            end = s0 + lane.length
            if end < reach:
                for succ in lane.successors:
                    if succ in lanes:
                        push(succ, end, need)
            if lane_changes and lid != lane_id:
                for attr in ("left_id", "right_id"):
                    nb = getattr(lane, attr)
                    if nb and nb in lanes:
                        start = lane.centerline.start
                        sn, _ = lanes[nb].centerline.project(*start)
                        push(nb, s0 - sn, need + 0.5 * (lane.width + lanes[nb].width))
        return list(nodes.values())

    # ----------------------------------------------------------- the sets
    def sets(self, x: float, y: float, yaw: float, v: float, length: float, width: float,
             lim: MotionLimits, times: np.ndarray, lane_changes: bool = False, lane_id: str | None = None,
             grow: float = 0.0, heading_slack: float = 0.1, speed_cap: float | None = None,
             upto: int | None = None, window: float | None = None, after: str = "hold",
             accel: float = 0.0, drift: float | None = 0.4) -> list[np.ndarray] | None:
        """Interval sets (``len(times) - 1`` arrays of capsules), or ``None`` if the vehicle is
        not on any lane in its direction.

        Without ``lane_changes`` the centre stays in a strip of its own lane
        (wide enough for the body to touch the lane lines, and wider if it is
        already off centre); with them, neighbouring lanes join the set once
        the centre could have moved across into them. A vehicle already moving
        sideways faster than ``drift`` m/s, or already over its lane line, is
        treated as changing lanes whatever ``lane_changes`` says.
        """
        lm = self.map
        if lane_id is None or lane_id not in lm.lanes:
            hit = lm.nearest_lane(x, y, yaw, max_heading_diff=math.radians(60.0))
            if hit is None:
                return None
            lane, s, d = hit
            if abs(d) > lane.width / 2.0 + 1.5:
                return None
        else:
            lane = lm.lanes[lane_id]
            s, d = lane.centerline.project(x, y)
        n_int = len(times) - 1
        upto = n_int if upto is None else min(upto, n_int)
        dyaw = wrap_angle(yaw - lane.centerline.heading_at(s))
        if not lane_changes and drift is not None:
            lane_changes = abs(v * math.sin(dyaw)) > drift or abs(d) > self.band(lane.id, width) + 0.2
        v_max = max(v, lim.speed_factor * lane.speed_limit if speed_cap is None else speed_cap)
        lo, hi = windowed_bounds(v, accel, times, lim, v_max, window, after, v_road=lane.speed_limit)
        h_body = length / 2.0
        reach = float(hi[upto]) + h_body + 1.0
        nodes = self.tree(lane.id, s, d, x, y, reach, width, lane_changes)
        tilt = h_body * math.sin(min(abs(dyaw) + heading_slack, math.pi / 2))
        base_r = width / 2.0 + tilt + grow
        # interval k: from the slowest start to the fastest end, with room for measurement error
        # (``grow`` for the position, as across the lane; the body turned by the heading error
        # reaches a little further along the lane too)
        behind, ahead = noise_pad(times, v, lim.max_decel, grow, self.speed_noise)
        turned = 0.5 * width * math.sin(min(abs(dyaw) + heading_slack, math.pi / 2))
        a = lo[:upto] - h_body - turned - behind[:upto]
        b = hi[1:upto + 1] + h_body + turned + ahead[1:upto + 1]
        # sideways: at most what a lane change allows, and no more than turning as tightly as the
        # vehicle can (relative to a lane that may itself curve that tightly) over the distance it
        # can cover; the centre starts at offset d and moves at most `side[k]` by the end of interval k
        lat_all = np.minimum(lateral_reach(times, lim, v * math.sin(dyaw)),
                             turn_reach(hi + ahead, abs(dyaw) + heading_slack, lim.min_radius / 2.0))
        lat = lat_all if lane_changes else None
        side = lat_all[1:upto + 1]
        # one stretch of lane per (node, interval), all built in one call
        rows_k, rows_line, rows_a, rows_b, rows_r, rows_c = [], [], [], [], [], []
        for n in nodes:
            ks = np.arange(upto)
            if lat is not None:
                ks = ks[n.lat_need <= lat[1:upto + 1] + 1e-9]
            ks = ks[(b[ks] - n.s0_min >= 0.0) & (a[ks] - n.s0_max <= self.map.lanes[n.lane_id].length)]
            if not len(ks):
                continue
            band = max(self.band(n.lane_id, width), abs(d))
            if n.lat_need <= 0.0:
                # its own lane and the lanes it leads to: from where it is now, within the lane
                lo_side = np.maximum(-band, np.minimum(d - side[ks], band))
                hi_side = np.minimum(band, np.maximum(d + side[ks], -band))
                centre, half = 0.5 * (lo_side + hi_side), 0.5 * (hi_side - lo_side)
            else:
                centre, half = np.zeros(len(ks)), np.full(len(ks), band)
            rows_k.append(ks)
            rows_line.append(np.full(len(ks), self.line_index(n.lane_id)))
            rows_a.append(a[ks] - n.s0_max)
            rows_b.append(b[ks] - n.s0_min)
            rows_r.append(half + base_r)
            rows_c.append(centre)
        if not rows_k:
            return [EMPTY] * n_int
        ks = np.concatenate(rows_k)
        caps, cnt = self.cache.joined.chains_flat(np.concatenate(rows_line), np.concatenate(rows_a),
                                                  np.concatenate(rows_b), np.concatenate(rows_r),
                                                  offset=np.concatenate(rows_c), max_r=self.max_radius)
        # gather by interval, keeping the order of the lanes within each
        owner = np.repeat(ks, cnt)
        order = np.argsort(owner, kind="stable")
        caps = caps[order]
        ends = np.cumsum(np.bincount(owner, minlength=n_int)).tolist()
        return [caps[s0:s1] if s1 > s0 else EMPTY for s0, s1 in zip([0] + ends[:-1], ends)]


# ------------------------------------------------------------ free space
def kinematic_fan(x: float, y: float, yaw: float, v: float, length: float, width: float,
                  lim: MotionLimits, times: np.ndarray, n_arcs: int = 9, chunk: float = 6.0,
                  grow: float = 0.0, upto: int | None = None, v_max: float = 25.0) -> list[np.ndarray]:
    """Worst case ignoring lanes: constant-curvature arcs from straight ahead to the
    tightest turn the lateral acceleration allows, each between hard braking
    and full acceleration. Capsules along each arc are grown by half the gap
    to the next arc, so the whole fan is covered."""
    n_int = len(times) - 1
    upto = n_int if upto is None else min(upto, n_int)
    lo, hi = along_bounds(v, times, lim, max(v, v_max))
    v_ref = max(v, 2.0)
    k_max = min(1.0 / lim.min_radius, lim.lat_accel / (v_ref * v_ref))
    kappas = np.linspace(-k_max, k_max, max(n_arcs, 3))
    dk = kappas[1] - kappas[0]
    h, r_body = body_cover(length, width)
    c, s_ = math.cos(yaw), math.sin(yaw)
    out = []
    for k in range(n_int):
        if k >= upto:
            out.append(EMPTY)
            continue
        a, b = float(lo[k]) - h, float(hi[k + 1]) + h
        a = max(a, -h)
        n_pts = max(2, int(math.ceil((b - a) / chunk)) + 1)
        sv = np.linspace(a, b, n_pts)                                          # (p,)
        # local arc points for every curvature: x = sin(ks)/k, y = (1 - cos(ks))/k
        ks = kappas[:, None] * sv[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            lx = np.where(np.abs(kappas[:, None]) > 1e-9, np.sin(ks) / kappas[:, None], sv[None, :])
            ly = np.where(np.abs(kappas[:, None]) > 1e-9, (1.0 - np.cos(ks)) / kappas[:, None], 0.0)
        gx = x + c * lx - s_ * ly
        gy = y + s_ * lx + c * ly
        pts = np.stack([gx, gy], axis=2)                                        # (arcs, p, 2)
        seg_len = np.abs(np.diff(sv))[0]
        sag = 0.125 * k_max * seg_len * seg_len                                 # chord error on the arc
        gap = 0.5 * 0.5 * dk * np.maximum(np.abs(sv[:-1]), np.abs(sv[1:])) ** 2  # half the gap between arcs
        r = r_body + grow + sag + gap                                           # (p-1,)
        a_pts = pts[:, :-1].reshape(-1, 2)
        b_pts = pts[:, 1:].reshape(-1, 2)
        out.append(capsules(a_pts, b_pts, np.tile(r, len(kappas))))
    return out


# ------------------------------------------------------------ predictions
def mode_sets(xy: np.ndarray, yaw: np.ndarray, margin: np.ndarray, length: float, width: float,
              heading_slack: float = 0.1, grow: float = 0.0, start: int = 0) -> list[np.ndarray]:
    """The body swept along one predicted trajectory, grown by its margin (one capsule per interval)."""
    n_int = len(xy) - 1
    h, r_body = body_cover(length, width)
    r = r_body + h * math.sin(heading_slack) + grow + np.maximum(margin[:-1], margin[1:])
    caps = swept_capsules(xy[:-1], yaw[:-1], xy[1:], yaw[1:], h, r)
    return [caps[k:k + 1] if k >= start else EMPTY for k in range(n_int)]


def strip_extra(margin: float, centre: np.ndarray | float, e: np.ndarray | float, half: float,
                samples: int = 9, seam: np.ndarray | float | None = None) -> np.ndarray:
    """How much longer than the predicted stretch a strip set must be, so that it holds
    every point of the disc of radius ``margin`` around a point at sideways offset ``e``
    that also lies in the strip ``centre +- half``: the largest along-path reach of the
    cut disc beyond the reach of a capsule of radius ``half``, over the strip's width.

    Where ``seam`` is given (not NaN) the strip is covered by side-by-side chains whose
    ends reach only ``seam`` past the stretch everywhere across it (see
    ``geometry.seam_reach``): the largest reach of the cut disc, less that."""
    half_a = np.asarray(half, dtype=float)
    half = half_a[..., None]
    y = np.asarray(centre)[..., None] + half * np.linspace(-1.0, 1.0, samples)
    disc = np.sqrt(np.maximum(np.asarray(margin)[..., None] ** 2 - (y - np.asarray(e)[..., None]) ** 2, 0.0))
    cap = np.sqrt(np.maximum(half * half - (y - np.asarray(centre)[..., None]) ** 2, 0.0))
    out = np.max(disc - cap, axis=-1).clip(min=0.0)
    if seam is None:
        return out
    seam = np.asarray(seam, dtype=float)
    # the disc's reach is largest where the strip comes nearest its centre
    gap = np.maximum(np.abs(np.asarray(e, dtype=float) - np.asarray(centre, dtype=float)) - half_a, 0.0)
    flat = (np.sqrt(np.maximum(np.asarray(margin, dtype=float) ** 2 - gap ** 2, 0.0)) - seam).clip(min=0.0)
    return np.where(np.isnan(seam), out, flat)


def path_sets(line: Polyline, s_lo: np.ndarray, s_hi: np.ndarray, margin: np.ndarray, strip: tuple | None,
              e: np.ndarray, length: float, width: float, heading_slack: float = 0.1, grow: float = 0.0,
              start: int = 0, fallback: list[np.ndarray] | None = None,
              max_radius: float | None = None, angle: np.ndarray | None = None,
              along_pad: tuple | None = None, s_floor: float | None = None) -> list[np.ndarray]:
    """Sets that follow a destination's path: between arc lengths ``s_lo[k]`` and
    ``s_hi[k + 1]`` (a predicted position, or a whole along-path envelope), grown by
    the margin, but kept inside ``strip = (lo, hi)``, the sideways offsets from the
    path that a vehicle really taking this destination keeps to (its lane, or both
    lanes during a lane change). ``e[k]`` is the predicted sideways offset.

    Of the disc of radius ``m`` around a prediction only the part inside the strip
    can be reached; it lies within a stretch of the strip ``strip_extra`` longer at
    each end. With ``along_pad = (behind, ahead)`` (per time) the stretch is instead
    longer by just that: for an along-path envelope, which already holds every
    position the vehicle can reach, only measurement error is left. A vehicle does
    not reverse along its path, so no set reaches further back than ``s_floor`` (its
    position now, less measurement error) and the body. Where the stretch runs past
    the ends of the path it carries straight on; the matching ``fallback`` set (the
    unclipped one) is used only if nothing is left.

    ``angle[k]``, when given, is the predicted body's angle to the path (as in a
    lane change); the body then counts as turned by that plus ``heading_slack``.
    """
    n_int = len(s_lo) - 1
    h = length / 2.0
    if angle is None:
        r_side = np.full(n_int, width / 2.0 + h * math.sin(heading_slack) + grow)
    else:
        turned = np.minimum(np.maximum(np.abs(angle[:-1]), np.abs(angle[1:])) + heading_slack, math.pi / 2)
        r_side = width / 2.0 + h * np.sin(turned) + grow
    m = np.maximum(margin[:-1], margin[1:])
    if strip is None:
        lo, hi = -np.inf, np.inf
    else:
        lo, hi = strip
    ks = np.arange(start, n_int)
    out = [EMPTY] * n_int
    if not len(ks):
        return out
    mk = m[ks]
    e0, e1 = e[ks], e[ks + 1]
    # the sideways range actually needed: the disc around the prediction, cut to the strip
    e_min, e_max = np.minimum(e0, e1), np.maximum(e0, e1)
    a_side = np.maximum(lo, e_min - mk)
    b_side = np.minimum(hi, e_max + mk)
    outside = b_side < a_side                                # prediction far outside its own strip
    a_side = np.where(outside, e_min - mk, a_side)
    b_side = np.where(outside, e_max + mk, b_side)
    centre, half = 0.5 * (a_side + b_side), 0.5 * (b_side - a_side)
    rad = half + r_side[ks]
    if along_pad is None:
        seam = None
        if max_radius is not None:
            seam = np.where(split_count(rad, max_radius) > 1, seam_reach(rad, max_radius), np.nan)
        extra = np.maximum(strip_extra(mk, centre, e0, half, seam=seam), strip_extra(mk, centre, e1, half, seam=seam))
        behind = ahead = extra
    else:
        behind = np.broadcast_to(np.asarray(along_pad[0], dtype=float), (n_int + 1,))[ks]
        ahead = np.broadcast_to(np.asarray(along_pad[1], dtype=float), (n_int + 1,))[ks + 1]
    a = np.minimum(s_lo[ks], s_lo[ks + 1]) - behind - h
    b = np.maximum(s_hi[ks], s_hi[ks + 1]) + ahead + h
    if s_floor is not None:
        a = np.maximum(a, s_floor - h)
    chains = line.chains(a, b, rad, offset=centre, max_r=max_radius)
    tails = line.tails(a, b, rad, offset=centre, max_r=max_radius)
    for j, k in enumerate(ks):
        caps = chains[j]
        if len(tails[j]):
            caps = np.vstack([caps, tails[j]]) if len(caps) else tails[j]
        if fallback is not None and not len(caps):
            caps = fallback[k]
        out[k] = caps
    return out


def envelope_sets(path, along: np.ndarray, margin: np.ndarray, length: float, width: float,
                  heading_slack: float = 0.1, grow: float = 0.0, start: int = 0, tol: float = 0.15,
                  line: Polyline | None = None, strip: tuple | None = None,
                  e: np.ndarray | None = None) -> list[np.ndarray]:
    """After a speed failure: the whole stretch of the path between ``along[k, 0]`` and
    ``along[k + 1, 1]``, grown by the margin (kept inside ``strip``) and the body."""
    pl = line or Polyline(path.points, path.s, tol)
    e = np.zeros(len(along)) if e is None else e
    return path_sets(pl, along[:, 0], along[:, 1], margin, strip, e, length, width, heading_slack, grow, start)


def constant_velocity_sets(x: float, y: float, yaw: float, v: float, length: float, width: float,
                           times: np.ndarray, margin: np.ndarray, grow: float = 0.0) -> list[np.ndarray]:
    """Constant speed and heading, grown by a fixed margin: the classic baseline."""
    t = np.asarray(times, dtype=float)
    xy = np.column_stack([x + v * math.cos(yaw) * t, y + v * math.sin(yaw) * t])
    return mode_sets(xy, np.full(len(t), yaw), margin, length, width, heading_slack=0.0, grow=grow)


__all__ = ["MotionLimits", "DEFAULT_LIMITS", "limits_for", "along_bounds", "windowed_bounds", "lateral_reach",
           "turn_reach", "noise_pad", "static_set",
           "LaneReach", "LaneNode", "kinematic_fan", "mode_sets", "strip_extra", "path_sets", "envelope_sets",
           "constant_velocity_sets"]
