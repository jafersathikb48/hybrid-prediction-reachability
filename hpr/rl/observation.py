"""What the agent sees: a fixed-length vector built from the outputs of the driving modules.

Three groups, all scaled to about -1 to 1:

* **ego and route**: whether a junction is near, speed, acceleration, place on
  the road, heading and steering, the last action, how much road there is to
  either side here and further on, the speed the next bends allow, the
  distance to go, and points of the road ahead in the ego's frame;
* **obstacles**: the ``K`` nearest obstacles that matter (high-risk and static
  ones first, as screening labels them), each with its place and speed along
  and across the road, its predicted place 1 to 4 s ahead on its likeliest
  destination with the learned safety margin at each time, and which kind of
  prediction failure, if any, it shows;
* **reachable sets**: distances from the ego to the nearest reachable set
  along 16 rays, closer together straight ahead.

Places across the road are measured from the middle of the drivable road, the
same scale the action's lateral offset uses.

Standing objects next to each other (a row of cones) are seen as one, since
there is no way between them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hpr.prediction.failures import FAILURE_TYPES
from hpr.screening.screener import HIGH_RISK, STATIC

EGO_FEATURES = 26
BASE_FEATURES = 8                    # per obstacle, without predictions and failure flags


@dataclass
class ObservationConfig:
    obstacles: int = 6                               # K
    times: tuple = (1.0, 2.0, 3.0, 4.0)              # s ahead of the predicted places
    rays: tuple = (0.0, 5.0, -5.0, 11.0, -11.0, 20.0, -20.0, 35.0, -35.0, 60.0, -60.0, 90.0, -90.0,
                   135.0, -135.0, 180.0)             # degrees from the ego's heading, + = left
    ray_length: float = 50.0                         # m
    ahead: float = 60.0                              # m: obstacles further ahead are left out
    behind: float = 30.0                             # m: ... or further behind
    row_gap: float = 2.3                             # m between standing objects that count as one
    lookahead: tuple = (6.0, 14.0, 26.0, 42.0)       # m along the road of the route points
    predictions: bool = True                         # False: only where obstacles are and how they move now
    sets: bool = True                                # False: no rays to the reachable sets
    screened: bool = True                            # False: simply the nearest obstacles

    @property
    def obstacle_features(self) -> int:
        return BASE_FEATURES + (3 * len(self.times) + len(FAILURE_TYPES) if self.predictions else 0)

    @property
    def size(self) -> int:
        return EGO_FEATURES + self.obstacles * self.obstacle_features + (len(self.rays) if self.sets else 0)


class Observer:
    """Builds the vector for one route."""

    def __init__(self, motion, config: ObservationConfig | None = None):
        self.motion, self.road, self.ref = motion, motion.road, motion.ref
        self.config = config or ObservationConfig()
        a = np.radians(self.config.rays)
        self._rays = np.column_stack([np.cos(a), np.sin(a)])

    def __call__(self, state, screened, predicted, reach, last=(0.0, 0.0), replaced: float = 0.0) -> np.ndarray:
        """``last`` is the action taken before (scaled to -1..1), ``replaced`` how far the shield moved it."""
        fr = self.ref.locate(state.ego.x, state.ego.y, state.ego.yaw, self.motion._s)
        parts = [self._ego(state.ego, fr, last, replaced), self._obstacles(state, fr, screened, predicted)]
        if self.config.sets:
            parts.append(self._sets(state.ego, reach))
        out = np.concatenate(parts).astype(np.float32)
        return np.clip(np.nan_to_num(out, nan=0.0, posinf=2.0, neginf=-2.0), -2.0, 2.0)

    # ------------------------------------------------------- ego and route
    def _ego(self, e, fr, last, replaced) -> np.ndarray:
        cfg, road, p = self.config, self.road, self.motion.params
        top = self.motion.config.max_speed
        y = float(road.to_offset(fr.s, fr.d))
        limits = [q / 7.0 for ahead in (0.0, 15.0, 35.0) for q in road.limits(fr.s + ahead)]
        cols = np.clip(np.rint((fr.d + 10.5) / 1.75), 0, len(road.cap_offsets) - 1).astype(int)
        caps = [min(road.speed_cap[road.station(fr.s + q), cols], 1.5 * top) / top - 0.5 for q in (0.0, 12.0)]
        s = np.minimum(fr.s + np.array(cfg.lookahead), self.ref.s[-1])
        i = road.station(s)
        x, yy, _ = road.pose(s, road.middle[i])
        c, n = math.cos(e.yaw), math.sin(e.yaw)
        dx, dy = x - e.x, yy - e.y
        pts = np.column_stack([(dx * c + dy * n) / 40.0, (-dx * n + dy * c) / 20.0]).ravel()
        to_go = max(self.ref.goal_s - fr.s, 0.0)
        junction = self.ref.in_junction[road.station(fr.s):road.station(fr.s + 25.0) + 1].any()
        return np.array([float(junction), e.v / top, e.accel / 5.0, y / 7.0, 2.0 * fr.heading_error, 2.0 * e.steer / p.max_steer,
                         last[0], last[1], 2.0 * replaced, *limits, *caps, min(to_go, 100.0) / 100.0, *pts])

    # ----------------------------------------------------------- obstacles
    def _obstacles(self, state, fr, screened, predicted) -> np.ndarray:
        cfg = self.config
        out = np.zeros((cfg.obstacles, cfg.obstacle_features))
        obs = state.obstacles
        if not obs:
            return out.ravel()
        lo, hi = fr.s - cfg.behind - 10.0, fr.s + cfg.ahead + 60.0
        x, y = np.array([o.x for o in obs]), np.array([o.y for o in obs])
        s, d = self.ref.path.project_window_many(x, y, lo, hi)
        i = self.road.station(s)
        rel = np.array([o.yaw for o in obs]) - self.road.heading[i]
        c, n = np.abs(np.cos(rel)), np.abs(np.sin(rel))
        half_l, half_w = np.array([o.length for o in obs]) / 2.0, np.array([o.width for o in obs]) / 2.0
        ext_s, ext_d = half_l * c + half_w * n, half_l * n + half_w * c
        v = np.array([o.v for o in obs])
        still = np.array([o.kind == "static" for o in obs])
        labels = screened.labels if screened is not None and cfg.screened else {}
        first = np.array([labels.get(o.id) in (HIGH_RISK, STATIC) for o in obs]) if labels else np.ones(len(obs), bool)
        lat = d - self.road.middle[i]
        here = float(self.road.to_offset(fr.s, fr.d))
        items = [{"s": s[j], "back": ext_s[j], "front": ext_s[j], "right": lat[j] - ext_d[j], "left": lat[j] + ext_d[j],
                  "vs": v[j] * math.cos(rel[j]), "vd": v[j] * math.sin(rel[j]), "still": still[j], "first": first[j],
                  "id": obs[j].id} for j in range(len(obs))]
        items = self._rows(items)
        near = []
        for it in items:
            gap = it["s"] - fr.s
            if not -cfg.behind < gap < cfg.ahead or min(abs(it["left"]), abs(it["right"])) > 25.0:
                continue
            far = gap if gap >= 0.0 else -1.5 * gap              # what lies ahead matters more
            across = max(it["right"] - here, here - it["left"], 0.0)
            near.append((not it["first"], math.hypot(far, across), it))
        near.sort(key=lambda q: q[:2])
        chosen = sorted(near[:cfg.obstacles], key=lambda q: q[1])
        for row, (_, _, it) in zip(out, chosen):
            row[:BASE_FEATURES] = (1.0, (it["s"] - fr.s) / 40.0, _across(it["right"]), _across(it["left"]), it["vs"] / 12.0,
                                   it["vd"] / 4.0, (it["front"] + it["back"]) / 10.0, float(it["still"]))
            if cfg.predictions:
                self._prediction(row, it, fr, predicted, lo, hi)
        return out.ravel()

    def _rows(self, items: list[dict]) -> list[dict]:
        """Standing objects with no way between them as one."""
        gap, out = self.config.row_gap, []
        for it in sorted(items, key=lambda q: (q["right"], q["s"])):
            if it["still"]:
                mate = next((q for q in out if q["still"] and abs(q["s"] - it["s"]) < 3.0
                             and it["right"] - q["left"] < gap and q["right"] - it["left"] < gap), None)
                if mate is not None:
                    front = max(mate["s"] + mate["front"], it["s"] + it["front"])
                    back = min(mate["s"] - mate["back"], it["s"] - it["back"])
                    mate["s"] = 0.5 * (front + back)
                    mate["front"] = mate["back"] = 0.5 * (front - back)
                    mate["left"], mate["right"] = max(mate["left"], it["left"]), min(mate["right"], it["right"])
                    mate["first"] = mate["first"] or it["first"]
                    continue
            out.append(dict(it))
        return out

    def _prediction(self, row, it, fr, predicted, lo, hi) -> None:
        cfg, n = self.config, len(self.config.times)
        times = np.array(cfg.times)
        veh = None if it["still"] or predicted is None else predicted.get(it["id"])
        mode = veh.top if veh is not None else None
        if mode is not None:
            k = np.clip(np.searchsorted(mode.t, times - 1e-6), 0, len(mode.t) - 1)
            s, d = self.ref.path.project_window_many(mode.xy[k, 0], mode.xy[k, 1], lo, hi)
            y, margin = d - self.road.middle[self.road.station(s)], mode.margin[k]
        else:                                    # nothing predicted: it keeps its speed along the road
            s = it["s"] + it["vs"] * times
            y = 0.5 * (it["left"] + it["right"]) + it["vd"] * times
            margin = np.zeros(n)
        b = BASE_FEATURES
        row[b:b + n] = (s - fr.s) / 40.0
        row[b + n:b + 2 * n] = _across(y)
        row[b + 2 * n:b + 3 * n] = 0.5 * np.log1p(margin)        # 5 m is 0.9, 20 m is 1.5
        if veh is not None and veh.failure in FAILURE_TYPES:
            row[b + 3 * n + FAILURE_TYPES.index(veh.failure)] = 1.0

    # ------------------------------------------------------ reachable sets
    def _sets(self, e, reach) -> np.ndarray:
        """1 where a ray meets no set within its length, down to 0 at the ego's centre."""
        top = self.config.ray_length
        caps = [c for occ in reach.occupancies for c in occ.sets if len(c)] if reach is not None else []
        if not caps:
            return np.ones(len(self._rays))
        caps = np.vstack(caps)
        c, n = math.cos(e.yaw), math.sin(e.yaw)
        rays = self._rays @ np.array([[c, n], [-n, c]])
        return np.minimum(ray_distances(np.array([e.x, e.y]), rays, caps), top) / top


def _across(y) -> np.ndarray:
    """Metres from the middle of the road, scaled: 7 m is 1, and further out it counts a quarter."""
    q = np.asarray(y, dtype=float) / 7.0
    return np.where(np.abs(q) <= 1.0, q, np.sign(q) * (1.0 + 0.25 * (np.abs(q) - 1.0)))


def ray_distances(origin: np.ndarray, rays: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Distance from ``origin`` along each unit vector of ``rays`` to the nearest capsule
    ``(x0, y0, x1, y1, r)``; ``inf`` where a ray meets none, 0 inside one."""
    p, q, r = caps[:, 0:2] - origin, caps[:, 2:4] - origin, caps[:, 4]
    best = np.full(len(rays), np.inf)
    # the round ends
    for c in (p, q):
        along = rays @ c.T                                            # (R, n)
        off2 = np.sum(c * c, axis=1)[None, :] - along ** 2
        half = r[None, :] ** 2 - off2
        root = np.sqrt(np.maximum(half, 0.0))
        t = np.where((half >= 0.0) & (along + root >= 0.0), np.maximum(along - root, 0.0), np.inf)
        best = np.minimum(best, t.min(axis=1))
    # the straight sides: the box between the ends
    axis = q - p
    length = np.hypot(axis[:, 0], axis[:, 1])
    keep = length > 1e-6
    if keep.any():
        p, r, length = p[keep], r[keep], length[keep]
        u = axis[keep] / length[:, None]
        w = np.column_stack([-u[:, 1], u[:, 0]])
        o_u, o_w = -np.sum(p * u, axis=1), -np.sum(p * w, axis=1)     # origin in the box's frame
        d_u, d_w = rays @ u.T, rays @ w.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (0.0 - o_u) / d_u, (length - o_u) / d_u
            t3, t4 = (-r - o_w) / d_w, (r - o_w) / d_w
        # a ray along a side never crosses it: inside its strip everywhere or nowhere
        flat_u, flat_w = np.abs(d_u) < 1e-9, np.abs(d_w) < 1e-9
        in_u, in_w = (o_u >= 0.0) & (o_u <= length), np.abs(o_w) <= r
        lo_u = np.where(flat_u, np.where(in_u, -np.inf, np.inf), np.minimum(t1, t2))
        hi_u = np.where(flat_u, np.where(in_u, np.inf, -np.inf), np.maximum(t1, t2))
        lo_w = np.where(flat_w, np.where(in_w, -np.inf, np.inf), np.minimum(t3, t4))
        hi_w = np.where(flat_w, np.where(in_w, np.inf, -np.inf), np.maximum(t3, t4))
        enter, leave = np.maximum(lo_u, lo_w), np.minimum(hi_u, hi_w)
        t = np.where((leave >= enter) & (leave >= 0.0), np.maximum(enter, 0.0), np.inf)
        best = np.minimum(best, t.min(axis=1))
    return best


__all__ = ["ObservationConfig", "Observer", "ray_distances"]
