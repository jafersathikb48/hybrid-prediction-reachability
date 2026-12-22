"""Geometry helpers: polyline paths with arc length, curves and box overlap."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Path:
    """A 2D polyline parameterised by arc length ``s``.

    Used for lane centrelines, destination routes and obstacle scripts.
    """

    def __init__(self, points: Sequence[Sequence[float]] | np.ndarray):
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
            raise ValueError("a path needs at least two (x, y) points")
        # drop consecutive duplicates so every segment has non-zero length
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9
        pts = pts[keep]
        if len(pts) < 2:
            raise ValueError("path points are all identical")
        self.points = pts
        seg = np.diff(pts, axis=0)
        self._seg_len = np.linalg.norm(seg, axis=1)
        self._seg_dir = seg / self._seg_len[:, None]
        self.s = np.concatenate([[0.0], np.cumsum(self._seg_len)])

    # ------------------------------------------------------------------ basics
    @property
    def length(self) -> float:
        return float(self.s[-1])

    @property
    def start(self) -> np.ndarray:
        return self.points[0].copy()

    @property
    def end(self) -> np.ndarray:
        return self.points[-1].copy()

    def _segment(self, s: float) -> int:
        s = min(max(s, 0.0), self.length)
        i = int(np.searchsorted(self.s, s, side="right") - 1)
        return min(max(i, 0), len(self._seg_len) - 1)

    def point_at(self, s: float) -> np.ndarray:
        """Point at arc length ``s`` (clamped to the path)."""
        s = min(max(float(s), 0.0), self.length)
        i = self._segment(s)
        return self.points[i] + self._seg_dir[i] * (s - self.s[i])

    def heading_at(self, s: float) -> float:
        """Tangent heading (rad) at arc length ``s``."""
        d = self._seg_dir[self._segment(float(s))]
        return math.atan2(d[1], d[0])

    def curvature_at(self, s: float, ds: float = 1.0) -> float:
        """Approximate signed curvature (1/m) at ``s``, positive turning left."""
        a = self.heading_at(s - ds)
        b = self.heading_at(s + ds)
        span = min(self.length, s + ds) - max(0.0, s - ds)
        return wrap_angle(b - a) / span if span > 1e-9 else 0.0

    def project(self, x: float, y: float) -> tuple[float, float]:
        """Closest point on the path to (x, y).

        Returns ``(s, d)``: arc length of the closest point and signed lateral
        offset, positive when the point lies to the left of the direction of
        travel.
        """
        p = np.array([x, y], dtype=float)
        rel = p - self.points[:-1]
        t = np.clip(np.einsum("ij,ij->i", rel, self._seg_dir), 0.0, self._seg_len)
        closest = self.points[:-1] + self._seg_dir * t[:, None]
        dist = np.linalg.norm(p - closest, axis=1)
        i = int(np.argmin(dist))
        d_vec = p - closest[i]
        dir_ = self._seg_dir[i]
        cross = dir_[0] * d_vec[1] - dir_[1] * d_vec[0]
        return float(self.s[i] + t[i]), float(math.copysign(dist[i], cross) if dist[i] > 0 else 0.0)

    def project_window(self, x: float, y: float, s_lo: float, s_hi: float) -> tuple[float, float]:
        """Like ``project`` but only searches the part of the path between
        ``s_lo`` and ``s_hi``. Much cheaper on long routes, and never jumps to
        a far part of a route that loops back near the point."""
        i0 = min(max(0, int(np.searchsorted(self.s, s_lo, side="right")) - 1), len(self._seg_len) - 1)
        i1 = min(len(self._seg_len), int(np.searchsorted(self.s, s_hi, side="left")) + 1)
        if i1 <= i0:
            i1 = min(len(self._seg_len), i0 + 1)
        p = np.array([x, y], dtype=float)
        pts, dirs, lens = self.points[i0:i1], self._seg_dir[i0:i1], self._seg_len[i0:i1]
        rel = p - pts
        t = np.clip(np.einsum("ij,ij->i", rel, dirs), 0.0, lens)
        closest = pts + dirs * t[:, None]
        dist = np.linalg.norm(p - closest, axis=1)
        k = int(np.argmin(dist))
        d_vec = p - closest[k]
        cross = dirs[k][0] * d_vec[1] - dirs[k][1] * d_vec[0]
        return float(self.s[i0 + k] + t[k]), float(math.copysign(dist[k], cross) if dist[k] > 0 else 0.0)

    def project_window_many(self, xs, ys, s_lo: float, s_hi: float) -> tuple[np.ndarray, np.ndarray]:
        """``project_window`` for many points at once: arrays of ``s`` and ``d``."""
        i0 = min(max(0, int(np.searchsorted(self.s, s_lo, side="right")) - 1), len(self._seg_len) - 1)
        i1 = min(len(self._seg_len), int(np.searchsorted(self.s, s_hi, side="left")) + 1)
        if i1 <= i0:
            i1 = min(len(self._seg_len), i0 + 1)
        p = np.column_stack([np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)])   # (m, 2)
        pts, dirs, lens = self.points[i0:i1], self._seg_dir[i0:i1], self._seg_len[i0:i1]
        rel = p[:, None, :] - pts[None, :, :]                                              # (m, k, 2)
        t = np.clip(np.einsum("mkj,kj->mk", rel, dirs), 0.0, lens)
        closest = pts[None, :, :] + dirs[None, :, :] * t[:, :, None]
        d_vec = p[:, None, :] - closest
        dist = np.sqrt(np.add.reduce(d_vec * d_vec, axis=2))      # as np.linalg.norm, so ties break alike
        k = np.argmin(dist, axis=1)
        rows = np.arange(len(p))
        dk, tk, dirk = d_vec[rows, k], t[rows, k], dirs[k]
        cross = dirk[:, 0] * dk[:, 1] - dirk[:, 1] * dk[:, 0]
        dmin = dist[rows, k]
        signed = np.where(dmin > 0, np.copysign(dmin, cross), 0.0)
        return self.s[i0 + k] + tk, signed

    def curvature_many(self, s, ds: float = 1.0) -> np.ndarray:
        """``curvature_at`` for an array of arc lengths."""
        s = np.asarray(s, dtype=float)
        L = self.length
        heads = getattr(self, "_seg_head", None)
        if heads is None:
            heads = self._seg_head = np.arctan2(self._seg_dir[:, 1], self._seg_dir[:, 0])
        last = len(self._seg_len) - 1

        def head(q):
            q = np.clip(q, 0.0, L)
            i = np.clip(np.searchsorted(self.s, q, side="right") - 1, 0, last)
            return heads[i]

        diff = (head(s + ds) - head(s - ds) + math.pi) % (2.0 * math.pi) - math.pi
        span = np.minimum(L, s + ds) - np.maximum(0.0, s - ds)
        out = np.zeros_like(s)
        ok = span > 1e-9
        out[ok] = diff[ok] / span[ok]
        return out

    def resample(self, step: float = 1.0) -> "Path":
        n = max(2, int(math.ceil(self.length / step)) + 1)
        return Path([self.point_at(s) for s in np.linspace(0.0, self.length, n)])

    def sub_path(self, s0: float, s1: float, step: float = 0.5) -> "Path":
        s0, s1 = max(0.0, s0), min(self.length, s1)
        n = max(2, int(math.ceil((s1 - s0) / step)) + 1)
        return Path([self.point_at(s) for s in np.linspace(s0, s1, n)])

    def offset(self, d: float) -> np.ndarray:
        """Points shifted sideways by ``d`` (positive = left). Used for drawing lane edges."""
        normals = np.empty_like(self.points)
        dirs = np.vstack([self._seg_dir, self._seg_dir[-1]])
        dirs[1:-1] = dirs[:-2] + dirs[1:-1]
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        normals[:, 0], normals[:, 1] = -dirs[:, 1], dirs[:, 0]
        return self.points + d * normals

    def mirrored_y(self) -> "Path":
        """Reflect across the x axis (y -> -y)."""
        return Path(self.points * np.array([1.0, -1.0]))

    def to_list(self) -> list[list[float]]:
        return [[round(float(x), 4), round(float(y), 4)] for x, y in self.points]

    @staticmethod
    def concat(paths: Iterable["Path"]) -> "Path":
        pts: list[np.ndarray] = []
        for p in paths:
            if pts and np.linalg.norm(pts[-1][-1] - p.points[0]) < 1e-6:
                pts.append(p.points[1:])
            else:
                pts.append(p.points)
        return Path(np.vstack(pts))

    def __repr__(self) -> str:
        return f"Path(n={len(self.points)}, length={self.length:.1f} m)"


def straight(p0: Sequence[float], p1: Sequence[float], step: float = 1.0) -> Path:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(math.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
    return Path(np.linspace(p0, p1, n))


def bezier_connector(p0, h0: float, p1, h1: float, n: int = 30, tension: float = 0.5) -> Path:
    """Cubic Bezier from ``p0`` (heading ``h0``) to ``p1`` (heading ``h1``).

    Used for turn connectors inside a junction.
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    k = tension * np.linalg.norm(p1 - p0)
    c0 = p0 + k * np.array([math.cos(h0), math.sin(h0)])
    c1 = p1 - k * np.array([math.cos(h1), math.sin(h1)])
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t**2 * c1 + t**3 * p1
    return Path(pts)


def blend_paths(a: Path, b: Path, s_start: float, length: float, step: float = 0.5) -> Path:
    """Smooth transition from path ``a`` to path ``b``.

    Follows ``a`` up to ``s_start``, moves across to ``b`` over ``length`` metres
    with a smoothstep profile, then continues along the rest of ``b``.
    Used for lane changes and cut-ins between roughly parallel lanes.
    """
    s_start = min(max(s_start, 0.0), a.length)
    pts = [a.point_at(s) for s in np.arange(0.0, s_start, step)]
    n = max(2, int(math.ceil(length / step)) + 1)
    last_sb = 0.0
    for i, s in enumerate(np.linspace(s_start, s_start + length, n)):
        u = i / (n - 1)
        w = u * u * (3.0 - 2.0 * u)
        pa = a.point_at(s)
        sb, _ = b.project(*pa)
        pb = b.point_at(sb)
        pts.append((1.0 - w) * pa + w * pb)
        last_sb = sb
    for s in np.arange(last_sb + step, b.length, step):
        pts.append(b.point_at(s))
    pts.append(b.end)
    return Path(np.asarray(pts))


def box_corners(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    """Four corners (4x2) of an oriented rectangle centred at (x, y)."""
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = length / 2.0, width / 2.0
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([x, y])


def boxes_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test for two convex quadrilaterals given as 4x2 corners."""
    for poly in (a, b):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def box_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Smallest distance between two oriented boxes (4x2 corners); 0 when they overlap."""
    if boxes_overlap(a, b):
        return 0.0
    best = math.inf
    for p_poly, q_poly in ((a, b), (b, a)):
        for p in p_poly:
            for i in range(4):
                best = min(best, _point_segment_distance(p, q_poly[i], q_poly[(i + 1) % 4]))
    return best
