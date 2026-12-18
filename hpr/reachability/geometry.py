"""Capsules: the one shape every reachable set is made of.

A capsule is a line segment ``a -> b`` grown by a radius ``r`` (every point
within ``r`` of the segment). Unions of capsules describe all sets used
here: a box (one capsule), a vehicle swept over a time step (one capsule),
a stretch of lane (a chain of capsules along its centreline) and a fan of
arcs (chains along each arc). Two capsules touch exactly when the distance
between their segments is at most the sum of the radii, so one vectorised
segment-to-segment distance is the whole collision test.

Capsules are stored as rows ``[ax, ay, bx, by, r]`` in float arrays of
shape ``(n, 5)``.
"""

from __future__ import annotations

import math

import numpy as np

EMPTY = np.zeros((0, 5))


def capsules(a: np.ndarray, b: np.ndarray, r) -> np.ndarray:
    """Rows ``[ax, ay, bx, by, r]`` from end points (n, 2) and radii (n,) or one radius."""
    a = np.asarray(a, dtype=float).reshape(-1, 2)
    b = np.asarray(b, dtype=float).reshape(-1, 2)
    r = np.broadcast_to(np.asarray(r, dtype=float), (len(a),))
    return np.column_stack([a, b, r])


def body_cover(length: float, width: float, cover: float = 1.1) -> tuple[float, float]:
    """Smallest capsule along a box's long axis that contains the box.

    The radius is ``cover * width / 2`` and the segment half-length ``h`` is
    chosen so the corners are just inside. ``cover = 1.1`` adds 9% of the half
    width at the sides and about half a width at the ends.
    Returns ``(h, r)``.
    """
    hw = width / 2.0
    r = max(cover, 1.0) * hw
    h = max(0.0, length / 2.0 - math.sqrt(max(r * r - hw * hw, 0.0)))
    return h, r


def box_capsule(x: float, y: float, yaw: float, length: float, width: float,
                cover: float = 1.1, grow: float = 0.0) -> np.ndarray:
    """One capsule (1, 5) containing an oriented box, grown by ``grow`` metres."""
    h, r = body_cover(length, width, cover)
    u = np.array([math.cos(yaw), math.sin(yaw)])
    c = np.array([x, y])
    return capsules(c - h * u, c + h * u, r + grow)


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from points ``p`` to segments ``a -> b``; all broadcast over leading axes (..., 2)."""
    ab = b - a
    ap = p - a
    den = np.einsum("...i,...i->...", ab, ab)
    t = np.where(den > 1e-12, np.einsum("...i,...i->...", ap, ab) / np.maximum(den, 1e-12), 0.0)
    t = np.clip(t, 0.0, 1.0)
    d = ap - ab * t[..., None]
    return np.sqrt(np.einsum("...i,...i->...", d, d))


def segment_distance(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Smallest distance between segments ``p0 -> p1`` and ``q0 -> q1``.

    All inputs broadcast over their leading axes and end in 2. Exact, including
    parallel and zero-length segments: if the segments cross the distance is 0,
    otherwise the closest pair always involves an end point of one of them.
    """
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    # proper crossing: the end points of each lie on opposite sides of the other
    c1 = cross(d1, q0 - p0)
    c2 = cross(d1, q1 - p0)
    c3 = cross(d2, r)           # p0 relative to q0
    c4 = cross(d2, p1 - q0)
    crossing = (c1 * c2 < 0.0) & (c3 * c4 < 0.0)
    best = np.minimum(
        np.minimum(point_segment_distance(p0, q0, q1), point_segment_distance(p1, q0, q1)),
        np.minimum(point_segment_distance(q0, p0, p1), point_segment_distance(q1, p0, p1)))
    return np.where(crossing, 0.0, best)


def capsule_gap(caps_a: np.ndarray, caps_b: np.ndarray) -> np.ndarray:
    """Gap (m) between every capsule of ``caps_a`` (n, 5) and every one of ``caps_b`` (m, 5).

    Negative when they overlap. Returns (n, m).
    """
    a0, a1, ra = caps_a[:, None, 0:2], caps_a[:, None, 2:4], caps_a[:, None, 4]
    b0, b1, rb = caps_b[None, :, 0:2], caps_b[None, :, 2:4], caps_b[None, :, 4]
    return segment_distance(a0, a1, b0, b1) - ra - rb


def capsule_bounds(caps: np.ndarray) -> np.ndarray:
    """Axis-aligned bounding boxes ``[xmin, ymin, xmax, ymax]`` (n, 4) of capsules."""
    r = caps[:, 4]
    return np.column_stack([np.minimum(caps[:, 0], caps[:, 2]) - r, np.minimum(caps[:, 1], caps[:, 3]) - r,
                            np.maximum(caps[:, 0], caps[:, 2]) + r, np.maximum(caps[:, 1], caps[:, 3]) + r])


def contains_points(caps: np.ndarray, pts: np.ndarray, slack: float = 0.0) -> np.ndarray:
    """For each point (m, 2): is it inside at least one capsule (within ``slack``)?"""
    if len(caps) == 0 or len(pts) == 0:
        return np.zeros(len(pts), dtype=bool)
    d = point_segment_distance(pts[:, None, :], caps[None, :, 0:2], caps[None, :, 2:4])
    return np.any(d <= caps[None, :, 4] + slack, axis=1)


def capsule_area(caps: np.ndarray) -> float:
    """Sum of capsule areas (overlaps counted twice): an upper bound on the area of the union."""
    if len(caps) == 0:
        return 0.0
    length = np.hypot(caps[:, 2] - caps[:, 0], caps[:, 3] - caps[:, 1])
    r = caps[:, 4]
    return float(np.sum(2.0 * r * length + math.pi * r * r))


def box_corner_array(x, y, yaw, length, width) -> np.ndarray:
    """Corners (n, 4, 2) of oriented boxes; every argument broadcasts to (n,)."""
    x, y, yaw, length, width = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, y, yaw, length, width)))
    c, s = np.cos(yaw), np.sin(yaw)
    hl, hw = length / 2.0, width / 2.0
    lx = np.stack([hl, -hl, -hl, hl], axis=-1)
    ly = np.stack([hw, hw, -hw, -hw], axis=-1)
    px = x[..., None] + lx * c[..., None] - ly * s[..., None]
    py = y[..., None] + lx * s[..., None] + ly * c[..., None]
    return np.stack([px, py], axis=-1)


def box_gaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact gap between pairs of oriented boxes (corners (..., 4, 2) each); 0 when they overlap."""
    a, b = np.broadcast_arrays(a, b)
    edges_a = np.roll(a, -1, axis=-2) - a
    edges_b = np.roll(b, -1, axis=-2) - b
    axes = np.concatenate([edges_a[..., :2, :], edges_b[..., :2, :]], axis=-2)       # (..., 4, 2)
    axes = np.stack([-axes[..., 1], axes[..., 0]], axis=-1)
    pa = np.einsum("...ci,...ki->...kc", a, axes)                                   # (..., 4 axes, 4 corners)
    pb = np.einsum("...ci,...ki->...kc", b, axes)
    separated = np.any((pa.max(-1) < pb.min(-1)) | (pb.max(-1) < pa.min(-1)), axis=-1)
    a0, a1 = a, np.roll(a, -1, axis=-2)
    b0, b1 = b, np.roll(b, -1, axis=-2)
    d1 = point_segment_distance(a[..., :, None, :], b0[..., None, :, :], b1[..., None, :, :])
    d2 = point_segment_distance(b[..., :, None, :], a0[..., None, :, :], a1[..., None, :, :])
    dist = np.minimum(d1.min(axis=(-1, -2)), d2.min(axis=(-1, -2)))
    return np.where(separated, dist, 0.0)


# ------------------------------------------------------------------- sweeping
def swept_capsules(c0: np.ndarray, yaw0: np.ndarray, c1: np.ndarray, yaw1: np.ndarray,
                   h: float | np.ndarray, r: float | np.ndarray) -> np.ndarray:
    """One capsule per row that contains a body capsule (half-length ``h``, radius ``r``)
    moving from pose ``(c0, yaw0)`` to ``(c1, yaw1)`` over one time step.

    The body's axis end points at both poses are four points. The new segment
    joins the two that are furthest apart (rear at the start, front at the end
    when driving forward), and the radius grows by the furthest any of the
    four points lies from it, which covers the body turning on the way.
    Vectorised over rows; returns (n, 5).
    """
    c0, c1 = np.atleast_2d(c0), np.atleast_2d(c1)
    yaw0, yaw1 = np.atleast_1d(yaw0), np.atleast_1d(yaw1)
    h = np.broadcast_to(np.asarray(h, dtype=float), yaw0.shape)
    r = np.broadcast_to(np.asarray(r, dtype=float), yaw0.shape)
    u0 = np.column_stack([np.cos(yaw0), np.sin(yaw0)]) * h[:, None]
    u1 = np.column_stack([np.cos(yaw1), np.sin(yaw1)]) * h[:, None]
    pts = np.stack([c0 - u0, c0 + u0, c1 - u1, c1 + u1], axis=1)           # (n, 4, 2)
    pairs = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
    d = np.linalg.norm(pts[:, pairs[:, 0]] - pts[:, pairs[:, 1]], axis=2)    # (n, 6)
    best = pairs[np.argmax(d, axis=1)]
    rows = np.arange(len(pts))
    a, b = pts[rows, best[:, 0]], pts[rows, best[:, 1]]
    dev = point_segment_distance(pts, a[:, None, :], b[:, None, :]).max(axis=1)
    return np.column_stack([a, b, r + dev])


# --------------------------------------------------------------- polylines
def simplify(points: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Douglas-Peucker: indices of the points kept, and for each kept segment the
    largest distance of a dropped point from it (at most ``tol``)."""
    n = len(points)
    if n <= 2:
        return np.arange(n), np.zeros(max(n - 1, 0))
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        d = point_segment_distance(points[i + 1:j], points[i], points[j])
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack.extend([(i, m), (m, j)])
    idx = np.nonzero(keep)[0]
    dev = np.zeros(len(idx) - 1)
    for q in range(len(idx) - 1):
        i, j = idx[q], idx[q + 1]
        if j > i + 1:
            dev[q] = float(point_segment_distance(points[i + 1:j], points[i], points[j]).max())
    return idx, dev


SPLIT_OVERLAP = 0.02    # m by which side-by-side chains overlap where they meet


def split_count(r: np.ndarray | float, max_r: float | None) -> np.ndarray:
    """How many side-by-side chains ``Polyline.chains`` uses for radius ``r`` (1: not split)."""
    r = np.asarray(r, dtype=float)
    if max_r is None:
        return np.ones(r.shape, dtype=int)
    return np.maximum(np.ceil(r / max_r - 1e-9).astype(int), 1)


def seam_reach(r: np.ndarray | float, max_r: float | None) -> np.ndarray:
    """How far past the ends of a stretch split chains reach at every point across their
    width (least at the seams between neighbours): what is left of the rounded ends."""
    r = np.asarray(r, dtype=float)
    rho = r / split_count(r, max_r)
    return np.sqrt((rho + SPLIT_OVERLAP) ** 2 - rho ** 2)


def _chains(arrays: tuple, bounds: tuple, s_a: np.ndarray, s_b: np.ndarray, r: np.ndarray | float,
            offset: np.ndarray | float | None, max_r: float | None) -> list[np.ndarray]:
    """Capsule chains for many stretches, each on its own line inside ``arrays`` (points,
    arc lengths, deviations, normals and joint turns, lines stored end to end).
    ``bounds = (first, last, base, length)`` per stretch: the line's first and last point
    index, the arc length its first point has in ``arrays`` and its length."""
    caps, cnt = _chains_flat(arrays, bounds, s_a, s_b, r, offset, max_r)
    ends = np.cumsum(cnt).tolist()
    return [caps[a:b] for a, b in zip([0] + ends[:-1], ends)]


def _chains_flat(arrays: tuple, bounds: tuple, s_a: np.ndarray, s_b: np.ndarray, r: np.ndarray | float,
                 offset: np.ndarray | float | None, max_r: float | None) -> tuple[np.ndarray, np.ndarray]:
    """``_chains`` as one array of capsules, stretch after stretch, and the count of each."""
    s_a = np.asarray(s_a, dtype=float)
    s_b = np.asarray(s_b, dtype=float)
    n_out = len(s_a)
    if not n_out:
        return EMPTY, np.zeros(0, dtype=int)
    r = np.broadcast_to(np.asarray(r, dtype=float), (n_out,))
    off = np.zeros(n_out) if offset is None else np.broadcast_to(np.asarray(offset, dtype=float), (n_out,))
    split = split_count(r, max_r)
    if split.max() > 1:
        # side-by-side chains: row j of stretch k sits at offset base - r + rho (2 j + 1)
        rows = np.repeat(np.arange(n_out), split)
        j = np.arange(len(rows)) - np.repeat(np.cumsum(split) - split, split)
        n = split[rows]
        rho = r[rows] / n
        sub_r = rho + np.where(n > 1, SPLIT_OVERLAP, 0.0)
        sub_off = off[rows] - r[rows] + rho * (2 * j + 1)
        caps, cnt = _chain_caps(arrays, tuple(b[rows] for b in bounds), s_a[rows], s_b[rows], sub_r, sub_off)
        return caps, np.bincount(rows, weights=cnt, minlength=n_out).astype(int)
    return _chain_caps(arrays, bounds, s_a, s_b, r, off)


def _chain_caps(arrays: tuple, bounds: tuple, s_a: np.ndarray, s_b: np.ndarray, r: np.ndarray,
                off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The capsules of every stretch, one after another, and how many belong to each."""
    pts, s, dev, normals, turn_in, turn_out = arrays
    first_pt, last_pt, base, length = bounds
    s_a = np.maximum(s_a, 0.0)
    s_b = np.minimum(s_b, length)
    ga, gb = s_a + base, s_b + base
    i0 = np.clip(np.searchsorted(s, ga, side="right") - 1, first_pt, last_pt - 1)
    i1 = np.clip(np.searchsorted(s, gb, side="left"), i0 + 1, last_pt)
    cnt = np.where(s_b < s_a, 0, i1 - i0)
    starts = np.cumsum(cnt) - cnt
    total = int(cnt.sum())
    owner = np.repeat(np.arange(len(s_a)), cnt)
    seg = i0[owner] + (np.arange(total) - starts[owner])
    caps = np.empty((total, 5))
    caps[:, 0:2] = pts[seg]
    caps[:, 2:4] = pts[seg + 1]
    used = cnt > 0
    first, last = starts[used], starts[used] + cnt[used] - 1
    ga, gb = ga[used], gb[used]
    caps[first, 0] = np.interp(ga, s, pts[:, 0])
    caps[first, 1] = np.interp(ga, s, pts[:, 1])
    caps[last, 2] = np.interp(gb, s, pts[:, 0])
    caps[last, 3] = np.interp(gb, s, pts[:, 1])
    caps[:, 4] = r[owner] + dev[seg]
    o = off[owner]
    if total and np.any(o != 0.0):
        nrm = normals[seg]
        caps[:, 0:2] += o[:, None] * nrm
        caps[:, 2:4] += o[:, None] * nrm
        # joints: the shifted ends of neighbouring segments are |offset| * angle apart
        gap = np.maximum(turn_in[seg], turn_out[seg])
        gap[first] = turn_out[seg[first]]
        gap[last] = turn_in[seg[last]]
        gap[first[first == last]] = 0.0
        caps[:, 4] += np.abs(o) * np.sin(np.minimum(gap, math.pi) / 2.0)
    return caps, cnt


class Polyline:
    """A centreline simplified for set building, with exact arc lengths.

    ``chain(s_a, s_b, r)`` returns capsules that cover every point within ``r``
    of the original centreline between arc lengths ``s_a`` and ``s_b``.
    Built once per lane and reused on every planning step.
    """

    __slots__ = ("pts", "s", "dev", "length", "_normals", "_turn_in", "_turn_out")

    def __init__(self, points: np.ndarray, s: np.ndarray, tol: float = 0.15):
        idx, dev = simplify(np.asarray(points, dtype=float), tol)
        self.pts = np.asarray(points, dtype=float)[idx]
        self.s = np.asarray(s, dtype=float)[idx]
        self.dev = dev
        self.length = float(s[-1])
        self._normals = None

    def _joints(self) -> None:
        """Unit left normal of every segment, and the turn at its start and end joints."""
        d = self.pts[1:] - self.pts[:-1]
        n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        turn = np.arccos(np.clip(np.einsum("ij,ij->i", n[:-1], n[1:]), -1.0, 1.0))
        self._turn_in = np.concatenate([[0.0], turn])
        self._turn_out = np.concatenate([turn, [0.0]])
        self._normals = n

    def at(self, s: float) -> np.ndarray:
        s = min(max(s, 0.0), self.length)
        return np.array([np.interp(s, self.s, self.pts[:, 0]), np.interp(s, self.s, self.pts[:, 1])])

    def chain(self, s_a: float, s_b: float, r: float, offset: float = 0.0) -> np.ndarray:
        """Capsules covering every point within ``r`` of the centreline between arc lengths
        ``s_a`` and ``s_b``; with ``offset``, of the centreline shifted sideways by that much
        (+ = left). Where a shifted chain bends, the radius grows enough to close the joint."""
        s_a, s_b = max(s_a, 0.0), min(s_b, self.length)
        if s_b < s_a:
            return EMPTY
        i0 = int(np.searchsorted(self.s, s_a, side="right")) - 1
        i1 = int(np.searchsorted(self.s, s_b, side="left"))
        i0 = min(max(i0, 0), len(self.s) - 2)
        i1 = min(max(i1, i0 + 1), len(self.s) - 1)
        pts = self.pts[i0:i1 + 1].copy()
        pts[0] = self.at(s_a)
        pts[-1] = self.at(s_b)
        rad = r + self.dev[i0:i1]
        a, b = pts[:-1], pts[1:]
        if offset:
            d = self.pts[i0 + 1:i1 + 1] - self.pts[i0:i1]
            n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
            a, b = a + offset * n, b + offset * n
            if len(n) > 1:
                # joints: the shifted ends of neighbouring segments are |offset| * angle apart
                turn = np.arccos(np.clip(np.einsum("ij,ij->i", n[:-1], n[1:]), -1.0, 1.0))
                gap = np.zeros(len(n))
                gap[:-1] = np.maximum(gap[:-1], turn)
                gap[1:] = np.maximum(gap[1:], turn)
                rad = rad + abs(offset) * np.sin(np.minimum(gap, math.pi) / 2.0)
        return capsules(a, b, rad)

    def chains(self, s_a: np.ndarray, s_b: np.ndarray, r: np.ndarray | float,
               offset: np.ndarray | float | None = None, max_r: float | None = None) -> list[np.ndarray]:
        """``chain`` for many stretches at once (one per entry of ``s_a``, ``s_b``, ``r``
        and ``offset``): the same capsules, built for all stretches together.

        With ``max_r``, a stretch whose radius is larger is covered by ``n`` side-by-side
        chains of radius ``r / n <= max_r`` instead: the same band across the path, but
        the rounded ends reach only ``r / n`` past the stretch instead of ``r``."""
        s_a = np.asarray(s_a, dtype=float)
        n = len(self.s)
        if self._normals is None:
            self._joints()
        arrays = (self.pts, self.s, self.dev, self._normals, self._turn_in, self._turn_out)
        bounds = (np.zeros(len(s_a), dtype=int), np.full(len(s_a), n - 1), np.zeros(len(s_a)),
                  np.full(len(s_a), self.length))
        return _chains(arrays, bounds, s_a, s_b, r, offset, max_r)

    def tails(self, s_a: np.ndarray, s_b: np.ndarray, r: np.ndarray | float,
              offset: np.ndarray | float | None = None, max_r: float | None = None) -> list[np.ndarray]:
        """Capsules for the parts of each stretch that run past the ends of the line (before
        arc length 0 or after ``length``), carried straight on along its first and last
        segments; split side by side like ``chains``. ``EMPTY`` where a stretch stays on the line."""
        s_a = np.asarray(s_a, dtype=float)
        s_b = np.asarray(s_b, dtype=float)
        n_out = len(s_a)
        r = np.broadcast_to(np.asarray(r, dtype=float), (n_out,))
        off = np.zeros(n_out) if offset is None else np.broadcast_to(np.asarray(offset, dtype=float), (n_out,))
        need = (s_b >= s_a) & ((s_a < 0.0) | (s_b > self.length))
        if not need.any():
            return [EMPTY] * n_out
        split = split_count(r, max_r)
        ends = []
        for p, q in ((self.pts[0], self.pts[1]), (self.pts[-2], self.pts[-1])):
            t = (q - p) / max(float(np.hypot(*(q - p))), 1e-9)
            ends.append((t, np.array([-t[1], t[0]])))
        (t0, n0), (t1, n1) = ends
        out = []
        for k in range(n_out):
            rows = []
            if need[k]:
                n = int(split[k])
                rho = r[k] / n
                rad = rho + (SPLIT_OVERLAP if n > 1 else 0.0)
                for j in range(n):
                    o = off[k] - r[k] + rho * (2 * j + 1)
                    if s_a[k] < 0.0:
                        base = self.pts[0] + o * n0
                        rows.append([*(base + s_a[k] * t0), *(base + min(s_b[k], 0.0) * t0), rad])
                    if s_b[k] > self.length:
                        base = self.pts[-1] + o * n1
                        rows.append([*(base + (max(s_a[k], self.length) - self.length) * t1),
                                     *(base + (s_b[k] - self.length) * t1), rad])
            out.append(np.array(rows) if rows else EMPTY)
        return out



class PolylineSet:
    """Many ``Polyline`` objects stored end to end, so that chains on different lines (all
    the lanes one vehicle can reach, say) are built in one vectorised call. ``add``
    returns a line's index; the joined arrays are rebuilt when lines were added."""

    def __init__(self):
        self.lines: list[Polyline] = []
        self._arrays = None
        self._first = self._last = self._base = self._length = None

    def add(self, line: Polyline) -> int:
        self.lines.append(line)
        self._arrays = None
        return len(self.lines) - 1

    def _build(self) -> None:
        pts, s, dev, nrm, t_in, t_out = [], [], [], [], [], []
        first, base, at = [], [], 0.0
        n_pts = 0
        for i, pl in enumerate(self.lines):
            if pl._normals is None:
                pl._joints()
            b = at - float(pl.s[0])
            first.append(n_pts)
            base.append(b)
            pts.append(pl.pts)
            s.append(pl.s + b)
            pad = i < len(self.lines) - 1           # a joining segment to the next line, never used
            dev.append(np.concatenate([pl.dev, [0.0]]) if pad else pl.dev)
            nrm.append(np.vstack([pl._normals, [[0.0, 0.0]]]) if pad else pl._normals)
            t_in.append(np.concatenate([pl._turn_in, [0.0]]) if pad else pl._turn_in)
            t_out.append(np.concatenate([pl._turn_out, [0.0]]) if pad else pl._turn_out)
            n_pts += len(pl.pts)
            at = float(pl.s[-1] + b) + 1.0
        self._arrays = (np.vstack(pts), np.concatenate(s), np.concatenate(dev), np.vstack(nrm),
                        np.concatenate(t_in), np.concatenate(t_out))
        self._first = np.asarray(first, dtype=int)
        self._last = self._first + np.array([len(pl.pts) - 1 for pl in self.lines])
        self._base = np.asarray(base)
        self._length = np.array([pl.length for pl in self.lines])

    def chains(self, line: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, r: np.ndarray | float,
               offset: np.ndarray | float | None = None, max_r: float | None = None) -> list[np.ndarray]:
        """``Polyline.chains`` for stretches on different lines: stretch ``k`` lies on
        ``self.lines[line[k]]``."""
        caps, cnt = self.chains_flat(line, s_a, s_b, r, offset, max_r)
        ends = np.cumsum(cnt).tolist()
        return [caps[a:b] for a, b in zip([0] + ends[:-1], ends)]

    def chains_flat(self, line: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, r: np.ndarray | float,
                    offset: np.ndarray | float | None = None, max_r: float | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
        """``chains`` as one array of capsules, stretch after stretch, and the count of each."""
        if self._arrays is None:
            self._build()
        line = np.asarray(line, dtype=int)
        bounds = (self._first[line], self._last[line], self._base[line], self._length[line])
        return _chains_flat(self._arrays, bounds, s_a, s_b, r, offset, max_r)

__all__ = ["EMPTY", "capsules", "body_cover", "box_capsule", "point_segment_distance", "segment_distance",
           "capsule_gap", "capsule_bounds", "contains_points", "capsule_area", "box_corner_array", "box_gaps", "swept_capsules",
           "simplify",
           "SPLIT_OVERLAP", "split_count", "seam_reach", "Polyline", "PolylineSet"]
