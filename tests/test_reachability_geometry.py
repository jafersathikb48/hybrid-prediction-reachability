"""Reachability geometry: capsules, sweeping, simplified centrelines and exact box gaps."""

import math

import numpy as np
import pytest

from hpr.env.geometry import box_corners, box_distance, straight
from hpr.reachability.geometry import (SPLIT_OVERLAP, Polyline, PolylineSet, body_cover, box_capsule, box_corner_array, box_gaps,
                                       capsule_gap, contains_points, point_segment_distance, seam_reach,
                                       segment_distance, swept_capsules)


def brute_segment_distance(p0, p1, q0, q1, n=2001):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return float(point_segment_distance(p0 + t * (p1 - p0), q0, q1).min())


def test_segment_distance_matches_brute_force():
    rng = np.random.default_rng(1)
    pts = rng.uniform(-5, 5, (400, 4, 2))
    d = segment_distance(pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3])
    for i in range(400):
        bf = brute_segment_distance(*pts[i])
        assert d[i] <= bf + 1e-9
        assert bf - d[i] < 0.01


def test_segment_distance_special_cases():
    o = np.zeros(2)
    # crossing, parallel, collinear apart, zero length, far apart on the same line
    assert segment_distance(np.array([-1, 0.]), np.array([1, 0.]), np.array([0, -1.]), np.array([0, 1.])) == 0.0
    assert segment_distance(np.array([0, 0.]), np.array([4, 0.]), np.array([1, 2.]), np.array([3, 2.])) == \
        pytest.approx(2.0)
    assert segment_distance(np.array([0, 0.]), np.array([1, 0.]), np.array([3, 0.]), np.array([5, 0.])) == \
        pytest.approx(2.0)
    assert segment_distance(o, o, np.array([3, 4.]), np.array([3, 4.])) == pytest.approx(5.0)
    # lines that would cross, but not within the segments (a bug once reported these as touching)
    assert segment_distance(np.array([1.75, 59.0]), np.array([1.75, 55.3]),
                            np.array([-7.5, 1.75]), np.array([1.9, 1.75])) == pytest.approx(53.55)


@pytest.mark.parametrize("length,width", [(4.5, 1.8), (11.0, 2.6), (2.0, 0.8), (1.0, 2.0)])
def test_box_capsule_contains_the_box(length, width):
    cap = box_capsule(3.0, -2.0, 0.7, length, width)
    corners = box_corners(3.0, -2.0, 0.7, length, width)
    edges = np.vstack([corners, 0.5 * (corners + np.roll(corners, -1, axis=0))])
    assert contains_points(cap, edges, 1e-9).all()
    h, r = body_cover(length, width)
    assert r == pytest.approx(1.1 * width / 2)        # 9 % wider than the half width only


def test_swept_capsule_covers_the_body_while_turning():
    h, r = body_cover(4.5, 1.8)
    x0, y0, yaw0, x1, y1, yaw1 = 0.0, 0.0, 0.0, 2.6, 0.4, 0.3
    cap = swept_capsules(np.array([[x0, y0]]), np.array([yaw0]), np.array([[x1, y1]]), np.array([yaw1]), h, r)
    for u in np.linspace(0, 1, 11):
        corners = box_corners(x0 + u * (x1 - x0), y0 + u * (y1 - y0), yaw0 + u * (yaw1 - yaw0), 4.5, 1.8)
        assert contains_points(cap, corners, 1e-9).all()


def test_capsule_gap_is_negative_when_touching():
    a = box_capsule(0, 0, 0, 4.5, 1.8)
    b = box_capsule(0, 1.5, 0, 4.5, 1.8)
    c = box_capsule(0, 5.0, 0, 4.5, 1.8)
    gaps = capsule_gap(a, np.vstack([b, c]))[0]
    assert gaps[0] < 0 < gaps[1]


def test_polyline_chain_covers_the_curve_and_its_offset():
    t = np.linspace(0, math.pi / 2, 200)
    pts = np.column_stack([20 * np.cos(t), 20 * np.sin(t)])            # quarter circle, radius 20 m
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    pl = Polyline(pts, s, tol=0.15)
    assert len(pl.pts) < 40                                          # simplified ...
    caps = pl.chain(5.0, 25.0, 0.0)                                  # ... but the curve stays covered
    inside = (s >= 5.0) & (s <= 25.0)
    assert contains_points(caps, pts[inside], 1e-6).all()
    # shifted 3 m to the left of travel (towards the centre): points of the inner arc are covered
    inner = np.column_stack([17 * np.cos(t), 17 * np.sin(t)])
    caps = pl.chain(5.0, 25.0, 0.0, offset=3.0)
    assert contains_points(caps, inner[inside], 1e-6).all()


def test_box_gaps_matches_exact_distance():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = rng.uniform(-5, 5, 6)
        a = box_corner_array(p[0], p[1], p[2], 4.5, 1.8)
        b = box_corner_array(p[3], p[4], p[5], 3.0, 1.2)
        assert box_gaps(a, b) == pytest.approx(box_distance(box_corners(p[0], p[1], p[2], 4.5, 1.8),
                                                            box_corners(p[3], p[4], p[5], 3.0, 1.2)))


def test_straight_path_simplifies_to_one_segment():
    path = straight((0, 0), (100, 0), step=1.0)
    pl = Polyline(path.points, path.s)
    assert len(pl.pts) == 2
    caps = pl.chain(10, 30, 1.0)
    assert caps.shape == (1, 5)
    assert caps[0, 0] == pytest.approx(10) and caps[0, 2] == pytest.approx(30)


def test_polyline_chains_match_chain():
    t = np.linspace(0.0, 1.0, 200)
    pts = np.column_stack([60.0 * t, 15.0 * np.sin(4.0 * t) + 3.0 * t ** 2])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    pl = Polyline(pts, s, 0.15)
    rng = np.random.default_rng(3)
    a = rng.uniform(-5.0, pl.length + 5.0, 300)
    b = a + rng.uniform(-3.0, 40.0, 300)
    r = rng.uniform(0.5, 3.0, 300)
    off = np.where(rng.random(300) < 0.5, 0.0, rng.uniform(-3.0, 3.0, 300))
    many = pl.chains(a, b, r, offset=off)
    for i in range(300):
        one = pl.chain(a[i], b[i], r[i], offset=off[i])
        assert one.shape == many[i].shape and np.allclose(one, many[i])
    # split side by side: the same as one chain per strip of the band
    split = pl.chains(a, b, r, offset=off, max_r=1.0)
    for i in range(300):
        n = int(np.ceil(r[i] - 1e-9))
        rho = r[i] / n
        rad = rho + (SPLIT_OVERLAP if n > 1 else 0.0)
        parts = [pl.chain(a[i], b[i], rad, offset=off[i] - r[i] + rho * (2 * j + 1)) for j in range(n)]
        one = np.vstack(parts)
        assert one.shape == split[i].shape and np.allclose(one, split[i])


def test_split_chains_cover_the_band_and_reach_a_little_past_the_ends():
    pl = Polyline(np.array([[0.0, 0.0], [50.0, 0.0]]), np.array([0.0, 50.0]))
    r, max_r, off = 2.6, 1.0, 0.4
    caps = pl.chains(np.array([10.0]), np.array([30.0]), r, offset=off, max_r=max_r)[0]
    assert len(caps) == 3 and caps[:, 4].max() <= max_r + SPLIT_OVERLAP + 1e-9
    ys = off + np.linspace(-r, r, 101) * (1.0 - 1e-6)
    reach = float(seam_reach(r, max_r))
    for x in (10.0 - reach + 1e-6, 10.0, 20.0, 30.0, 30.0 + reach - 1e-6):
        assert contains_points(caps, np.column_stack([np.full_like(ys, x), ys])).all(), x
    # the rounded ends reach only r / 3 past the stretch, not r
    assert not contains_points(caps, np.array([[30.0 + r / 3 + SPLIT_OVERLAP + 0.01, off]]))[0]


def test_polyline_tails_carry_straight_on_past_the_ends():
    t = np.linspace(0.0, 1.0, 100)
    pts = np.column_stack([40.0 * t, 8.0 * np.sin(3.0 * t)])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    pl = Polyline(pts, s, 0.15)
    tails = pl.tails(np.array([-4.0, 5.0, pl.length - 2.0]), np.array([3.0, 10.0, pl.length + 6.0]), 0.5)
    assert len(tails[1]) == 0                                  # stays on the line
    t0 = (pl.pts[1] - pl.pts[0]) / np.linalg.norm(pl.pts[1] - pl.pts[0])
    t1 = (pl.pts[-1] - pl.pts[-2]) / np.linalg.norm(pl.pts[-1] - pl.pts[-2])
    assert contains_points(tails[0], (pl.pts[0] - 3.5 * t0)[None])[0]
    assert contains_points(tails[2], (pl.pts[-1] + 5.5 * t1)[None])[0]
    assert not contains_points(tails[2], (pl.pts[-1] + 7.0 * t1)[None])[0]
    # split side by side like chains
    wide = pl.tails(np.array([pl.length - 1.0]), np.array([pl.length + 4.0]), 2.5, offset=0.5, max_r=1.0)[0]
    assert len(wide) == 3 and wide[:, 4].max() <= 1.0 + SPLIT_OVERLAP + 1e-9


def test_polyline_set_matches_each_line():
    rng = np.random.default_rng(7)
    lines = []
    for i in range(5):
        t = np.linspace(0.0, 1.0, 60 + 20 * i)
        pts = np.column_stack([30.0 * t + 50.0 * i, 6.0 * np.sin((2.0 + i) * t) - 10.0 * i])
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        lines.append(Polyline(pts, s, 0.15))
    joined = PolylineSet()
    assert [joined.add(pl) for pl in lines] == list(range(5))
    n = 200
    which = rng.integers(0, 5, n)
    lengths = np.array([pl.length for pl in lines])[which]
    a = rng.uniform(-5.0, lengths + 5.0)
    b = a + rng.uniform(-3.0, 30.0, n)
    r = rng.uniform(0.3, 3.0, n)
    off = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(-2.0, 2.0, n))
    for max_r in (None, 1.0):
        many = joined.chains(which, a, b, r, offset=off, max_r=max_r)
        for i in range(n):
            one = lines[which[i]].chains(a[i:i + 1], b[i:i + 1], r[i:i + 1], offset=off[i:i + 1], max_r=max_r)[0]
            assert one.shape == many[i].shape and np.allclose(one, many[i])
