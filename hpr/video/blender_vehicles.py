"""The vehicles of Indian streets for which there is no model file: motorcycles, auto rickshaws, buses, lorries.

Each is built around its middle, x forward, y to the left, wheels on z = 0.
"""

from __future__ import annotations

import math

import numpy as np

from .solid import CLOTH, GLASS, LAMP, METAL, PAINT, RUBBER, TAIL, Solid, limb, rounded

SKIN, HAIR, BLACK = (0.42, 0.27, 0.18), (0.04, 0.035, 0.03), (0.04, 0.04, 0.04)
SHIRTS = ((0.80, 0.80, 0.78), (0.25, 0.42, 0.65), (0.55, 0.12, 0.12), (0.20, 0.42, 0.30), (0.70, 0.55, 0.22),
          (0.50, 0.52, 0.55), (0.35, 0.25, 0.45), (0.72, 0.66, 0.55))
TROUSERS = ((0.12, 0.13, 0.17), (0.20, 0.24, 0.34), (0.32, 0.28, 0.22), (0.08, 0.08, 0.09))


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def _wheel(m: Solid, x: float, y: float, r: float, width: float, rim=(0.55, 0.55, 0.57)) -> None:
    n, h = 24, width / 2.0
    a = np.arange(n) * 2.0 * math.pi / n

    def ring(q, off):
        return np.column_stack([x + q * np.cos(a), np.full(n, y + off), r + q * np.sin(a)])

    def skin(p, q, colour):
        for i in range(n):
            j = (i + 1) % n
            m.face((p[i], p[j], q[j], q[i]), colour)

    m.kind = RUBBER
    rows = [(0.70 * r, -h), (0.94 * r, -h), (r, -0.6 * h), (r, 0.6 * h), (0.94 * r, h), (0.70 * r, h)]
    for (q0, o0), (q1, o1) in zip(rows, rows[1:]):
        skin(ring(q0, o0), ring(q1, o1), (0.10, 0.10, 0.10))
    m.kind = METAL
    for s in (-1.0, 1.0):
        skin(ring(0.70 * r, s * h)[::int(s)], ring(0.12 * r, 0.55 * s * h)[::int(s)], rim)
        m.face(ring(0.12 * r, 0.55 * s * h)[::int(-s)], rim)


def _person(m: Solid, hip, rng, hands=None, feet=None, lean: float = 0.12, helmet: bool = False) -> None:
    """Someone sitting with the hip at ``hip``; ``hands`` and ``feet`` are places (x, y, z), y for the left side."""
    hip, shirt, legs = np.asarray(hip, dtype=float), _pick(rng, SHIRTS), _pick(rng, TROUSERS)
    m.kind = CLOTH
    chest = hip + (0.45 * lean, 0.0, 0.32)
    neck = hip + (lean, 0.0, 0.54)
    a = np.arange(12) * 2.0 * math.pi / 12
    rows = []
    for p, rx, ry in ((hip - (0.0, 0.0, 0.08), 0.12, 0.17), (hip + (0.0, 0.0, 0.05), 0.13, 0.175), (chest, 0.13, 0.20),
                      (neck - (0.0, 0.0, 0.07), 0.10, 0.19), (neck, 0.05, 0.07)):
        rows.append(np.column_stack([p[0] + rx * np.cos(a), p[1] + ry * np.sin(a), np.full(12, p[2])]))
    for p, q in zip(rows, rows[1:]):
        for i in range(12):
            j = (i + 1) % 12
            m.face((p[i], p[j], q[j], q[i]), shirt)
    limb(m, neck - (0.0, 0.0, 0.03), neck + (0.02, 0.0, 0.10), 0.05, 0.05, 8, SKIN)
    head = neck + (0.03, 0.0, 0.20)
    if helmet:
        m.kind = PAINT
        m.ball(head + (0.0, 0.0, 0.02), (0.145, 0.125, 0.145), _pick(rng, (BLACK, (0.5, 0.05, 0.05), (0.6, 0.6, 0.6), (0.05, 0.1, 0.3))))
        m.kind = GLASS
        m.ball(head + (0.05, 0.0, 0.015), (0.105, 0.105, 0.06), (0.05, 0.05, 0.06))
    else:
        m.ball(head, (0.10, 0.08, 0.12), SKIN)
        m.ball(head + (-0.02, 0.0, 0.035), (0.105, 0.09, 0.105), HAIR)
    for s in (1.0, -1.0):
        side = np.array([1.0, s, 1.0])
        shoulder = neck + (0.0, 0.18 * s, -0.09)
        m.kind = CLOTH
        if hands is not None:
            hand = np.asarray(hands) * side
            elbow = (shoulder + hand) / 2.0 + (-0.05, 0.06 * s, -0.10)
            limb(m, shoulder, elbow, 0.055, 0.045, 8, shirt)
            limb(m, elbow, hand, 0.04, 0.033, 8, SKIN)
        if feet is not None:
            foot = np.asarray(feet) * side
            knee = np.array([max(hip[0] + 0.38, foot[0] + 0.02), foot[1] * 0.95, hip[2] + 0.02])
            limb(m, hip + (0.0, 0.10 * s, 0.0), knee, 0.09, 0.065, 8, legs)
            limb(m, knee, foot + (0.0, 0.0, 0.06), 0.062, 0.045, 8, legs)
            m.kind = RUBBER
            m.ball(foot + (0.06, 0.0, 0.02), (0.13, 0.05, 0.045), BLACK, 5, 8)


def two_wheeler(length: float, width: float, rng) -> Solid:
    return (_scooter if rng.random() < 0.35 else _motorcycle)(length, width, rng)


def _motorcycle(length: float, width: float, rng) -> Solid:
    m, f = Solid("two_wheeler"), length / 2.0
    paint = _pick(rng, ((0.45, 0.02, 0.03), (0.04, 0.04, 0.05), (0.03, 0.08, 0.32), (0.45, 0.45, 0.47), (0.06, 0.06, 0.07)))
    front, rear, r = f - 0.30, -f + 0.32, 0.30
    _wheel(m, front, 0.0, r, 0.08)
    _wheel(m, rear, 0.0, r, 0.10)
    head = np.array([front - 0.27, 0.0, 0.92])
    m.kind = METAL
    for s in (-0.07, 0.07):
        limb(m, np.array([front, s, r]), head + (0.0, s, 0.05), 0.022, 0.026, 7, (0.6, 0.6, 0.62))
        limb(m, np.array([rear, s * 1.5, r]), np.array([rear + 0.18, s * 1.4, 0.74]), 0.025, 0.025, 6, (0.5, 0.1, 0.1))
        limb(m, np.array([rear, s, r]), np.array([0.0, s, 0.36]), 0.02, 0.02, 6, BLACK)
    limb(m, np.array([-0.05, -0.12, 0.30]), np.array([rear - 0.1, -0.16, 0.36]), 0.03, 0.045, 8, (0.55, 0.55, 0.57))
    m.ball((0.08, 0.0, 0.42), (0.20, 0.13, 0.17), (0.28, 0.28, 0.29), 6, 10)
    m.ball((0.16, 0.0, 0.58), (0.10, 0.09, 0.12), (0.35, 0.35, 0.36), 6, 8)
    for s in (-1.0, 1.0):
        limb(m, head + (-0.02, 0.0, 0.08), head + (-0.14, 0.33 * s, 0.13), 0.014, 0.018, 6, BLACK)
        limb(m, head + (-0.10, 0.22 * s, 0.10), head + (-0.10, 0.27 * s, 0.30), 0.006, 0.006, 4, BLACK)
        m.ball(head + (-0.10, 0.29 * s, 0.32), (0.015, 0.06, 0.04), BLACK, 5, 8)
    m.kind = PAINT
    m.ball((0.17, 0.0, 0.83), (0.27, 0.14, 0.13), paint)
    for s in (-1.0, 1.0):
        m.ball((-0.32, 0.11 * s, 0.66), (0.24, 0.035, 0.10), paint, 6, 10)
    m.loft([rounded(x, h, z, z + 0.10, 0.04, 2) for x, h, z in ((rear - 0.22, 0.05, 0.86), (rear + 0.0, 0.09, 0.80), (-0.3, 0.10, 0.72))], paint)
    m.ball((front - 0.02, 0.0, r + 0.30), (0.26, 0.06, 0.035), paint, 5, 10)
    m.kind = RUBBER
    m.loft([rounded(x, h, z, z + 0.09, 0.04, 2) for x, h, z in ((rear - 0.05, 0.10, 0.87), (-0.35, 0.13, 0.82), (0.0, 0.11, 0.81))], BLACK)
    limb(m, np.array([rear - 0.20, 0.0, 0.78]), np.array([rear - 0.30, 0.0, 0.50]), 0.05, 0.06, 6, BLACK)
    m.kind = PAINT
    m.ball(head + (0.10, 0.0, 0.0), (0.09, 0.09, 0.10), paint, 6, 10)
    m.kind = LAMP
    m.ball(head + (0.15, 0.0, 0.0), (0.05, 0.07, 0.075), (0.9, 0.9, 0.85), 6, 10)
    m.kind = TAIL
    m.ball((rear - 0.26, 0.0, 0.88), (0.03, 0.07, 0.035), (0.6, 0.02, 0.02), 5, 8)
    m.kind = PAINT
    m.box((rear - 0.34, -0.10, 0.56), (rear - 0.33, 0.10, 0.66), (0.75, 0.75, 0.72))
    _riders(m, rng, (-0.18, 0.0, 0.96), head + (-0.14, 0.31, 0.15), (0.05, 0.20, 0.28), -0.46)
    return m


def _scooter(length: float, width: float, rng) -> Solid:
    m, f = Solid("two_wheeler"), length / 2.0
    paint = _pick(rng, ((0.70, 0.70, 0.68), (0.40, 0.03, 0.04), (0.10, 0.16, 0.30), (0.30, 0.30, 0.32), (0.04, 0.04, 0.05)))
    front, rear = f - 0.28, -f + 0.30
    _wheel(m, front, 0.0, 0.23, 0.10, BLACK)
    _wheel(m, rear, 0.0, 0.23, 0.10, BLACK)
    m.kind = PAINT
    m.loft([rounded(x, h, a, b, 0.09, 3) for x, h, a, b in (
        (rear - 0.24, 0.07, 0.62, 0.78), (rear - 0.05, 0.17, 0.42, 0.80), (rear + 0.22, 0.19, 0.30, 0.78), (-0.12, 0.15, 0.26, 0.74))], paint)
    m.box((-0.15, -0.17, 0.24), (0.32, 0.17, 0.30), (0.10, 0.10, 0.10))
    m.loft([rounded(x, h, a, b, 0.05, 3) for x, h, a, b in ((0.28, 0.20, 0.28, 0.92), (0.36, 0.20, 0.34, 0.94), (0.44, 0.10, 0.50, 0.90))], paint)
    m.ball((front, 0.0, 0.42), (0.24, 0.08, 0.07), paint, 6, 10)
    m.ball((0.32, 0.0, 1.02), (0.11, 0.15, 0.09), paint, 6, 10)
    m.kind = METAL
    limb(m, np.array([front, 0.0, 0.23]), np.array([0.34, 0.0, 0.95]), 0.03, 0.03, 7, (0.3, 0.3, 0.3))
    for s in (-1.0, 1.0):
        limb(m, np.array([0.30, 0.0, 1.03]), np.array([0.22, 0.32 * s, 1.06]), 0.016, 0.018, 6, BLACK)
        limb(m, np.array([0.27, 0.2 * s, 1.05]), np.array([0.27, 0.26 * s, 1.25]), 0.006, 0.006, 4, BLACK)
        m.ball((0.27, 0.28 * s, 1.27), (0.015, 0.06, 0.04), BLACK, 5, 8)
    m.kind = RUBBER
    m.loft([rounded(x, h, 0.77, z, 0.05, 2) for x, h, z in ((rear - 0.2, 0.09, 0.85), (rear + 0.1, 0.15, 0.88), (-0.10, 0.12, 0.85))], BLACK)
    m.kind = LAMP
    m.ball((0.42, 0.0, 1.02), (0.03, 0.07, 0.05), (0.9, 0.9, 0.85), 5, 8)
    m.kind = TAIL
    m.ball((rear - 0.23, 0.0, 0.70), (0.03, 0.09, 0.04), (0.6, 0.02, 0.02), 5, 8)
    m.kind = PAINT
    m.box((rear - 0.27, -0.10, 0.48), (rear - 0.26, 0.10, 0.58), (0.75, 0.75, 0.72))
    _riders(m, rng, (-0.25, 0.0, 0.95), (0.20, 0.30, 1.08), (0.18, 0.13, 0.31), -0.55)
    return m


def _riders(m: Solid, rng, hip, hands, feet, behind: float) -> None:
    _person(m, hip, rng, hands, feet, 0.14, rng.random() < 0.7)
    if rng.random() < 0.35:
        x = behind - 0.05
        _person(m, (x, 0.0, hip[2] + 0.03), rng, (x + 0.24, 0.17, hip[2] + 0.12), (x + 0.22, 0.20, 0.36), 0.05, rng.random() < 0.35)


def auto_rickshaw(length: float, width: float, rng) -> Solid:
    m, f, w = Solid("auto_rickshaw"), length / 2.0, width / 2.0
    yellow = np.array((0.88, 0.62, 0.04)) * rng.uniform(0.85, 1.0)
    hood = yellow if rng.random() < 0.55 else np.array((0.05, 0.05, 0.05))
    for y in (-w + 0.10, w - 0.10):
        _wheel(m, -f + 0.52, y, 0.23, 0.11)
    _wheel(m, f - 0.30, 0.0, 0.23, 0.11)
    m.kind = PAINT
    # the tub, and the narrow front with its mudguard
    m.loft([rounded(x, h, a, b, 0.10) for x, h, a, b in ((-f, 0.90 * w, 0.42, 1.00), (-f + 0.12, w, 0.34, 1.05),
                                                         (-f + 0.75, w, 0.30, 1.05), (-f + 0.85, w, 0.30, 0.52))], yellow)
    m.loft([rounded(x, h, a, b, 0.05) for x, h, a, b in ((-f + 0.80, w, 0.30, 0.42), (f - 0.85, w, 0.30, 0.42),
                                                         (f - 0.62, 0.80 * w, 0.32, 0.46))], (0.10, 0.10, 0.10))
    m.loft([rounded(x, h, a, b, 0.08) for x, h, a, b in ((f - 0.72, 0.88 * w, 0.36, 1.02), (f - 0.50, 0.72 * w, 0.40, 1.04),
                                                         (f - 0.26, 0.45 * w, 0.48, 0.98), (f - 0.12, 0.26 * w, 0.56, 0.86))], yellow)
    m.ball((f - 0.27, 0.0, 0.46), (0.30, 0.12, 0.09), yellow, 6, 12)
    # the hood on its posts
    m.kind = CLOTH if hood[0] < 0.1 else PAINT
    m.loft([rounded(x, h, a, b, 0.16) for x, h, a, b in (
        (-f + 0.02, 0.84 * w, 1.42, 1.58), (-f + 0.20, 0.93 * w, 1.48, 1.72), (-0.1, 0.95 * w, 1.60, 1.80),
        (f - 0.95, 0.90 * w, 1.60, 1.76), (f - 0.72, 0.84 * w, 1.60, 1.68))], hood)
    m.loft([rounded(x, h, 1.0, 1.60, 0.06) for x, h in ((-f + 0.02, 0.86 * w), (-f + 0.10, 0.92 * w))], hood)
    for s in (-1.0, 1.0):
        m.face([(-f + 0.08, s * 0.93 * w, 1.0), (-f + 0.62, s * 0.95 * w, 1.0), (-f + 0.48, s * 0.93 * w, 1.62),
                (-f + 0.10, s * 0.90 * w, 1.60)][::int(-s)], hood)
        limb(m, np.array([f - 0.52, s * 0.72 * w, 1.0]), np.array([f - 0.74, s * 0.84 * w, 1.66]), 0.022, 0.022, 6, BLACK)
        limb(m, np.array([-0.18, s * 0.95 * w, 0.42]), np.array([-0.18, s * 0.93 * w, 1.64]), 0.016, 0.016, 6, BLACK)
        m.kind = METAL
        limb(m, np.array([f - 0.52, s * 0.72 * w, 1.1]), np.array([f - 0.50, s * (w + 0.10), 1.18]), 0.008, 0.008, 4, BLACK)
        m.ball((f - 0.50, s * (w + 0.12), 1.2), (0.015, 0.06, 0.08), BLACK, 5, 8)
        m.kind = CLOTH if hood[0] < 0.1 else PAINT
    m.kind = GLASS
    m.face(((-f + 0.0, 0.42 * w, 1.18), (-f + 0.0, -0.42 * w, 1.18), (-f + 0.0, -0.42 * w, 1.42), (-f + 0.0, 0.42 * w, 1.42)), (0.10, 0.12, 0.13))
    for s in (1, -1):
        m.face(((f - 0.52, -0.70 * w, 1.03), (f - 0.52, 0.70 * w, 1.03), (f - 0.73, 0.80 * w, 1.62), (f - 0.73, -0.80 * w, 1.62))[::s],
               (0.16, 0.18, 0.19))
    m.kind = LAMP
    m.ball((f - 0.14, 0.0, 0.76), (0.05, 0.09, 0.09), (0.9, 0.9, 0.85), 6, 12)
    m.kind = TAIL
    for s in (-1.0, 1.0):
        m.box((-f - 0.02, s * 0.72 * w - 0.06, 0.72), (-f + 0.05, s * 0.72 * w + 0.06, 0.86), (0.6, 0.03, 0.02))
    m.kind = PAINT
    m.box((-f - 0.015, -0.22, 0.52), (-f + 0.02, 0.22, 0.64), (0.80, 0.62, 0.05))
    m.kind = RUBBER
    m.box((-f - 0.06, -0.85 * w, 0.36), (-f + 0.05, 0.85 * w, 0.44), (0.06, 0.06, 0.06))
    m.kind = CLOTH
    seat = _pick(rng, ((0.25, 0.05, 0.05), (0.08, 0.10, 0.16), (0.12, 0.12, 0.12)))
    m.box((-f + 0.55, -0.85 * w, 0.42), (-f + 1.02, 0.85 * w, 0.74), seat)
    m.box((0.10, -0.30, 0.42), (0.42, 0.30, 0.76), seat)
    _person(m, (0.24, 0.0, 0.82), rng, (f - 0.62, 0.25, 1.02), (f - 0.72, 0.14, 0.44), 0.05)
    for y in (-0.32, 0.30):
        if rng.random() < 0.55:
            _person(m, (-f + 0.80, y, 0.80), rng, (-f + 1.05, y * 0.0 + 0.16, 0.9), None, -0.05)
    return m


def _arch(m: Solid, x: float, y: float, r: float, side: float) -> None:
    a = np.radians(np.linspace(0.0, 180.0, 13))
    p = [(x + r * math.cos(t), y, 0.42 + r * math.sin(t)) for t in a]
    m.face(p[::int(-side)], (0.02, 0.02, 0.02), (0.0, side, 0.0))


def bus(length: float, width: float, rng) -> Solid:
    """A town bus: open windows with bars, a big number board, some dirt."""
    m, f, w = Solid("bus", PAINT), length / 2.0, width / 2.0
    main, band = _pick(rng, (((0.42, 0.04, 0.05), (0.78, 0.74, 0.62)), ((0.05, 0.20, 0.42), (0.78, 0.79, 0.79)),
                             ((0.06, 0.30, 0.17), (0.80, 0.77, 0.48)), ((0.62, 0.60, 0.55), (0.30, 0.08, 0.30))))
    m.loft([rounded(x, h, 0.42, 1.42, 0.10) for x, h in ((-f, 0.93 * w), (-f + 0.12, w), (f - 0.25, w), (f, 0.90 * w))], main)
    m.loft([rounded(x, h, 1.42, 1.52, 0.02) for x, h in ((-f + 0.01, 0.93 * w), (-f + 0.12, w + 0.01), (f - 0.25, w + 0.01), (f - 0.02, 0.90 * w))], band)
    m.loft([rounded(x, h, a, b, 0.22) for x, h, a, b in ((-f + 0.04, 0.88 * w, 2.42, 2.95), (-f + 0.25, w, 2.36, 3.05),
                                                         (f - 0.45, w, 2.36, 3.05), (f - 0.10, 0.88 * w, 2.42, 2.92))], main)
    m.kind = GLASS
    m.loft([rounded(x, h, 1.45, 2.45, 0.05) for x, h in ((-f + 0.06, 0.88 * w), (-f + 0.14, 0.95 * w), (f - 0.36, 0.95 * w), (f - 0.12, 0.86 * w))],
           (0.10, 0.12, 0.13))
    m.kind = PAINT
    for s in (-1.0, 1.0):
        for x in np.arange(-f + 0.12, f - 0.3, 1.18):
            m.box((x, min(s * 0.94 * w, s * w), 1.5), (x + 0.12, max(s * 0.94 * w, s * w), 2.42), band)
        m.kind = METAL
        for z in (1.68, 1.84):
            m.box((-f + 0.2, min(s * 0.955 * w, s * 0.965 * w), z), (f - 0.5, max(s * 0.955 * w, s * 0.965 * w), z + 0.02), (0.5, 0.5, 0.5))
        m.kind = PAINT
        m.box((-f + 0.1, min(s * w, s * (w + 0.012)), 0.95), (f - 0.3, max(s * w, s * (w + 0.012)), 1.10), band)
        for x in (-f + 2.4, f - 2.5):
            m.kind = RUBBER
            _arch(m, x, s * (w + 0.016), 0.60, s)
            _wheel(m, x, s * (w - 0.13), 0.47, 0.28, (0.35, 0.34, 0.32))
        m.kind = PAINT
        m.box((-f - 0.01, s * 0.72 * w - 0.03, 1.5), (-f + 0.10, s * 0.72 * w + 0.03, 2.42), band)
        m.kind = TAIL
        m.box((-f - 0.03, s * 0.78 * w - 0.10, 0.80), (-f + 0.05, s * 0.78 * w + 0.10, 1.12), (0.6, 0.03, 0.02))
        m.kind = LAMP
        m.ball((f - 0.02, s * 0.68 * w, 0.85), (0.06, 0.13, 0.13), (0.9, 0.9, 0.85), 6, 12)
        m.kind = METAL
        limb(m, np.array([f - 0.15, s * 0.9 * w, 2.4]), np.array([f + 0.18, s * (w + 0.12), 2.1]), 0.015, 0.015, 5, BLACK)
        m.ball((f + 0.18, s * (w + 0.14), 1.95), (0.03, 0.09, 0.17), BLACK, 6, 8)
        m.kind = PAINT
    m.box((-f - 0.05, -0.92 * w, 0.40), (-f + 0.04, 0.92 * w, 0.62), (0.16, 0.16, 0.16))
    m.box((f - 0.04, -0.92 * w, 0.38), (f + 0.06, 0.92 * w, 0.62), (0.16, 0.16, 0.16))
    m.box((-f - 0.02, -0.26, 0.66), (-f + 0.02, 0.26, 0.80), (0.80, 0.62, 0.05))
    for x, out in ((-f - 0.01, -1), (f - 0.07, 1)):                 # number boards
        m.box((x - 0.04, -0.62 * w, 2.50), (x + 0.04, 0.62 * w, 2.80), (0.04, 0.04, 0.04))
        m.kind = LAMP
        m.box((x - 0.045, -0.40 * w, 2.56), (x + 0.045, 0.40 * w, 2.74), (0.75, 0.42, 0.05))
        m.kind = PAINT
    return m


def lorry(length: float, width: float, rng) -> Solid:
    m, f, w = Solid("lorry", PAINT), length / 2.0, width / 2.0
    cab = _pick(rng, ((0.75, 0.33, 0.03), (0.48, 0.06, 0.05), (0.06, 0.18, 0.38), (0.74, 0.62, 0.12)))
    load = _pick(rng, ((0.42, 0.24, 0.10), (0.14, 0.24, 0.34), (0.40, 0.09, 0.06)))
    m.box((-f + 0.05, -0.45, 0.58), (f - 0.3, 0.45, 0.86), (0.07, 0.07, 0.07))
    front = f - 2.05
    m.box((-f, -w, 0.95), (front, w, 1.05), tuple(0.6 * v for v in load))
    for s in (-1.0, 1.0):
        y0, y1 = sorted((s * w, s * (w - 0.06)))
        m.box((-f, y0, 1.05), (front, y1, 2.35), load)
        y0, y1 = sorted((s * w, s * (w + 0.05)))
        for x in np.arange(-f, front - 0.05, 0.62):
            m.box((x, y0, 0.98), (x + 0.09, y1, 2.38), tuple(0.75 * v for v in load))
        for z in (1.35, 1.80, 2.28):
            m.box((-f, y0, z), (front, (y0 + y1) / 2 if s > 0 else y1, z + 0.07), (0.70, 0.55, 0.12))
    m.box((-f, -w, 1.05), (-f + 0.06, w, 2.35), load)
    for y in np.linspace(-w, w - 0.09, 5):
        m.box((-f - 0.05, y, 0.98), (-f, y + 0.09, 2.38), tuple(0.75 * v for v in load))
    m.kind = CLOTH                                       # the tarpaulin over the load
    m.loft([rounded(x, 1.01 * w, 2.0, z, 0.35) for x, z in ((-f + 0.03, 2.62), (-f + 1.5, 2.90), (front - 1.2, 2.84), (front - 0.05, 2.66))],
           _pick(rng, ((0.08, 0.16, 0.30), (0.30, 0.30, 0.26), (0.10, 0.20, 0.13))))
    m.kind = PAINT
    m.loft([rounded(x, h, a, b, 0.14) for x, h, a, b in ((front + 0.10, 0.96 * w, 0.55, 2.72), (f - 0.75, 0.96 * w, 0.55, 2.74),
                                                         (f - 0.25, 0.94 * w, 0.55, 2.50), (f - 0.10, 0.92 * w, 0.55, 1.62), (f, 0.90 * w, 0.58, 1.45))], cab)
    m.kind = GLASS
    m.face(((f - 0.09, -0.84 * w, 1.66), (f - 0.09, 0.84 * w, 1.66), (f - 0.235, 0.84 * w, 2.42), (f - 0.235, -0.84 * w, 2.42)), (0.10, 0.12, 0.13))
    for s in (-1.0, 1.0):
        y = s * (0.96 * w + 0.008)
        m.face([(f - 1.45, y, 1.62), (f - 0.55, y, 1.62), (f - 0.65, y, 2.35), (f - 1.45, y, 2.35)][::int(-s)], (0.08, 0.10, 0.11))
        m.kind = LAMP
        m.ball((f, s * 0.66 * w, 0.98), (0.05, 0.13, 0.13), (0.9, 0.9, 0.85), 6, 12)
        m.kind = TAIL
        m.box((-f - 0.05, s * 0.8 * w - 0.12, 0.72), (-f, s * 0.8 * w + 0.12, 0.88), (0.6, 0.03, 0.02))
        for x in (-f + 1.35, -f + 2.45, f - 1.25):
            _wheel(m, x, s * (w - 0.17), 0.48, 0.30, (0.45, 0.20, 0.08))
        m.kind = GLASS
    m.kind = PAINT
    m.box((-f - 0.04, -0.95 * w, 0.52), (-f + 0.05, 0.95 * w, 0.66), (0.80, 0.62, 0.08))
    m.box((-f - 0.055, -0.30, 0.70), (-f - 0.03, 0.30, 0.86), (0.80, 0.62, 0.05))
    m.box((f - 0.04, -0.92 * w, 0.45), (f + 0.08, 0.92 * w, 0.66), (0.72, 0.70, 0.66))
    return m


BUILT = {2.0: two_wheeler, 2.8: auto_rickshaw, 8.5: lorry, 11.0: bus}        # by length, as in ``hpr.env.traffic``


__all__ = ["BUILT"]
