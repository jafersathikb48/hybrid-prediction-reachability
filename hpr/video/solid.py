"""Meshes whose faces know what they are made of, for ``blender_scene``."""

from __future__ import annotations

import math

import numpy as np

from .scenery import Mesh

WALL, PAINT, GLASS, METAL, RUBBER, LEAF, STONE, CLOTH, LAMP, TAIL = range(10)


class Solid(Mesh):
    """A ``Mesh`` that also remembers what each face is made of: set ``kind`` before adding faces."""

    def __init__(self, name: str, kind: int = WALL):
        super().__init__(name)
        self.kind = kind

    def corners(self, points, normals, colour) -> None:
        for (x, y, z), n in zip(points, normals):
            self.place.addData3(x, y, z)
            self.normal.addData3(*n)
            self.paint.addData4(*(min(1.0, max(0.0, c)) for c in colour[:3]), (self.kind + 0.5) / 255.0)

    def loft(self, sections, colour, close: bool = True) -> None:
        """A skin over cross-sections, each (n, 3) corners in the same order, counter-clockwise seen from the front
        (from +x); the first is the rear one. ``close`` adds the two ends."""
        rows = [np.asarray(s, dtype=float) for s in sections]
        n = len(rows[0])
        for p, q in zip(rows, rows[1:]):
            for i in range(n):
                j = (i + 1) % n
                self.face((p[i], q[i], q[j]), colour)
                self.face((p[i], q[j], p[j]), colour)
        if close:
            self.face(rows[0][::-1], colour)
            self.face(rows[-1], colour)

    def ball(self, at, r, colour, rows: int = 8, cols: int = 14) -> None:
        """An ellipsoid with the half axes ``r``."""
        at, r = np.asarray(at, dtype=float), np.broadcast_to(np.asarray(r, dtype=float), 3)
        t, u = np.linspace(0.0, math.pi, rows + 1), np.arange(cols) * 2.0 * math.pi / cols
        p = np.stack([np.sin(t)[:, None] * np.cos(u), np.sin(t)[:, None] * np.sin(u),
                      np.repeat(np.cos(t)[:, None], cols, axis=1)], axis=2) * r + at
        for i in range(rows):
            for j in range(cols):
                k = (j + 1) % cols
                if i:
                    self.face((p[i, j], p[i + 1, j], p[i, k]), colour)
                if i < rows - 1:
                    self.face((p[i, k], p[i + 1, j], p[i + 1, k]), colour)

    def attach(self, parent):
        return parent.attachNewNode(self.node())


def limb(mesh: Solid, a, b, r0: float, r1: float, sides: int = 7, colour=(0.36, 0.30, 0.24)) -> None:
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, (1.0, 0.0, 0.0) if abs(d[0]) < 0.8 else (0.0, 1.0, 0.0))
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    t = np.arange(sides) * 2.0 * math.pi / sides
    ring = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
    for k in range(sides):
        m = (k + 1) % sides
        mesh.face((a + r0 * ring[k], a + r0 * ring[m], b + r1 * ring[m], b + r1 * ring[k]), colour)


def rounded(x: float, half: float, z0: float, z1: float, corner: float = 0.12, n: int = 4, top: float | None = None):
    """An upright cross-section at ``x``: a box with round corners, ``half`` wide to each side (``top`` at its top)."""
    top = half if top is None else top
    out, r = [], min(corner, 0.49 * (z1 - z0), 0.95 * half)
    for cy, cz, a0 in ((half - r, z0 + r, -90.0), (top - r, z1 - r, 0.0), (-top + r, z1 - r, 90.0), (-half + r, z0 + r, 180.0)):
        for a in np.radians(np.linspace(a0, a0 + 90.0, n + 1)):
            out.append((x, cy + r * math.cos(a), cz + r * math.sin(a)))
    return np.array(out)


__all__ = ["Solid", "limb", "rounded"]
