"""What stands beside a real road: flyovers, footpaths, trees, water, name boards, and the vehicles of Indian traffic.

``Scenery`` reads the file ``scripts/overture_to_net.py`` writes beside a network. Positions and names come
from the map. What maps do not hold is made up: the heights and piers of flyovers, single trees, and the look
of vehicles and boards.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter, Material,
                          Texture, Triangulator)
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon

from .hud import font

DECK = {1: 9.5, 2: 16.0}             # m, height of the road on a flyover, by its level in the map
SLOPE = 0.05                         # of its ramps
THICK = 1.2                          # m
CONCRETE, ASPHALT, PAVING = (0.62, 0.61, 0.58), (0.24, 0.24, 0.26), (0.60, 0.57, 0.53)
LEAVES = ((0.13, 0.30, 0.09), (0.18, 0.36, 0.11), (0.22, 0.38, 0.14), (0.12, 0.26, 0.10))
BOARDS = (((178, 24, 32), (255, 255, 255)), ((18, 60, 130), (255, 255, 255)), ((250, 200, 30), (30, 20, 20)),
          ((14, 100, 62), (255, 255, 255)), ((245, 245, 240), (160, 20, 30)), ((240, 110, 20), (255, 255, 255)),
          ((70, 25, 90), (255, 230, 120)))


@dataclass
class Scenery:
    """The surroundings of a network, in its coordinates."""

    elevated: list = field(default_factory=list)     # (n, 3) middle of the roadway of a flyover, and its width
    places: list = field(default_factory=list)       # x, y, name, kind
    water: list = field(default_factory=list)        # shapely polygons
    green: list = field(default_factory=list)

    @staticmethod
    def load(path) -> "Scenery":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        areas = {k: [p for p in (Polygon(q).buffer(0) for q in d[k]) if not p.is_empty] for k in ("water", "green")}
        return Scenery(flyovers(d["elevated"]), [(p["at"][0], p["at"][1], p["name"], p["kind"]) for p in d["places"]], **areas)


def flyovers(roads: list[dict]) -> list[tuple[np.ndarray, float]]:
    """Heights for elevated roads: level in the middle, sloping down at every end that meets no other one."""
    lines = [LineString(r["line"]) for r in roads]
    out = []
    for k, (line, r) in enumerate(zip(lines, roads)):
        s = np.append(np.arange(0.0, line.length, 6.0), line.length)
        top = np.full(len(s), DECK.get(r["level"], DECK[2]))
        for end, away in ((Point(line.coords[0]), s), (Point(line.coords[-1]), line.length - s)):
            if not any(o.distance(end) < 4.0 for j, o in enumerate(lines) if j != k):
                top = np.minimum(top, 0.15 + SLOPE * away)
        out.append((np.column_stack([[line.interpolate(q).coords[0][:2] for q in s], top]), float(r["width"])))
    return out


class Mesh:
    """Coloured faces that are lit and throw shadows, collected into one node."""

    def __init__(self, name: str):
        self.name, self.n = name, 0
        self.data = GeomVertexData(name, GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
        self.place, self.normal, self.paint = (GeomVertexWriter(self.data, w) for w in ("vertex", "normal", "color"))
        self.faces = GeomTriangles(Geom.UHStatic)

    def face(self, corners, colour, normal=None) -> None:
        """A flat convex face, counter-clockwise from outside."""
        p = np.asarray(corners, dtype=float)
        if normal is None:
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            size = np.linalg.norm(normal)
            if size < 1e-9:
                return
            normal = normal / size
        self.corners(p, [normal] * len(p), colour)
        for k in range(1, len(p) - 1):
            self.faces.addVertices(self.n, self.n + k, self.n + k + 1)
        self.n += len(p)

    def corners(self, points, normals, colour) -> None:
        for (x, y, z), n in zip(points, normals):
            self.place.addData3(x, y, z)
            self.normal.addData3(*n)
            self.paint.addData4(*colour, 1.0)

    def box(self, lo, hi, colour) -> None:
        (a, b, c), (d, e, f) = lo, hi
        for q in (((a, b, c), (a, e, c), (d, e, c), (d, b, c)), ((a, b, f), (d, b, f), (d, e, f), (a, e, f)),
                  ((a, b, c), (d, b, c), (d, b, f), (a, b, f)), ((d, e, c), (a, e, c), (a, e, f), (d, e, f)),
                  ((d, b, c), (d, e, c), (d, e, f), (d, b, f)), ((a, e, c), (a, b, c), (a, b, f), (a, e, f))):
            self.face(q, colour)

    def side_view(self, outline, y0: float, y1: float, colour) -> None:
        """A body from its outline seen from its right-hand side (x forward, z up), ``y0`` to ``y1`` wide."""
        p = np.asarray(outline, dtype=float)
        if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0.0:
            p = p[::-1]
        for (x0, z0), (x1, z1) in zip(p, np.roll(p, -1, axis=0)):
            self.face(((x1, y0, z1), (x0, y0, z0), (x0, y1, z0), (x1, y1, z1)), colour)
        cut = Triangulator()
        for x, z in p:
            cut.addPolygonVertex(cut.addVertex(x, z))
        cut.triangulate()
        tri = [(cut.getTriangleV0(i), cut.getTriangleV1(i), cut.getTriangleV2(i)) for i in range(cut.getNumTriangles())]
        for y, turn in ((y0, 1), (y1, -1)):
            for t in tri:
                self.face([(p[i][0], y, p[i][1]) for i in t[::turn]], colour, (0.0, -float(turn), 0.0))

    def wheel(self, x: float, y: float, radius: float, width: float) -> None:
        a = np.arange(14) * 2.0 * math.pi / 14
        ring = np.column_stack([x + radius * np.cos(a), radius + radius * np.sin(a)])
        self.side_view(ring, y - width / 2.0, y + width / 2.0, (0.05, 0.05, 0.05))
        hub = np.column_stack([x + 0.5 * radius * np.cos(a), radius + 0.5 * radius * np.sin(a)])
        self.side_view(hub, y - width / 2.0 - 0.01, y + width / 2.0 + 0.01, (0.5, 0.5, 0.52))

    def slab(self, area, z0: float, z1: float, colour) -> None:
        """A shapely area as a slab with sides."""
        for part in getattr(area, "geoms", [area]):
            if part.is_empty or part.geom_type != "Polygon":
                continue
            cut, points = Triangulator(), []

            def add(p):
                points.append((p[0], p[1], z1))
                return cut.addVertex(p[0], p[1])

            for p in part.exterior.coords[:-1]:
                cut.addPolygonVertex(add(p))
            for ring in part.interiors:
                cut.beginHole()
                for p in ring.coords[:-1]:
                    cut.addHoleVertex(add(p))
            cut.triangulate()
            self.corners(points, [(0.0, 0.0, 1.0)] * len(points), colour)
            for i in range(cut.getNumTriangles()):
                self.faces.addVertices(self.n + cut.getTriangleV0(i), self.n + cut.getTriangleV1(i),
                                       self.n + cut.getTriangleV2(i))
            self.n += len(points)
            for k, ring in enumerate((part.exterior, *part.interiors)):
                c = np.asarray(ring.coords)[:, :2]
                if ring.is_ccw != (k == 0):
                    c = c[::-1]
                for a, b in zip(c, c[1:]):
                    self.face(((*a, z0), (*b, z0), (*b, z1), (*a, z1)), tuple(0.8 * v for v in colour))

    def blob(self, x, y, z, rx, rz, colour, turn=0.0) -> None:
        """A rough ball, for the crown of a tree or a head."""
        rows, cols = 6, 10
        at = np.array([[(math.sin(math.pi * i / rows) * math.cos(turn + 2 * math.pi * j / cols),
                         math.sin(math.pi * i / rows) * math.sin(turn + 2 * math.pi * j / cols),
                         math.cos(math.pi * i / rows)) for j in range(cols)] for i in range(rows + 1)]).reshape(-1, 3)
        for p in at:                                     # lighter towards the sky
            c = tuple(v * (0.8 + 0.35 * max(p[2], -0.5)) for v in colour)
            self.corners([(x + rx * p[0], y + rx * p[1], z + rz * p[2])], [p], c)
        for i in range(rows):
            for j in range(cols):
                a, b = i * cols + j, i * cols + (j + 1) % cols
                self.faces.addVertices(self.n + a, self.n + a + cols, self.n + b + cols)
                self.faces.addVertices(self.n + a, self.n + b + cols, self.n + b)
        self.n += len(at)

    def node(self) -> GeomNode:
        geom = Geom(self.data)
        geom.addPrimitive(self.faces)
        node = GeomNode(self.name)
        node.addGeom(geom)
        return node

    def attach(self, parent):
        """Put it into the world, with a dull surface."""
        path = parent.attachNewNode(self.node())
        dull = Material()
        dull.setBaseColor((1.0, 1.0, 1.0, 1.0))
        dull.setRoughness(0.9)
        dull.setMetallic(0.0)
        path.setMaterial(dull)
        return path


# ---------------------------------------------------------------- roadside
def build_flyover(mesh: Mesh, line: np.ndarray, width: float, road, every: float = 30.0) -> None:
    """Roadway, parapets and piers; piers stand where they do not block the ground ``road``."""
    d = np.gradient(line[:, :2], axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    side = np.column_stack([-d[:, 1], d[:, 0]])

    def at(k, off, z):
        return (*(line[k, :2] + off * side[k]), line[k, 2] + z)

    room = [_room(line[k], side[k], width / 2.0, road) for k in range(len(line))]
    for k in range(len(line) - 1):
        n = k + 1
        if min(sum(room[k]), sum(room[n])) < 4.0:        # no place for it between the roads on the ground
            continue
        (r0, l0), (r1, l1) = room[k], room[n]
        mesh.face((at(k, -r0, 0), at(n, -r1, 0), at(n, l1, 0), at(k, l0, 0)), ASPHALT)
        mesh.face((at(k, l0, -THICK), at(n, l1, -THICK), at(n, -r1, -THICK), at(k, -r0, -THICK)), CONCRETE)
        for s, h0, h1 in ((-1, r0, r1), (1, l0, l1)):
            out, inn, out_n, inn_n = s * (h0 + 0.05), s * (h0 - 0.25), s * (h1 + 0.05), s * (h1 - 0.25)
            low = -THICK if line[k, 2] > 3.0 else -line[k, 2]      # a ramp near the ground has walls below it
            low_n = -THICK if line[k, 2] > 3.0 else -line[n, 2]
            mesh.face((at(k, out, low), at(n, out_n, low_n), at(n, out_n, 0.95), at(k, out, 0.95))[::-s], CONCRETE)
            mesh.face((at(k, inn, 0), at(n, inn_n, 0), at(n, inn_n, 0.95), at(k, inn, 0.95))[::s], CONCRETE)
            mesh.face((at(k, inn, 0.95), at(n, inn_n, 0.95), at(n, out_n, 0.95), at(k, out, 0.95))[::s], CONCRETE)
    drawn = [min(sum(room[k]), sum(room[k + 1])) >= 4.0 for k in range(len(line) - 1)]
    for k, (before, after) in enumerate(zip([False, *drawn], [*drawn, False])):
        if before == after or line[k, 2] > 3.0:
            continue
        r, l = room[k]                                   # the foot of a ramp is closed
        for a, b, top in ((-r - 0.05, l + 0.05, 0.0), (-r - 0.05, -r + 0.25, 0.95), (l - 0.25, l + 0.05, 0.95)):
            end = (at(k, a, -line[k, 2]), at(k, b, -line[k, 2]), at(k, b, top), at(k, a, top))
            mesh.face(end, CONCRETE)
            mesh.face(end[::-1], CONCRETE)
    way = LineString(line[:, :2])
    for s in np.arange(every / 2.0, way.length, every):
        for shift in (0.0, 5.0, -5.0, 10.0, -10.0):
            q = float(np.clip(s + shift, 0.0, way.length))
            x, y = way.interpolate(q).coords[0][:2]
            k = int(np.argmin(np.hypot(*(line[:, :2] - (x, y)).T)))
            if line[k, 2] < 6.6 or road.intersects(Point(x, y).buffer(1.2)):
                continue
            under = line[k, 2] - THICK
            mesh.slab(Point(x, y).buffer(0.9, quad_segs=4), 0.0, under - 1.4, CONCRETE)
            a, b = (x, y) + (0.42 * width) * side[k], (x, y) - (0.42 * width) * side[k]
            mesh.slab(LineString([a, b]).buffer(0.8, cap_style="flat"), under - 1.4, under, CONCRETE)
            break


def _room(place, side, half: float, road) -> tuple[float, float]:
    """How far a flyover can reach to its right and left: low ramps stay between the roads on the ground."""
    if place[2] - THICK > 4.0:
        return half, half
    if road.intersects(Point(place[:2])):
        return 0.0, 0.0
    out = []
    for s in (-1.0, 1.0):
        beam = LineString([place[:2], place[:2] + s * (half + 0.5) * side]).intersection(road)
        out.append(half if beam.is_empty else max(0.0, min(half, beam.distance(Point(place[:2])) - 0.5)))
    return out[0], out[1]


def build_tree(mesh: Mesh, x: float, y: float, rng) -> None:
    if rng.random() < 0.22:                              # a coconut palm
        h = rng.uniform(7.0, 10.5)
        mesh.slab(Point(x, y).buffer(0.16, quad_segs=1), 0.0, h, (0.36, 0.30, 0.23))
        for a in np.arange(9) * 2.0 * math.pi / 9 + rng.uniform(0, 1):
            c, s = math.cos(a), math.sin(a)
            tip, mid = (x + 2.9 * c, y + 2.9 * s, h - 1.1), (x + 1.6 * c, y + 1.6 * s, h + 0.55)
            for u in (-0.35, 0.35):
                edge = (mid[0] - u * s, mid[1] + u * c, mid[2] - 0.25)
                for q in (((x, y, h), edge, mid), (mid, edge, tip)):
                    mesh.face(q, (0.20, 0.36, 0.10), (0.0, 0.0, 1.0))
                    mesh.face(q[::-1], (0.14, 0.27, 0.08), (0.0, 0.0, 1.0))
        return
    size, leaf = rng.uniform(0.7, 1.25), np.array(LEAVES[int(rng.integers(len(LEAVES)))])
    mesh.slab(Point(x, y).buffer(0.2 * size, quad_segs=1), 0.0, 3.0 * size, (0.30, 0.22, 0.15))
    for _ in range(4):
        dx, dy = rng.uniform(-1.3, 1.3, 2) * size
        mesh.blob(x + dx, y + dy, rng.uniform(3.6, 5.0) * size, rng.uniform(1.5, 2.2) * size,
                  rng.uniform(1.2, 1.7) * size, leaf * rng.uniform(0.85, 1.15), rng.uniform(0, 1))


def landmark(name: str, kind: str):
    """The builder and the half size (m) of a building that is known by its shape, or None."""
    text = name.lower()
    if "clock tower" in text or "manikoondu" in text:
        return clock_tower, 2.6
    if kind == "hindu_place_of_worship" and any(w in text for w in ("temple", "kovil", "koil")):
        return temple_tower, 5.0
    if kind == "christian_place_of_worship" and "church" in text:
        return church, 6.0
    return None


def temple_tower(mesh: Mesh, x: float, y: float) -> None:
    """The stepped, painted tower over the gate of a South Indian temple."""
    colours = ((0.90, 0.72, 0.30), (0.25, 0.55, 0.60), (0.85, 0.45, 0.40), (0.55, 0.70, 0.35), (0.80, 0.55, 0.70))
    mesh.box((x - 5.0, y - 4.0, 0.0), (x + 5.0, y + 4.0, 5.0), (0.62, 0.54, 0.44))
    for s in (-1, 1):
        mesh.box((x - 1.4, y + s * 4.0 - 0.05, 0.0), (x + 1.4, y + s * 4.0 + 0.05, 3.8), (0.18, 0.10, 0.06))
    z = 5.0
    for k in range(6):
        w, d, h = 4.5 - 0.5 * k, 3.4 - 0.38 * k, 1.9 - 0.12 * k
        mesh.box((x - w - 0.2, y - d - 0.2, z), (x + w + 0.2, y + d + 0.2, z + 0.3), (0.93, 0.86, 0.68))
        mesh.box((x - w, y - d, z + 0.3), (x + w, y + d, z + h), colours[k % len(colours)])
        for at in np.linspace(-w + 0.5, w - 0.5, 7 - k // 2):      # the row of figures
            for s in (-1, 1):
                mesh.box((x + at - 0.2, y + s * d - 0.16, z + 0.3), (x + at + 0.2, y + s * d + 0.16, z + h - 0.35),
                         colours[(k + 2) % len(colours)])
        z += h
    mesh.box((x - 2.1, y - 1.2, z), (x + 2.1, y + 1.2, z + 1.0), (0.90, 0.72, 0.30))
    for at in (-1.5, -0.75, 0.0, 0.75, 1.5):
        mesh.blob(x + at, y, z + 1.35, 0.22, 0.45, (0.95, 0.75, 0.15))


def clock_tower(mesh: Mesh, x: float, y: float) -> None:
    stone, light = (0.80, 0.70, 0.52), (0.93, 0.90, 0.80)
    for r, z0, z1, colour in ((2.4, 0.0, 1.2, stone), (1.7, 1.2, 9.0, light), (2.0, 9.0, 9.4, stone),
                              (1.7, 9.4, 13.0, light), (2.1, 13.0, 13.4, stone), (1.2, 13.4, 14.8, light),
                              (0.6, 14.8, 16.0, stone)):
        mesh.box((x - r, y - r, z0), (x + r, y + r, z1), colour)
    a = np.arange(20) * 2.0 * math.pi / 20
    for turn in range(4):                                # a dial on every side, ten past ten
        c, s = math.cos(turn * math.pi / 2), math.sin(turn * math.pi / 2)

        def on(u, v, out, c=c, s=s):
            return x + out * c - u * s, y + out * s + u * c, 11.2 + v

        mesh.face([on(1.25 * math.cos(t), 1.25 * math.sin(t), 1.72) for t in a], (0.12, 0.12, 0.12), (c, s, 0.0))
        mesh.face([on(1.1 * math.cos(t), 1.1 * math.sin(t), 1.75) for t in a], (0.97, 0.97, 0.95), (c, s, 0.0))
        for angle, far in ((math.radians(30), 0.95), (math.radians(145), 0.65)):
            u, v = math.cos(angle), math.sin(angle)
            mesh.face((on(0.06 * v, -0.06 * u, 1.78), on(far * u + 0.04 * v, far * v - 0.04 * u, 1.78),
                       on(far * u - 0.04 * v, far * v + 0.04 * u, 1.78), on(-0.06 * v, 0.06 * u, 1.78)),
                      (0.05, 0.05, 0.05), (c, s, 0.0))


def church(mesh: Mesh, x: float, y: float) -> None:
    white, roof = (0.93, 0.92, 0.88), (0.55, 0.22, 0.16)
    mesh.box((x - 6.0, y - 3.5, 0.0), (x + 4.0, y + 3.5, 6.0), white)
    for q in (((x - 6, y - 3.8, 5.9), (x + 4, y - 3.8, 5.9), (x + 4, y, 9.0), (x - 6, y, 9.0)),
              ((x + 4, y + 3.8, 5.9), (x - 6, y + 3.8, 5.9), (x - 6, y, 9.0), (x + 4, y, 9.0))):
        mesh.face(q, roof)
    mesh.face(((x - 6, y + 3.5, 6), (x - 6, y - 3.5, 6), (x - 6, y, 9)), white)
    mesh.box((x + 3.0, y - 1.7, 0.0), (x + 6.0, y + 1.7, 12.0), white)
    top = (x + 4.5, y, 17.0)
    ring = [(x + 2.9, y - 1.8, 12.0), (x + 6.1, y - 1.8, 12.0), (x + 6.1, y + 1.8, 12.0), (x + 2.9, y + 1.8, 12.0)]
    for p, q in zip(ring, ring[1:] + ring[:1]):
        mesh.face((p, q, top), roof)
    mesh.box((x + 4.42, y - 0.08, 16.8), (x + 4.58, y + 0.08, 18.6), white)
    mesh.box((x + 4.42, y - 0.5, 17.8), (x + 4.58, y + 0.5, 17.96), white)


def name_board(parent, text: str, a, b, z: float, height: float, style: int) -> None:
    """A board with ``text`` from ``a`` to ``b`` (left to right for who reads it)."""
    (back, ink), px = BOARDS[style % len(BOARDS)], 96
    length = float(np.hypot(*(np.asarray(b) - a)))
    w = max(8, int(px * length / height))
    img = Image.new("RGB", (w, px), back)
    pen, size = ImageDraw.Draw(img), 62
    while size > 16 and font(size, True).getlength(text) > 0.92 * w:
        size -= 3
    pen.rectangle([2, 2, w - 3, px - 3], outline=ink, width=3)
    pen.text((w / 2, px / 2), text, font=font(size, True), fill=ink, anchor="mm")
    tex = Texture("board")
    raw = np.asarray(img)[::-1, :, ::-1]
    tex.setup2dTexture(w, px, Texture.TUnsignedByte, Texture.FRgb)
    tex.setRamImage(raw.tobytes())
    tex.setMinfilter(Texture.FTLinearMipmapLinear)
    tex.setAnisotropicDegree(8)
    data = GeomVertexData("board", GeomVertexFormat.getV3t2(), Geom.UHStatic)
    place, uv = GeomVertexWriter(data, "vertex"), GeomVertexWriter(data, "texcoord")
    for (x, y), u, v in ((a, 0, 0), (b, 1, 0), (b, 1, 1), (a, 0, 1)):
        place.addData3(x, y, z + v * height)
        uv.addData2(u, v)
    tri = GeomTriangles(Geom.UHStatic)
    tri.addVertices(0, 1, 2)
    tri.addVertices(0, 2, 3)
    geom = Geom(data)
    geom.addPrimitive(tri)
    node = GeomNode("board")
    node.addGeom(geom)
    path = parent.attachNewNode(node)
    path.setTexture(tex)
    path.setShaderOff(100)
    path.setLightOff(100)
    path.setTwoSided(True)
    path.setColorScale(0.86, 0.86, 0.86, 1.0)


# ---------------------------------------------------------------- vehicles
class Prop:
    """A vehicle that is only looked at: it has the calls of a MetaDrive object that a scene uses."""

    def __init__(self, parent, mesh: Mesh):
        self.origin = mesh.attach(parent)

    def set_position(self, place, height: float = 0.0) -> None:
        self.origin.setPos(place[0], place[1], 0.0)

    def set_heading_theta(self, yaw: float) -> None:
        self.origin.setH(math.degrees(yaw))


def auto_rickshaw(length: float, width: float, rng) -> Mesh:
    m, f, w = Mesh("auto_rickshaw"), length / 2.0, width / 2.0
    yellow, black = (0.93, 0.68, 0.05), (0.05, 0.05, 0.05)
    m.side_view([(-f, 0.35), (f - 0.55, 0.30), (f - 0.12, 0.45), (f - 0.05, 0.95), (f - 0.42, 1.05), (f - 0.75, 0.55),
                 (-0.25, 0.55), (-0.35, 0.95), (-f, 0.95)], -w, w, yellow)
    m.side_view([(-f, 0.95), (-0.35, 0.95), (-0.42, 1.55), (f - 0.72, 1.62), (f - 0.42, 1.05), (f - 0.32, 1.05),
                 (f - 0.62, 1.74), (0.0, 1.84), (-f + 0.25, 1.78), (-f, 1.5)], -w, w, black)
    m.box((-f - 0.01, -0.45, 1.1), (-f + 0.02, 0.45, 1.5), (0.25, 0.3, 0.33))
    m.box((-f - 0.02, -w + 0.05, 0.55), (-f + 0.02, -w + 0.2, 0.7), (0.7, 0.03, 0.03))
    m.box((-f - 0.02, w - 0.2, 0.55), (-f + 0.02, w - 0.05, 0.7), (0.7, 0.03, 0.03))
    m.box((-0.95, -0.42, 0.55), (-0.7, 0.42, 1.0), (0.15, 0.15, 0.16))
    m.side_view([(0.05, 0.6), (0.35, 0.6), (0.3, 1.2), (0.05, 1.2)], -0.2, 0.2, (0.55, 0.47, 0.30))      # the driver
    m.blob(0.18, 0.0, 1.35, 0.13, 0.16, (0.20, 0.13, 0.09))
    for x, y in ((-f + 0.45, -w + 0.1), (-f + 0.45, w - 0.1), (f - 0.32, 0.0)):
        m.wheel(x, y, 0.24, 0.12)
    return m


def two_wheeler(length: float, width: float, rng) -> Mesh:
    m, f = Mesh("two_wheeler"), length / 2.0
    paint = ((0.55, 0.03, 0.04), (0.05, 0.05, 0.06), (0.05, 0.12, 0.40), (0.55, 0.55, 0.57))[int(rng.integers(4))]
    shirt = ((0.85, 0.85, 0.82), (0.15, 0.30, 0.55), (0.60, 0.15, 0.12), (0.15, 0.40, 0.25), (0.75, 0.6, 0.2))
    m.side_view([(-f + 0.1, 0.62), (-0.35, 0.40), (0.35, 0.36), (f - 0.42, 0.75), (f - 0.5, 0.98), (0.25, 0.95),
                 (0.0, 0.78), (-f + 0.1, 0.80)], -0.13, 0.13, paint)
    m.box((f - 0.62, -0.35, 1.0), (f - 0.56, 0.35, 1.05), (0.1, 0.1, 0.1))
    m.box((-f + 0.02, -0.1, 0.66), (-f + 0.1, 0.1, 0.76), (0.75, 0.03, 0.03))
    for x in (-f + 0.3, f - 0.3):
        m.wheel(x, 0.0, 0.29, 0.1)
    for k in range(1 + int(rng.random() < 0.35)):        # sometimes with a passenger
        x = -0.12 - 0.42 * k
        m.side_view([(x - 0.13, 0.8), (x + 0.13, 0.8), (x + 0.24, 1.38), (x - 0.02, 1.42)], -0.2, 0.2,
                    shirt[int(rng.integers(len(shirt)))])
        m.blob(x + 0.12, 0.0, 1.58, 0.14, 0.17, ((0.05, 0.05, 0.05), (0.6, 0.05, 0.05), (0.2, 0.13, 0.09))[(k * 2) % 3])
        for s in (-1, 1):
            m.side_view([(x, 0.72), (x + 0.42, 0.72), (x + 0.38, 0.35), (x + 0.52, 0.30), (x + 0.28, 0.28),
                         (x + 0.24, 0.62), (x, 0.88)], s * 0.23 - 0.07, s * 0.23 + 0.07, (0.12, 0.13, 0.18))
    return m


def bus(length: float, width: float, rng) -> Mesh:
    m, f, w = Mesh("bus"), length / 2.0, width / 2.0
    main, band = (((0.55, 0.05, 0.06), (0.85, 0.80, 0.68)), ((0.08, 0.25, 0.50), (0.85, 0.86, 0.86)),
                  ((0.10, 0.36, 0.22), (0.86, 0.83, 0.55)))[int(rng.integers(3))]
    glass = (0.07, 0.09, 0.11)
    m.side_view([(-f, 0.45), (f - 0.1, 0.45), (f, 0.8), (f, 1.45), (-f, 1.45)], -w, w, main)
    m.side_view([(-f, 1.45), (f, 1.45), (f - 0.12, 2.55), (-f, 2.55)], -w, w, band)
    m.side_view([(-f, 2.55), (f - 0.12, 2.55), (f - 0.25, 3.0), (-f + 0.15, 3.05), (-f, 2.95)], -w, w, main)
    for x in np.arange(-f + 0.35, f - 1.3, 1.25):
        m.box((x, -w - 0.015, 1.6), (x + 1.05, w + 0.015, 2.4), glass)
    m.box((-f - 0.02, -w + 0.3, 1.65), (-f + 0.02, w - 0.3, 2.45), glass)
    m.face(((f + 0.02, -w + 0.12, 1.4), (f + 0.02, w - 0.12, 1.4), (f - 0.09, w - 0.12, 2.5), (f - 0.09, -w + 0.12, 2.5)),
           glass)
    for s in (-1, 1):
        m.box((-f - 0.03, s * (w - 0.25) - 0.12, 0.75), (-f + 0.02, s * (w - 0.25) + 0.12, 1.0), (0.75, 0.03, 0.03))
        for x in (-f + 2.3, f - 2.2):
            m.wheel(x, s * (w - 0.14), 0.48, 0.3)
    return m


def lorry(length: float, width: float, rng) -> Mesh:
    m, f, w = Mesh("lorry"), length / 2.0, width / 2.0
    cab = ((0.85, 0.42, 0.05), (0.60, 0.10, 0.08), (0.10, 0.28, 0.48))[int(rng.integers(3))]
    load = ((0.45, 0.30, 0.16), (0.20, 0.32, 0.42), (0.36, 0.38, 0.22))[int(rng.integers(3))]
    m.box((-f, -w + 0.3, 0.6), (f - 0.2, w - 0.3, 0.95), (0.12, 0.12, 0.13))
    m.box((-f, -w, 0.95), (f - 2.1, w, 2.75), load)
    for x in np.arange(-f + 0.05, f - 2.2, 0.9):
        m.box((x, -w - 0.04, 0.95), (x + 0.1, w + 0.04, 2.8), tuple(0.7 * v for v in load))
    m.side_view([(f - 1.95, 0.6), (f - 0.05, 0.6), (f, 1.6), (f - 0.3, 2.65), (f - 1.95, 2.75)], -w + 0.05, w - 0.05, cab)
    m.box((f - 1.3, -w + 0.03, 1.65), (f - 0.5, w - 0.03, 2.35), (0.07, 0.09, 0.11))
    m.box((-f - 0.03, -w + 0.1, 0.65), (-f, w - 0.1, 0.9), (0.80, 0.62, 0.08))
    for s in (-1, 1):
        m.box((-f - 0.05, s * (w - 0.3) - 0.12, 0.68), (-f, s * (w - 0.3) + 0.12, 0.86), (0.75, 0.03, 0.03))
        for x in (-f + 1.2, -f + 2.35, f - 1.2):
            m.wheel(x, s * (w - 0.16), 0.48, 0.3)
    return m


MODELS = {2.0: two_wheeler, 2.8: auto_rickshaw, 8.5: lorry, 11.0: bus}       # by length, as in ``hpr.env.traffic``


__all__ = ["Scenery", "Mesh", "Prop", "MODELS", "flyovers", "build_flyover", "build_tree", "landmark", "name_board"]
