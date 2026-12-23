"""A recorded drive on a real road, in 3D.

``RoadScene`` paints the lanes of any ``LaneMap`` on MetaDrive's ground and puts the vehicles of the
drive on it. ``buildings`` may name a file of building outlines in the coordinates of the map, see
``load_buildings``; they are drawn as plain blocks. The ground is flat, and bridges are not drawn.
"""

from __future__ import annotations

import json
import math
import zlib

import cv2
import numpy as np
from metadrive.component.static_object.traffic_object import TrafficBarrier
from metadrive.component.vehicle.vehicle_type import LVehicle, MVehicle, SVehicle, XLVehicle
from panda3d.core import PNMImage, Texture
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon, box
from shapely.affinity import translate
from shapely.ops import substring, unary_union
from shapely.prepared import prep

from hpr.env.lane_map import LaneMap
from hpr.env.map_loader import load_map
from hpr.env.metadrive_sim import MetaDriveConfig

from .recording import Drive
from .scenery import MODELS, PAVING, Mesh, Prop, Scenery, build_flyover, build_tree, landmark, name_board
from .scene import GROUND, GROUND_SIZE, TEXTURE, DriveScene, View, _smooth_heading, flat, lay_flat

ROAD = 20                            # code of a road in the ground texture
WHITE = (0.93, 0.93, 0.90, 0.85)
LINE, EDGE = 0.13, 0.22              # m, width of a line between lanes, and at the edge, where it also covers
                                     # the steps of the texture
DASH, GAP = 3.0, 6.0                 # m
HOLE = 20.0                          # m^2, largest gap inside a junction that is paved over
MARKED = 4                           # smallest road priority with painted lines; side streets have none
NEAR = 130.0                         # m from the ego within which vehicles are shown
SIGHT = 260.0                        # m from the route within which buildings are drawn
FLOOR = 3.2                          # m per floor
WALLS = ((0.86, 0.82, 0.72), (0.80, 0.76, 0.70), (0.88, 0.74, 0.56), (0.66, 0.74, 0.80), (0.90, 0.88, 0.82),
         (0.78, 0.60, 0.50), (0.72, 0.82, 0.68), (0.90, 0.72, 0.70), (0.92, 0.84, 0.52), (0.62, 0.70, 0.78))
SHUTTERS = ((0.30, 0.33, 0.36), (0.16, 0.28, 0.42), (0.40, 0.42, 0.42), (0.36, 0.16, 0.14), (0.14, 0.32, 0.26))
WATER, GRASS = (0.20, 0.36, 0.42, 1.0), (0.24, 0.36, 0.14, 0.9)
PATH = 1.7                           # m, footpath beside the bigger roads
BOARDS_WITHIN = 80.0                 # m from the route within which shops get a name board


def load_buildings(path) -> list[tuple[np.ndarray, float | None]]:
    """Outlines (n, 2) and heights (m, None if not known) from a JSON file: a list of
    ``{"outline": [[x, y], ...], "height": 9.6}``."""
    with open(path, encoding="utf-8") as f:
        return [(np.asarray(b["outline"], dtype=float), b.get("height")) for b in json.load(f)]


class RoadScene(DriveScene):
    """The world of a drive on the network ``map`` (a ``LaneMap`` or its file)."""

    def __init__(self, drive: Drive, size=(1920, 1080), map: LaneMap | str = "", buildings: str | None = None,
                 view: View | None = None, scenery: str | None = None,
                 landmarks: tuple = ()):
        self.landmarks = landmarks                       # (name, x, y, height), named by the Hud
        self._lanes = load_map(map) if isinstance(map, str) else map
        self._buildings = load_buildings(buildings) if buildings else []
        self._scenery = Scenery.load(scenery) if scenery else Scenery()
        super().__init__(drive, size, view, MetaDriveConfig(blocks="S", sensor=None))

    @property
    def lane_map(self) -> LaneMap:
        return self._lanes

    @property
    def world(self):
        """The node everything that stands still hangs on."""
        return self.sim.env.engine.render

    # --------------------------------------------------------------- world
    def _build(self) -> None:
        way = self.drive.route
        self.middle = (way.min(axis=0) + way.max(axis=0)) / 2.0
        self.shift = -self.middle
        engine = self.sim.env.engine
        if engine is None:                               # the engine starts with the first episode
            self.sim.load(0, "only_static")
            engine = self.sim.env.engine
        ground = engine.terrain
        ground.get_drivable_region = lambda centre: np.ones((GROUND_SIZE, GROUND_SIZE, 1), dtype=bool)
        ground.get_terrain_semantics = lambda centre: self._painted_ground()
        ground.before_reset()
        ground.reset((0.0, 0.0))
        ground._mesh_terrain.set_shader_input("grass_tex", _dusty(ground.grass_tex))
        for block in engine.current_map.blocks:          # MetaDrive's own road
            block.origin.hide()
        for thing in engine.obstacle_manager.static:
            thing.origin.hide()
        self._draw_lines()
        self._put_up_scenery(self._put_up_buildings())

    def _obstacles(self) -> dict:
        manager = self.sim.env.engine.obstacle_manager
        lane = self.sim.env.agent.lane
        close = {i for m in self.drive.moments for i, p in m.obstacles.items()
                 if math.hypot(p[0] - m.ego[0], p[1] - m.ego[1]) < NEAR}
        out = {}
        for k, name in enumerate(sorted(close)):
            kind, length, width = self.drive.sizes[name]
            if kind == "TrafficBarrier":
                out[name] = manager.spawn_object(TrafficBarrier, position=(0.0, 60.0 + 4.0 * k), lane=lane,
                                                 heading_theta=0.0, static=True)
                continue
            if length in MODELS:
                out[name] = Prop(self.sim.env.engine.render, MODELS[length](length, width, _dice(name)))
                continue
            big = length > 6.0
            model = XLVehicle if big else (SVehicle, MVehicle, LVehicle)[zlib.crc32(name.encode()) % 3]
            car = manager.spawn_object(model, vehicle_config=manager._vehicle_config(lane, 5.0))
            car.set_position((0.0, 60.0 + 4.0 * k))      # in a row, to sink onto their springs
            if big:
                _stretch(car, length / car.LENGTH)
            out[name] = car
        return out

    # -------------------------------------------------------------- ground
    def _pixels(self, points) -> np.ndarray:
        """Places of the drive as pixels of the ground texture, in 1/16 pixel."""
        k = TEXTURE / GROUND_SIZE
        return np.round(((np.asarray(points, dtype=float) + self.shift) * k + TEXTURE / 2.0) * 16.0).astype(np.int32)

    def _painted_ground(self) -> np.ndarray:
        img = np.zeros((TEXTURE, TEXTURE), dtype=np.uint8)
        half = GROUND_SIZE / 2.0
        lanes = [l for l in self._lanes.lanes.values()
                 if (np.abs(l.centerline.points + self.shift).min(axis=0) < half).all()]
        for lane in lanes:
            self._fill(img, lane)
        # the lanes of a junction leave small holes between them
        rings, tree = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        small = HOLE * (TEXTURE / GROUND_SIZE) ** 2
        holes = [r for r, t in zip(rings, tree[0] if tree is not None else ()) if t[3] >= 0 and cv2.contourArea(r) < small]
        cv2.drawContours(img, holes, -1, ROAD, cv2.FILLED)
        return img[:, :, None]

    def _fill(self, img, lane) -> None:
        area = LineString(lane.centerline.points).buffer(lane.width / 2.0, cap_style="flat", join_style="mitre")
        for part in getattr(area, "geoms", [area]):
            if not part.is_empty:
                cv2.fillPoly(img, [self._pixels(part.exterior.coords)], ROAD, shift=4)

    def _draw_lines(self) -> None:
        """The painted lines, as thin areas on the ground: the texture is too coarse for lines at any angle."""
        way = LineString(self.drive.route)
        near = [l for l in self._lanes.lanes.values() if way.distance(LineString(l.centerline.points)) < SIGHT]
        lines = []
        for lane in (l for l in near if not l.in_junction and l.priority >= MARKED):
            for other, side in ((lane.left_id, 0.5), (lane.right_id, -0.5)):
                if other and side > 0:
                    continue                             # painted from the lane on its left
                line = LineString(lane.centerline.offset(side * lane.width))
                if other:
                    lines += [substring(line, s, s + DASH).buffer(LINE / 2.0, cap_style="flat")
                              for s in np.arange(GAP / 2.0, line.length - DASH, DASH + GAP)]
                else:
                    lines.append(line.buffer(EDGE / 2.0, cap_style="flat"))
        crossings = unary_union([LineString(l.centerline.points).buffer(l.width / 2.0, cap_style="flat")
                                 for l in near if l.in_junction])
        areas = unary_union(lines).difference(crossings)
        node = flat(areas, WHITE)
        if node is not None:
            layer = lay_flat(self.world, "lines")
            layer.setPos(*self.shift, 0.0)
            path = layer.attachNewNode(node)
            path.setZ(GROUND - 0.02)
            path.setBin("fixed", -1)

    # ----------------------------------------------------------- buildings
    def _put_up_buildings(self) -> list[Polygon]:
        """The buildings near the route, cut back where the drawn road is wider than the real one; returns their
        outlines."""
        way = LineString(self.drive.route)
        self._near = [l for l in self._lanes.lanes.values() if way.distance(LineString(l.centerline.points)) < SIGHT]
        self._road = unary_union([LineString(l.centerline.points).buffer(l.width / 2.0) for l in self._near])
        clear = self._road.buffer(PATH + 0.4)
        road = prep(clear)
        mesh, out = self.mesh("buildings"), []
        special = self._put_up_landmarks(mesh, way, clear)
        for k, (outline, height) in enumerate(self._buildings):
            shape = Polygon(outline)
            if not shape.is_valid or shape.area < 12.0 or shape.distance(way) > SIGHT \
                    or any(shape.intersects(s) for s in special):
                continue
            if road.intersects(shape):
                rest = shape.difference(clear)
                rest = max(getattr(rest, "geoms", [rest]), key=lambda g: g.area)
                shape = Polygon(rest.exterior).simplify(0.3) if rest.geom_type == "Polygon" else rest
                if shape.area < 15.0 or shape.buffer(-1.2).is_empty or road.intersects(shape.buffer(-0.5)):
                    continue
            rng = np.random.default_rng(k)
            h = height or FLOOR * (int(rng.integers(1, 4)) + (shape.area > 400.0)) + 0.8
            self.house(mesh, np.asarray(shape.exterior.coords)[:-1, :2] + self.shift, h, rng, shape.distance(way) < 90.0)
            out.append(shape)
        if out or special:
            mesh.attach(self.world)
        self._special = len(special)                     # they come last
        return out + special

    def _put_up_landmarks(self, mesh: Mesh, way, clear) -> list[Polygon]:
        """Temples, churches and clock towers near the route, as close to their place as the drawn roads allow."""
        out, taken = [], prep(clear)
        for x, y, name, kind in self._scenery.places:
            built = landmark(name, kind)
            if built is None or way.distance(Point(x, y)) > 130.0:
                continue
            build, half = built
            for r in np.arange(0.0, 26.0, 2.0):
                spots = [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.arange(0.0, 6.2, 0.5 if r else 7.0)]
                free = [p for p in spots if not taken.intersects(box(p[0] - half, p[1] - half, p[0] + half, p[1] + half))]
                if free:
                    base = box(free[0][0] - half, free[0][1] - half, free[0][0] + half, free[0][1] + half)
                    if not any(base.intersects(o) for o in out):
                        build(mesh, *(np.asarray(free[0]) + self.shift))
                        out.append(base)
                    break
        return out

    # ------------------------------------------------------------- scenery
    def _put_up_scenery(self, buildings: list[Polygon]) -> None:
        world, way, view = self._scenery, LineString(self.drive.route), self.world
        window = way.buffer(SIGHT)
        layer = lay_flat(view, "land")
        layer.setPos(*self.shift, 0.0)
        dry = window.difference(self._road.buffer(0.5))
        for areas, colour in ((world.green, GRASS), (world.water, WATER)):
            node = flat(unary_union(areas).intersection(dry), colour) if areas else None
            if node is not None:
                path = layer.attachNewNode(node)
                path.setZ(GROUND - 0.03)
                path.setBin("fixed", -3)
        mesh, decks = self.mesh("scenery"), []
        big = unary_union([LineString(l.centerline.points).buffer(l.width / 2.0 + PATH) for l in self._near
                           if l.priority >= MARKED and not l.in_junction])
        paths = big.difference(self._road.buffer(0.12)).buffer(-0.1).simplify(0.05)
        paths = unary_union([p for p in getattr(paths, "geoms", [paths]) if p.area > 4.0])        # no splinters
        mesh.slab(_moved(paths, self.shift), 0.0, 0.14, PAVING)
        for line, width in world.elevated:
            keep = np.array([window.contains(Point(p[:2])) for p in line])
            for run in np.split(np.arange(len(line)), np.nonzero(np.diff(keep.astype(int)))[0] + 1):
                if keep[run[0]] and len(run) > 1:
                    build_flyover(mesh, line[run] + (*self.shift, 0.0), width, _moved(self._road, self.shift))
                    decks.append(LineString(line[run][:, :2]).buffer(width / 2.0 + 1.5))
        self._plant(mesh, buildings, decks, way)
        if world.elevated or world.places:
            mesh.attach(view)
            self._hang_boards(buildings, way)

    def _plant(self, mesh: Mesh, buildings, decks, way) -> None:
        """Trees along the roads and, closer together, in parks."""
        taken = prep(unary_union([self._road.buffer(1.0), *decks, *(b.buffer(1.2) for b in buildings), *self._scenery.water]))
        in_view = prep(self._looked_through())
        rng, spots = np.random.default_rng(self.drive.seed), []
        for lane in self._near:
            line = lane.centerline
            if lane.in_junction or lane.priority < 2:
                continue
            for s in np.arange(rng.uniform(4.0, 16.0), line.length, 26.0):
                off = lane.width / 2.0 + rng.uniform(2.6, 5.0)
                (x, y), h = line.point_at(s), line.heading_at(s)
                side = 1.0 if lane.left_id is None and (lane.right_id or rng.random() < 0.5) else -1.0
                spots.append((x - side * off * math.sin(h), y + side * off * math.cos(h)))
        for park in self._scenery.green:
            if way.distance(park) < 120.0:
                x0, y0, x1, y1 = park.bounds
                for p in rng.uniform((x0, y0), (x1, y1), (min(250, int((x1 - x0) * (y1 - y0) / 110.0)), 2)):
                    if park.contains(Point(p)):
                        spots.append(tuple(p))
        planted = []
        for p in spots:
            if way.distance(Point(p)) < 150.0 and not taken.intersects(Point(p)) \
                    and not in_view.intersects(Point(p)) \
                    and all(abs(p[0] - q[0]) + abs(p[1] - q[1]) > 5.0 for q in planted):
                planted.append(p)
                self.tree(mesh, *(np.asarray(p) + self.shift), rng)

    def _looked_through(self):
        """The ground between the camera and the ego during the drive, where a tree would hide the car."""
        yaw, behind = _smooth_heading(self.drive, self.view.smooth), self.view.behind + 3.0
        ego = np.array([m.ego[:2] for m in self.drive.moments])
        camera = ego - behind * np.column_stack([np.cos(yaw), np.sin(yaw)])
        return unary_union([LineString([a, b]).buffer(3.8) for a, b in zip(camera[::2], ego[::2])])

    def _hang_boards(self, buildings, way) -> None:
        """The names of shops, on the wall of the closest building that looks to the road."""
        if not buildings:
            return
        tree, used, known = STRtree(buildings), {}, len(buildings) - self._special
        for k, (x, y, name, kind) in enumerate(self._scenery.places):
            if way.distance(Point(x, y)) > BOARDS_WITHIN:
                continue
            i = int(tree.nearest(Point(x, y)))
            if buildings[i].distance(Point(x, y)) > 25.0 or (i >= known and landmark(name, kind) is None):
                continue
            c = np.asarray(buildings[i].exterior.coords)[:, :2]
            if not buildings[i].exterior.is_ccw:
                c = c[::-1]
            best = None
            for j, (a, b) in enumerate(zip(c, c[1:])):
                length = float(np.hypot(*(b - a)))
                if length < 2.4:
                    continue
                out, mid = np.array([b[1] - a[1], a[0] - b[0]]) / length, (a + b) / 2.0
                foot = np.asarray(way.interpolate(way.project(Point(mid))).coords[0])
                looks = float(out @ (foot - mid)) / max(float(np.hypot(*(foot - mid))), 1e-6)
                if looks > 0.45 and (best is None or np.hypot(*(foot - mid)) < best[0]):
                    best = (float(np.hypot(*(foot - mid))), j, a, b, length, out)
            if best is None:
                continue
            _, j, a, b, length, out = best
            wide = min(0.92 * length, 2.0 + 0.5 * len(name), 11.0)
            row, at = used.get((i, j), (0, 0.04 * length))       # side by side, then above
            if at + wide > length:
                row, at = row + 1, 0.04 * length
            if row > 2:
                continue
            used[i, j] = (row, at + wide + 0.25)
            along = (b - a) / length
            left = a + at * along + 0.16 * out + self.shift
            name_board(self.world, name, left, left + wide * along, 2.7 + 1.5 * row, 1.35, k)

    mesh = staticmethod(Mesh)
    house = staticmethod(lambda *a: _building(*a))
    tree = staticmethod(build_tree)


def _dice(name: str):
    return np.random.default_rng(zlib.crc32(name.encode()))


def _moved(area, by):
    return translate(area, float(by[0]), float(by[1]))


def _building(mesh: Mesh, outline: np.ndarray, height: float, rng, fine: bool) -> None:
    """Walls, windows, a flat roof; ``fine`` adds shutters on the ground floor, ledges and a water tank."""
    colour = np.array(WALLS[int(rng.integers(len(WALLS)))]) * rng.uniform(0.85, 1.0)
    shutter = SHUTTERS[int(rng.integers(len(SHUTTERS)))]
    if np.sum(outline[:, 0] * np.roll(outline[:, 1], -1) - np.roll(outline[:, 0], -1) * outline[:, 1]) < 0.0:
        outline = outline[::-1]                          # counter-clockwise, so that walls face outwards
    floors = max(1, int(round(height / FLOOR)))
    storey = height / floors
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        along = b - a
        length = float(np.hypot(*along))
        if length < 0.05:
            continue
        n = np.array([along[1], -along[0]]) / length
        bays = int(length // 3.0)
        quads = [(0.0, 1.0, 0.0, height, 0.0, colour)]
        for f in range(floors if bays else 0):
            z = f * storey
            if f == 0 and fine:
                quads += [((i + 0.08) / bays, (i + 0.92) / bays, 0.1, min(2.5, storey - 0.5), 0.04, np.array(shutter))
                          for i in range(bays)]
                continue
            quads += [((i + 0.28) / bays, (i + 0.72) / bays, z + 1.0, z + min(2.3, storey - 0.4), 0.04, colour * 0.22)
                      for i in range(bays)]
        if fine:
            quads += [(0.0, 1.0, (f + 1) * storey - 0.28, (f + 1) * storey, 0.10, np.minimum(colour * 1.12, 0.95))
                      for f in range(floors)]
        for u0, u1, z0, z1, out, paint in quads:
            p, q = a + u0 * along + out * n, a + u1 * along + out * n
            mesh.face(((*p, z0), (*q, z0), (*q, z1), (*p, z1)), tuple(paint), (*n, 0.0))
    shape = Polygon(outline)
    mesh.slab(shape, height - 0.01, height, tuple(colour * 0.85))
    if fine and shape.area > 40.0 and rng.random() < 0.6:
        spot = shape.representative_point()
        mesh.slab(spot.buffer(0.75, quad_segs=3), height, height + 1.5, (0.07, 0.07, 0.08))


def _stretch(car, factor: float) -> None:
    """Make the body of a truck longer, but not its wheels."""
    for part in car.origin.getChildren():
        if part.getName() != "wheel":
            part.setSy(part.getSy() * factor)
            part.setY(part.getY() * factor)


def _dusty(grass: Texture) -> Texture:
    """The ground of a town: the grass texture in the colours of dry earth."""
    img = PNMImage()
    grass.store(img)
    h, w = img.getYSize(), img.getXSize()
    raw = np.frombuffer(grass.getRamImageAs("RGB"), np.uint8).reshape(h, w, 3).astype(np.float32)
    grey = cv2.GaussianBlur(raw.mean(axis=2), (0, 0), 1.5)
    grey = 1.0 + 0.2 * (grey - grey.mean()) / max(float(grey.std()) * 3.0, 1e-3)
    out = np.clip(grey[:, :, None] * np.array([238.0, 218.0, 186.0]), 0, 255).astype(np.uint8)
    tex = Texture("earth")
    tex.setup2dTexture(w, h, Texture.TUnsignedByte, Texture.F_srgb)
    tex.setRamImageAs(out.tobytes(), "RGB")
    tex.setWrapU(Texture.WMRepeat)
    tex.setWrapV(Texture.WMRepeat)
    tex.setMinfilter(Texture.FTLinearMipmapLinear)
    tex.setAnisotropicDegree(16)
    return tex


__all__ = ["RoadScene", "load_buildings"]
