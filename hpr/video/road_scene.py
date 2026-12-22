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
from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter, Material,
                          PNMImage, Texture, Triangulator)
from shapely.geometry import LineString, Polygon
from shapely.ops import substring, unary_union
from shapely.prepared import prep

from hpr.env.lane_map import LaneMap
from hpr.env.map_loader import load_map
from hpr.env.metadrive_sim import MetaDriveConfig

from .recording import Drive
from .scene import GROUND, GROUND_SIZE, TEXTURE, DriveScene, View, flat, lay_flat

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
WALLS = ((0.80, 0.76, 0.68), (0.74, 0.70, 0.66), (0.82, 0.72, 0.60), (0.66, 0.70, 0.74), (0.86, 0.84, 0.78),
         (0.72, 0.62, 0.54))


def load_buildings(path) -> list[tuple[np.ndarray, float | None]]:
    """Outlines (n, 2) and heights (m, None if not known) from a JSON file: a list of
    ``{"outline": [[x, y], ...], "height": 9.6}``."""
    with open(path, encoding="utf-8") as f:
        return [(np.asarray(b["outline"], dtype=float), b.get("height")) for b in json.load(f)]


class RoadScene(DriveScene):
    """The world of a drive on the network ``map`` (a ``LaneMap`` or its file)."""

    def __init__(self, drive: Drive, size=(1920, 1080), map: LaneMap | str = "", buildings: str | None = None,
                 view: View | None = None):
        self._lanes = load_map(map) if isinstance(map, str) else map
        self._buildings = load_buildings(buildings) if buildings else []
        super().__init__(drive, size, view, MetaDriveConfig(blocks="S", sensor=None))

    @property
    def lane_map(self) -> LaneMap:
        return self._lanes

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
        self._put_up_buildings()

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
            layer = lay_flat(self.sim.env.engine.render, "lines")
            layer.setPos(*self.shift, 0.0)
            path = layer.attachNewNode(node)
            path.setZ(GROUND - 0.02)
            path.setBin("fixed", -1)

    # ----------------------------------------------------------- buildings
    def _put_up_buildings(self) -> None:
        if not self._buildings:
            return
        way = LineString(self.drive.route)
        road = prep(unary_union([LineString(l.centerline.points).buffer(l.width / 2.0 + 0.8)
                                 for l in self._lanes.lanes.values()
                                 if way.distance(LineString(l.centerline.points)) < SIGHT]))
        data = GeomVertexData("buildings", GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
        writers = [GeomVertexWriter(data, w) for w in ("vertex", "normal", "color")]
        faces, count = GeomTriangles(Geom.UHStatic), 0
        for k, (outline, height) in enumerate(self._buildings):
            shape = Polygon(outline)
            if not shape.is_valid or shape.area < 12.0 or shape.distance(way) > SIGHT or road.intersects(shape):
                continue
            seed = np.random.default_rng(k)
            h = height or FLOOR * (int(seed.integers(1, 4)) + (shape.area > 400.0)) + 0.8
            colour = np.array(WALLS[int(seed.integers(len(WALLS)))]) * seed.uniform(0.85, 1.0)
            count = _block(np.asarray(shape.exterior.coords)[:-1] + self.shift, h, colour, writers, faces, count)
        geom = Geom(data)
        geom.addPrimitive(faces)
        node = GeomNode("buildings")
        node.addGeom(geom)
        path = self.sim.env.engine.render.attachNewNode(node)
        plaster = Material()
        plaster.setBaseColor((1.0, 1.0, 1.0, 1.0))
        plaster.setRoughness(1.0)
        plaster.setMetallic(0.0)
        path.setMaterial(plaster)


def _block(outline: np.ndarray, height: float, colour, writers, faces, count: int) -> int:
    """One building: its walls and a flat roof. Returns the number of corners written so far."""
    place, normal, paint = writers

    def corner(x, y, z, n, light=1.0):
        place.addData3(x, y, z)
        normal.addData3(*n)
        paint.addData4(*(colour * light), 1.0)

    if np.sum(outline[:, 0] * np.roll(outline[:, 1], -1) - np.roll(outline[:, 0], -1) * outline[:, 1]) < 0.0:
        outline = outline[::-1]                          # counter-clockwise, so that walls face outwards
    floors = max(1, int(round(height / FLOOR)))
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        along = b - a
        length = float(np.hypot(*along))
        if length < 0.05:
            continue
        n = (along[1] / length, -along[0] / length, 0.0)
        quads = [(0.0, 1.0, 0.0, height, 0.0, 1.0)]
        bays = int(length // 3.0)
        for f in range(floors if bays else 0):           # a dark window in every bay of every floor
            z = f * height / floors
            quads += [((i + 0.28) / bays, (i + 0.72) / bays, z + 1.0, z + min(2.3, height / floors - 0.4), 0.04, 0.22)
                      for i in range(bays)]
        for u0, u1, z0, z1, out, light in quads:
            p, q = a + u0 * along + out * np.array(n[:2]), a + u1 * along + out * np.array(n[:2])
            for (x, y), z in ((p, z0), (q, z0), (q, z1), (p, z1)):
                corner(x, y, z, n, light)
            faces.addVertices(count, count + 1, count + 2)
            faces.addVertices(count, count + 2, count + 3)
            count += 4
    cut = Triangulator()
    for x, y in outline:
        cut.addPolygonVertex(cut.addVertex(x, y))
        corner(x, y, height, (0.0, 0.0, 1.0), 0.9)
    cut.triangulate()
    for i in range(cut.getNumTriangles()):
        faces.addVertices(count + cut.getTriangleV0(i), count + cut.getTriangleV1(i), count + cut.getTriangleV2(i))
    return count + len(outline)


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
