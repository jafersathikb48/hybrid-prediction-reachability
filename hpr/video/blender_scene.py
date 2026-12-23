"""A recorded drive on a real road, drawn by Blender.

``BlenderScene`` shows the same drive on the same map as ``RoadScene``, but its pictures are ray traced by
Blender's Cycles: sunlight and sky, soft shadows, reflections, worn asphalt, plastered houses with balconies
and shop fronts, trees with leaves. Only the look differs; every vehicle is where the recording has it.

It needs ``pip install bpy`` (Blender as a Python module) and takes a few seconds per picture on a CPU.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

if "bpy" not in sys.modules:         # a process started by one that uses Blender inherits Blender's own folders here,
    sys.path[:] = [p for p in sys.path if "bpy" not in Path(p).parts]        # and would find the wrong bpy in them
import bpy
import cv2
import metadrive
import numpy as np
import OpenEXR
from panda3d.core import NodePath, Triangulator
from shapely.affinity import translate
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
from shapely.prepared import prep

from hpr.env.lane_map import LaneMap
from hpr.env.map_loader import load_map
from hpr.rl.shield import REPLACED

from .between import Shot, between
from .blender_materials import board as _board, car_paint as _car_paint, developed as _developed
from .blender_materials import finished as _finished, glow as _glow, ground as _ground_material
from .blender_materials import material as _material, worn_paint as _worn_paint
from .blender_vehicles import BUILT
from .recording import Drive
from .road_scene import MARKED, NEAR, PATH, SIGHT, RoadScene, _dice, load_buildings
from .scene import COLOURS, DriveScene, View, _smooth_heading, _Track
from .scenery import Scenery
from .solid import CLOTH, GLASS, LEAF, METAL, PAINT, RUBBER, STONE, WALL, Solid, limb

ASSETS = Path(metadrive.__file__).parent / "assets"
SUN = (math.radians(42.0), math.radians(-128.0))          # height, direction
MASK = 8192                          # pixels along each side of the picture that tells road from earth
HAZE = 1500.0                        # m, distance over which the air takes the colours away
PAINTS = ((0.78, 0.78, 0.76), (0.80, 0.80, 0.79), (0.42, 0.43, 0.44), (0.10, 0.10, 0.11), (0.30, 0.03, 0.03),
          (0.05, 0.10, 0.24), (0.55, 0.53, 0.48), (0.20, 0.21, 0.22), (0.75, 0.74, 0.70), (0.24, 0.12, 0.06))
SEEN = {COLOURS[REPLACED]: (1.0, 0.44, 0.01, 0.78), COLOURS["high_risk"]: (1.0, 0.30, 0.08, 0.40)}      # in this light
EGO_PAINT = (0.55, 0.012, 0.012)
HOUSES = ((0.80, 0.74, 0.60), (0.72, 0.68, 0.60), (0.78, 0.62, 0.42), (0.56, 0.64, 0.68), (0.82, 0.80, 0.74),
          (0.66, 0.46, 0.36), (0.60, 0.68, 0.55), (0.78, 0.60, 0.56), (0.80, 0.70, 0.40), (0.50, 0.58, 0.66),
          (0.84, 0.82, 0.78), (0.70, 0.66, 0.62))
SHUTTERS = ((0.30, 0.33, 0.36), (0.12, 0.22, 0.36), (0.40, 0.42, 0.42), (0.34, 0.12, 0.10), (0.10, 0.28, 0.22),
            (0.45, 0.44, 0.40))
CLOTHS = ((0.42, 0.14, 0.12), (0.18, 0.26, 0.40), (0.62, 0.58, 0.50), (0.20, 0.32, 0.24), (0.58, 0.44, 0.20),
          (0.66, 0.65, 0.62), (0.34, 0.28, 0.24), (0.50, 0.36, 0.34))


class BlenderScene(RoadScene):
    """The world of a drive on the network ``map``; ``samples`` rays are sent through every pixel."""

    mesh = Solid

    def __init__(self, drive: Drive, size=(1920, 1080), map: LaneMap | str = "", buildings: str | None = None,
                 view: View | None = None, scenery: str | None = None, landmarks: tuple = (), samples: int = 4,
                 threads: int = 0, every: float = 0.1, scale: float = 0.8333):
        self.drive, self.size, self.view, self.landmarks = drive, size, view or View(), landmarks
        self._lanes = load_map(map) if isinstance(map, str) else map
        self._buildings = load_buildings(buildings) if buildings else []
        self._scenery = Scenery.load(scenery) if scenery else Scenery()
        self._root = NodePath("world")
        self.traced = tuple(2 * round(v * scale / 2.0) for v in size)      # then enlarged to ``size``
        self.every, self._shots = every, {}
        self._trees, self._shown, self._layer = [], None, []
        way = drive.route
        self.middle = (way.min(axis=0) + way.max(axis=0)) / 2.0
        self.shift = -self.middle
        self._folder = tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = bpy.context.scene
        self._settings(samples, threads)
        self._materials = [_material(k) for k in range(10)]
        self._light()
        self._draw_lines()
        self._outlines = self._put_up_buildings()
        self._put_up_scenery(self._outlines)
        self._put_up_poles()
        self._pave_fronts()
        self._ground()
        self._from_panda()
        self._plant_trees()
        self._plant_weeds()
        self.things = self._vehicles()
        for k, thing in enumerate(self.things.values(), 1):
            for o in thing.objects:
                o.pass_index = k
        self.tracks = {i: _Track(drive, i) for i in self.things}
        self._camera_yaw = _smooth_heading(drive, self.view.smooth)

    @property
    def world(self):
        return self._root

    def close(self) -> None:
        self._folder.cleanup()

    # ------------------------------------------------------------ pictures
    def picture(self, t: float) -> np.ndarray:
        """The picture at ``t``. One is ray traced for every ``self.every`` seconds, the others come from those."""
        start, end = self.drive.times[0], self.drive.times[-1]
        k = int((t - start) / self.every + 1e-6)
        at = [min(start + q * self.every, end) for q in (k, k + 1)]
        self._shots = {q: s for q, s in self._shots.items() if q in at}
        for q in at if at[1] > t + 1e-6 and t > at[0] + 1e-6 else at[:1] if t <= at[0] + 1e-6 else at[1:]:
            if q not in self._shots:
                self._shots[q] = self._trace(q)
        self._look(t)
        near = min(self._shots.values(), key=lambda s: abs(s.time - t))
        if abs(near.time - t) < 1e-3:
            out = near.picture
        else:
            out = between(self._shots[at[0]], self._shots[at[1]], t, self._eye, self._axes, self._poses(t))
        if self.traced != tuple(self.size):
            out = cv2.resize(out, tuple(self.size), interpolation=cv2.INTER_CUBIC)
            out = cv2.addWeighted(out, 1.35, cv2.GaussianBlur(out, (0, 0), 1.2), -0.35, 0.0)
        return _developed(out, int(t * 1000))

    def _poses(self, t: float) -> dict:
        out = {}
        for k, i in enumerate(self.things, 1):
            pose = self.tracks[i].at(t)
            if pose is not None:
                out[k] = (pose[0] + self.shift[0], pose[1] + self.shift[1], pose[2])
        return out

    def _trace(self, t: float) -> Shot:
        poses = self._poses(t)
        for k, (i, thing) in enumerate(self.things.items(), 1):
            for o in thing.objects:
                o.hide_render = k not in poses
            if k in poses:
                x, y, yaw = poses[k]
                thing.base.location, thing.base.rotation_euler = (x, y, 0.0), (0.0, 0.0, yaw)
                for wheel, turns, radius in thing.wheels:
                    roll = (self.tracks[i].distance(t) / radius) % (2.0 * math.pi)
                    wheel.rotation_euler = (-roll, 0.0, self.tracks[i].steer(t) if turns else 0.0)
        self._look(t)
        self.camera.location, self.camera.rotation_euler = self._eye, self._turn
        self._draw(int(np.clip(np.searchsorted(self.drive.times, t + 1e-6) - 1, 0, len(self.drive.moments) - 1)))
        bpy.ops.render.render()
        result, kind = bpy.data.images["Render Result"], self.scene.render.image_settings
        colour, layers = (os.path.join(self._folder.name, n) for n in ("shot.png", "shot.exr"))
        kind.media_type = "IMAGE"
        kind.file_format, kind.color_mode, kind.color_depth, kind.compression = "PNG", "RGB", "8", 0
        result.save_render(colour, scene=self.scene)
        kind.media_type = "MULTI_LAYER_IMAGE"
        kind.file_format, kind.color_depth, kind.exr_codec = "OPEN_EXR_MULTILAYER", "32", "NONE"
        result.save_render(layers, scene=self.scene)
        with OpenEXR.File(layers, separate_channels=True) as f:
            channels = {n: c for p in f.parts for n, c in p.channels.items()}
            depth, thing = (next(c.pixels for n, c in channels.items() if n.endswith(e)) for e in ("Depth.Z", "Object Index.X"))
            thing = self._with_shadows(depth, np.round(thing).astype(np.int32), poses)
            return Shot(t, cv2.imread(colour)[:, :, ::-1].copy(), depth.copy(), thing, self._eye,
                        self._axes, self.traced[0] / 2.0 / math.tan(math.radians(self.view.fov) / 2.0), poses)

    def _with_shadows(self, depth, thing, poses) -> np.ndarray:
        """``thing`` with the shadows on the ground given to the vehicles that throw them, as they move along."""
        h, w = depth.shape
        k = 2.0 * math.tan(math.radians(self.view.fov) / 2.0) / w
        y, x = np.mgrid[:h, :w].astype(np.float32)
        right, up, ahead = self._axes
        at = [self._eye[i] + depth * (((x + 0.5 - w / 2.0) * right[i] + (h / 2.0 - y - 0.5) * up[i]) * k + ahead[i])
              for i in range(3)]
        rows, cols = np.nonzero((thing == 0) & (depth < 90.0) & (np.abs(at[2]) < 0.16))
        px, py = at[0][rows, cols], at[1][rows, cols]
        to_sun = np.array([math.cos(SUN[1]), math.sin(SUN[1])]) / math.tan(SUN[0])        # m sideways per m of height
        out = thing.copy()
        for i, name in enumerate(self.things, 1):
            kind, length, width = self.drive.sizes[name]
            if i not in poses or kind != "vehicle" and name != "ego":
                continue
            x0, y0, yaw = poses[i]
            c, s = math.cos(yaw), math.sin(yaw)
            u, v = c * (px - x0) + s * (py - y0), -s * (px - x0) + c * (py - y0)
            du, dv = c * to_sun[0] + s * to_sun[1], -s * to_sun[0] + c * to_sun[1]
            # the heights at which the way to the sun is inside the outline of the vehicle
            low, high = np.zeros_like(u), np.full_like(u, _TALL.get(length, 1.4))
            for q, dq, half in ((u, du, length / 2.0 + 0.1), (v, dv, width / 2.0 + 0.1)):
                dq = dq if abs(dq) > 1e-6 else 1e-6
                a, b = (-half - q) / dq, (half - q) / dq
                low, high = np.maximum(low, np.minimum(a, b)), np.minimum(high, np.maximum(a, b))
            hit = low < high
            out[rows[hit], cols[hit]] = i
        return out

    def _look(self, t: float) -> None:
        x, y = np.add(self.tracks["ego"].at(t)[:2], self.shift)
        yaw = float(np.interp(t, self.drive.times, self._camera_yaw))
        c, s, v = math.cos(yaw), math.sin(yaw), self.view
        self._eye = np.array([x - v.behind * c, y - v.behind * s, v.height])
        ahead = np.array([x + v.ahead * c, y + v.ahead * s, 0.0]) - self._eye
        ahead /= np.linalg.norm(ahead)
        right = np.array([ahead[1], -ahead[0], 0.0]) / math.hypot(ahead[0], ahead[1])
        self._axes = np.array([right, np.cross(right, ahead), ahead])
        self._turn = (math.acos(-ahead[2]), 0.0, math.atan2(ahead[1], ahead[0]) - math.pi / 2.0)

    def pixel(self, x: float, y: float, z: float) -> tuple[float, float] | None:
        r, u, f = self._axes @ (np.array([x + self.shift[0], y + self.shift[1], z]) - self._eye)
        if f < 0.1:
            return None
        k = self.size[0] / 2.0 / math.tan(math.radians(self.view.fov) / 2.0) / f
        px, py = self.size[0] / 2.0 + k * r, self.size[1] / 2.0 - k * u
        return (px, py) if 0.0 <= px <= self.size[0] and 0.0 <= py <= self.size[1] else None

    # -------------------------------------------------------- the renderer
    def _settings(self, samples: int, threads: int) -> None:
        s, c = self.scene, self.scene.cycles
        s.render.engine = "CYCLES"
        c.device, c.samples, c.use_adaptive_sampling = "CPU", samples, False
        c.use_denoising, c.denoiser, c.denoising_prefilter = True, "OPENIMAGEDENOISE", "FAST"
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 3, 2, 2, 0
        c.transparent_max_bounces = 6
        c.caustics_reflective = c.caustics_refractive = False
        c.sample_clamp_indirect = 3.0
        c.seed = 1
        s.render.use_persistent_data = True
        s.render.resolution_x, s.render.resolution_y = self.traced
        layer = self.scene.view_layers[0]
        layer.use_pass_z = layer.use_pass_object_index = True
        if threads:
            s.render.threads_mode, s.render.threads = "FIXED", threads
        s.view_settings.view_transform = "AgX"
        s.view_settings.look = "AgX - High Contrast"
        s.view_settings.exposure = 0.55

    def _light(self) -> None:
        world = bpy.data.worlds.new("sky")
        self.scene.world = world
        world.use_nodes = True
        t = world.node_tree
        t.nodes.clear()
        sky = t.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "MULTIPLE_SCATTERING"
        sky.sun_elevation, sky.sun_rotation, sky.sun_disc = SUN[0], math.pi / 2.0 - SUN[1], False
        sky.aerosol_density, sky.air_density = 1.2, 1.3
        back, out = t.nodes.new("ShaderNodeBackground"), t.nodes.new("ShaderNodeOutputWorld")
        # thin clouds
        place, wide, noise, ramp, mix = (t.nodes.new("ShaderNode" + n) for n in
                                         ("TexCoord", "Mapping", "TexNoise", "ValToRGB", "MixRGB"))
        wide.inputs["Scale"].default_value = (1.6, 1.6, 6.0)
        noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 1.7, 9.0
        noise.inputs["Roughness"].default_value = 0.62
        ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.50, 0.80
        ramp.color_ramp.elements[1].color = (0.6, 0.6, 0.6, 1.0)
        mix.inputs[2].default_value = (9.0, 9.2, 9.5, 1.0)
        for a, b in ((place.outputs["Generated"], wide.inputs[0]), (wide.outputs[0], noise.inputs["Vector"]),
                     (noise.outputs[0], ramp.inputs[0]), (ramp.outputs[0], mix.inputs[0]), (sky.outputs[0], mix.inputs[1]),
                     (mix.outputs[0], back.inputs[0]), (back.outputs[0], out.inputs[0])):
            t.links.new(a, b)
        back.inputs[1].default_value = 0.085
        sun = bpy.data.lights.new("sun", "SUN")
        sun.energy, sun.angle, sun.color = 4.6, math.radians(0.9), (1.0, 0.92, 0.80)
        lamp = self._add("sun", sun)
        lamp.rotation_euler = (math.pi / 2.0 - SUN[0], 0.0, SUN[1] + math.pi / 2.0)
        lens = bpy.data.cameras.new("camera")
        lens.sensor_fit, lens.angle = "HORIZONTAL", math.radians(self.view.fov)
        lens.clip_end = 2000.0
        self.camera = self._add("camera", lens)
        self.scene.camera = self.camera

    def _add(self, name: str, data, parent=None):
        o = bpy.data.objects.new(name, data)
        self.scene.collection.objects.link(o)
        if parent is not None:
            o.parent = parent
        return o

    # --------------------------------------------------------------- world
    def _from_panda(self) -> None:
        """Everything the builders of ``RoadScene`` made, as Blender objects."""
        for path in self._root.findAllMatches("**/+GeomNode"):
            node, name = path.node(), path.getName()
            move = np.array(path.getNetTransform().getPos())
            for g in range(node.getNumGeoms()):
                place, colour, uv, faces = _arrays(node.getGeom(g))
                if name == "board":
                    me = _mesh(name, place + move, faces, uv=uv)
                    me.materials.append(_board(path.findTexture("*") or path.getTexture(), len(bpy.data.images)))
                elif name == "area":                      # painted on the ground
                    if path.getParent().getName() != "lines":
                        continue                          # parks and water are in the picture of the ground
                    me = _mesh("lines", place + move + (0.0, 0.0, 0.012 - (place + move)[0, 2]), faces)
                    me.materials.append(_worn_paint())
                else:
                    me = _mesh(name, place + move, faces, colour)
                    for m in self._materials:
                        me.materials.append(m)
                self._add(name, me)

    def _ground(self) -> None:
        """One plane; a picture tells its shader how far every place is from the edge of the road (m, inside is
        positive), how much tyres wear it, and where grass and water are."""
        lo = np.minimum(self.drive.route.min(axis=0), self.drive.route.max(axis=0)) + self.shift - 1.15 * SIGHT
        size = float(max(self.drive.route.max(axis=0) + self.shift + 1.15 * SIGHT - lo))
        k = MASK / size

        def paint(area) -> np.ndarray:
            img = np.zeros((MASK, MASK), np.uint8)
            for part in getattr(area, "geoms", [area]):
                if part.geom_type == "Polygon" and not part.is_empty:
                    rings = [np.round((np.asarray(r.coords)[:, :2] + self.shift - lo) * k * 16.0).astype(np.int32)
                             for r in (part.exterior, *part.interiors)]
                    cv2.fillPoly(img, rings, 255, lineType=cv2.LINE_AA, shift=4)
            return img

        road = paint(self._road.buffer(0.4).buffer(-0.4))
        inside = cv2.distanceTransform((road > 127).astype(np.uint8), cv2.DIST_L2, 5) / k
        outside = cv2.distanceTransform((road <= 127).astype(np.uint8), cv2.DIST_L2, 5) / k
        edge = np.clip(0.5 + (inside - outside) / 8.0, 0.0, 1.0)
        wear = np.zeros((MASK, MASK), np.uint8)
        for l in self._near:
            for off in (-0.85, 0.85):
                p = np.round((np.asarray(l.centerline.offset(off)) + self.shift - lo) * k * 16.0).astype(np.int32)
                cv2.polylines(wear, [p], False, 255, max(1, int(0.55 * k)), cv2.LINE_AA, 4)
        wear = cv2.GaussianBlur(wear, (0, 0), 0.35 * k)
        green = paint(unary_union(self._scenery.green)) if self._scenery.green else np.zeros_like(road)
        water = paint(unary_union(self._scenery.water)) if self._scenery.water else np.zeros_like(road)
        a = os.path.join(self._folder.name, "edge.png")
        b = os.path.join(self._folder.name, "ground.png")
        cv2.imwrite(a, (edge[::-1] * 65535).astype(np.uint16))
        cv2.imwrite(b, np.dstack([water, green, wear])[::-1])
        far = 1400.0
        me = _mesh("ground", np.array([(lo[0] - far, lo[1] - far, 0), (lo[0] + size + far, lo[1] - far, 0),
                                       (lo[0] + size + far, lo[1] + size + far, 0), (lo[0] - far, lo[1] + size + far, 0)]),
                   np.array([(0, 1, 2), (0, 2, 3)]))
        me.materials.append(_ground_material(a, b, lo, size))
        self._add("ground", me)

    # ---------------------------------------------------- beside the road
    @staticmethod
    def house(mesh: Solid, outline: np.ndarray, height: float, rng, fine: bool) -> None:
        _house(mesh, outline, height, rng, fine)

    def tree(self, mesh, x: float, y: float, rng) -> None:
        self._trees.append((x, y, bool(rng.random() < 0.2), int(rng.integers(5)), rng.uniform(0.75, 1.3),
                            rng.uniform(0.0, 6.28)))

    def _plant_trees(self) -> None:
        palms, broad = [_palm(s) for s in range(2)], [_broadleaf(s) for s in range(5)]
        for p in palms + broad:
            for m in self._materials:
                p.materials.append(m)
        yaw = _smooth_heading(self.drive, self.view.smooth)
        ego = np.array([m.ego[:2] for m in self.drive.moments]) + self.shift
        flight = LineString(ego - self.view.behind * np.column_stack([np.cos(yaw), np.sin(yaw)]))
        for x, y, palm, k, size, turn in self._trees:
            if flight.distance(Point(x, y)) < (4.5 if palm else 6.5 * size):
                continue                                  # the camera would fly through its leaves
            o = self._add("tree", palms[k % 2] if palm else broad[k])
            o.location, o.rotation_euler, o.scale = (x, y, 0.0), (0.0, 0.0, turn), (size, size, size)

    def _pave_fronts(self) -> None:
        """Concrete in front of the houses along the way."""
        way = LineString(self.drive.route)
        near = [b.buffer(3.4, join_style="mitre") for b in self._outlines if b.distance(way) < 70.0]
        self._paved = unary_union(near).difference(self._road.buffer(PATH - 0.1))
        if self._scenery.green or self._scenery.water:
            self._paved = self._paved.difference(unary_union(self._scenery.green + self._scenery.water))
        if not self._paved.is_empty:
            mesh = Solid("fronts", STONE)
            mesh.slab(translate(self._paved.simplify(0.05), *self.shift), 0.0, 0.08, (0.50, 0.47, 0.43))
            mesh.attach(self._root)

    def _plant_weeds(self) -> None:
        """Bushes and tufts of grass on the open ground, more of them near walls and trees."""
        kinds = [_bush(s) for s in range(4)]
        for me in kinds:
            for m in self._materials:
                me.materials.append(m)
        way, rng = self.drive.route, np.random.default_rng(self.drive.seed + 1)
        taken = prep(unary_union([self._road.buffer(1.2 + PATH), *(b.buffer(0.3) for b in self._outlines), self._paved, *self._scenery.water]))
        hidden = prep(self._looked_through())
        middle = way[rng.integers(0, len(way), 2600)] + rng.normal(0.0, 26.0, (2600, 2))
        for p in middle:
            if taken.contains(Point(p)) or hidden.contains(Point(p)):
                continue
            o, size = self._add("bush", kinds[int(rng.integers(4))]), 0.35 + 0.75 * rng.random() ** 2.5
            o.location, o.scale = (p[0] + self.shift[0], p[1] + self.shift[1], 0.0), (size, size, size * rng.uniform(0.7, 1.2))
            o.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 6.28))

    def _put_up_poles(self) -> None:
        """Electric poles along the bigger roads, with their wires and street lamps."""
        mesh, taken = Solid("poles", STONE), unary_union([self._road.buffer(0.3), *self._outlines])
        hidden, way = self._looked_through(), LineString(self.drive.route)
        for lane in self._near:
            line = lane.centerline
            if lane.in_junction or lane.priority < MARKED or lane.left_id is not None or line.length < 25.0:
                continue
            last = None
            for s in np.arange(6.0, line.length, 30.0):
                h, off = line.heading_at(s), lane.width / 2.0 + 0.9
                side = np.array([-math.sin(h), math.cos(h)])
                p = np.asarray(line.point_at(s)) + off * side
                spot = Point(p)
                if way.distance(spot) > 160.0 or taken.intersects(spot) or hidden.intersects(spot):
                    last = None
                    continue
                q = p + self.shift
                _pole(mesh, q, h)
                tops = [np.array([*(q + r * side), 8.3]) for r in (-0.8, 0.0, 0.8)] + [np.array([*q, 7.2])]
                if last is not None:
                    for a, b in zip(last, tops):
                        _wire(mesh, a, b)
                last = tops
        if mesh.n:
            mesh.attach(self._root)

    # ------------------------------------------------------------ vehicles
    def _vehicles(self) -> dict:
        close = {i for m in self.drive.moments for i, p in m.obstacles.items()
                 if math.hypot(p[0] - m.ego[0], p[1] - m.ego[1]) < NEAR}
        self._cars = _Garage(self)
        out = {"ego": self._cars.car("ego", *self.drive.sizes["ego"][1:], EGO_PAINT, "130")}
        for name in sorted(close):
            kind, length, width = self.drive.sizes[name]
            rng = _dice(name)
            if kind == "TrafficBarrier":
                out[name] = self._cars.barrier(name, length, width)
            elif length in BUILT:
                out[name] = self._cars.built(name, BUILT[length](length, width, rng))
            elif length > 6.0:
                out[name] = self._cars.car(name, length, width, PAINTS[int(rng.integers(len(PAINTS)))], "truck")
            else:
                out[name] = self._cars.car(name, length, width, PAINTS[int(rng.integers(len(PAINTS)))],
                                           ("130", "lada", "130", "beetle", "lada", "130", "130")[int(rng.integers(7))])
        return out

    # ---------------------------------------------------------- the ground
    def _draw(self, k: int) -> None:
        if k == self._shown:
            return
        for o in self._layer:
            me = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(me)
        self._layer, self._shown = [], k
        DriveScene._draw_moment(self, self.drive.moments[k])

    def _paint(self, area, colour, order: int) -> None:
        points, faces = _filled(area)
        if not len(faces):
            return
        z = np.full((len(points), 1), 0.03 + 0.012 * order)
        me = _mesh("overlay", np.hstack([points + self.shift, z]), faces)
        me.materials.append(_glow(SEEN.get(colour, colour)))
        o = self._add("overlay", me)
        o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
        self._layer.append(o)


class _Thing:
    """A vehicle: ``base`` is moved, ``wheels`` (object, steered, radius) turn."""

    def __init__(self, base, objects, wheels=()):
        self.base, self.objects, self.wheels = base, objects, wheels


class _Garage:
    """The vehicle models; each file is read once and its meshes are shared."""

    def __init__(self, scene: BlenderScene):
        self.scene, self.known = scene, {}

    def _load(self, file: Path) -> list:
        """(mesh with its place applied, names of its materials) of a glTF file, x forward and y to the left."""
        if file not in self.known:
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(file))
            new, parts = [o for o in bpy.data.objects if o not in before], []
            bpy.context.view_layer.update()
            for o in new:
                if o.type == "MESH":
                    me = o.data.copy()
                    me.transform(o.matrix_world)
                    parts.append(me)
            for o in new:
                bpy.data.objects.remove(o)
            for me in parts:
                for k, m in enumerate(me.materials):
                    me.materials[k] = _finished(m)
            self.known[file] = parts
        return self.known[file]

    def car(self, name: str, length: float, width: float, paint, model: str) -> _Thing:
        body = self._load(ASSETS / "models" / model / "vehicle.gltf")
        lo, hi = _bounds(body)
        base = self.scene._add(name, None)
        turn = self.scene._add(name, None, base)          # the files look along y
        grow = (width / (hi[0] - lo[0]), length / (hi[1] - lo[1]))
        tall = min(grow[1], 1.1) if model != "truck" else 1.0
        turn.rotation_euler = (0.0, 0.0, -math.pi / 2.0)
        axles, radius, half = _WHEELS[model]
        middle = (hi[1] + lo[1]) / 2.0
        objects = []
        for me in body:
            o = self.scene._add(name, me, turn)
            o.scale, o.location = (grow[0], grow[1], tall), (0.0, -middle * grow[1], 0.0)
            for slot in o.material_slots:
                if slot.material and slot.material.get("body"):
                    slot.link = "OBJECT"
                    slot.material = _car_paint(paint)
            objects.append(o)
        wheels = []
        for y, front in axles:
            for side in (-1.0, 1.0):
                hub = self.scene._add(name, None, turn)
                hub.rotation_mode = "XYZ"
                hub.location = (side * half * grow[0], (y - middle) * grow[1], radius)
                for me in _wheel(self._materials(), radius):
                    w = self.scene._add(name, me, hub)
                    w.scale = (side, 1.0, 1.0)
                    objects.append(w)
                wheels.append((hub, front, radius))
        return _Thing(base, objects, wheels)

    def _materials(self):
        return self.scene._materials

    def barrier(self, name: str, length: float, width: float) -> _Thing:
        m = Solid(name, PAINT)
        w = max(width, length) / 2.0
        for k in range(8):                               # a police barricade in yellow and black
            a, b = -w + k * w / 4.0, -w + (k + 1) * w / 4.0
            colour = ((0.80, 0.52, 0.02), (0.03, 0.03, 0.03))[k % 2]
            for z in (0.95, 0.5):
                m.box((-0.03, a, z), (0.03, b, z + 0.28), colour)
        for y in (-w + 0.08, w - 0.08):
            m.side_view([(-0.35, 0.0), (-0.29, 0.0), (0.03, 1.25), (-0.03, 1.25)], y - 0.03, y + 0.03, (0.75, 0.75, 0.72))
            m.side_view([(0.29, 0.0), (0.35, 0.0), (0.03, 1.25), (-0.03, 1.25)], y - 0.03, y + 0.03, (0.75, 0.75, 0.72))
        return self.built(name, m)

    def built(self, name: str, mesh: Solid) -> _Thing:
        place, colour, _, faces = _arrays(mesh.node().getGeom(0))
        me = _mesh(name, place, faces, colour, smooth=True)
        for m in self._materials():
            me.materials.append(m)
        o = self.scene._add(name, me)
        return _Thing(o, [o])


_TALL = {2.0: 1.6, 2.8: 1.8, 8.5: 2.8, 11.0: 3.0}        # m, by length

# (y of the axle, steered), radius, half the track: in the coordinates of the model files
_WHEELS = {"130": (((1.36, True), (-1.27, False)), 0.33, 0.80), "lada": (((1.42, True), (-1.05, False)), 0.38, 0.80),
           "beetle": (((1.60, True), (-1.02, False)), 0.33, 0.68), "truck": (((1.75, True), (-1.8, False)), 0.45, 1.05)}


# ------------------------------------------------------------------ meshes
def _arrays(geom):
    """Corners, colours (with the kind of face in the last column), texture places and triangles of a Panda geom."""
    data, form = geom.getVertexData(), geom.getVertexData().getFormat()
    out = {}
    for a in range(form.getNumArrays()):
        array, rows = form.getArray(a), data.getArray(a)
        raw = np.frombuffer(bytes(memoryview(rows).cast("B")), np.uint8).reshape(rows.getNumRows(), array.getStride())
        for c in range(array.getNumColumns()):
            col = array.getColumn(c)
            part = raw[:, col.getStart():col.getStart() + col.getTotalBytes()]
            out[str(col.getName())] = part.copy() if col.getTotalBytes() == 4 else \
                np.frombuffer(part.tobytes(), np.float32).reshape(len(raw), -1)
    faces = []
    for k in range(geom.getNumPrimitives()):
        prim = geom.getPrimitive(k).decompose()
        faces.append(np.array(prim.getVertexList(), dtype=np.int32).reshape(-1, 3))
    return out["vertex"][:, :3].astype(float), out.get("color"), out.get("texcoord"), np.concatenate(faces)


def _mesh(name: str, points, faces, colour=None, uv=None, smooth=None):
    """A Blender mesh; ``colour`` (n, 4) bytes holds the kind of material in its last column."""
    me = bpy.data.meshes.new(name)
    points, faces = np.asarray(points, dtype=float), np.asarray(faces, dtype=np.int32)
    if smooth is not None and colour is not None:        # join the faces that share a corner
        key = np.hstack([np.round(points * 2000.0).astype(np.int64), np.asarray(colour, dtype=np.int64)])
        _, first, same = np.unique(key, axis=0, return_index=True, return_inverse=True)
        points, colour, faces = points[first], np.asarray(colour)[first], same.reshape(-1)[faces]
        a, b, c = faces.T
        faces = faces[(a != b) & (b != c) & (a != c)]
    me.vertices.add(len(points))
    me.vertices.foreach_set("co", np.asarray(points, dtype=np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    if colour is not None:
        layer = me.color_attributes.new("paint", "FLOAT_COLOR", "POINT")
        c = np.ones((len(points), 4), np.float32)
        c[:, :3] = (np.asarray(colour)[:, :3] / 255.0) ** 1.6      # the builders think in colours of a screen
        layer.data.foreach_set("color", c.ravel())
        me.polygons.foreach_set("material_index", np.asarray(colour)[faces[:, 0], 3].astype(np.int32))
    if uv is not None:
        me.uv_layers.new(name="uv").data.foreach_set("uv", np.asarray(uv)[faces.ravel()].astype(np.float32).ravel())
    if smooth is not None:
        me.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    me.update(calc_edges=True)
    if smooth is not None:
        me.set_sharp_from_angle(angle=math.radians(38.0))
    return me


def _filled(area) -> tuple[np.ndarray, np.ndarray]:
    """A shapely area as corners (n, 2) and triangles."""
    points, faces = [], []
    for part in getattr(area, "geoms", [area]):
        if part.is_empty or part.geom_type != "Polygon":
            continue
        cut, first = Triangulator(), len(points)

        def corner(p):
            points.append(p[:2])
            return cut.addVertex(p[0], p[1])

        for p in part.exterior.coords[:-1]:
            cut.addPolygonVertex(corner(p))
        for ring in part.interiors:
            cut.beginHole()
            for p in ring.coords[:-1]:
                cut.addHoleVertex(corner(p))
        cut.triangulate()
        faces += [(first + cut.getTriangleV0(i), first + cut.getTriangleV1(i), first + cut.getTriangleV2(i))
                  for i in range(cut.getNumTriangles())]
    return np.array(points, dtype=float).reshape(-1, 2), np.array(faces, dtype=np.int32).reshape(-1, 3)


def _bounds(parts) -> tuple[np.ndarray, np.ndarray]:
    p = np.concatenate([np.array([v.co for v in me.vertices]) for me in parts])
    return p.min(axis=0), p.max(axis=0)


def _wheel(materials, radius: float, known={}) -> list:
    """A tyre with a rim, its axis along x and its outer side towards +x."""
    if radius not in known:
        n = 28
        a = np.arange(n) * 2.0 * math.pi / n

        def lathe(rows, kind, colour):
            pts = np.concatenate([np.column_stack([np.full(n, x), r * np.cos(a), r * np.sin(a)]) for x, r in rows])
            f = [t for i in range(len(rows) - 1) for j in range(n)
                 for t in ((i * n + j, i * n + (j + 1) % n, (i + 1) * n + j),
                           ((i + 1) * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n))]
            c = np.tile(np.array([*(int(255 * v) for v in colour), kind], np.uint8), (len(pts), 1))
            me = _mesh("wheel", pts, f, c, smooth=True)
            for m in materials:
                me.materials.append(m)
            return me

        r = radius
        tyre = lathe([(-0.11, 0.62 * r), (-0.11, 0.93 * r), (-0.08, r), (0.08, r), (0.11, 0.93 * r), (0.10, 0.66 * r)],
                     RUBBER, (0.10, 0.10, 0.10))
        rim = lathe([(0.10, 0.66 * r), (0.085, 0.62 * r), (0.05, 0.55 * r), (0.07, 0.2 * r), (0.08, 0.0)], METAL,
                    (0.62, 0.62, 0.64))
        spokes = Solid("spokes", RUBBER)
        for k in range(8):
            t = k * math.pi / 4.0
            at = [(0.076, r * q * math.cos(t + d), r * q * math.sin(t + d)) for q, d in
                  ((0.28, -0.2), (0.5, -0.17), (0.5, 0.17), (0.28, 0.2))]
            spokes.face(at, (0.03, 0.03, 0.03))
        p, c, _, f = _arrays(spokes.node().getGeom(0))
        holes = _mesh("spokes", p, f, c)
        for m in materials:
            holes.materials.append(m)
        known[radius] = [tyre, rim, holes]
    return known[radius]


def _pole(mesh: Solid, at, heading: float) -> None:
    x, y = at
    mesh.kind = STONE
    mesh.slab(Point(x, y).buffer(0.13, quad_segs=2), 0.0, 8.6, (0.58, 0.56, 0.52))
    c, s = math.cos(heading), math.sin(heading)
    across = np.array([-s, c])
    mesh.kind = METAL
    for z, w in ((8.2, 0.95), (7.1, 0.3)):
        a, b = at - w * across, at + w * across
        mesh.slab(LineString([a, b]).buffer(0.05, cap_style="flat"), z, z + 0.09, (0.35, 0.34, 0.33))
    a, b = at, at - 1.7 * across                          # the lamp reaches over the road
    mesh.slab(LineString([a, b]).buffer(0.035, cap_style="flat"), 7.55, 7.62, (0.45, 0.45, 0.45))
    mesh.slab(LineString([b, b - 0.55 * across]).buffer(0.13, cap_style="flat"), 7.5, 7.62, (0.7, 0.7, 0.7))
    mesh.kind = STONE


def _wire(mesh: Solid, a, b) -> None:
    kind, mesh.kind = mesh.kind, RUBBER
    n, r = 8, 0.016
    p = a + np.linspace(0.0, 1.0, n + 1)[:, None] * (b - a)
    u = np.linspace(-1.0, 1.0, n + 1)
    p[:, 2] -= 0.55 * (1.0 - u ** 2)
    side = np.cross(b - a, (0.0, 0.0, 1.0))
    side *= r / np.linalg.norm(side)
    up = np.array([0.0, 0.0, r])
    for q0, q1 in zip(p, p[1:]):
        ring = (side, up, -side, -up)
        for e, f in zip(ring, ring[1:] + ring[:1]):
            mesh.face((q0 + e, q0 + f, q1 + f, q1 + e), (0.03, 0.03, 0.03))
    mesh.kind = kind


# ------------------------------------------------------------------ houses
class _Wall:
    """Puts boxes on a wall: ``u`` runs along it (m), ``out`` stands off it."""

    def __init__(self, mesh: Solid, a, along, n):
        self.mesh, self.a, self.along, self.n = mesh, a, along, n

    def at(self, u, z, out):
        return (*(self.a + u * self.along + out * self.n), z)

    def sheet(self, u0, u1, z0, z1, out, colour, kind=WALL):
        self.mesh.kind = kind
        self.mesh.face([self.at(u0, z0, out), self.at(u1, z0, out), self.at(u1, z1, out), self.at(u0, z1, out)],
                       colour, (*self.n, 0.0))

    def block(self, u0, u1, z0, z1, out0, out1, colour, kind=WALL):
        self.mesh.kind = kind
        q = {(i, j, k): self.at(u, z, o) for i, u in enumerate((u0, u1)) for j, z in enumerate((z0, z1))
             for k, o in enumerate((out0, out1))}
        for f in (((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)), ((0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)),
                  ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
                  ((1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1))):
            self.mesh.face([q[i] for i in f], colour)


def _house(mesh: Solid, outline: np.ndarray, height: float, rng, fine: bool) -> None:
    """A town house: shops or a door below, windows with sunshades and grilles, balconies, a parapet, tanks."""
    from shapely.geometry import Polygon
    colour = np.array(HOUSES[int(rng.integers(len(HOUSES)))]) * rng.uniform(0.85, 1.05)
    trim = np.clip(colour * (0.72 if rng.random() < 0.5 else 1.18), 0.0, 0.92)
    if np.sum(outline[:, 0] * np.roll(outline[:, 1], -1) - np.roll(outline[:, 0], -1) * outline[:, 1]) < 0.0:
        outline = outline[::-1]
    floors = max(1, int(round(height / 3.2)))
    storey = height / floors
    modern = fine and height > 9.0 and rng.random() < 0.22          # a front of glass
    bay = rng.uniform(2.8, 3.8)
    frame = (0.80, 0.79, 0.76) if rng.random() < 0.5 else (0.22, 0.14, 0.09)
    glass = (0.10, 0.13, 0.15)
    grey = (0.55, 0.54, 0.51)
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        d = b - a
        length = float(np.hypot(*d))
        if length < 0.05:
            continue
        along = d / length
        w = _Wall(mesh, a, along, np.array([along[1], -along[0]]))
        w.sheet(0.0, length, 0.0, height + 0.9, 0.0, colour)
        bays = int(length // bay)
        if not bays:
            continue
        step = length / bays
        if fine:
            w.block(0.0, length, height + 0.82, height + 0.95, -0.1, 0.08, trim)
            for f in range(1, floors + 1):
                w.block(0.0, length, f * storey - 0.12, f * storey, 0.0, 0.07, trim)
        for f in range(floors):
            z = f * storey
            for i in range(bays):
                u = i * step
                if f == 0 and fine:
                    _shop(w, u, step, storey, rng, trim)
                    continue
                if modern:
                    w.sheet(u + 0.06, u + step - 0.06, z + 0.25, z + storey - 0.1, 0.05, (0.08, 0.13, 0.17), GLASS)
                    continue
                wide = 0.62 * step if rng.random() < 0.3 else 0.44 * step
                u0, u1, z0, z1 = u + (step - wide) / 2, u + (step + wide) / 2, z + 0.95, z + min(2.35, storey - 0.4)
                if not fine:
                    w.sheet(u0, u1, z0, z1, 0.03, glass, GLASS)
                    continue
                balcony = rng.random() < 0.22
                if balcony:
                    z0 = z + 0.12
                w.sheet(u0, u1, z0, z1, 0.02, glass, GLASS)
                m = (u0 + u1) / 2
                for p, q in ((u0 - 0.06, u0), (u1, u1 + 0.06), (m - 0.025, m + 0.025)):
                    w.block(p, q, z0, z1, 0.0, 0.08, frame, WALL)
                for p in (z0 - 0.06, z1):
                    w.block(u0 - 0.06, u1 + 0.06, p, p + 0.06, 0.0, 0.08, frame, WALL)
                w.block(u0 - 0.25, u1 + 0.25, z1 + 0.12, z1 + 0.20, 0.0, 0.5, trim)          # sunshade
                if balcony:
                    v0, v1 = u + 0.15, u + step - 0.15
                    w.block(v0, v1, z - 0.02, z + 0.12, 0.0, 1.05, trim)
                    if rng.random() < 0.5:
                        w.block(v0, v1, z + 0.12, z + 1.0, 0.97, 1.05, colour)
                    else:
                        for p in np.arange(v0, v1, 0.16):
                            w.block(p, p + 0.025, z + 0.12, z + 1.0, 1.0, 1.025, (0.2, 0.2, 0.2), METAL)
                        w.block(v0, v1, z + 1.0, z + 1.05, 0.98, 1.04, (0.2, 0.2, 0.2), METAL)
                    if rng.random() < 0.25:                                               # washing
                        for p in np.arange(v0 + 0.2, v1 - 0.5, 0.55):
                            w.sheet(p, p + 0.42, z + 1.1, z + 1.85, 0.8, CLOTHS[int(rng.integers(len(CLOTHS)))], CLOTH)
                elif rng.random() < 0.4:
                    for p in np.arange(u0 + 0.1, u1, 0.14):
                        w.block(p, p + 0.02, z0, z1, 0.09, 0.11, (0.25, 0.25, 0.25), METAL)
                if rng.random() < 0.12:                                                   # air conditioner
                    w.block(u1 + 0.1, u1 + 0.85, z + 0.35, z + 0.9, 0.05, 0.38, (0.74, 0.74, 0.70), PAINT)
    shape = Polygon(outline)
    mesh.kind = STONE
    mesh.slab(shape, height - 0.01, height, grey)
    if fine and shape.area > 40.0:
        for _ in range(int(rng.integers(0, 3))):
            x0, y0, x1, y1 = shape.bounds
            p = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
            if shape.buffer(-1.2).contains(p):
                mesh.kind = PAINT
                mesh.slab(p.buffer(0.7, quad_segs=5), height + 0.6, height + 1.9, (0.05, 0.05, 0.055))
                mesh.slab(p.buffer(0.35, quad_segs=4), height + 1.9, height + 2.05, (0.05, 0.05, 0.055))
                mesh.kind = STONE
                mesh.slab(p.buffer(0.75, quad_segs=2), height, height + 0.6, grey)
        if shape.area > 70.0 and rng.random() < 0.6:
            p = shape.representative_point()
            room = p.buffer(1.9, cap_style="square").intersection(shape.buffer(-0.4))
            mesh.kind = WALL
            mesh.slab(room, height, height + 2.4, tuple(colour))
            mesh.slab(room.buffer(0.25, join_style="mitre"), height + 2.4, height + 2.52, tuple(trim))
    mesh.kind = WALL


def _shop(w: _Wall, u: float, step: float, storey: float, rng, trim) -> None:
    """The ground floor between two pillars: a closed shutter, an open shop, or a wall with a door."""
    top, what = min(2.55, storey - 0.55), rng.random()
    u0, u1 = u + 0.18, u + step - 0.18
    w.block(u - 0.12, u + 0.12, 0.0, storey - 0.15, 0.0, 0.10, trim)
    if what < 0.48:                                      # shutter, with its ribs
        colour = SHUTTERS[int(rng.integers(len(SHUTTERS)))]
        for z in np.arange(0.12, top, 0.12):
            w.block(u0, u1, z, min(z + 0.085, top), 0.0, 0.045, colour, PAINT)
        w.block(u0, u1, top, top + 0.25, 0.0, 0.12, (0.4, 0.4, 0.4), PAINT)
    elif what < 0.85:                                    # open: goods in the dark
        w.sheet(u0, u1, 0.1, top, 0.02, (0.05, 0.045, 0.04), CLOTH)
        if rng.random() < 0.5:                           # shelves
            rows = [(z, 0.12, 0.34, 0.02, 0.16) for z in (0.62, 1.05, 1.48, 1.9)]
        else:                                            # things that hang from the top, over a counter
            rows = [(top - 0.75, 0.3, 0.7, 0.05, 0.1)]
        rows.append((0.12, 0.3, 0.45, 0.05, 0.45))
        for z, low, high, o0, o1 in rows:
            p = u0 + 0.1
            while p < u1 - 0.2:
                q = p + rng.uniform(0.08, 0.4)
                c = np.array(CLOTHS[int(rng.integers(len(CLOTHS)))]) * rng.uniform(0.25, 0.9)
                w.block(p, min(q, u1 - 0.05), z, z + rng.uniform(low, high), o0, o1, c, CLOTH)
                p = q + rng.choice((0.02, 0.02, 0.15, 0.4))
        w.block(u0, u1, 0.0, 0.14, 0.0, 0.6, (0.50, 0.49, 0.46), STONE)
        if rng.random() < 0.6:                           # awning
            c, z = np.array(CLOTHS[int(rng.integers(len(CLOTHS)))]), top + 0.15
            w.mesh.kind = CLOTH
            for s in (1, -1):
                w.mesh.face([w.at(u0, z, 0.05), w.at(u0, z - 0.45, 1.25), w.at(u1, z - 0.45, 1.25), w.at(u1, z, 0.05)][::s],
                            c)
    else:
        w.block(u0 + 0.3, u0 + 1.25, 0.1, 2.15, 0.0, 0.05, (0.25, 0.14, 0.08), PAINT)
        if step > 2.9:
            w.sheet(u0 + 1.6, u1 - 0.2, 1.0, 2.1, 0.02, (0.10, 0.13, 0.15), GLASS)
            w.block(u0 + 1.4, u1, 2.2, 2.28, 0.0, 0.45, trim)


# ------------------------------------------------------------------- trees
def _broadleaf(seed: int):
    """A street tree: a forked trunk and a crown of leaves, about 7 m high."""
    rng = np.random.default_rng(100 + seed)
    wood = Solid("tree", CLOTH)
    tips = []

    def branch(p, d, length, r, depth):
        q = p + d * length
        limb(wood, p, q, r, 0.68 * r)
        if depth == 0:
            tips.append(q)
            return
        for _ in range(3 if depth > 1 else 2):
            e = d + rng.normal(0.0, 0.55, 3) + (0.0, 0.0, 0.1)
            branch(q, e / np.linalg.norm(e), length * rng.uniform(0.62, 0.85), 0.62 * r, depth - 1)
        tips.append(q)

    branch(np.zeros(3), np.array([0.03, 0.02, 1.0]), rng.uniform(1.9, 2.5), 0.17, 3)
    place, colour, _, faces = _arrays(wood.node().getGeom(0))
    tips = np.array([t for t in tips if t[2] > 2.6])
    n = 520
    at = np.repeat(tips, n, axis=0)
    at = at + rng.normal(0.0, 1.0, at.shape) * (0.62, 0.62, 0.42)
    return _with_leaves(place, colour, faces, at, rng, 0.085, np.array([0.13, 0.19, 0.045]) * rng.uniform(0.85, 1.2))


def _palm(seed: int):
    """A coconut palm with feathered fronds."""
    rng = np.random.default_rng(200 + seed)
    wood = Solid("tree", CLOTH)
    height, lean = rng.uniform(8.0, 9.5), rng.uniform(-0.6, 0.6, 2)
    path = [np.array([*(lean * (z / height) ** 2), z]) for z in np.linspace(0.0, height, 8)]
    for a, b in zip(path, path[1:]):
        limb(wood, a, b, 0.15, 0.14)
    top, wood.kind = path[-1], LEAF
    for k in range(20):
        turn, rise = 2.399 * k, rng.uniform(-0.2, 1.1)
        out = np.array([math.cos(turn), math.sin(turn), 0.0])
        rib = [top + out * 3.4 * u * math.cos(0.4 * rise) + (0.0, 0.0, rise * 1.8 * u - 2.6 * u * u) for u in
               np.linspace(0.0, 1.0, 9)]
        across = np.cross(out, (0.0, 0.0, 1.0))
        for a, b in zip(rib, rib[1:]):
            limb(wood, a, b, 0.02, 0.02, 3, (0.30, 0.34, 0.12))
        for u in np.linspace(0.08, 0.99, 46):
            j = min(int(u * 8), 7)
            p = rib[j] + (rib[j + 1] - rib[j]) * (u * 8 - j)
            reach = 0.75 * math.sin(math.pi * min(1.0, u * 0.85 + 0.12)) + 0.1
            for s in (-1.0, 1.0):
                tip = p + s * across * reach + 0.35 * reach * out + (0.0, 0.0, -0.45 * reach)
                wood.face((p - 0.055 * out, p + 0.055 * out, tip), np.array([0.26, 0.36, 0.10]) * rng.uniform(0.75, 1.2))
    place, colour, _, faces = _arrays(wood.node().getGeom(0))
    return _mesh("palm", place, faces, colour)


def _bush(seed: int):
    rng = np.random.default_rng(300 + seed)
    if seed % 2:                                         # a tuft of grass
        n = 160
        foot, a = rng.normal(0.0, 0.16, (n, 2)), rng.uniform(0.0, 6.28, n)
        out, reach, high = np.column_stack([np.cos(a), np.sin(a)]), rng.uniform(0.05, 0.3, n), rng.uniform(0.25, 0.65, n)
        side = np.column_stack([-out[:, 1], out[:, 0]]) * 0.012
        p = np.stack([np.column_stack([foot - side, np.zeros(n)]), np.column_stack([foot + side, np.zeros(n)]),
                      np.column_stack([foot + out * reach[:, None], high])], axis=1).reshape(-1, 3)
        c = np.clip(np.array([0.30, 0.32, 0.12]) * rng.uniform(0.7, 1.4, (n, 1)), 0.0, 1.0)
        c = np.hstack([(c * 255).astype(np.uint8), np.full((n, 1), LEAF, np.uint8)])
        return _mesh("bush", p, np.arange(3 * n).reshape(-1, 3), np.repeat(c, 3, axis=0))
    at = rng.normal(size=(1500, 3))
    at *= (rng.random((1500, 1)) ** 0.4) / np.linalg.norm(at, axis=1)[:, None]
    at = np.abs(at * (0.75, 0.75, 0.9)) * (np.sign(at) * (1, 1, 0) + (0, 0, 1))
    return _with_leaves(np.zeros((0, 3)), np.zeros((0, 4), np.uint8), np.zeros((0, 3), np.int32), at, rng, 0.07,
                        np.array([0.11, 0.17, 0.045]) * rng.uniform(0.8, 1.2))


def _with_leaves(place, colour, faces, at, rng, size, tint):
    n = len(at)
    a = rng.normal(size=(n, 3)) + (0.0, 0.0, -0.3)
    a /= np.linalg.norm(a, axis=1)[:, None]
    b = np.cross(a, rng.normal(size=(n, 3)))
    b /= np.linalg.norm(b, axis=1)[:, None]
    s = size * rng.uniform(0.7, 1.4, (n, 1))
    quad = np.stack([at - a * s, at + b * s * 0.5, at + a * s, at - b * s * 0.5], axis=1).reshape(-1, 3)
    c = np.clip(tint * rng.uniform(0.7, 1.35, (n, 1)) * (1.0, rng.uniform(0.95, 1.1), 1.0), 0.0, 1.0)
    c = np.hstack([(c ** (1 / 1.6) * 255).astype(np.uint8), np.full((n, 1), LEAF, np.uint8)])
    first = len(place) + 4 * np.arange(n)[:, None]
    f = np.concatenate([first + (0, 1, 2), first + (0, 2, 3)])
    return _mesh("tree", np.vstack([place, quad]), np.vstack([faces, f]), np.vstack([colour, np.repeat(c, 4, axis=0)]))


__all__ = ["BlenderScene"]
