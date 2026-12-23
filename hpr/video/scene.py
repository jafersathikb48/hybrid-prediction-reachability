"""A recorded drive in MetaDrive's 3D world, one picture at a time.

``DriveScene`` builds the road and the obstacles of the recorded episode again, in a simulator with
a window, and from then on only places things: the physics never runs, so every picture shows the
drive as it was. What the system knew is drawn flat on the road:

* the way the ego takes in the next 2 s, green when it is the agent's own choice and amber when
  the shield changed it, with a thin red line where the agent wanted to go;
* the places every obstacle could reach in those 2 s (the reachable sets the shield checks);
* the predicted paths of the vehicles that matter, with a dot for every second.

A window needs a display. Without one (a server) run under ``xvfb-run``; MetaDrive then renders on
the CPU, which is slow but gives the same pictures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from metadrive.constants import CamMask, TerrainProperty
from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat,
                          GeomVertexWriter, Point2, Point3, SamplerState, TransparencyAttrib, Triangulator,
                          loadPrcFileData)
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from hpr.env.metadrive_sim import MetaDriveConfig, MetaDriveSim
from hpr.rl.shield import FAILSAFE, PROPOSED, REPLACED

from .recording import Drive

GROUND = 0.05                        # m above the road at which the lowest layer is drawn
GROUND_SIZE = 1024                   # m along each side of the landscape
TEXTURE = 16384                      # pixels along each side of its texture
SETTLE = 40                          # physics steps for the cars to sink onto their springs
COLOURS = {                          # red, green, blue, opacity
    PROPOSED: (0.03, 0.62, 0.22, 0.65), REPLACED: (1.0, 0.30, 0.0, 0.75), FAILSAFE: (0.95, 0.03, 0.03, 0.7),
    "asked": (0.85, 0.0, 0.02, 1.0),
    "high_risk": (1.0, 0.10, 0.03, 0.34), "low_risk": (1.0, 0.8, 0.1, 0.16), "static": (0.55, 0.15, 0.75, 0.30),
    "path": (0.1, 0.75, 1.0, 0.95),
}


@dataclass
class View:
    """Where the camera is: behind and above the ego, looking ahead of it."""

    behind: float = 16.0             # m
    height: float = 8.5              # m
    ahead: float = 12.0              # m ahead of the ego that it looks at
    fov: float = 58.0                # degrees across the picture
    smooth: float = 0.8              # s over which turns of the camera are smoothed


class DriveScene:
    """The world of ``drive``; ``picture(t)`` shows it at ``t`` seconds of the episode."""

    def __init__(self, drive: Drive, size: tuple[int, int] = (1920, 1080), view: View | None = None,
                 config: MetaDriveConfig | None = None):
        self.drive, self.size, self.view = drive, size, view or View()
        self.shift = np.zeros(2)                         # from the places of the drive to those in this world
        # lane lines are painted into one big texture of the ground; at this scale it just fits a graphics card
        TerrainProperty.get_semantic_map_pixel_per_meter = classmethod(lambda cls: TEXTURE // GROUND_SIZE)
        self.sim = MetaDriveSim(_with_window(config or MetaDriveConfig(), size))
        self._build()
        engine = self.engine = self.sim.env.engine
        engine.force_fps.disable()
        for name in (engine.main_camera.CHASE_TASK_NAME, engine.main_camera.TOP_DOWN_TASK_NAME):
            engine.taskMgr.remove(name)
        engine.pbrpipe.msaa_samples = 4
        # the terrain shader compares depths itself, so it must read them as they are
        engine.pssm.depth_tex.setMinfilter(SamplerState.FT_nearest)
        engine.pssm.depth_tex.setMagfilter(SamplerState.FT_nearest)
        engine.cam.node().getLens().setFov(self.view.fov)
        self.things = {**self._obstacles(), "ego": self.sim.env.agent}
        for _ in range(SETTLE):
            engine.step_physics_world()
        self.heights = {i: o.origin.getZ() for i, o in self.things.items()}
        self.tracks = {i: _Track(drive, i) for i in self.things}
        self._camera_yaw = _smooth_heading(drive, self.view.smooth)
        self._layer = None
        self._shown = None
        self.picture(drive.times[0])                     # the first picture still loads textures

    def close(self) -> None:
        self.sim.close()

    # --------------------------------------------------------------- world
    @property
    def lane_map(self):
        """The road network, in the places of the drive."""
        return self.sim.lane_map

    def _build(self) -> None:
        """Set up the road of the drive."""
        self.sim.load(self.drive.seed, self.drive.mix)

    def _obstacles(self) -> dict:
        """The MetaDrive object of every obstacle of the drive."""
        manager = self.sim.env.engine.obstacle_manager
        return {manager.names[o.id]: o for o in manager.static + manager.asleep + manager.driving}

    # ------------------------------------------------------------ pictures
    def picture(self, t: float) -> np.ndarray:
        """(H, W, 3) uint8, red green blue."""
        for i, thing in self.things.items():
            pose = self.tracks[i].at(t)
            if pose is None:
                thing.origin.hide()
                continue
            thing.origin.show()
            x, y, yaw = pose
            thing.set_position((x + self.shift[0], y + self.shift[1]), self.heights[i])
            thing.set_heading_theta(yaw)
        self._turn_wheels(t)
        self._look(t)
        self._draw(int(np.clip(np.searchsorted(self.drive.times, t + 1e-6) - 1, 0, len(self.drive.moments) - 1)))
        self.engine.taskMgr.step()
        shot = self.engine.win.getScreenshot()
        data = np.frombuffer(shot.getRamImageAs("RGB"), np.uint8)
        return data.reshape(shot.getYSize(), shot.getXSize(), 3)[::-1].copy()

    def pixel(self, x: float, y: float, z: float) -> tuple[float, float] | None:
        """Where a place in the world is in the last picture; None if it is not in it."""
        lens, out = self.engine.cam.node().getLens(), Point2()
        place = Point3(x + self.shift[0], y + self.shift[1], z)
        seen = lens.project(self.engine.cam.getRelativePoint(self.engine.render, place), out)
        return ((out[0] + 1.0) / 2.0 * self.size[0], (1.0 - out[1]) / 2.0 * self.size[1]) if seen else None

    def _look(self, t: float) -> None:
        x, y = np.add(self.tracks["ego"].at(t)[:2], self.shift)
        yaw = float(np.interp(t, self.drive.times, self._camera_yaw))
        c, s, v = math.cos(yaw), math.sin(yaw), self.view
        self.engine.camera.setPos(x - v.behind * c, y - v.behind * s, v.height)
        self.engine.camera.lookAt(Point3(x + v.ahead * c, y + v.ahead * s, 0.0))

    def _turn_wheels(self, t: float) -> None:
        for i, thing in self.things.items():
            wheels = getattr(thing, "wheels", None)
            if not wheels or self.tracks[i].at(t) is None:
                continue
            rolled = math.degrees(self.tracks[i].distance(t) / thing.TIRE_RADIUS) % 360.0
            steer = math.degrees(self.tracks[i].steer(t))
            for k, wheel in enumerate(thing.origin.findAllMatches("**/wheel")):
                wheel.setHpr(steer if k < 2 else 0.0, -rolled, 0.0)

    # ---------------------------------------------------------- the ground
    def _draw(self, k: int) -> None:
        if k == self._shown:
            return
        if self._layer is not None:
            self._layer.removeNode()
        self._shown, m = k, self.drive.moments[k]
        self._layer = lay_flat(self.engine.render, "overlay")
        self._layer.setPos(*self.shift, 0.0)
        self._draw_moment(m)

    def _draw_moment(self, m) -> None:
        for order, label in enumerate(("low_risk", "static", "high_risk")):
            shapes = [_area(caps) for i, (kind, caps) in m.sets.items() if _group(kind, i, self.drive) == label]
            if shapes:
                area = unary_union(shapes).simplify(0.05)
                self._paint(area, COLOURS[label], order)
                r, g, b, a = COLOURS[label]
                self._paint(area.boundary.buffer(0.07), (r, g, b, min(1.0, 2.5 * a)), order)
        for paths in m.paths.values():
            for share, places, _ in paths:
                if share < 0.1 or np.hypot(*(places[-1] - places[0])) < 1.0:
                    continue
                r, g, b, a = COLOURS["path"]
                line = LineString(places)
                per_second = max(1, int(round((len(places) - 1) / 4.0)))
                dots = [Point(p).buffer(0.38) for p in places[per_second::per_second]]
                self._paint(unary_union([line.buffer(0.11), *dots]), (r, g, b, a * (0.35 + 0.65 * share)), 3)
        if m.chosen is not None:
            self._ribbon(m.chosen, 0.8 * self.drive.sizes["ego"][2] / 2.0, COLOURS[m.shield], 4)
        if m.asked is not None:
            self._ribbon(m.asked, 0.12, COLOURS["asked"], 5)

    def _ribbon(self, points: np.ndarray, half: float, colour, order: int) -> None:
        if np.hypot(*(points[-1] - points[0])) > 0.3:
            self._paint(LineString(points).buffer(half, cap_style="flat"), colour, order)

    def _paint(self, area, colour, order: int) -> None:
        """Fill a shapely area on the road."""
        node = flat(area, colour)
        if node is not None:
            path = self._layer.attachNewNode(node)
            path.setZ(GROUND + 0.01 * order)
            path.setBin("fixed", order)


def lay_flat(parent, name: str):
    """A node for flat areas on the ground: see-through, not lit, and without a shadow."""
    layer = parent.attachNewNode(name)
    layer.setShaderOff(100)
    layer.setLightOff(100)
    layer.setTransparency(TransparencyAttrib.MAlpha)
    layer.setDepthWrite(False)
    layer.setTwoSided(True)
    layer.hide(CamMask.Shadow)
    return layer


def flat(area, colour) -> GeomNode | None:
    """A shapely area as triangles in one colour, None if there is nothing to fill."""
    data = GeomVertexData("area", GeomVertexFormat.getV3c4(), Geom.UHStatic)
    place, paint = GeomVertexWriter(data, "vertex"), GeomVertexWriter(data, "color")
    faces, n = GeomTriangles(Geom.UHStatic), 0
    for part in getattr(area, "geoms", [area]):
        if part.is_empty or part.geom_type != "Polygon":
            continue
        cut = Triangulator()
        points = []

        def corner(p):
            points.append(p)
            return cut.addVertex(p[0], p[1])

        for p in part.exterior.coords[:-1]:
            cut.addPolygonVertex(corner(p))
        for ring in part.interiors:
            cut.beginHole()
            for p in ring.coords[:-1]:
                cut.addHoleVertex(corner(p))
        cut.triangulate()
        for p in points:
            place.addData3(p[0], p[1], 0.0)
            paint.addData4(*colour)
        for i in range(cut.getNumTriangles()):
            faces.addVertices(n + cut.getTriangleV0(i), n + cut.getTriangleV1(i), n + cut.getTriangleV2(i))
        n += len(points)
    if not n:
        return None
    geom = Geom(data)
    geom.addPrimitive(faces)
    node = GeomNode("area")
    node.addGeom(geom)
    return node


class _Track:
    """The motion of one thing between the recorded moments."""

    def __init__(self, drive: Drive, name: str):
        rows = [(m.time, *(m.ego if name == "ego" else (*m.obstacles[name], 0.0)))
                for m in drive.moments if name == "ego" or name in m.obstacles]
        self.rows = np.array(rows, dtype=float).reshape(-1, 6)
        self.ahead = self._along()

    def _along(self) -> np.ndarray:
        steps = np.hypot(*np.diff(self.rows[:, 1:3], axis=0).T) if len(self.rows) > 1 else np.zeros(0)
        return np.concatenate([[0.0], np.cumsum(steps)])

    def at(self, t: float) -> tuple[float, float, float] | None:
        """Position and heading, or None once the thing has left the road."""
        r = self.rows
        if not len(r) or t > r[-1, 0] + 1e-6:
            return None
        k = int(np.clip(np.searchsorted(r[:, 0], t, side="right") - 1, 0, max(len(r) - 2, 0)))
        if len(r) == 1:
            return tuple(r[0, 1:4])
        a, b = r[k], r[k + 1]
        dt = b[0] - a[0]
        u = float(np.clip((t - a[0]) / dt, 0.0, 1.0))
        # a cubic with the recorded speeds at both ends
        h = (2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2)
        chord = math.atan2(b[2] - a[2], b[1] - a[1]) if self.ahead[k + 1] - self.ahead[k] > 0.05 else a[3]
        turn = (b[3] - a[3] + math.pi) % (2.0 * math.pi) - math.pi
        # the centre of a turning car moves half a turn either side of the chord
        x, y = (h[0] * a[i] + h[2] * b[i] + dt * (h[1] * a[4] * f(chord - turn / 2.0) + h[3] * b[4] * f(chord + turn / 2.0))
                for i, f in ((1, math.cos), (2, math.sin)))
        return float(x), float(y), float(a[3] + u * turn)

    def distance(self, t: float) -> float:
        return float(np.interp(t, self.rows[:, 0], self.ahead))

    def steer(self, t: float) -> float:
        return float(np.interp(t, self.rows[:, 0], self.rows[:, 5]))


def _with_window(cfg: MetaDriveConfig, size) -> MetaDriveConfig:
    loadPrcFileData("", "framebuffer-multisample 0\nmultisamples 0")      # the picture is smoothed on its own
    extra = {"window_size": size, "show_interface": False, "show_logo": False, "show_fps": False,
             "multi_thread_render": False, "height_scale": 40, "drivable_area_extension": 15, "shadow_range": 80,
             "map_region_size": GROUND_SIZE,
             **cfg.extra}
    return replace(cfg, render=True, extra=extra)


def _smooth_heading(drive: Drive, seconds: float) -> np.ndarray:
    yaw = np.unwrap([m.ego[2] for m in drive.moments])
    step = float(np.median(np.diff(drive.times)))
    reach = int(3 * seconds / step)
    w = np.exp(-0.5 * (np.arange(-reach, reach + 1) * step / seconds) ** 2)
    return np.convolve(np.pad(yaw, reach, mode="edge"), w / w.sum(), mode="valid")


def _area(caps: np.ndarray):
    """The union of capsules (x0, y0, x1, y1, radius)."""
    return unary_union([(LineString([c[:2], c[2:4]]) if np.hypot(*(c[2:4] - c[:2])) > 1e-6 else Point(c[:2]))
                        .buffer(c[4], quad_segs=6) for c in caps])


def _group(label: str, name: str, drive: Drive) -> str:
    if drive.sizes[name][0] != "vehicle":
        return "static"
    return label if label in ("high_risk", "low_risk") else "low_risk"


__all__ = ["DriveScene", "View", "COLOURS"]
