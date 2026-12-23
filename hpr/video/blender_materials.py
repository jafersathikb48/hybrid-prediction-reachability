"""The surfaces of ``blender_scene``, as shader nodes for Cycles."""

from __future__ import annotations

from pathlib import Path

import bpy
import cv2
import metadrive
import numpy as np

from .solid import CLOTH, GLASS, LAMP, LEAF, METAL, PAINT, RUBBER, STONE, TAIL, WALL

TEXTURES = Path(metadrive.__file__).parent / "assets" / "textures"
AIR = (0.50, 0.57, 0.66, 1.0)        # what far things fade to
HAZE = 1500.0                        # m
CELLS = 32                           # across the picture of clouds


def _image(name: str, values: np.ndarray):
    h, w = values.shape
    img = bpy.data.images.new(name, w, h, float_buffer=True, is_data=True)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[:, :, :3] = values[:, :, None]
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def _clouds(fine: bool, n: int = 2048):
    """Smooth random values that repeat after ``CELLS`` cells, with finer ones on top if ``fine``."""
    name = f"clouds {fine}"
    if name not in bpy.data.images:
        rng, out, size, share = np.random.default_rng(5), np.zeros((n, n), np.float32), CELLS, 1.0
        for _ in range(6 if fine else 1):
            grid = np.pad(rng.normal(size=(size, size)).astype(np.float32), 4, mode="wrap")
            k = n // size
            big = cv2.resize(grid, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)[4 * k:-4 * k, 4 * k:-4 * k]
            out, size, share = out + share * big, 2 * size, 0.55 * share
        _image(name, np.clip(0.5 + 0.105 * (out - out.mean()) / out.std(), 0.0, 1.0))
    return bpy.data.images[name]


def _cracks(n: int = 4096):
    """Cracks of old asphalt, 40 m to a side: the borders of irregular cells."""
    if "cracks" not in bpy.data.images:
        rng, pad = np.random.default_rng(6), n // 4
        seeds = np.full((n + 2 * pad, n + 2 * pad), 255, np.uint8)
        at = rng.integers(0, n, (260, 2))
        for a in (-n, 0, n):
            for b in (-n, 0, n):
                q = at + (a + pad, b + pad)
                q = q[((q >= 0) & (q < len(seeds))).all(axis=1)]
                seeds[q[:, 1], q[:, 0]] = 0
        _, cell = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        cell = cell.astype(np.float32)
        lines = ((cell != np.roll(cell, 1, axis=0)) | (cell != np.roll(cell, 1, axis=1))).astype(np.float32)
        y, x = np.mgrid[:n, :n].astype(np.float32) + pad
        for size, reach in ((32, 40.0), (256, 7.0)):       # no crack is straight
            for v in (x, y):
                grid = np.pad(rng.normal(size=(size, size)).astype(np.float32), 4, mode="wrap")
                k = n // size
                v += reach * cv2.resize(grid, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)[4 * k:-4 * k, 4 * k:-4 * k]
        _image("cracks", cv2.GaussianBlur(cv2.remap(lines, x, y, cv2.INTER_LINEAR), (0, 0), 0.8) * 1.6)
    return bpy.data.images["cracks"]


class _Nodes:
    """Shorthand for building a shader."""

    def __init__(self, name: str):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.tree = self.m.node_tree
        self.tree.nodes.clear()

    def add(self, kind: str, **settings):
        node = self.tree.nodes.new("ShaderNode" + kind)
        for k, v in settings.items():
            setattr(node, k, v)
        return node

    def put(self, value, socket) -> None:
        """A number, a colour, or the output of another node into ``socket``."""
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, how: str, *values, clamp: bool = False):
        node = self.add("Math", operation=how, use_clamp=clamp)
        for v, s in zip(values, node.inputs):
            self.put(v, s)
        return node.outputs[0]

    def mix(self, share, a, b, how: str = "MIX"):
        node = self.add("MixRGB", blend_type=how)
        for v, s in zip((share, a, b), node.inputs):
            self.put(v, s)
        return node.outputs[0]

    def place(self):
        return self.add("NewGeometry").outputs["Position"]

    def noise(self, scale: float, detail: float = 4.0, where=None, stretch=(1.0, 1.0, 1.0)):
        """Cloudy values around 0.5, from a picture: far quicker than working them out at every ray."""
        wide = self.add("Mapping")
        self.put(where or self.place(), wide.inputs[0])
        k = scale / CELLS
        wide.inputs["Scale"].default_value = tuple(k * v for v in stretch)
        wide.inputs["Location"].default_value = (0.37 * scale, 0.61 * scale, 0.13)
        node = self.add("TexImage", image=_clouds(detail > 2.0), projection="BOX")
        self.put(wide.outputs[0], node.inputs[0])
        return node.outputs[0]

    def between(self, value, lo: float, hi: float, a: float = 0.0, b: float = 1.0):
        node = self.add("MapRange", interpolation_type="SMOOTHSTEP")
        for v, s in zip((value, lo, hi, a, b), node.inputs):
            self.put(v, s)
        return node.outputs[0]

    def surface(self, colour, rough=0.8, metal=0.0, bump=None, depth: float = 0.02, shine: float = 0.5, coat: float = 0.0):
        s = self.add("BsdfPrincipled")
        for v, k in ((colour, "Base Color"), (rough, "Roughness"), (metal, "Metallic"), (shine, "Specular IOR Level"),
                     (coat, "Coat Weight")):
            self.put(v, s.inputs[k])
        if coat:
            s.inputs["Coat Roughness"].default_value = 0.04
        if bump is not None:
            b = self.add("Bump")
            b.inputs["Distance"].default_value = depth
            self.put(bump, b.inputs["Height"])
            self.put(b.outputs[0], s.inputs["Normal"])
        return s.outputs[0]

    def finish(self, shader, hazy: bool = True):
        out = self.add("OutputMaterial")
        self.tree.links.new(self.air(shader) if hazy else shader, out.inputs[0])
        self.m.cycles.emission_sampling = "NONE"         # glowing is a look here; as real lamps they take most of the time
        return self.m

    def air(self, shader):
        """Far things lose their colour to the air."""
        far = self.add("CameraData").outputs["View Distance"]
        share = self.math("SUBTRACT", 1.0, self.math("EXPONENT", self.math("DIVIDE", far, -HAZE)))
        seen = self.math("MULTIPLY", share, self.add("LightPath").outputs["Is Camera Ray"])
        light, mix = self.add("Emission"), self.add("MixShader")
        light.inputs[0].default_value = AIR
        self.put(seen, mix.inputs[0])
        self.tree.links.new(shader, mix.inputs[1])
        self.tree.links.new(light.outputs[0], mix.inputs[2])
        return mix.outputs[0]


def material(kind: int):
    n = _Nodes(f"kind {kind}")
    colour = n.add("Attribute", attribute_name="paint").outputs["Color"]
    if kind == WALL:                                     # plaster: patchy, with streaks of old rain, dirty at the foot
        patches = n.between(n.noise(0.35, 5.0), 0.35, 0.7, 0.80, 1.05)
        streaks = n.between(n.noise(1.0, 5.0, stretch=(2.6, 2.6, 0.10)), 0.48, 0.72, 0.0, 0.42)
        height = n.add("SeparateXYZ")
        n.put(n.place(), height.inputs[0])
        foot = n.math("MULTIPLY", n.between(height.outputs[2], 0.0, 1.3, 0.55, 0.0), n.noise(1.5))
        c = n.mix(streaks, colour, (0.16, 0.14, 0.12, 1.0))
        c = n.mix(foot, c, (0.22, 0.16, 0.11, 1.0))
        shade = n.add("HueSaturation")
        n.put(patches, shade.inputs["Value"])
        n.put(c, shade.inputs["Color"])
        return n.finish(n.surface(shade.outputs[0], 0.88, bump=n.noise(9.0, 6.0), depth=0.012, shine=0.25))
    if kind == PAINT:
        dirt = n.between(n.noise(2.2, 5.0), 0.45, 0.8, 0.0, 0.35)
        return n.finish(n.surface(n.mix(dirt, colour, (0.20, 0.17, 0.13, 1.0)), n.between(n.noise(3.0), 0.3, 0.7, 0.28, 0.5), coat=0.25))
    if kind == GLASS:
        return n.finish(n.surface(colour, 0.06, shine=0.9))
    if kind == METAL:
        return n.finish(n.surface(colour, 0.38, 0.75))
    if kind == RUBBER:
        return n.finish(n.surface(colour, 0.75, shine=0.3))
    if kind == LEAF:
        s, back, both = n.surface(colour, 0.5, shine=0.35), n.add("BsdfTranslucent"), n.add("MixShader")
        n.put(n.mix(1.0, colour, (1.5, 1.6, 0.6, 1.0), "MULTIPLY"), back.inputs[0])
        both.inputs[0].default_value = 0.42
        n.tree.links.new(s, both.inputs[1])
        n.tree.links.new(back.outputs[0], both.inputs[2])
        return n.finish(both.outputs[0])
    if kind == STONE:
        c = n.mix(n.between(n.noise(0.8, 6.0), 0.35, 0.75, 0.0, 0.6), colour, (0.20, 0.17, 0.14, 1.0))
        tiles = n.add("TexBrick", offset=0.0)
        n.put(n.place(), tiles.inputs["Vector"])
        for k, v in (("Scale", 1.0), ("Mortar Size", 0.012), ("Brick Width", 0.6), ("Row Height", 0.6)):
            tiles.inputs[k].default_value = v
        for k, v in (("Color1", 1.0), ("Color2", 0.86), ("Mortar", 0.45)):
            tiles.inputs[k].default_value = (v, v, v, 1.0)
        return n.finish(n.surface(n.mix(0.8, c, tiles.outputs[0], "MULTIPLY"), 0.9, bump=n.noise(12.0, 5.0), depth=0.01, shine=0.2))
    if kind in (LAMP, TAIL):
        light, both = n.add("Emission"), n.add("AddShader")
        n.put(colour, light.inputs[0])
        light.inputs[1].default_value = 0.5 if kind == LAMP else 0.35
        n.tree.links.new(light.outputs[0], both.inputs[0])
        n.tree.links.new(n.surface(colour, 0.15), both.inputs[1])
        return n.finish(both.outputs[0])
    assert kind == CLOTH
    return n.finish(n.surface(colour, 0.92, bump=n.noise(25.0, 3.0), depth=0.006, shine=0.15))


def car_paint(colour):
    name = "car " + " ".join(f"{v:.3f}" for v in colour)
    if name not in bpy.data.materials:
        n = _Nodes(name)
        height = n.add("SeparateXYZ")
        n.put(n.place(), height.inputs[0])
        dust = n.math("MULTIPLY", n.between(height.outputs[2], 0.15, 0.95, 0.55, 0.04), n.noise(3.0, 5.0))
        n.finish(n.surface(n.mix(dust, (*colour, 1.0), (0.30, 0.24, 0.18, 1.0)), n.between(dust, 0.0, 0.3, 0.30, 0.6), 0.15, coat=1.0))
    return bpy.data.materials[name]


def finished(m):
    """A material of a model file, with the air in front of it; the body of a car is marked for its own paint."""
    if m is None or m.get("done"):
        return m
    m["done"], m["body"] = True, m.name.split(".")[0] == "body"
    n = _Nodes.__new__(_Nodes)
    n.m, n.tree = m, m.node_tree
    out = next((x for x in m.node_tree.nodes if x.type == "OUTPUT_MATERIAL" and x.inputs[0].is_linked), None)
    if out is not None:
        n.tree.links.new(n.air(out.inputs[0].links[0].from_socket), out.inputs[0])
        m.cycles.emission_sampling = "NONE"
    if "glass" in m.name.lower():
        for x in m.node_tree.nodes:
            if x.type == "BSDF_PRINCIPLED":
                x.inputs["Alpha"].default_value = 1.0
                for i in (x.inputs["Alpha"], x.inputs["Base Color"]):
                    for link in list(i.links):
                        n.tree.links.remove(link)
                x.inputs["Base Color"].default_value = (0.015, 0.02, 0.022, 1.0)
                x.inputs["Roughness"].default_value, x.inputs["Metallic"].default_value = 0.05, 0.0
    return m


def worn_paint():
    """Road markings, scratched and faded."""
    name = "road paint"
    if name not in bpy.data.materials:
        n = _Nodes(name)
        gone = n.math("MULTIPLY", n.between(n.noise(7.0, 8.0), 0.50, 0.66), n.between(n.noise(0.35), 0.3, 0.7, 0.45, 1.0))
        clear, mix = n.add("BsdfTransparent"), n.add("MixShader")
        n.put(n.math("ADD", gone, 0.12, clamp=True), mix.inputs[0])
        n.tree.links.new(n.surface((0.52, 0.51, 0.47, 1.0), 0.7), mix.inputs[1])
        n.tree.links.new(clear.outputs[0], mix.inputs[2])
        n.finish(mix.outputs[0], hazy=False)
    return bpy.data.materials[name]


def glow(colour):
    """What the system knows, drawn on the road: see-through and not lit."""
    r, g, b, a = colour
    name = f"glow {r:.2f} {g:.2f} {b:.2f} {a:.2f}"
    if name not in bpy.data.materials:
        n = _Nodes(name)
        light, clear, mix = n.add("Emission"), n.add("BsdfTransparent"), n.add("MixShader")
        light.inputs[0].default_value, light.inputs[1].default_value = (r ** 1.8, g ** 1.8, b ** 1.8, 1.0), 1.2
        mix.inputs[0].default_value = 0.9 * a
        n.tree.links.new(clear.outputs[0], mix.inputs[1])
        n.tree.links.new(light.outputs[0], mix.inputs[2])
        n.finish(mix.outputs[0], hazy=False)
    return bpy.data.materials[name]


def board(texture, number: int):
    """A painted name board from the texture of a Panda node."""
    w, h = texture.getXSize(), texture.getYSize()
    rgb = np.frombuffer(bytes(texture.getRamImageAs("RGB")), np.uint8).reshape(h, w, 3)
    img = bpy.data.images.new(f"board {number}", w, h)
    img.pixels.foreach_set(np.dstack([rgb / 255.0, np.ones((h, w))]).astype(np.float32).ravel())
    img.pack()
    n = _Nodes(f"board {number}")
    tex = n.add("TexImage", image=img, extension="EXTEND")
    dirt = n.between(n.noise(1.6, 6.0), 0.4, 0.8, 0.0, 0.45)
    return n.finish(n.surface(n.mix(dirt, tex.outputs[0], (0.20, 0.17, 0.14, 1.0)), 0.5))


def ground(edge_file: str, use_file: str, corner, size: float):
    """Asphalt, its dusty edge, earth with grass, and water; see ``BlenderScene._ground``."""
    n = _Nodes("ground")
    where = n.place()

    def picture(file, colour=False, scale=None, at=None):
        img = bpy.data.images.load(str(file))
        img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        wide = n.add("Mapping")
        n.put(where, wide.inputs[0])
        if scale:
            wide.inputs["Scale"].default_value = (scale, scale, scale)
            wide.inputs["Rotation"].default_value = (0.0, 0.0, 0.4)
        else:
            wide.vector_type = "TEXTURE"
            wide.inputs["Location"].default_value = (*at, 0.0)
            wide.inputs["Scale"].default_value = (size, size, 1.0)
        tex = n.add("TexImage", image=img, extension="REPEAT" if scale else "EXTEND")
        n.put(wide.outputs[0], tex.inputs[0])
        return tex.outputs[0]

    split = n.add("SeparateColor")
    n.put(picture(use_file, at=corner), split.inputs[0])
    wear, green, water = split.outputs[0], split.outputs[1], split.outputs[2]
    metres = n.math("MULTIPLY", n.math("SUBTRACT", picture(edge_file, at=corner), 0.5), 8.0)
    ragged = n.math("ADD", metres, n.math("MULTIPLY", n.math("SUBTRACT", n.noise(1.4, 6.0), 0.5), 0.7))
    # asphalt: the photo, evened out, with patches of repair, oil and cracks
    stone = picture(TEXTURES / "asphalt" / "diff_2k.png", True, 0.30)
    even = n.mix(0.55, stone, (0.115, 0.112, 0.108, 1.0))
    big = n.between(n.noise(0.09, 5.0), 0.35, 0.68, 0.72, 1.25)
    tone = n.add("HueSaturation")
    n.put(big, tone.inputs["Value"])
    n.put(even, tone.inputs["Color"])
    tone.inputs["Saturation"].default_value = 0.6
    tyres = n.mix(n.math("MULTIPLY", wear, n.between(n.noise(0.5), 0.2, 0.8, 0.10, 0.42)), tone.outputs[0], (0.045, 0.043, 0.042, 1.0))
    cells = n.add("Mapping")
    n.put(where, cells.inputs[0])
    cells.inputs["Scale"].default_value = (1.0 / 40.0,) * 3
    lines = n.add("TexImage", image=_cracks())
    n.put(cells.outputs[0], lines.inputs[0])
    crack = n.math("MULTIPLY", lines.outputs[0], n.between(n.noise(0.13), 0.50, 0.62))
    tarred = n.between(n.noise(0.16, 1.0, stretch=(1.0, 1.0, 1.0)), 0.64, 0.655, 0.0, 0.55)
    asphalt = n.mix(crack, n.mix(tarred, tyres, (0.050, 0.049, 0.048, 1.0)), (0.015, 0.014, 0.013, 1.0))
    dust = n.math("MULTIPLY", n.between(ragged, 0.0, 1.5, 0.75, 0.0), n.between(n.noise(0.8, 6.0), 0.3, 0.7, 0.35, 1.0))
    earth_colour = (0.215, 0.160, 0.110, 1.0)
    asphalt = n.mix(dust, asphalt, earth_colour)
    # earth
    soil = picture(TEXTURES / "rock" / "brown_mud_leaves_01_diff_1k.png", True, 0.35)
    earth = n.mix(0.55, soil, earth_colour)
    earth = n.mix(n.between(n.noise(0.06, 5.0), 0.4, 0.7, 0.0, 0.5), earth, (0.26, 0.205, 0.145, 1.0))
    grass = picture(TEXTURES / "grass1" / "GroundGrassGreen002_COL_1K.jpg", True, 0.4)
    weeds = n.math("MAXIMUM", green, n.math("MULTIPLY", n.between(n.noise(0.25, 7.0), 0.54, 0.62), n.between(metres, -3.5, -0.6, 0.8, 0.0)))
    earth = n.mix(weeds, earth, n.mix(0.35, grass, (0.10, 0.12, 0.04, 1.0)))
    on_road = n.between(ragged, -0.04, 0.05)
    colour, crack = n.mix(on_road, earth, asphalt), n.math("MULTIPLY", crack, on_road)
    rough = n.math("SUBTRACT", 0.92, n.math("MULTIPLY", n.math("MULTIPLY", on_road, wear), 0.22))
    bump = n.math("ADD", n.math("MULTIPLY", n.noise(30.0, 4.0), 0.35), n.math("MULTIPLY", n.noise(2.0, 6.0), n.between(on_road, 0.0, 1.0, 1.0, 0.12)))
    dry = n.surface(colour, rough, bump=n.math("SUBTRACT", bump, crack), depth=0.03, shine=0.35)
    wet = n.surface((0.06, 0.10, 0.10, 1.0), 0.3, bump=n.noise(1.2, 5.0), depth=0.03, shine=0.12)
    mix = n.add("MixShader")
    n.put(n.between(water, 0.4, 0.6), mix.inputs[0])
    n.tree.links.new(dry, mix.inputs[1])
    n.tree.links.new(wet, mix.inputs[2])
    return n.finish(mix.outputs[0])


def developed(picture: np.ndarray, number: int) -> np.ndarray:
    """What a camera adds: darker corners and a little grain."""
    h, w = picture.shape[:2]
    if developed.size != (h, w):
        y, x = np.mgrid[-1.0:1.0:h * 1j, -1.0:1.0:w * 1j].astype(np.float32)
        shade = 1.0 - 0.16 * np.clip((x * x + 0.8 * y * y) / 1.8, 0.0, 1.0) ** 1.5
        developed.size, developed.shade = (h, w), np.repeat((shade * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
        developed.grain = np.random.default_rng(1).normal(0.0, 2.2, (h + 64, w + 64)).astype(np.int8)
    out = cv2.multiply(picture, developed.shade, scale=1.0 / 255.0)
    i, j = (number * 37) % 64, (number * 23) % 64
    grain = developed.grain[i:i + h, j:j + w]
    grain = np.repeat(grain[:, :, None], 3, axis=2)
    return cv2.add(cv2.subtract(out, np.maximum(-grain, 0).astype(np.uint8)), np.maximum(grain, 0).astype(np.uint8))


developed.size = None


__all__ = ["material", "car_paint", "finished", "worn_paint", "glow", "board", "ground", "developed"]
