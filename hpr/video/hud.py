"""What is written over the pictures: mix, speed, what the shield does, a map, and a key to the colours.

Everything is laid out for a picture 1080 pixels high and scaled to others. Panels that stay the
same between two pictures are drawn once.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hpr.env.geometry import box_corners
from hpr.prediction.failures import BEHAVIOUR, INTENT, SPEED, TRACKING
from hpr.rl.env import COLLISION, GOAL, OFF_ROAD, TIMEOUT
from hpr.rl.shield import FAILSAFE, PROPOSED, REPLACED

from .recording import Drive

INK, SOFT, PANEL = (255, 255, 255, 255), (200, 206, 214, 255), (16, 20, 27, 205)
GREEN, AMBER, RED = (52, 199, 105), (255, 164, 28), (240, 66, 60)
ORANGE, YELLOW, PURPLE, BLUE = (255, 104, 48), (250, 214, 90), (178, 102, 220), (84, 205, 255)
SHIELD = {PROPOSED: (GREEN, "Agent's choice is safe"), REPLACED: (AMBER, "Shield changed the choice"),
          FAILSAFE: (RED, "Nothing is surely safe: least risky way")}
EVENTS = {"sudden_brake": "brakes suddenly", "cut_in": "cuts in"}
FAILURES = {INTENT: "goes another way than predicted", SPEED: "speed not as predicted",
            BEHAVIOUR: "unexplained motion", TRACKING: "lost from sight"}
KEY = (("Path of the car, next 2 s", GREEN), ("The same, changed by the shield", AMBER),
       ("What the agent asked for", RED), ("Predicted path, a dot per second", BLUE),
       ("Reachable in 2 s: high risk", ORANGE), ("Reachable in 2 s: low risk", YELLOW),
       ("Standing obstacle, with margin", PURPLE))


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """A plain sans serif: the first of a few that this computer has."""
    from matplotlib.font_manager import FontProperties, findfont
    names = ["Inter", "Segoe UI", "Helvetica Neue", "DejaVu Sans"]
    return ImageFont.truetype(findfont(FontProperties(family=names, weight="bold" if bold else "normal")), size)


@lru_cache(maxsize=64)
def serif(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Times New Roman, or a font like it."""
    from matplotlib.font_manager import FontProperties, findfont
    names = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
    return ImageFont.truetype(findfont(FontProperties(family=names, weight="bold" if bold else "normal")), size)


def quiet_fonts() -> None:
    """Keep matplotlib from reporting every font this computer does not have."""
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


class Hud:
    """The writing over the pictures of one drive. ``title`` and ``note`` stand at the top left."""

    def __init__(self, drive: Drive, lane_map, size: tuple[int, int], title: str, note: str, landmarks=()):
        quiet_fonts()
        self.drive, self.size, self.k = drive, size, size[1] / 1080.0
        self.start = drive.times[0]
        self.landmarks = landmarks                       # (name, x, y, height), named where they are in the picture
        self._base = self._fixed(title, note)
        self._map, self._to_map = self._small_map(lane_map)

    def px(self, v: float) -> int:
        return int(round(v * self.k))

    def draw(self, picture: np.ndarray, t: float, pixel) -> np.ndarray:
        """``picture`` (H, W, 3) at time ``t`` with everything written on it; ``pixel(x, y, z)`` is where
        a place in the world is in the picture."""
        m = self.drive.moments[int(np.clip(np.searchsorted(self.drive.times, t + 1e-6) - 1, 0,
                                           len(self.drive.moments) - 1))]
        img = Image.fromarray(picture).convert("RGBA")
        over = self._base.copy()
        pen = ImageDraw.Draw(over)
        self._names(pen, m, pixel)
        self._tags(pen, m, pixel)
        self._speed(pen, t, m)
        self._shield(pen, t, m)
        self._progress(pen, t)
        self._place_on_map(over, t, m)
        return np.asarray(Image.alpha_composite(img, over).convert("RGB"))

    # ------------------------------------------------------------- panels
    def _panel(self, pen, x0, y0, x1, y1, fill=PANEL) -> None:
        pen.rounded_rectangle([self.px(v) for v in (x0, y0, x1, y1)], self.px(14), fill=fill)

    def _text(self, pen, x, y, text, size, colour=INK, bold=False, anchor="la") -> None:
        pen.text((self.px(x), self.px(y)), text, font=font(self.px(size), bold), fill=colour, anchor=anchor)

    def _wide(self) -> float:
        return self.size[0] / self.k

    def _fixed(self, title: str, note: str) -> Image.Image:
        img = Image.new("RGBA", self.size, (0, 0, 0, 0))
        pen = ImageDraw.Draw(img)
        w = max(font(self.px(40), True).getlength(title), font(self.px(23)).getlength(note)) / self.k
        self._title_end = 32 + w + 48
        self._panel(pen, 32, 32, self._title_end, 142)
        self._text(pen, 56, 46, title, 40, bold=True)
        self._text(pen, 56, 98, note, 23, SOFT)
        # speed and the key to the colours
        self._panel(pen, 32, 884, 516, 1010)
        self._text(pen, 256, 916, "target", 20, SOFT)
        self._text(pen, 366, 916, "time", 20, SOFT)
        x = self._wide() - 32 - 402
        self._panel(pen, x, 1010 - 44 - 33 * len(KEY), x + 402, 1010)
        for i, (text, colour) in enumerate(KEY):
            y = 1010 - 22 - 33 * (len(KEY) - i) + 16
            pen.rounded_rectangle([self.px(v) for v in (x + 20, y - 8, x + 46, y + 8)], self.px(4), fill=(*colour, 255))
            self._text(pen, x + 60, y, text, 20, SOFT, anchor="lm")
        return img

    def _speed(self, pen, t: float, m) -> None:
        v = float(np.interp(t, self.drive.times, [q.ego[3] for q in self.drive.moments])) * 3.6
        self._text(pen, 158, 984, f"{v:.0f}", 84, bold=True, anchor="rs")
        self._text(pen, 170, 984, "km/h", 26, SOFT, anchor="ls")
        self._text(pen, 366, 984, f"{t - self.start:.1f} s", 40, SOFT, bold=True, anchor="ls")
        self._text(pen, 256, 984, f"{3.6 * m.target:.0f}", 40, SOFT, bold=True, anchor="ls")

    def _shield(self, pen, t: float, m) -> None:
        colour, text = SHIELD[m.shield]
        if t >= self.drive.times[-1] - 1e-6:
            colour, text = self._ending()
        w = font(self.px(27), True).getlength(text) / self.k + 86
        x = max(self._wide() / 2.0 - w / 2.0, self._title_end + 16)      # in the middle, but beside a long title
        self._panel(pen, x, 32, x + w, 90)
        pen.ellipse([self.px(v) for v in (x + 24, 51, x + 44, 71)], fill=(*colour, 255))
        self._text(pen, x + 60, 61, text, 27, bold=True, anchor="lm")

    def _ending(self) -> tuple:
        out = self.drive.outcome
        if out["outcome"] == GOAL:
            return GREEN, f"Arrived after {out['time']:.1f} s, no collision"
        return RED, {COLLISION: "Collision", OFF_ROAD: "Left the road", TIMEOUT: "Out of time"}[out["outcome"]]

    def _progress(self, pen, t: float) -> None:
        """The drive as a line, coloured by what the shield did."""
        times, x0, x1 = self.drive.times, 32.0, self._wide() - 32.0
        at = lambda q: x0 + 12 + (x1 - x0 - 24) * (q - self.start) / self.drive.duration    # noqa: E731
        self._panel(pen, x0, 1030, x1, 1062)
        for m, a, b in zip(self.drive.moments, times, times[1:]):
            pen.rectangle([self.px(at(a)), self.px(1040), max(self.px(at(b)), self.px(at(a))), self.px(1052)],
                          fill=(*SHIELD[m.shield][0], 255 if a <= t else 70))
        x = self.px(at(t))
        pen.rounded_rectangle([x - self.px(3), self.px(1033), x + self.px(3), self.px(1059)], self.px(3), fill=INK)

    def _names(self, pen, m, pixel) -> None:
        """Known places in sight, each with a line down to where it is."""
        x0, y0 = m.ego[:2]
        taken = []
        for name, x, y, z in sorted(self.landmarks, key=lambda q: np.hypot(q[1] - x0, q[2] - y0)):
            at = pixel(x, y, z) if np.hypot(x - x0, y - y0) < 230.0 else None
            if at is None or not 0 < at[0] < self.size[0] or at[1] > 0.75 * self.size[1]:
                continue
            w = font(self.px(24), True).getlength(name) / self.k + 32
            left = float(np.clip(at[0] / self.k - w / 2.0, 40, self._wide() - w - 40))
            top = float(np.clip(at[1] / self.k - 90, 165, 520))
            while any(abs(top - t) < 48 and left < r and q < left + w for q, r, t in taken):
                top += 50
            right_free = self._wide() - 32 - 410
            if top > 640 or (left + w > right_free and top < 345):
                continue
            taken.append((left, left + w, top))
            foot = max(at[1], self.px(top + 40))
            pen.line([at[0], self.px(top + 40), at[0], foot], fill=INK, width=self.px(3))
            pen.ellipse([at[0] - self.px(5), foot - self.px(5), at[0] + self.px(5), foot + self.px(5)], fill=INK)
            self._panel(pen, left, top, left + w, top + 40, (12, 74, 110, 235))
            self._text(pen, left + 16, top + 20, name, 24, bold=True, anchor="lm")

    def _tags(self, pen, m, pixel) -> None:
        """What a vehicle is up to, written above it."""
        for i, (x, y, *_) in m.obstacles.items():
            words = [(EVENTS[m.events[i]], RED)] if m.events.get(i) in EVENTS else []
            if i in m.failures:
                words.append((FAILURES.get(m.failures[i], m.failures[i]), ORANGE))
            at = pixel(x, y, 2.6) if words else None
            if at is None:
                continue
            size, y0 = 23, at[1] / self.k
            for text, colour in reversed(words):
                w = font(self.px(size), True).getlength(text) / self.k + 28
                x0 = float(np.clip(at[0] / self.k - w / 2.0, 8, self._wide() - w - 8))
                y0 -= 40
                if y0 > 0:
                    self._panel(pen, x0, y0, x0 + w, y0 + 35, (*colour, 235))
                    self._text(pen, x0 + 14, y0 + 17, text, size, bold=True, anchor="lm")

    # ---------------------------------------------------------------- map
    def _small_map(self, lane_map):
        """The road from above, and the function that puts places on it."""
        w, h, pad = self.px(400), self.px(300), self.px(22)
        lo, hi = self.drive.route.min(axis=0) - 18.0, self.drive.route.max(axis=0) + 18.0
        turned = (hi - lo)[1] > (hi - lo)[0] * 1.2
        span = (hi - lo)[::-1] if turned else hi - lo
        scale = min((w - 2 * pad) / span[0], (h - 2 * pad) / span[1])
        h = max(self.px(130), int(span[1] * scale + 2 * pad))
        mid = (lo + hi) / 2.0

        def place(points):
            d = (np.asarray(points, dtype=float).reshape(-1, 2) - mid) * scale
            if turned:                                   # a quarter turn, so that a long road fits
                d = np.stack([d[:, 1], -d[:, 0]], axis=1)
            return np.stack([w / 2.0 + d[:, 0], h / 2.0 - d[:, 1]], axis=1)

        big = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
        pen = ImageDraw.Draw(big)
        pen.rounded_rectangle([0, 0, 2 * w - 1, 2 * h - 1], self.px(28), fill=PANEL)
        for lane in lane_map.lanes.values():
            pts = place(lane.centerline.points) * 2
            pen.line([tuple(p) for p in pts], fill=(92, 100, 112, 255), width=max(2, int(2.3 * lane.width * scale)),
                     joint="curve")
        pen.line([tuple(p) for p in place(self.drive.route) * 2], fill=(255, 255, 255, 110), width=self.px(4))
        end = place(self.drive.route[-1])[0] * 2
        r = self.px(11)
        pen.ellipse([end[0] - r, end[1] - r, end[0] + r, end[1] + r], outline=INK, width=self.px(5))
        mask = Image.new("L", big.size, 0)               # roads that run on past the panel end at its edge
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, 2 * w - 1, 2 * h - 1], self.px(28), fill=255)
        big.putalpha(Image.fromarray(np.minimum(np.asarray(mask), np.asarray(big.getchannel("A")))))
        return big.resize((w, h), Image.LANCZOS), place

    def _place_on_map(self, over: Image.Image, t: float, m) -> None:
        small = self._map.copy()
        w, h = small.size
        big = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
        pen = ImageDraw.Draw(big)
        gone = [q.ego[:2] for q in self.drive.moments if q.time <= t + 1e-6]
        if len(gone) > 1:
            pen.line([tuple(p) for p in self._to_map(gone) * 2], fill=(*GREEN, 255), width=self.px(7), joint="curve")
        for i, (x, y, yaw, _) in m.obstacles.items():
            kind, length, width = self.drive.sizes[i]
            grow = 1.6                                   # a little larger than life, to be seen
            box = self._to_map(box_corners(x, y, yaw, grow * max(length, 2.0), grow * max(width, 2.0))) * 2
            pen.polygon([tuple(p) for p in box], fill=(*(ORANGE if kind == "vehicle" else PURPLE), 255))
        x, y = self._to_map(m.ego[:2])[0] * 2
        r = self.px(12)
        pen.ellipse([x - r, y - r, x + r, y + r], fill=(*GREEN, 255), outline=INK, width=self.px(4))
        small.alpha_composite(big.resize((w, h), Image.LANCZOS))
        over.alpha_composite(small, (self.size[0] - w - self.px(32), self.px(32)))


def describe(drive: Drive, within: float | None = None) -> str:
    """How many obstacles of which kind a drive has, e.g. "7 standing and 3 moving obstacles"; ``within``
    counts only those that came that close to the ego (m), for roads where vehicles come and go."""
    met = {i for m in drive.moments for i, o in m.obstacles.items()
           if within is None or np.hypot(o[0] - m.ego[0], o[1] - m.ego[1]) <= within}
    kinds = Counter("moving" if drive.sizes[i][0] == "vehicle" else "standing" for i in met)
    parts = [f"{kinds[k]} {k}" for k in ("standing", "moving") if kinds[k]]
    return (" and ".join(parts) or "no") + " obstacle" + "s" * (sum(kinds.values()) != 1)


__all__ = ["Hud", "describe", "font"]
