"""Captions that say in plain words what happens in a filmed drive.

``captions(drive)`` finds the moments worth a sentence in the record: the first time each drawing appears,
standing obstacles that are passed, slow traffic, choices the shield changed, and the end. ``annotate`` writes
them on a strip below the film, so that nothing of the picture is covered.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hpr.rl.shield import FAILSAFE, PROPOSED

from .film import FAINT, FPS, PAPER, SIZE, TEXT, Writer, _ffmpeg
from .hud import serif
from .recording import Drive

STRIP = 90                           # pixels of 1080 below the picture
SHORTEST, GAP = 3.4, 0.3             # s a caption stays at least, and between two of them
NAMES = {"parked_car": "parked car", "TrafficBarrier": "barrier", "barrier": "barrier", "TrafficCone": "traffic cone"}


@dataclass
class Caption:
    start: float                     # s from the start of the drive
    end: float
    text: str


@dataclass
class _Event:
    start: float                     # when it is worth saying ...
    until: float                     # ... and until when it can start
    weight: int                      # the heavier one is said if two come at once
    text: str
    key: str = ""                    # said once per film if set


def captions(drive: Drive, said: set[str] | None = None, landmarks=()) -> list[Caption]:
    """The captions of a drive. ``said`` holds the explanations given in earlier drives of the film;
    ``landmarks`` (name, x, y, ...) are announced when they come up."""
    said = set() if said is None else said
    times = drive.times - drive.times[0]
    events = _passed(drive, times) + _shielded(drive, times) + _followed(drive, times) + _first_seen(drive, times)
    events += _coming_up(drive, times, landmarks) + _clear(drive, times)
    end = float(times[-1])
    last = {"goal": "The car arrives at its goal without a collision.", "collision": "The drive ends with a collision.",
            "off_road": "The car leaves the road, which ends the drive.",
            "timeout": "The car does not get any further, and the time runs out."}[drive.outcome["outcome"]]
    closing = max(0.0, end - 2.0)
    out, t = [], 0.4
    while t < closing - SHORTEST:
        ready = [e for e in events if e.start <= t <= e.until and not (e.key and e.key in said)]
        if not ready:
            t += 0.1
            continue
        best = max(ready, key=lambda e: e.weight)
        events.remove(best)
        said.add(best.key or best.text)
        if not (out and out[-1].text == best.text and t - out[-1].end < 6.0):
            out.append(Caption(round(t, 2), round(t + max(SHORTEST, 0.058 * len(best.text)), 2), best.text))
            t = out[-1].end + GAP
    if out:
        out[-1].end = min(out[-1].end, closing - 0.1)
    return out + [Caption(closing, end + 60.0, last)]


def _seen_from(ego, other) -> tuple[float, float]:
    """How far ahead and to the left of the ego something is."""
    dx, dy, c, s = other[0] - ego[0], other[1] - ego[1], math.cos(ego[2]), math.sin(ego[2])
    return dx * c + dy * s, -dx * s + dy * c


def _passed(drive: Drive, times) -> list[_Event]:
    """Standing obstacles that were in the way and that the car went round."""
    out = []
    for i, (kind, *_) in drive.sizes.items():
        if i == "ego" or kind == "vehicle":
            continue
        in_way, k_seen = False, None
        for k, m in enumerate(drive.moments):
            if i not in m.obstacles:
                continue
            ahead, left = _seen_from(m.ego, m.obstacles[i])
            if 6.0 < ahead < 30.0 and abs(left) < 1.7:
                in_way, k_seen = True, k if k_seen is None else k_seen
            if in_way and ahead < 0.0:
                if abs(left) < 6.0:
                    start = max(times[k_seen], times[k] - 5.0)
                    out.append(_Event(start, max(start, times[k] - 1.5), 5,
                                      f"A {NAMES.get(kind, 'standing obstacle')} blocks the lane. The car steers around it."))
                break
    return out


def _runs(mask, times, least: float) -> list[tuple[float, float]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, dtype=int), [0]])))
    return [(times[a], times[b - 1]) for a, b in edges.reshape(-1, 2) if times[b - 1] - times[a] >= least]


def _shielded(drive: Drive, times) -> list[_Event]:
    out = []
    changed = [m.shield not in (PROPOSED, FAILSAFE) and m.asked is not None for m in drive.moments]
    for a, b in _runs(changed, times, 0.6):
        out.append(_Event(a, b, 6, "The agent's choice (red line) was not safe, so the shield picked a safer one (amber).",
                          "shield"))
        out.append(_Event(a, b, 4, "The shield changes the agent's choice to a safer one."))
    for a, b in _runs([m.shield == FAILSAFE for m in drive.moments], times, 0.4):
        out.append(_Event(a, b, 6, "No choice is fully safe here, so the shield takes the most careful one."))
    return out


def _followed(drive: Drive, times) -> list[_Event]:
    slow = []
    for m in drive.moments:
        lead = [_seen_from(m.ego, o) for i, o in m.obstacles.items() if drive.sizes[i][0] == "vehicle"]
        slow.append(m.ego[3] < 5.0 and any(4.0 < a < 16.0 and abs(l) < 2.2 for a, l in lead))
    return [_Event(a, b, 3, "Slow traffic ahead: the car waits at a safe distance.") for a, b in _runs(slow, times, 1.5)]


def _coming_up(drive: Drive, times, landmarks) -> list[_Event]:
    out = []
    for name, x, y, *_ in landmarks:
        there = []
        for m in drive.moments:
            ahead, left = _seen_from(m.ego, (x, y))
            there.append(12.0 < ahead < 75.0 and 4.0 < abs(left) < 60.0)
        for a, b in _runs(there, times, 1.0)[:1]:
            left = _seen_from(drive.moments[int(np.searchsorted(times, a))].ego, (x, y))[1]
            out.append(_Event(a, b, 5, f"Coming up on the {'left' if left > 0 else 'right'}: {name}."))
    return out


def _clear(drive: Drive, times) -> list[_Event]:
    free = _runs([m.shield == PROPOSED and m.ego[3] > 8.0 for m in drive.moments], times, 5.0)
    return [_Event(a + 1.5, b - 2.0, 1, "The way is clear. The agent's own choice is safe and is used as it is.", "clear")
            for a, b in free]


def _first_seen(drive: Drive, times) -> list[_Event]:
    """What the drawings mean, once each, while they are to be seen."""
    out = []

    def add(key, weight, text, there):
        for a, b in _runs([there(m) for m in drive.moments], times, 1.5):
            out.append(_Event(a, b - 1.0, weight, text, key))

    def near(m, i):
        ahead, left = _seen_from(m.ego, m.obstacles[i])
        return 4.0 < ahead < 45.0 and abs(left) < 12.0

    add("own", 7, "The green band is the path the car will take in the next 2 seconds.", lambda m: m.shield == PROPOSED)
    add("static", 2, "Purple marks a standing obstacle, with a safety margin around it.",
        lambda m: any(drive.sizes[i][0] != "vehicle" and i in m.obstacles and near(m, i) for i in m.sets))
    add("path", 2, "The blue line is where another vehicle will most likely go. Each dot is one second.",
        lambda m: any(i in m.obstacles and near(m, i) and np.hypot(*(p[0][1][-1] - p[0][1][0])) > 6.0
                      for i, p in m.paths.items() if p))
    add("reach", 2, "The red area shows every place a vehicle could reach in the next 2 seconds.",
        lambda m: any(label == "high_risk" and drive.sizes[i][0] == "vehicle" and i in m.obstacles and near(m, i)
                      for i, (label, _) in m.sets.items()))
    return out


def annotate(clip, out, lines: list[Caption], mark: str = "", size=SIZE, fps: int = FPS,
             note: str = "") -> Path:
    """Shrink a clip a little and write the captions, ``note`` at the left and ``mark`` at the right, on the strip
    below it."""
    w, h = size
    strip = int(round(STRIP * h / 1080 / 2)) * 2
    iw, ih = int(w * (h - strip) / h / 2) * 2, h - strip
    reader = subprocess.Popen(
        [_ffmpeg(), "-loglevel", "error", "-i", str(clip), "-vf",
         f"scale={iw}:{ih}:flags=lanczos,pad={w}:{h}:{(w - iw) // 2}:0:color=0x{PAPER[0]:02x}{PAPER[1]:02x}{PAPER[2]:02x}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    writer, n = Writer(out, size, fps, quality=12), 0
    empty = _strip("", mark, w, strip, note)
    drawn = [_strip(c.text, mark, w, strip, note) for c in lines]
    while len(raw := reader.stdout.read(w * h * 3)) == w * h * 3:
        t, below = n / fps, empty
        for c, picture in zip(lines, drawn):
            if c.start <= t < c.end:
                light = min(1.0, (t - c.start + 1.0 / fps) / 0.25, max(0.0, c.end - t) / 0.25)
                below = picture if light >= 1.0 else (empty + light * (picture.astype(float) - empty)).astype(np.uint8)
        frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()
        frame[ih:] = below
        writer.add(frame)
        n += 1
    writer.close()
    if reader.wait():
        raise RuntimeError(f"ffmpeg could not read {clip}")
    return Path(out)


def _strip(text: str, mark: str, width: int, height: int, note: str = "") -> np.ndarray:
    k = height / STRIP
    img = Image.new("RGB", (width, height), PAPER)
    pen = ImageDraw.Draw(img)
    size = 38
    while serif(int(size * k)).getlength(text) > width - 740 * k:
        size -= 1
    pen.text((width / 2, height / 2), text, font=serif(int(size * k)), fill=TEXT, anchor="mm")
    pen.text((width - 80 * k, height / 2), mark, font=serif(int(22 * k)), fill=FAINT, anchor="rm")
    pen.text((80 * k, height / 2), note, font=serif(int(22 * k)), fill=FAINT, anchor="lm")
    return np.asarray(img)


__all__ = ["Caption", "captions", "annotate"]
