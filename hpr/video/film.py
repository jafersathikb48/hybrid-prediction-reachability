"""From recorded drives to one video file.

The pictures of a drive only depend on their time, so several processes film a part each and
``ffmpeg`` joins the parts. ``title_card`` and ``still`` make the pages between the drives.
"""

from __future__ import annotations

import multiprocessing as mp
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .hud import AMBER, BLUE, GREEN, INK, ORANGE, PURPLE, RED, SOFT, YELLOW, Hud, describe, font, quiet_fonts
from .recording import Drive

SIZE, FPS = (1920, 1080), 30
HOLD = 1.5                           # s the last picture of a drive stays


class Writer:
    """Pictures (H, W, 3) into an H.264 file."""

    def __init__(self, path, size=SIZE, fps: int = FPS, quality: int = 18, preset: str = "veryfast"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.pipe = subprocess.Popen(
            [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(quality),
             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

    def add(self, picture: np.ndarray) -> None:
        self.pipe.stdin.write(np.ascontiguousarray(picture).tobytes())

    def close(self) -> None:
        self.pipe.stdin.close()
        if self.pipe.wait():
            raise RuntimeError("ffmpeg could not write the video")


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg is needed to write videos: https://ffmpeg.org/download.html "
                           "(Windows: winget install ffmpeg)")
    return exe


def frame_times(drive: Drive, fps: int = FPS) -> np.ndarray:
    """The times of the pictures: the whole drive, and its last moment for ``HOLD`` seconds."""
    start, end = drive.times[0], drive.times[-1]
    t = start + np.arange(int(drive.duration * fps) + 1) / fps
    return np.concatenate([t, np.full(int(HOLD * fps), end)])


def _part(drive_file, times, out, size, fps, title, note, make_scene) -> None:
    if make_scene is None:
        from .scene import DriveScene as make_scene
    drive = Drive.load(drive_file)
    scene = make_scene(drive, size)
    hud = Hud(drive, scene.lane_map, size, title, note, getattr(scene, "landmarks", ()))
    writer = Writer(out, size, fps, quality=12)
    last, picture = None, None
    for t in times:
        if t != last:
            picture, last = hud.draw(scene.picture(t), t, scene.pixel), t
        writer.add(picture)
    writer.close()
    scene.close()


def film(drive_file, out, workers: int = 3, size=SIZE, fps: int = FPS, title: str | None = None,
         note: str | None = None, make_scene=None) -> Path:
    """Film the drive saved in ``drive_file``. ``make_scene(drive, size)`` builds its world: by default a
    ``DriveScene``, for a real road a ``functools.partial`` of ``RoadScene``."""
    drive, out = Drive.load(drive_file), Path(out)
    title = title or drive.mix.replace("_", " ").capitalize()
    note = note or f"{describe(drive)}, test road {drive.seed}"
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    parts = [out.with_name(f"{out.stem}.part{k}.mp4") for k in range(workers)]
    jobs = [ctx.Process(target=_part, args=(str(drive_file), times, str(p), size, fps, title, note, make_scene))
            for p, times in zip(parts, np.array_split(frame_times(drive, fps), workers))]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode for job in jobs):
        raise RuntimeError(f"filming {drive_file} failed")
    join(parts, out, copy=True)
    for p in parts:
        p.unlink()
    return out


def join(clips, out, quality: int = 21, copy: bool = False) -> Path:
    """Put clips of the same size one after another; ``copy`` keeps them as they are."""
    names = Path(out).with_suffix(".txt")
    names.write_text("".join(f"file '{Path(c).resolve().as_posix()}'\n" for c in clips), encoding="utf-8")
    how = ["-c", "copy"] if copy else ["-c:v", "libx264", "-preset", "slow", "-crf", str(quality),
                                       "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(names), *how,
                    str(out)], check=True)
    names.unlink()
    return Path(out)


def title_card(title: str, lines: list[str], small: str = "", size=SIZE, table: list[tuple] | None = None,
               key: list[tuple] | None = None, mark: str = "") -> np.ndarray:
    """A plain page: a title, a few lines, optionally a table (the first row is its head) or a ``key``
    of colours (text, colour), a small print and a ``mark`` in the corner."""
    quiet_fonts()
    k = size[1] / 1080.0
    img = Image.new("RGB", size, (16, 20, 27))
    pen = ImageDraw.Draw(img)
    x, y = 200 * k, (250 if table or key else 340) * k
    pen.rectangle([x, y, x + 90 * k, y + 8 * k], fill=(52, 199, 105))
    y += 45 * k
    for part in title.split("\n"):
        pen.text((x, y), part, font=font(int(68 * k), True), fill=INK[:3])
        y += 86 * k
    y += 26 * k
    for line in lines:
        pen.text((x, y), line, font=font(int(34 * k)), fill=SOFT[:3])
        y += 52 * k
    y += 24 * k
    for r, row in enumerate(table or []):
        for c, cell in enumerate(row):
            at = x if c == 0 else x + (440 + 250 * c) * k
            pen.text((at, y), str(cell), font=font(int(32 * k), r == 0 or c == 0), anchor="la" if c == 0 else "ra",
                     fill=SOFT[:3] if r == 0 else INK[:3])
        y += 56 * k
        if r == 0:
            pen.line([x, y - 6 * k, x + 1500 * k, y - 6 * k], fill=(80, 88, 100), width=max(1, int(2 * k)))
    for text, colour in key or []:
        pen.rounded_rectangle([x, y + 4 * k, x + 58 * k, y + 34 * k], 6 * k, fill=colour)
        pen.text((x + 90 * k, y + 19 * k), text, font=font(int(33 * k)), fill=INK[:3], anchor="lm")
        y += 64 * k
    pen.text((size[0] - 80 * k, size[1] - 45 * k), mark, font=font(int(20 * k)), fill=(125, 130, 138), anchor="rm")
    pen.text((x, size[1] - 90 * k), small, font=font(int(24 * k)), fill=(140, 148, 160))
    return np.asarray(img)


def introduction(out, size=SIZE, fps: int = FPS, mark: str = "") -> list[Path]:
    """Two pages before the drives: what the film shows, and how to read the pictures."""
    out = Path(out)
    what = title_card("Driving with a safety shield", [
        "The red car drives itself from a start to a goal.",
        "On the way it meets parked cars, barriers and moving traffic.", "",
        "A learning agent decides how to steer and how fast to go.",
        "A safety shield checks every decision before the car carries it out.",
        "If the decision could lead to a collision, the shield picks a safer one."], size=size, mark=mark)
    how = title_card("How to read the pictures", [], size=size, mark=mark, key=[
        ("Path of the car for the next 2 seconds, as the agent chose it", GREEN),
        ("Path of the car after the shield changed the choice", AMBER),
        ("What the agent wanted to do instead", RED),
        ("Where another vehicle will most likely go, with a dot for every second", BLUE),
        ("Every place a vehicle close to the car's path could reach in 2 seconds", ORANGE),
        ("The same for vehicles that matter less", YELLOW),
        ("A standing obstacle with its safety margin", PURPLE)])
    return [still(what, 11.0, out / "what.mp4", fps), still(how, 12.0, out / "how.mp4", fps)]


def still(picture: np.ndarray, seconds: float, out, fps: int = FPS, fade: float = 0.4) -> Path:
    """A clip of one picture that comes out of black and goes back to it."""
    size = (picture.shape[1], picture.shape[0])
    writer = Writer(out, size, fps, quality=12)
    n = int(seconds * fps)
    for i in range(n):
        light = min(1.0, (i + 1) / (fade * fps), (n - i) / (fade * fps))
        writer.add(picture if light >= 1.0 else (picture * light).astype(np.uint8))
    writer.close()
    return Path(out)


__all__ = ["Writer", "film", "join", "still", "title_card", "introduction", "frame_times"]
