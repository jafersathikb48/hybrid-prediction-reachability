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

from .hud import AMBER, BLUE, GREEN, ORANGE, PURPLE, RED, YELLOW, Hud, describe, quiet_fonts, serif
from .recording import Drive

SIZE, FPS = (1920, 1080), 30
HOLD = 1.5                           # s the last picture of a drive stays
PAPER, TEXT, FAINT = (255, 255, 255), (0, 0, 0), (110, 110, 110)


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


def _part(drive_file, pieces, size, fps, title, note, make_scene) -> None:
    """Film the ``pieces`` (times, file) that are not there yet."""
    if make_scene is None:
        from .scene import DriveScene as make_scene
    pieces = [(times, Path(out)) for times, out in pieces if not Path(out).exists()]
    if not pieces:
        return
    drive = Drive.load(drive_file)
    scene = make_scene(drive, size)
    hud = Hud(drive, scene.lane_map, size, title, note, getattr(scene, "landmarks", ()))
    last, picture = None, None
    for times, out in pieces:
        unfinished = out.with_suffix(".tmp.mp4")
        writer = Writer(unfinished, size, fps, quality=12)
        for t in times:
            if t != last:
                picture, last = hud.draw(scene.picture(t), t, scene.pixel), t
            writer.add(picture)
        writer.close()
        unfinished.replace(out)
    scene.close()


def film(drive_file, out, workers: int = 3, size=SIZE, fps: int = FPS, title: str | None = None,
         note: str | None = None, make_scene=None, piece: float | None = None) -> Path:
    """Film the drive saved in ``drive_file``. ``make_scene(drive, size)`` builds its world: by default a
    ``DriveScene``, for a real road a ``functools.partial`` of ``RoadScene`` or ``BlenderScene``. With ``piece``
    the film is made in pieces of that many seconds, and an interrupted one goes on where it stopped."""
    drive, out = Drive.load(drive_file), Path(out)
    title = title or drive.mix.replace("_", " ").capitalize()
    note = note or f"{describe(drive)}, test road {drive.seed}"
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx, times = mp.get_context("spawn"), frame_times(drive, fps)
    n = workers if piece is None else max(workers, int(np.ceil(len(times) / (piece * fps))))
    parts = [out.with_name(f"{out.stem}.part{k:03d}.mp4") for k in range(n)]
    pieces = list(zip(np.array_split(times, n), map(str, parts)))
    if piece is None:
        for p in parts:                                  # left over from a run that failed
            p.unlink(missing_ok=True)
    jobs = [ctx.Process(target=_part, args=(str(drive_file), share, size, fps, title, note, make_scene))
            for share in (pieces[n * w // workers:n * (w + 1) // workers] for w in range(workers))]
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
               key: list[tuple] | None = None, mark: str = "", points: bool = False,
               notes: list[str] | tuple = ()) -> np.ndarray:
    """A white page like a slide: a title, a few lines (as a list with ``points``), optionally a table (the
    first row is its head) with ``notes`` under it or a ``key`` of colours (text, colour), a small print and a
    ``mark`` in the corner."""
    quiet_fonts()
    k = size[1] / 1080.0
    img = Image.new("RGB", size, PAPER)
    pen = ImageDraw.Draw(img)
    middle, x = size[0] / 2, 210 * k
    full = bool(points or table or key)
    y = (120 if full else 370) * k
    for part in title.split("\n"):
        pen.text((middle, y), part, font=serif(int(66 * k), True), fill=TEXT, anchor="ma")
        y += 84 * k
    y += (70 if points or key else 30) * k
    for line in lines:
        if points and line:
            pen.text((x, y), "\u2022", font=serif(int(42 * k)), fill=TEXT)
            pen.text((x + 45 * k, y), line, font=serif(int(42 * k)), fill=TEXT)
        elif line:
            pen.text((middle, y), line, font=serif(int(40 * k)), fill=TEXT, anchor="ma")
        y += (72 if points and line else 58 if line else 26) * k
    y += (0 if points else 40) * k
    columns = len(table[0]) if table else 0
    # a table with many columns takes the whole width of the page
    left, right, first, letters = (90, 1830, 400, 32) if columns > 5 else (330, 1590, 580, 36)
    step = (right - left - first) / max(1, columns - 1)
    row_height = min(64.0, (965 - y / k - 52 * len(notes)) / max(1, len(table or [])))      # above the small print
    for r, row in enumerate(table or []):
        if r < 2:
            pen.line([left * k, y, right * k, y], fill=TEXT, width=max(1, int(2 * k)))
        tall = (row_height + 40 * any("\n" in str(cell) for cell in row)) * k
        for c, cell in enumerate(row):
            at = (left + 15 if c == 0 else left + first + step * (c - 0.5)) * k
            pen.text((at, y + tall / 2), str(cell), font=serif(int(letters * k), r == 0), fill=TEXT,
                     anchor="lm" if c == 0 else "mm", align="center")
        y += tall
    if table:
        pen.line([left * k, y, right * k, y], fill=TEXT, width=max(1, int(2 * k)))
        y += 40 * k
    for line in notes:
        pen.text((middle, y), line, font=serif(int(34 * k)), fill=TEXT, anchor="ma")
        y += 52 * k
    for text, colour in key or []:
        pen.rectangle([x + 40 * k, y + 6 * k, x + 110 * k, y + 42 * k], fill=colour, outline=TEXT, width=max(1, int(k)))
        pen.text((x + 150 * k, y + 24 * k), text, font=serif(int(40 * k)), fill=TEXT, anchor="lm")
        y += 82 * k
    pen.text((size[0] - 80 * k, size[1] - 45 * k), mark, font=serif(int(22 * k)), fill=FAINT, anchor="rm")
    pen.text((80 * k, size[1] - 45 * k), small, font=serif(int(24 * k)), fill=FAINT, anchor="lm")
    return np.asarray(img)


def introduction(out, size=SIZE, fps: int = FPS, mark: str = "") -> list[Path]:
    """Two pages before the drives: what the film shows, and how to read the pictures."""
    out = Path(out)
    what = title_card("Driving with a safety shield", [
        "The red car drives itself from a start to a goal.",
        "On the way it meets parked cars, barriers and moving traffic.",
        "A learning agent decides how to steer and how fast to go.",
        "A safety shield checks every decision before the car carries it out.",
        "If the decision could lead to a collision, the shield picks a safer one."], size=size, mark=mark, points=True)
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
    """A clip of one picture that comes out of white and goes back to it."""
    size = (picture.shape[1], picture.shape[0])
    writer = Writer(out, size, fps, quality=12)
    n = int(seconds * fps)
    for i in range(n):
        light = min(1.0, (i + 1) / (fade * fps), (n - i) / (fade * fps))
        writer.add(picture if light >= 1.0 else (255 - (255.0 - picture) * light).astype(np.uint8))
    writer.close()
    return Path(out)


__all__ = ["Writer", "film", "join", "still", "title_card", "introduction", "frame_times"]
