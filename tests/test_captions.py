"""Captions of filmed drives."""

import shutil

import numpy as np
import pytest

pytest.importorskip("PIL", reason="Pillow is not installed")
pytest.importorskip("gymnasium", reason="gymnasium is not installed")

from hpr.rl.shield import PROPOSED, REPLACED  # noqa: E402
from hpr.video.captions import Caption, annotate, captions  # noqa: E402
from hpr.video.film import still  # noqa: E402
from hpr.video.recording import Drive, Moment  # noqa: E402


def drive(outcome="goal", obstacles=(), changed=(0.0, 0.0), seconds=30.0):
    """Straight along x at 10 m/s, 3 m to the left while something stands in the way."""
    moments = []
    for t in np.arange(0.0, seconds + 0.01, 0.2):
        x = 10.0 * t
        y = 3.0 if any(-6.0 < o[1] - x < 6.0 for o in obstacles) else 0.0
        busy = changed[0] <= t <= changed[1]
        moments.append(Moment(t, (x, y, 0.0, 10.0, 0.0), {o[0]: (o[1], o[2], 0.0, 0.0) for o in obstacles},
                              shield=REPLACED if busy else PROPOSED, asked=np.zeros((2, 2)) if busy else None))
    sizes = {"ego": ("ego", 4.5, 1.9), **{o[0]: ("parked_car", 4.4, 1.8) for o in obstacles}}
    return Drive(0, "only_static", moments, {"outcome": outcome, "time": seconds}, sizes, np.array([[0.0, 0.0], [300.0, 0.0]]))


def texts(d, *a, **k):
    return [c.text for c in captions(d, *a, **k)]


def test_only_obstacles_in_the_way_are_steered_around():
    assert any("parked car blocks the lane" in t for t in texts(drive(obstacles=[("a", 120.0, 0.0)])))
    assert not any("blocks the lane" in t for t in texts(drive(obstacles=[("a", 120.0, 5.0)])))


def test_the_shield_is_explained_once():
    said, d = set(), drive(changed=(10.0, 12.0))
    assert any("red line" in t for t in texts(d, said))
    again = texts(d, said)
    assert not any("red line" in t for t in again) and any(t.startswith("The shield changes") for t in again)


def test_captions_do_not_overlap_and_end_with_the_outcome():
    lines = captions(drive(obstacles=[("a", 120.0, 0.0)], changed=(10.0, 12.0)), landmarks=[("The temple", 200.0, 20.0)])
    assert all(a.end <= b.start for a, b in zip(lines, lines[1:]))
    assert "Coming up on the left: The temple." in [c.text for c in lines]
    assert "without a collision" in lines[-1].text
    assert "time runs out" in texts(drive("timeout"))[-1] and "with a collision" in texts(drive("collision"))[-1]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_captions_stand_below_the_picture(tmp_path):
    import subprocess
    size = (640, 360)
    clip = still(np.full((360, 640, 3), 200, np.uint8), 2.0, tmp_path / "a.mp4", fps=10, fade=0.01)
    annotate(clip, tmp_path / "b.mp4", [Caption(0.0, 5.0, "Hello")], "me", size, fps=10)
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(tmp_path / "b.mp4"), "-f", "rawvideo", "-pix_fmt",
                          "rgb24", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, 3)
    assert len(frames) == 20
    picture, strip = frames[10][20:320, 40:600], frames[10][334:]
    assert np.abs(picture.astype(int) - 200).max() < 8       # nothing is written on the picture
    assert strip[:, 280:360].min() < 100 and strip[:, 100:200].min() > 230
