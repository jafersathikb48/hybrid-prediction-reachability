"""The same drives drawn by Blender. Skipped where Blender's Python module is not installed."""

import numpy as np
import pytest

pytest.importorskip("bpy", reason="Blender (bpy) is not installed")
pytest.importorskip("OpenEXR", reason="OpenEXR is not installed")
pytest.importorskip("metadrive", reason="MetaDrive is not installed")

from hpr.rl.shield import PROPOSED  # noqa: E402
from hpr.video.blender_scene import BlenderScene  # noqa: E402
from hpr.video.recording import Drive, Moment  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    way = np.array([[x, 0.0] for x in np.arange(0.0, 80.0)]) + (20.0, 0.0)
    moments = [Moment(0.2 * k, (22.0 + 2.0 * k, 0.0, 0.0, 10.0, 0.0), {"bike": (45.0, -1.0 + 0.4 * k, 1.57, 2.0)},
                      target=10.0, shield=PROPOSED, chosen=np.array([[24.0 + 2.0 * k, 0.0], [40.0 + 2.0 * k, 0.0]]))
               for k in range(3)]
    drive = Drive(1, "only_dynamic", moments, {"outcome": "goal", "time": 0.4},
                  {"ego": ("ego", 4.515, 1.852), "bike": ("vehicle", 2.0, 0.8)}, way)
    s = BlenderScene(drive, (320, 180), map="maps/sample_grid.net.xml", samples=1)
    yield s
    s.close()


def test_the_car_is_where_the_recording_has_it(scene):
    picture = scene.picture(0.2)
    assert picture.shape == (180, 320, 3)
    x, y = (int(v) for v in scene.pixel(24.0, 0.0, 0.6))
    r, g, b = picture[y - 4:y + 5, x - 4:x + 5].reshape(-1, 3).mean(axis=0)
    assert r > 1.4 * g and r > 1.4 * b                   # the red car
    seen = {i for i in np.unique(scene._shots[0.2].thing) if i}
    assert seen == {1, 2}


def test_only_every_third_picture_is_traced(scene, monkeypatch):
    times, trace = [], scene._trace
    monkeypatch.setattr(scene, "_trace", lambda t: times.append(round(t, 3)) or trace(t))
    scene._shots = {}
    for t in (0.0, 1 / 30, 2 / 30, 0.1):
        scene.picture(t)
    assert times == [0.0, 0.1]
