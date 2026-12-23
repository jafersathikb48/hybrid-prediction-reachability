"""Pictures worked out between two others, from their depth and the motion of what is in them."""

import numpy as np
import pytest

pytest.importorskip("cv2", reason="OpenCV is not installed")

from hpr.video.between import Shot, between  # noqa: E402

H, W, FOCAL = 120, 160, 150.0
AXES = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])       # right, up, ahead: looking along y


def wall(t, eye, box=None):
    """A wall with soft stripes 10 m ahead, and maybe a red box 5 m ahead at x = ``box``."""
    x, z = np.meshgrid((np.arange(W) + 0.5 - W / 2) / FOCAL, (H / 2 - np.arange(H) - 0.5) / FOCAL)
    at = eye[0] + 10.0 * x
    picture = np.repeat((128 + 90 * np.sin(2.0 * at))[..., None], 3, axis=2)
    depth, thing, poses = np.full((H, W), 10.0), np.zeros((H, W), np.int32), {}
    if box is not None:
        hit = (np.abs(eye[0] + 5.0 * x - box) < 0.5) & (np.abs(5.0 * z) < 0.5)
        picture[hit], depth[hit], thing[hit], poses = (220, 20, 20), 5.0, 1, {1: (box, 5.0, 0.0)}
    return Shot(t, picture.astype(np.uint8), depth, thing, np.array(eye, dtype=float), AXES, FOCAL, poses)


def test_a_moving_camera_over_a_wall_that_stands_still():
    a, b, truth = (wall(t, (0.6 * t, 0.0, 0.0)) for t in (0.0, 1.0, 0.5))
    got = between(a, b, 0.5, truth.eye, AXES, {})
    assert np.abs(got[:, 12:-12].astype(float) - truth.picture[:, 12:-12]).max() < 8.0


def test_a_vehicle_moves_and_does_not_leave_a_ghost():
    a, b, truth = (wall(t, (0.0, 0.0, 0.0), box=-0.5 + t) for t in (0.0, 1.0, 0.5))
    got = between(a, b, 0.5, truth.eye, AXES, truth.poses).astype(float)
    red = got[..., 0] - got[..., 1] > 100.0
    assert np.mean(red == (truth.thing == 1)) > 0.985
    assert np.abs(got[:, :35] - truth.picture[:, :35]).max() < 8.0
