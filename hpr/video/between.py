"""Pictures between two ray traced ones.

Ray tracing takes seconds per picture, but the depth of every pixel and the motion of every vehicle are known.
So a pixel can be followed exactly from the picture before and the one after to any time between them; where one
of the two did not see a place, the other fills it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Shot:
    """A picture with what is needed to look at it from elsewhere."""

    time: float
    picture: np.ndarray              # (H, W, 3) uint8
    depth: np.ndarray                # (H, W) m along the view
    thing: np.ndarray                # (H, W) number of the moving thing seen, 0 for what stands still
    eye: np.ndarray                  # (3,) place of the camera
    axes: np.ndarray                 # (3, 3) rows: right, up, ahead
    focal: float                     # pixels
    poses: dict = field(default_factory=dict)        # number -> (x, y, yaw)


def _moved(shot: Shot, eye, axes, poses) -> tuple[np.ndarray, np.ndarray]:
    """How far every pixel of ``shot`` moves (H, W, 2) until things and camera are as given, and its new depth."""
    h, w = shot.depth.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    d = np.minimum(shot.depth, 5000.0).astype(np.float32)
    k = 1.0 / shot.focal
    ax = shot.axes.astype(np.float32)
    at = ((x + 0.5 - w / 2.0) * k * d)[..., None] * ax[0] + ((h / 2.0 - y - 0.5) * k * d)[..., None] * ax[1] + d[..., None] * ax[2]
    at += np.asarray(shot.eye - eye, dtype=np.float32)
    for i in np.unique(shot.thing):
        if i and i in poses and i in shot.poses:
            (x0, y0, a0), (x1, y1, a1) = shot.poses[i], poses[i]
            part = shot.thing == i
            c, s = np.cos(a1 - a0), np.sin(a1 - a0)
            px, py = at[part, 0] - (x0 - eye[0]), at[part, 1] - (y0 - eye[1])
            at[part, 0], at[part, 1] = c * px - s * py + (x1 - eye[0]), s * px + c * py + (y1 - eye[1])
    seen = at @ np.asarray(axes, dtype=np.float32).T
    z = np.maximum(seen[..., 2], 0.05)
    flow = np.dstack([seen[..., 0] / z * shot.focal + w / 2.0 - 0.5 - x, h / 2.0 - 0.5 - seen[..., 1] / z * shot.focal - y])
    return flow, z


def _pulled(shot: Shot, eye, axes, poses):
    """``shot`` as seen from elsewhere: the picture, how far to trust each pixel (0 to 1), and the depth."""
    flow, depth = _moved(shot, eye, axes, poses)
    h, w = depth.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    best, miss = np.dstack([x, y]), np.full((h, w), np.inf, np.float32)
    # look for the pixel that lands here, from two first guesses
    for start in (flow, cv2.blur(flow, (41, 41))):
        at = np.dstack([x, y]) - start
        for _ in range(6):
            f = cv2.remap(flow, at[..., 0], at[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            off = cv2.magnitude(at[..., 0] + f[..., 0] - x, at[..., 1] + f[..., 1] - y)
            better = off < miss
            best[better], miss[better] = at[better], off[better]
            at = np.dstack([x, y]) - f
    out = cv2.remap(shot.picture, best[..., 0], best[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    inside = (best[..., 0] > -0.5) & (best[..., 0] < w - 0.5) & (best[..., 1] > -0.5) & (best[..., 1] < h - 0.5)
    trust = np.where(inside, np.clip(2.0 - miss, 0.0, 1.0), 0.0).astype(np.float32)
    far = cv2.remap(depth.astype(np.float32), best[..., 0], best[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    return out, trust, far


def between(a: Shot, b: Shot, t: float, eye, axes, poses) -> np.ndarray:
    """The picture at ``t`` between the shots ``a`` and ``b``, for a camera and things as given."""
    u = float(np.clip((t - a.time) / (b.time - a.time), 0.0, 1.0))
    (pa, ta, za), (pb, tb, zb) = _pulled(a, eye, axes, poses), _pulled(b, eye, axes, poses)
    # where both find something but not the same thing, the nearer one hides the other
    both = (ta > 0.5) & (tb > 0.5)
    ta = np.where(both & (za > 1.08 * zb + 0.3), 0.02 * ta, ta)
    tb = np.where(both & (zb > 1.08 * za + 0.3), 0.02 * tb, tb)
    wa, wb = (1.0 - u) * (ta + 1e-3), u * (tb + 1e-3)
    share = cv2.GaussianBlur((wb / (wa + wb)).astype(np.float32), (0, 0), 0.6)[..., None]
    return np.clip(pa * (1.0 - share) + pb * share + 0.5, 0, 255).astype(np.uint8)


__all__ = ["Shot", "between"]
