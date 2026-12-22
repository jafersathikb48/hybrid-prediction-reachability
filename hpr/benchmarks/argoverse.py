"""Read Argoverse 2 motion forecasting recordings.

Argoverse 2 (Wilson et al., 2021) holds 11 s pieces of real traffic from six
American cities, sampled at 10 Hz: every road user a survey car saw, with the
lane map around it. A forecaster sees the first 5 s and predicts the next 6 s
of one chosen vehicle, the *focal* track.

This module turns one recording into what the rest of the system already uses:

* the lane segments become a ``LaneMap``, so destinations are found the same
  way as on MetaDrive and OpenStreetMap roads (``lane_map_from_segments``);
* the tracks become one ``WorldState`` per instant (``Recording.state``).

Reading needs ``pyarrow`` (``pip install -e ".[argoverse]"``). The data set is
published under CC BY-NC-SA 4.0 and is not part of this repository;
``scripts/get_argoverse.py`` downloads as much of it as asked for.
"""

from __future__ import annotations

import glob
import json
import math
import os
import tarfile
import urllib.request
from dataclasses import dataclass

import numpy as np

from hpr.env.destinations import add_destinations
from hpr.env.geometry import Path, wrap_angle
from hpr.env.interface import Goal, WorldState
from hpr.env.lane_map import Lane, LaneMap
from hpr.env.obstacles import ObstacleState
from hpr.env.vehicle import VehicleState

ARCHIVES = "https://argoverse.s3.us-east-1.amazonaws.com/datasets/av2/tars/motion-forecasting/{split}.tar"
RATE = 10                     # samples per second
OBSERVED_STEPS = 50           # the first 5 s are seen ...
FUTURE_STEPS = 60             # ... and the next 6 s are to be predicted
SURVEY_CAR = "AV"             # track id of the recording car: the ego here
VEHICLES = ("vehicle", "bus", "motorcyclist")      # what the benchmark's own baselines are scored on
CATEGORIES = {0: "fragment", 1: "unscored", 2: "scored", 3: "focal"}
# length and width (m) by type; the recordings give positions only
SIZES = {"vehicle": (4.6, 1.9), "bus": (12.0, 2.6), "motorcyclist": (2.2, 0.8), "cyclist": (1.8, 0.6),
         "pedestrian": (0.6, 0.6)}
SPEED_LIMIT = 13.9            # m/s: the maps carry no speed limits
EDGE_STUB = 20.0              # m of road added where the map ends inside a junction


# --------------------------------------------------------------------- map
def _points(line: list[dict]) -> np.ndarray:
    return np.array([[p["x"], p["y"]] for p in line], dtype=float)


def _same_way(a: Path, b: Path) -> bool:
    """Do two neighbouring lanes run in the same direction?"""
    s, _ = b.project(*a.point_at(a.length / 2.0))
    return abs(wrap_angle(a.heading_at(a.length / 2.0) - b.heading_at(s))) < math.radians(60.0)


def _chains(segments: dict[str, dict]) -> list[list[str]]:
    """Segments that simply follow each other, outside junctions, as one lane.

    The recordings cut lanes into short segments. A vehicle's destinations are the ways on
    from the end of its lane, so without this the next junction would often be hidden
    behind a cut in the lane."""
    before: dict[str, list[str]] = {i: [] for i in segments}
    for i, seg in segments.items():
        for j in seg["next"]:
            before[j].append(i)

    def follows(i: str) -> str | None:
        """The segment that continues lane ``i``, when there is no choice either way."""
        nxt = segments[i]["next"]
        if segments[i]["junction"] or len(nxt) != 1:
            return None
        j = nxt[0]
        return j if not segments[j]["junction"] and len(before[j]) == 1 and j != i else None

    continued = {j for i in segments if (j := follows(i)) is not None}
    chains, used = [], set()
    for start in [i for i in segments if i not in continued] + list(segments):    # the rest are closed loops
        if start in used:
            continue
        chain, i = [], start
        while i is not None and i not in used:
            chain.append(i)
            used.add(i)
            i = follows(i)
        chains.append(chain)
    return chains


def lane_map_from_segments(lane_segments: dict[str, dict], name: str = "argoverse",
                           speed_limit: float = SPEED_LIMIT) -> LaneMap:
    """The ``LaneMap`` of one recording's ``lane_segments``. Bicycle lanes are left out."""
    segments: dict[str, dict] = {}
    for raw in lane_segments.values():
        if raw["lane_type"] == "BIKE":
            continue
        pts = _points(raw["centerline"])
        if len(pts) < 2 or np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < 0.1:
            continue
        left, right = _points(raw["left_lane_boundary"]), _points(raw["right_lane_boundary"])
        ends = [np.linalg.norm(left[k] - right[k]) for k in (0, -1)]
        segments[str(raw["id"])] = {
            "path": Path(pts), "width": float(np.clip(np.mean(ends), 2.5, 5.0)),
            "junction": bool(raw["is_intersection"]), "next": [str(j) for j in raw["successors"]],
            "left": raw["left_neighbor_id"], "right": raw["right_neighbor_id"]}
    for seg in segments.values():
        seg["next"] = [j for j in seg["next"] if j in segments]
        for side in ("left", "right"):
            j = None if seg[side] is None else str(seg[side])
            ok = j in segments and not segments[j]["junction"] and _same_way(seg["path"], segments[j]["path"])
            seg[side] = j if ok else None

    chains = _chains(segments)
    lane_of = {i: chain[0] for chain in chains for i in chain}
    lanes = []
    for chain in chains:
        parts = [segments[i] for i in chain]
        path = parts[0]["path"] if len(parts) == 1 else Path.concat(p["path"] for p in parts)
        beside = {}
        for side in ("left", "right"):
            shared: dict[str, float] = {}         # neighbouring lane -> metres side by side
            for p in parts:
                if p[side] is not None and not p["junction"]:
                    k = lane_of[p[side]]
                    shared[k] = shared.get(k, 0.0) + p["path"].length
            shared.pop(chain[0], None)
            beside[side] = max(shared, key=shared.get) if shared else None
        successors = [lane_of[j] for j in parts[-1]["next"]]
        width = float(np.mean([p["width"] for p in parts]))
        junction = parts[0]["junction"]
        if junction and not successors:
            # the map ends inside this junction: the way through it comes out on a short stub
            h = path.heading_at(path.length)
            stub = Path([path.end, path.end + EDGE_STUB * np.array([math.cos(h), math.sin(h)])])
            successors = [chain[0] + "+"]
            lanes.append(Lane(successors[0], stub, width=width, speed_limit=speed_limit, road_id=chain[0]))
        lanes.append(Lane(chain[0], path, width=width, speed_limit=speed_limit, successors=successors,
                          left_id=beside["left"], right_id=beside["right"], road_id=chain[0], in_junction=junction))
    return add_destinations(LaneMap(lanes, [], name=name, traffic_side="right"))


# --------------------------------------------------------------- recording
def causal_accel(v: np.ndarray, seen: np.ndarray, window: int = 6) -> np.ndarray:
    """Acceleration (m/s^2) at every sample as the slope of the last ``window`` speeds of each
    track (rows). Only samples up to that instant are used; the recordings give no acceleration."""
    n, T = v.shape
    speed = np.where(seen, v, 0.0)
    w = seen.astype(float)
    sums = np.zeros((5, n, T))                     # count, t, t^2, v, t v
    for lag in range(window):
        t = -lag / RATE
        ww, vv = w[:, : T - lag], speed[:, : T - lag]
        for q, term in enumerate((ww, ww * t, ww * t * t, vv, vv * t)):
            sums[q, :, lag:] += term
    c, st, stt, sv, stv = sums
    det = c * stt - st * st
    slope = np.divide(c * stv - st * sv, det, out=np.zeros_like(det), where=(c >= 3) & (det > 1e-9))
    return np.where(seen, slope, 0.0)


@dataclass
class Recording:
    """One 11 s piece of traffic: ``n`` tracks by 110 samples, and its lane map."""

    id: str
    city: str
    map: LaneMap
    ids: list[str]
    types: list[str]
    category: np.ndarray       # (n,) see CATEGORIES
    seen: np.ndarray           # (n, T) was the track seen at this sample?
    xy: np.ndarray             # (n, T, 2) NaN where not seen
    yaw: np.ndarray
    v: np.ndarray
    accel: np.ndarray
    focal: int                 # row of the focal track

    @property
    def steps(self) -> int:
        return self.seen.shape[1]

    def is_vehicle(self, i: int) -> bool:
        return self.types[i] in VEHICLES and self.ids[i] != SURVEY_CAR

    def vehicles_at(self, step: int) -> list[int]:
        """Rows of the vehicles seen at sample ``step``."""
        return [i for i in range(len(self.ids)) if self.seen[i, step] and self.is_vehicle(i)]

    def state(self, step: int) -> WorldState:
        """Everything seen at sample ``step``, with the survey car as the ego. Road users that are
        not vehicles are marked static: they can be in the way, but are not predicted."""
        ego = VehicleState(1e6, 1e6, 0.0, 0.0)      # out of the way if the survey car is not in the data
        obstacles = []
        for i in np.nonzero(self.seen[:, step])[0]:
            x, y = self.xy[i, step]
            yaw, v = float(self.yaw[i, step]), float(self.v[i, step])
            if self.ids[i] == SURVEY_CAR:
                ego = VehicleState(float(x), float(y), yaw, v)
                continue
            length, width = SIZES.get(self.types[i], (1.0, 1.0))
            obstacles.append(ObstacleState(self.ids[i], "vehicle" if self.is_vehicle(i) else "static",
                                           float(x), float(y), yaw, v, float(self.accel[i, step]),
                                           length, width, vtype=self.types[i]))
        return WorldState(step / RATE, ego, obstacles, Goal(ego.x, ego.y))


def load_recording(folder: str) -> Recording:
    """Read one recording's folder (a ``scenario_*.parquet`` and a ``log_map_archive_*.json``)."""
    import pyarrow.parquet as pq

    name = os.path.basename(os.path.normpath(folder))
    table = pq.read_table(os.path.join(folder, f"scenario_{name}.parquet"),
                          columns=["track_id", "object_type", "object_category", "timestep", "position_x",
                                   "position_y", "heading", "velocity_x", "velocity_y", "focal_track_id", "city"])
    col = {k: table.column(k).to_numpy(zero_copy_only=False) for k in table.column_names}
    ids, first, row = np.unique(col["track_id"].astype(str), return_index=True, return_inverse=True)
    n, T, step = len(ids), OBSERVED_STEPS + FUTURE_STEPS, col["timestep"].astype(int)
    seen = np.zeros((n, T), dtype=bool)
    seen[row, step] = True

    def grid(values):
        out = np.full((n, T), np.nan)
        out[row, step] = values
        return out

    v = grid(np.hypot(col["velocity_x"], col["velocity_y"]))
    with open(os.path.join(folder, f"log_map_archive_{name}.json"), encoding="utf-8") as fh:
        lane_map = lane_map_from_segments(json.load(fh)["lane_segments"], name=name)
    return Recording(name, str(col["city"][0]), lane_map, ids.tolist(), [str(t) for t in col["object_type"][first]],
                     col["object_category"][first].astype(int), seen,
                     np.stack([grid(col["position_x"]), grid(col["position_y"])], axis=2), grid(col["heading"]), v,
                     causal_accel(v, seen), int(np.nonzero(ids == str(col["focal_track_id"][0]))[0][0]))


def recordings(root: str, split: str) -> list[str]:
    """Folders of the downloaded recordings of ``split``, in a fixed order."""
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, split, "*", "scenario_*.parquet")))


# ---------------------------------------------------------------- download
def download(root: str, split: str, count: int | None = None, progress=None) -> int:
    """Fetch the first ``count`` recordings of ``split`` (all by default) into ``root``.

    The archive is read as a stream and cut off once enough has arrived, so a part of the 51 GB
    training split does not need the whole file. Recordings are in random order in the archive.
    Returns the number of complete recordings."""
    files: dict[str, int] = {}
    done = 0
    with urllib.request.urlopen(ARCHIVES.format(split=split)) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for item in archive:
                parts = item.name.split("/")
                if not item.isfile() or len(parts) != 3 or ".." in parts:
                    continue
                target = os.path.join(root, split, parts[1], os.path.basename(parts[2]))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target + ".part", "wb") as out:
                    out.write(archive.extractfile(item).read())
                os.replace(target + ".part", target)
                files[parts[1]] = files.get(parts[1], 0) + 1
                if files[parts[1]] == 2:           # its tracks and its map
                    done += 1
                    if progress:
                        progress(done)
                    if done == count:
                        break
    return done


__all__ = ["Recording", "load_recording", "recordings", "lane_map_from_segments", "causal_accel", "download",
           "VEHICLES", "CATEGORIES", "RATE", "OBSERVED_STEPS", "FUTURE_STEPS"]
