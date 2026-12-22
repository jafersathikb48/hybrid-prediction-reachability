"""Argoverse 2: reading recordings and scoring the prediction module on them (made-up recordings)."""

import io
import json
import math
import os
import tarfile

import numpy as np
import pytest

from hpr.benchmarks import argoverse
from hpr.benchmarks.argoverse import Recording, causal_accel, download, lane_map_from_segments, load_recording
from hpr.benchmarks.forecasting import (ALL, MARK, Forecast, accuracy, coverage, forecast, learn_margins,
                                        new_memory, training_rows, warm_up)


def segment(i, points, nxt=(), left=None, right=None, junction=False, kind="VEHICLE"):
    pts = np.asarray(points, dtype=float)
    d = pts[-1] - pts[0]
    side = np.array([-d[1], d[0]]) / np.linalg.norm(d) * 1.8

    def line(p):
        return [{"x": float(x), "y": float(y), "z": 0.0} for x, y in p]
    return str(i), {"id": i, "centerline": line(pts), "left_lane_boundary": line(pts + side),
                    "right_lane_boundary": line(pts - side), "is_intersection": junction, "lane_type": kind,
                    "successors": list(nxt), "predecessors": [], "left_neighbor_id": left, "right_neighbor_id": right}


def crossing() -> dict:
    """Two lanes going east, cut into pieces, up to a junction with ways straight on and left."""
    return dict([
        segment(1, [(-120, 0), (-80, 0)], [2], left=11),
        segment(2, [(-80, 0), (-40, 0)], [3], left=12),
        segment(3, [(-40, 0), (0, 0)], [4, 999]),                 # 999 lies outside the map
        segment(4, [(0, 0), (20, 0)], [5], junction=True),
        segment(5, [(20, 0), (200, 0)]),
        segment(11, [(-120, 3.6), (-80, 3.6)], [12], right=1, left=21),
        segment(12, [(-80, 3.6), (0, 3.6)], [13], right=2),
        segment(13, [(0, 3.6), (7, 6), (10, 13.6)], junction=True),       # runs off the map in the junction
        segment(21, [(-80, 7.2), (-120, 7.2)], left=11),          # the other way
        segment(31, [(-120, -3), (0, -3)], kind="BIKE"),
    ])


def recording(speed=10.0, future_speed=None, name="made-up", n=1) -> Recording:
    """Cars at constant speed on the right-hand lane, changing speed after the observed part if asked."""
    t = np.arange(110) / 10.0
    v = np.where(np.arange(110) > MARK, speed if future_speed is None else future_speed, speed)
    x = -110.0 + np.concatenate([[0.0], np.cumsum(v[1:] * 0.1)])
    xy = np.stack([np.column_stack([x + 25.0 * i, np.zeros(110)]) for i in range(n)]
                  + [np.column_stack([-200.0 + t, np.full(110, 60.0)])])
    seen = np.ones((n + 1, 110), dtype=bool)
    speeds = np.vstack([np.tile(v, (n, 1)), np.ones(110)])
    return Recording(name, "nowhere", lane_map_from_segments(crossing(), name), [f"car{i}" for i in range(n)] + ["AV"],
                     ["vehicle"] * (n + 1), np.array([3] + [2] * (n - 1) + [1]), seen, xy, np.zeros((n + 1, 110)),
                     speeds, causal_accel(speeds, seen), 0)


# --------------------------------------------------------------------- map
def test_pieces_of_a_lane_are_joined_up_to_the_junction():
    m = lane_map_from_segments(crossing())
    assert set(m.lanes) == {"1", "4", "5", "11", "13", "13+", "21"}
    assert m.lanes["1"].length == pytest.approx(120.0)
    assert m.lanes["1"].successors == ["4"] and m.lanes["4"].in_junction
    assert {d.move for d in m.destinations_from("1")} == {"straight", "lane_change_left"}


def test_neighbours_must_go_the_same_way():
    m = lane_map_from_segments(crossing())
    assert m.lanes["1"].left_id == "11" and m.lanes["11"].right_id == "1"
    assert m.lanes["11"].left_id is None and m.lanes["21"].left_id is None


def test_a_way_through_a_junction_may_end_at_the_edge_of_the_map():
    m = lane_map_from_segments(crossing())
    left = [d for d in m.destinations_from("11") if d.move == "left"]
    assert len(left) == 1 and left[0].lane_ids == ["11", "13", "13+"]


def test_a_closed_loop_of_lanes_is_read():
    ring = [(0, 0), (30, 0), (30, 30), (0, 30), (0, 0)]
    m = lane_map_from_segments(dict(segment(i, ring[i: i + 2], [(i + 1) % 4]) for i in range(4)))
    assert len(m.lanes) == 1 and next(iter(m.lanes.values())).length == pytest.approx(120.0)


# --------------------------------------------------------------- recordings
def test_acceleration_uses_only_the_past():
    t = np.arange(40) / 10.0
    v = np.vstack([5.0 + 2.0 * t, np.full(40, 7.0)])
    seen = np.ones_like(v, dtype=bool)
    seen[1, :30] = False
    a = causal_accel(v, seen)
    assert a[0, 10] == pytest.approx(2.0) and a[1, 35] == pytest.approx(0.0) and a[1, 5] == 0.0
    changed = v.copy()
    changed[0, 21:] = 0.0
    np.testing.assert_allclose(causal_accel(changed, seen)[0, :21], a[0, :21])


def write_recording(folder, rec):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    target = folder / rec.id
    target.mkdir(parents=True)
    rows = [(rec.ids[i], rec.types[i], int(rec.category[i]), k, *rec.xy[i, k], rec.yaw[i, k],
             rec.v[i, k] * math.cos(rec.yaw[i, k]), rec.v[i, k] * math.sin(rec.yaw[i, k]))
            for i in range(len(rec.ids)) for k in range(rec.steps) if rec.seen[i, k]]
    names = ["track_id", "object_type", "object_category", "timestep", "position_x", "position_y", "heading",
             "velocity_x", "velocity_y"]
    cols = dict(zip(names, map(list, zip(*rows))))
    cols.update(focal_track_id=[rec.ids[rec.focal]] * len(rows), city=[rec.city] * len(rows))
    pq.write_table(pa.table(cols), target / f"scenario_{rec.id}.parquet")
    (target / f"log_map_archive_{rec.id}.json").write_text(json.dumps({"lane_segments": crossing()}))
    return str(target)


def test_recordings_are_read_from_their_files(tmp_path):
    made = recording(n=2)
    made.seen[1, 60:] = False
    rec = load_recording(write_recording(tmp_path, made))
    order = [rec.ids.index(i) for i in made.ids]
    assert rec.ids[rec.focal] == "car0" and rec.city == "nowhere" and rec.map.lanes.keys() == made.map.lanes.keys()
    np.testing.assert_array_equal(rec.seen[order], made.seen)
    np.testing.assert_allclose(rec.xy[order][0], made.xy[0])
    assert np.isnan(rec.xy[order][1, 60:]).all()
    state = rec.state(MARK)
    assert state.time == pytest.approx(4.9) and {o.id for o in state.obstacles} == {"car0", "car1"}
    assert state.ego.y == pytest.approx(60.0)


def test_download_stops_after_the_recordings_asked_for(tmp_path, monkeypatch):
    archive = tmp_path / "val.tar"
    with tarfile.open(archive, "w") as tar:
        for name in ("a", "b", "c"):
            for file in (f"scenario_{name}.parquet", f"log_map_archive_{name}.json"):
                info = tarfile.TarInfo(f"val/{name}/{file}")
                info.size = 3
                tar.addfile(info, io.BytesIO(b"abc"))
    monkeypatch.setattr(argoverse, "ARCHIVES", tmp_path.as_uri() + "/{split}.tar")
    assert download(str(tmp_path / "data"), "val", 2) == 2
    assert [os.path.basename(f) for f in argoverse.recordings(str(tmp_path / "data"), "val")] == ["a", "b"]


# ---------------------------------------------------------------- forecasts
def test_a_steady_car_is_predicted_well():
    made, _ = forecast(recording(), new_memory())
    assert len(made) == 1
    f = made[0]
    assert f.moves[f.realized] == "straight" and f.errors["modes"][f.realized].max() < 1.0
    assert f.errors["cv"].max() < 0.5
    acc = accuracy(made)
    assert acc["k6"].fde <= acc["k1"].fde and acc["cv"].miss == 0.0


def test_forecasts_do_not_see_the_future():
    a, pa = forecast(recording(), new_memory(), ALL)
    b, pb = forecast(recording(future_speed=1.0), new_memory(), ALL)
    for m, n in zip(pa.tracks["car0"].pending[-1].modes, pb.tracks["car0"].pending[-1].modes):
        np.testing.assert_array_equal(m.xy, n.xy)
        assert m.prob == n.prob
    assert b[0].errors["modes"][0][-1] > a[0].errors["modes"][0][-1] + 40.0


def test_the_survey_car_is_not_predicted():
    made, predictor = forecast(recording(n=3), new_memory(), ALL)
    assert {f.vehicle for f in made} == {"car0", "car1", "car2"} and "AV" not in predictor.tracks


def synthetic(rng, move, spread, n, v0=5.0):
    out = []
    for _ in range(n):
        err = np.cumsum(np.abs(rng.normal(0.0, spread, 30))) * np.exp(rng.normal(0.0, 0.5))
        fine = np.interp(np.arange(1, 61) / 10, 0.2 * np.arange(1, 31), err)
        out.append(Forecast("r", "v", 4.9, "vehicle", 3, v0, 1.0, None, False, [move], [move], np.array([1.0]),
                            err[None], err[None], {"cv": fine, "ctra": fine, "modes": fine[None]}, 0, [0],
                            "geometry", err))
    return out


def test_learned_margins_cover_each_type_of_move():
    rng = np.random.default_rng(0)
    learn = synthetic(rng, "straight", 0.1, 1500) + synthetic(rng, "left", 0.3, 400)
    test = synthetic(rng, "straight", 0.1, 1500) + synthetic(rng, "left", 0.3, 400)
    order = rng.permutation(len(learn))
    c = coverage(test, learn_margins([learn[i] for i in order]))
    full, pooled = c["policies"]["full"]["moves"], c["policies"]["pooled"]["moves"]
    for move in ("straight", "left"):
        assert 0.92 < full[move]["coverage"] < 0.98
    assert pooled["left"]["coverage"] < 0.90 < 0.97 < pooled["straight"]["coverage"]
    assert c["set"]["all"] == pytest.approx(c["policies"]["full"]["coverage"])


def test_what_no_path_explains_counts_as_outside_the_set():
    f = synthetic(np.random.default_rng(1), "straight", 0.1, 1)[0]
    f.realized, f.ties, f.how = None, [], "unexplained"
    f.dist = f.reach = np.full((1, 30), 50.0)
    c = coverage([f], new_memory())
    assert c["unexplained"] == 1.0 and c["set"]["all"] == 0.0


def test_warm_up_and_rows_for_the_network(tmp_path):
    folder = write_recording(tmp_path, recording(n=2))
    memory = warm_up([folder])
    assert memory.checked > 0 and not any(k[0] == "dest" for k in memory.groups)
    rows = training_rows(folder, memory)
    assert rows["x"].shape[0] == rows["y"].shape[0] > 0 and rows["y"].shape[1] == 60
    assert rows["mask"].all() and np.abs(rows["y"]).max() < 1.5       # a steady car: the roll-out is right
