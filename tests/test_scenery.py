"""What stands beside a real road in the films. Skipped without the packages for videos."""

import json

import numpy as np
import pytest

pytest.importorskip("panda3d", reason="panda3d is not installed")
pytest.importorskip("PIL", reason="Pillow is not installed")

from shapely.geometry import Point, box  # noqa: E402

from hpr.video.scenery import (DECK, MODELS, SLOPE, Mesh, Scenery, build_flyover, build_tree,  # noqa: E402
                               flyovers, landmark)


def bounds(mesh):
    lo, hi = mesh.node().getGeom(0).getVertexData().getNumRows(), None
    assert lo == mesh.n > 0
    path = pytest.importorskip("panda3d.core").NodePath(mesh.node())
    lo, hi = path.getTightBounds()
    return np.array(lo), np.array(hi)


def test_a_flyover_comes_down_only_where_it_ends():
    first, second = flyovers([{"line": [[0, 0], [600, 0]], "level": 1, "width": 14.0},
                              {"line": [[600, 0], [900, 0]], "level": 1, "width": 14.0}])
    z = first[0][:, 2]
    assert z[0] < 0.5 and z[-1] == DECK[1]               # the second one goes on from there
    assert np.abs(np.diff(z) / np.diff(first[0][:, 0])).max() <= SLOPE + 1e-6
    assert second[0][0, 2] == DECK[1] and second[0][-1, 2] < 0.5


def test_ramps_and_piers_keep_off_the_roads_on_the_ground():
    (line, width), = flyovers([{"line": [[0, 0], [600, 0]], "level": 1, "width": 14.0}])
    mesh, road = Mesh("a"), box(-10, 3, 610, 10).union(box(-10, -10, 610, -3))
    build_flyover(mesh, line, width, road)
    data = mesh.node().getGeom(0).getVertexData()
    from panda3d.core import GeomVertexReader
    reader, points = GeomVertexReader(data, "vertex"), []
    while not reader.isAtEnd():
        points.append(tuple(reader.getData3()))
    low = [p for p in points if p[2] < 4.0]
    assert low and not any(road.contains(Point(p[:2])) for p in low)
    assert max(abs(p[1]) for p in points) > 6.0          # above them it is as wide as it should be


@pytest.mark.parametrize("length, width", [(2.0, 0.8), (2.8, 1.4), (8.5, 2.5), (11.0, 2.6)])
def test_vehicles_are_as_big_as_in_the_traffic(length, width):
    lo, hi = bounds(MODELS[length](length, width, np.random.default_rng(0)))
    assert hi[0] - lo[0] == pytest.approx(length, abs=0.15)
    assert hi[1] - lo[1] == pytest.approx(width, abs=0.15)
    assert lo[2] == pytest.approx(0.0, abs=0.02)


def test_known_shapes():
    assert landmark("Koniamman Temple", "hindu_place_of_worship") and landmark("Clock Tower", "historic_site")
    assert landmark("Temple Traders", "shopping") is None
    for name, kind in (("A temple", "hindu_place_of_worship"), ("Clock tower", "x"), ("B church", "christian_place_of_worship")):
        build, half = landmark(name, kind)
        mesh = Mesh("a")
        build(mesh, 100.0, 50.0)
        lo, hi = bounds(mesh)
        assert (lo[:2] >= (99.5 - half, 49.5 - half)).all() and (hi[:2] <= (100.5 + half, 50.5 + half)).all()


def test_trees_stand_on_the_ground():
    for seed in range(6):
        mesh = Mesh("a")
        build_tree(mesh, 0.0, 0.0, np.random.default_rng(seed))
        lo, hi = bounds(mesh)
        assert abs(lo[2]) < 0.01 and 3.0 < hi[2] < 14.0


def test_scenery_comes_from_its_file(tmp_path):
    square = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    (tmp_path / "a.json").write_text(json.dumps({
        "elevated": [{"line": [[0, 0], [400, 0]], "level": 1, "width": 8.5}], "water": [square], "green": [],
        "places": [{"at": [5, 5], "name": "A shop", "kind": "shopping"}]}))
    s = Scenery.load(tmp_path / "a.json")
    assert s.places == [(5, 5, "A shop", "shopping")] and s.water[0].area == 100.0 and len(s.elevated) == 1
