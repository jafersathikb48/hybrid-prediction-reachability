"""Roads from Overture Maps records, without the download."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

shapely = pytest.importorskip("shapely", reason="shapely is not installed")
for name in ("pyarrow", "pyproj"):
    pytest.importorskip(name, reason=f"{name} is not installed")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import overture_to_net  # noqa: E402
from overture_to_net import ground_roads, write_buildings, write_osm, write_scenery  # noqa: E402

BOX = (11.0, 77.0, 11.1, 77.1)       # south, west, north, east


def road(points, kind="primary", one_way=False, flags=None, levels=None, name=None):
    back = [{"access_type": "denied", "when": {"heading": "backward", "mode": None, "vehicle": None}}]
    return {"subtype": "road", "class": kind, "geometry": shapely.to_wkb(shapely.LineString(points)),
            "names": {"primary": name, "common": None} if name else None,
            "access_restrictions": back if one_way else None, "road_flags": flags, "level_rules": levels}


def lines(roads):
    return sorted(tuple(line.coords[0]) + tuple(line.coords[-1]) for line, _ in ground_roads(roads))


def test_long_elevated_roads_are_left_out_and_short_bridges_stay():
    bridge = [{"values": ["is_bridge"], "between": None}]
    below = road([(77.01, 11.05), (77.03, 11.05)])
    above = road([(77.01, 11.0501), (77.03, 11.0501)], flags=bridge)
    short = road([(77.05, 11.05), (77.051, 11.05)], flags=bridge)
    assert lines([below, above, short]) == [(77.01, 11.05, 77.03, 11.05), (77.05, 11.05, 77.051, 11.05)]


def test_only_the_raised_part_of_a_road_goes():
    half = road([(77.01, 11.05), (77.03, 11.05)], levels=[{"value": 1, "between": [0.5, 1.0]}])
    (x0, _, x1, _), = lines([half])
    assert x0 == 77.01 and x1 == pytest.approx(77.02)


def test_the_foot_of_a_ramp_goes_with_the_ramp():
    ramp = road([(77.01, 11.06), (77.02, 11.05)], one_way=True, flags=[{"values": ["is_bridge"], "between": None}])
    foot = road([(77.02, 11.05), (77.03, 11.05)], one_way=True)
    side = road([(77.02, 11.04), (77.02, 11.05)])
    assert lines([ramp, foot]) == []
    assert len(lines([ramp, foot, side])) == 2           # a side street leads to it as well


def test_the_osm_file_keeps_names_directions_and_the_area(tmp_path):
    roads = [road([(76.99, 11.05), (77.01, 11.05), (77.02, 11.05)], one_way=True, name='A "quoted" & long road')]
    write_osm(ground_roads(roads), BOX, tmp_path / "a.osm")
    root = ET.parse(tmp_path / "a.osm").getroot()
    tags = {t.get("k"): t.get("v") for t in root.find("way").findall("tag")}
    assert tags == {"highway": "primary", "name": 'A "quoted" & long road', "oneway": "yes"}
    assert len(root.findall("node")) == 2                # the point outside the area is cut off


def test_buildings_stand_in_the_coordinates_of_the_network(tmp_path):
    import json

    import pyproj
    where = "+proj=utm +zone=43 +datum=WGS84 +units=m"
    x, y = pyproj.Proj(where)(77.01, 11.05)
    net = tmp_path / "a.net.xml"
    net.write_text(f'<net><location netOffset="{-x:.2f},{-y:.2f}" projParameter="{where}"/></net>')
    shape = shapely.Polygon([(77.01, 11.05), (77.0102, 11.05), (77.0102, 11.0502)])
    data = [{"geometry": shapely.to_wkb(shape), "height": None, "num_floors": 3}]
    assert write_buildings(data, net, tmp_path / "b.json") == 1
    (b,) = json.loads((tmp_path / "b.json").read_text())
    assert b["outline"][0] == pytest.approx([0.0, 0.0], abs=0.02)
    assert b["outline"][1] == pytest.approx([21.9, 0.0], abs=0.5) and b["height"] == pytest.approx(9.6)


def test_the_scenery_has_what_the_roads_leave_out(tmp_path):
    net = tmp_path / "a.net.xml"
    net.write_text('<net><location netOffset="-700000.00,-1200000.00" projParameter="+proj=utm +zone=43 +ellps=WGS84 '
                   '+datum=WGS84 +units=m +no_defs"/></net>')
    above = road([(77.01, 11.05), (77.03, 11.05)], flags=[{"values": ["is_bridge"], "between": None}])
    below = road([(77.01, 11.06), (77.03, 11.06)])

    def shop(name, kind="restaurant", confidence=0.9):
        return {"names": {"primary": name}, "basic_category": kind, "confidence": confidence,
                "geometry": shapely.to_wkb(shapely.Point(77.02, 11.05))}

    lake = {"class": "lake", "geometry": shapely.to_wkb(shapely.box(77.01, 11.01, 77.02, 11.02))}
    works = {"class": "industrial", "geometry": lake["geometry"]}
    out = write_scenery([above, below], [shop("Annapoorna"), shop("Doubtful", confidence=0.2), shop("Office", "attorney")],
                        [lake], [works], net, tmp_path / "a.scenery.json")
    assert out == {"elevated": 1, "places": 1, "water": 1, "green": 0}


def test_the_newest_release_is_taken_when_the_usual_one_is_gone(monkeypatch):
    names = "".join(f"<CommonPrefixes><Prefix>release/{n}/</Prefix></CommonPrefixes>" for n in ("2027-01-20.0", "2027-02-17.0"))
    answer = f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Prefix>release/</Prefix>{names}</ListBucketResult>'
    monkeypatch.setattr(overture_to_net, "_get", lambda url: answer.encode())
    assert overture_to_net.available("2027-01-20.0") == "2027-01-20.0"
    assert overture_to_net.available("2026-12-16.0") == "2027-02-17.0"
