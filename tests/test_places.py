"""Tests for ready-made places, traffic levels and the street-name check."""

import importlib.util
import os

import pytest

from hpr.env.generator import ScenarioConfig, random_scenario, sample_map
from hpr.env.places import MIXES, PLACES, TRAFFIC_LEVELS, place_scenario, traffic_config
from hpr.env.traffic import VEHICLE_TYPES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _osm_to_net():
    spec = importlib.util.spec_from_file_location("osm_to_net", os.path.join(ROOT, "scripts", "osm_to_net.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mixes_are_distributions():
    for name, mix in MIXES.items():
        assert abs(sum(mix.values()) - 1.0) < 1e-9, name
        assert set(mix) <= set(VEHICLE_TYPES), name


def test_places_are_valid():
    assert len(PLACES) >= 8
    for p in PLACES.values():
        south, west, north, east = p.bbox
        assert south < north and west < east, p.name
        # a few square kilometres at most, so the maps stay small
        assert (north - south) < 0.03 and (east - west) < 0.03, p.name
        assert p.level in TRAFFIC_LEVELS and p.mix in MIXES and p.streets, p.name
    levels = {p.level for p in PLACES.values()}
    assert {"light", "moderate", "heavy", "peak"} <= levels


def test_levels_grow_heavier():
    order = ["light", "moderate", "heavy", "peak"]
    cfgs = [traffic_config(level) for level in order]
    for a, b in zip(cfgs, cfgs[1:]):
        assert b.density > a.density
        assert b.max_vehicles >= a.max_vehicles
    assert max(c.max_vehicles for c in cfgs) <= 100     # laptop limit


def test_traffic_config_mix_and_overrides():
    cfg = traffic_config("heavy", "highway", max_vehicles=12)
    assert cfg.mix == MIXES["highway"] and cfg.max_vehicles == 12
    with pytest.raises(ValueError):
        traffic_config("rush")
    with pytest.raises(ValueError):
        traffic_config("light", "nowhere")


def test_place_scenario_uses_place_level_unless_given():
    cfg = place_scenario("gandhipuram")
    assert isinstance(cfg, ScenarioConfig)
    assert cfg.traffic.density == TRAFFIC_LEVELS["peak"]["density"]
    assert cfg.traffic.mix == MIXES["old_city"]
    light = place_scenario("gandhipuram", level="light", duration=10.0)
    assert light.traffic.density == TRAFFIC_LEVELS["light"]["density"] and light.duration == 10.0


@pytest.mark.parametrize("level", sorted(TRAFFIC_LEVELS))
def test_every_level_runs(level):
    cfg = ScenarioConfig(traffic=traffic_config(level), duration=3.0)
    sim = random_scenario(sample_map("sample_area"), seed=3, config=cfg)
    assert sim.traffic.vehicles
    for _ in range(20):
        sim.step()


def test_street_check(tmp_path, capsys):
    tool = _osm_to_net()
    net = tmp_path / "x.net.xml"
    net.write_text('<net>\n<edge id="a" from="1" to="2" name="Avinashi Road" priority="10">\n'
                   '<edge id="b" from="2" to="3" name="Hope College Road">\n'
                   '<edge id=":j_0" function="internal">\n</net>\n', encoding="utf-8")
    assert tool.street_names(str(net)) == {"Avinashi Road", "Hope College Road"}
    assert tool.check_place("avinashi_road_peelamedu", str(net))
    assert not tool.check_place("gandhipuram", str(net))
    assert "WARNING" in capsys.readouterr().out
    assert set(tool.PRESETS) == set(PLACES)


def test_street_check_knows_other_spellings(tmp_path):
    tool = _osm_to_net()
    net = tmp_path / "y.net.xml"
    net.write_text('<edge id="a" name="Tiruchi Road">\n<edge id="b" name="Racecourse Road">\n'
                   '<edge id="c" name="Thiruvenkatasamy (TV Samy) Road">\n', encoding="utf-8")
    for place in ("trichy_road", "race_course", "rs_puram"):
        assert tool.check_place(place, str(net)), place
