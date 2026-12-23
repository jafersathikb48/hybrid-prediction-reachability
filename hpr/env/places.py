"""Ready-made real places and traffic levels.

``PLACES`` lists areas of Coimbatore that cover different kinds of roads:
crowded city centres, busy arterial roads, an IT corridor, a highway
stretch and quiet residential streets. Each has a bounding box for
``scripts/osm_to_net.py``, the traffic level that fits it, a vehicle mix,
and street names that must appear in the converted network (a check that
the box really covers the intended place).

Any other place works too: give ``osm_to_net.py`` its bounding box. The
road layout comes from OpenStreetMap; the traffic on it is simulated, at
whatever level you choose.

``ROUTES`` lists stretches of road there, each past a well-known place, for test drives and films
(``scripts/drive_places.py``).

``traffic_config(level, mix)`` turns a level and a mix name into a
``TrafficConfig``; ``place_scenario(name, level=None)`` gives the
``ScenarioConfig`` for a place.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .traffic import INDIAN_MIX, TrafficConfig

# vehicle mixes (shares add up to 1)
MIXES: dict[str, dict[str, float]] = {
    "city": INDIAN_MIX,                                        # general urban mix
    "old_city": {"car": 0.30, "two_wheeler": 0.42, "auto_rickshaw": 0.16, "bus": 0.08, "truck": 0.04},
    "arterial": {"car": 0.40, "two_wheeler": 0.30, "auto_rickshaw": 0.08, "bus": 0.12, "truck": 0.10},
    "it_corridor": {"car": 0.52, "two_wheeler": 0.32, "auto_rickshaw": 0.06, "bus": 0.07, "truck": 0.03},
    "highway": {"car": 0.40, "two_wheeler": 0.20, "auto_rickshaw": 0.03, "bus": 0.15, "truck": 0.22},
    "residential": {"car": 0.35, "two_wheeler": 0.50, "auto_rickshaw": 0.12, "bus": 0.01, "truck": 0.02},
}

# traffic levels. Vehicle counts are capped to what a mid-range laptop runs
# comfortably in real time (about 100 vehicles; see the README).
TRAFFIC_LEVELS: dict[str, dict] = {
    "light": dict(density=10.0, max_vehicles=30, aggressive_share=0.15, hard_brake_rate=0.3),
    "moderate": dict(density=25.0, max_vehicles=60, aggressive_share=0.25, hard_brake_rate=0.5),
    "heavy": dict(density=45.0, max_vehicles=80, aggressive_share=0.30, hard_brake_rate=0.8,
                  time_headway=(0.7, 1.5)),
    "peak": dict(density=60.0, max_vehicles=100, aggressive_share=0.35, hard_brake_rate=1.0,
                 time_headway=(0.6, 1.3), junction_patience=(3.0, 7.0)),
}


@dataclass(frozen=True)
class Place:
    name: str
    title: str
    bbox: tuple[float, float, float, float]     # south, west, north, east
    kind: str                                    # what sort of roads it has
    level: str                                   # traffic level that fits it
    mix: str                                     # key of MIXES
    streets: tuple[str, ...]                     # at least one must appear in the network


PLACES: dict[str, Place] = {p.name: p for p in [
    Place("avinashi_road_peelamedu", "Avinashi Road, Peelamedu", (11.018, 76.995, 11.032, 77.015),
          "busy arterial road with colleges and side streets", "heavy", "arterial", ("Avinashi",)),
    Place("avinashi_road_lakshmi_mills", "Avinashi Road, Lakshmi Mills", (11.000, 76.978, 11.014, 76.996),
          "busy arterial road with a flyover and big junctions", "heavy", "arterial", ("Avinashi",)),
    Place("gandhipuram", "Gandhipuram", (11.010, 76.958, 11.024, 76.975),
          "crowded city centre around the bus stands", "peak", "old_city",
          ("Cross Cut", "100 Feet", "Nanjappa", "Sathy")),
    Place("town_hall_ukkadam", "Town Hall and Ukkadam", (10.983, 76.952, 10.999, 76.968),
          "old city: narrow, crowded streets and a big bus stand", "peak", "old_city",
          ("Oppanakara", "Big Bazaar", "Raja", "Ukkadam", "Town Hall")),
    Place("trichy_road", "Trichy Road, Ramanathapuram", (10.990, 76.985, 11.004, 77.005),
          "arterial road with markets and signals", "heavy", "arterial", ("Trichy", "Tiruchi", "Trichi")),
    Place("saravanampatti", "Saravanampatti IT corridor", (11.072, 76.990, 11.087, 77.008),
          "IT parks on Sathy Road, office-hour traffic", "moderate", "it_corridor",
          ("Sathy", "Sathyamangalam", "Saravanampatti")),
    Place("airport_avinashi_road", "Avinashi Road near the airport", (11.024, 77.025, 11.038, 77.050),
          "faster highway stretch with buses and trucks", "moderate", "highway", ("Avinashi",)),
    Place("race_course", "Race Course", (10.993, 76.968, 11.006, 76.983),
          "wide, calm roads around a park", "light", "city", ("Race Course", "Racecourse")),
    Place("rs_puram", "R.S. Puram", (11.001, 76.942, 11.015, 76.958),
          "residential streets with local shops", "light", "residential",
          ("D.B.", "DB Road", "Diwan Bahadur", "T.V. Swamy", "TV Swamy", "TV Samy",
           "Thiruvenkatasamy", "Lawley")),
]}


@dataclass(frozen=True)
class Route:
    """A stretch of road for test drives, by a place that people of the city know."""

    name: str
    title: str
    about: str                                   # a sentence on what is there
    place: str                                   # key of PLACES
    past: tuple[float, float]                    # longitude and latitude that every drive comes by, ...
    within: float                                # m ... this close
    landmarks: tuple[tuple[str, float, float, float], ...]    # what is named in films: longitude, latitude, height (m)


ROUTES: dict[str, Route] = {r.name: r for r in [
    Route("psg_tech", "Avinashi Road, PSG Tech",
          "A main road below a long flyover, past PSG College of Technology.", "avinashi_road_peelamedu", (77.002602, 11.023857), 25.0,
          (("PSG College of Technology", 77.00265, 11.02404, 8.0), ("PSG Institute of Management", 77.00311, 11.02302, 8.0),
           ("PSG Hospitals", 77.00165, 11.02342, 8.0), ("PSG Sarvajana School", 77.00379, 11.02308, 7.0),
           ("PSG Public Schools", 77.00482, 11.02373, 7.0))),
    Route("gandhipuram", "Bharathiyar Road, Gandhipuram",
          "Past the bus stands, with a roundabout and tight bends.", "gandhipuram", (76.969421, 11.016710), 25.0,
          (("Gandhipuram Bus Stand", 76.96942, 11.01671, 6.0), ("SETC Bus Stand", 76.97014, 11.01712, 6.0),
           ("Kovai Cinemas", 76.96989, 11.01698, 8.0), ("Siddhi Vinayagar Temple", 76.96831, 11.01690, 12.0))),
    Route("town_hall", "Big Bazaar Street, Town Hall",
          "A market street past Koniamman Temple and the clock tower.", "town_hall_ukkadam", (76.963805, 10.993742), 25.0,
          (("Koniamman Temple", 76.96380, 10.99374, 14.0), ("Manikoondu (clock tower)", 76.96283, 10.99410, 14.0),
           ("Town Hall", 76.96331, 10.99418, 8.0), ("Carnatic Cinema", 76.96423, 10.99345, 8.0))),
    Route("ukkadam", "Bus stand and lake road, Ukkadam",
          "Past the bus stand and below the flyovers, close to Ukkadam Lake.", "town_hall_ukkadam", (76.961812, 10.988458), 50.0,
          (("Ukkadam Bus Stand", 76.96181, 10.98846, 6.0), ("Ukkadam Lake", 76.95880, 10.98760, 1.0),
           ("Ukkadam Police Station", 76.96153, 10.98907, 7.0), ("Lake View Residency", 76.96113, 10.99020, 9.0))),
    Route("race_course", "Near VOC Park, Race Course",
          "A main road beside VOC Park, where a flyover comes down.", "race_course", (76.971593, 11.003526), 25.0,
          (("VOC Park", 76.97160, 11.00352, 5.0), ("VOC Ground", 76.97162, 11.00486, 3.0),
           ("Bishop Appasamy College", 76.97093, 11.00306, 8.0), ("CSI Immanuel Church", 76.96924, 11.00198, 14.0))),
    Route("rs_puram", "Thadagam Road, R.S. Puram",
          "A wide road with shops, a church and many two-wheelers.", "rs_puram", (76.942241, 11.013013), 50.0,
          (("St John De Britto Church", 76.94293, 11.01274, 14.0), ("Saaol Heart Hospital", 76.94320, 11.01221, 9.0),
           ("Forest Academy", 76.94679, 11.01673, 8.0))),
]}


def traffic_config(level: str = "moderate", mix: str | None = None, **overrides) -> TrafficConfig:
    """A ``TrafficConfig`` for one of ``TRAFFIC_LEVELS``, with an optional mix from ``MIXES``."""
    if level not in TRAFFIC_LEVELS:
        raise ValueError(f"unknown traffic level {level!r}; choose from {sorted(TRAFFIC_LEVELS)}")
    cfg = TrafficConfig(**TRAFFIC_LEVELS[level])
    if mix is not None:
        if mix not in MIXES:
            raise ValueError(f"unknown mix {mix!r}; choose from {sorted(MIXES)}")
        cfg = replace(cfg, mix=dict(MIXES[mix]))
    return replace(cfg, **overrides) if overrides else cfg


def place_scenario(name: str, level: str | None = None, **scenario_fields):
    """The ``ScenarioConfig`` for a place in ``PLACES`` (its own traffic level unless ``level``)."""
    from .generator import ScenarioConfig
    place = PLACES[name]
    return ScenarioConfig(traffic=traffic_config(level or place.level, place.mix), **scenario_fields)


__all__ = ["MIXES", "TRAFFIC_LEVELS", "Place", "PLACES", "traffic_config", "place_scenario"]
