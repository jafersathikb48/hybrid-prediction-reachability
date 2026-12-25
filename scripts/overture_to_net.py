"""Roads and buildings of an area from Overture Maps, as a lane network and building outlines.

An alternative to the download in ``scripts/osm_to_net.py``. Overture Maps publishes the roads of
OpenStreetMap every month as files that can be read in parts, so nothing but the wanted area is
downloaded. Its buildings are used as scenery by the 3D films (``scripts/record_demo.py``)::

    pip install -e ".[maps]"
    python scripts/overture_to_net.py --preset avinashi_road_peelamedu
    python scripts/overture_to_net.py --bbox 11.018,76.995,11.032,77.015 --name my_area

writes ``maps/<name>.net.xml``, and for the films ``maps/<name>.buildings.json`` and ``maps/<name>.scenery.json``
(elevated roads, shops and other places by name, water and parks). The simulator is flat, so long elevated roads
are not part of the network: on the ground they would lie on top of the road below them.

Data: (c) OpenStreetMap contributors, Overture Maps Foundation. Say so wherever a map is shown.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.sax.saxutils import quoteattr

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pyproj
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import substring

sys.path.insert(0, str(Path(__file__).resolve().parent))
from osm_to_net import PRESETS, convert  # noqa: E402

BUCKET = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/"
RELEASE = "2026-12-16.0"
ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street"}
GREEN = {"park", "garden", "playground", "pitch", "recreation_ground", "grass", "track"}
SMALL = {"unclassified", "residential", "living_street"}
ELEVATED = 300.0                 # m: longer stretches above the ground are left out, shorter bridges stay
DEGREE = 110_000.0               # m, roughly
SHOPS = set("""arts_crafts_and_hobby_store automotive_service bank_or_credit_union books_music_and_video_store cafe casual_eatery
christian_place_of_worship coffee_shop college_university convenience_store dental_clinic department_store
diagnostics_imaging_or_lab_service electronics_store fashion_and_apparel_store fast_food_restaurant
flowers_and_gifts_store food_and_beverage_store gas_station government_office gym hardware_home_and_garden_store
high_school hindu_place_of_worship historic_site hospital hotel library lodging movie_theater
muslim_place_of_worship pharmacy_and_drug_store place_of_learning police_station printing_service
public_transit_facility_or_service restaurant shopping shopping_mall smoothie_juice_bar specialty_store
sporting_goods_store toys_and_games_store travel_service auto_dealer vehicle_dealer vehicle_parts_store
warehouse_club_store""".split())      # what hangs out a sign
FLOOR = 3.2                      # m per floor, where only the number of floors is known


# ---------------------------------------------------------------- download
def _get(url: str, headers: dict | None = None) -> bytes:
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "hpr-overture-to-net/1.0", **(headers or {})})
            with urllib.request.urlopen(request, timeout=60) as reply:
                return reply.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2.0 ** attempt)
    raise AssertionError


class _Remote(io.RawIOBase):
    """A file on the web, read in parts."""

    def __init__(self, url: str, size: int):
        self.url, self.length, self.at = url, size, 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.length)[whence]
        return self.at

    def read(self, n: int = -1) -> bytes:
        n = self.length - self.at if n < 0 else min(n, self.length - self.at)
        if n <= 0:
            return b""
        data = _get(self.url, {"Range": f"bytes={self.at}-{self.at + n - 1}"})
        self.at += len(data)
        return data


def _files(prefix: str) -> list[tuple[str, int]]:
    out, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}
        page = ET.fromstring(_get(BUCKET + "?" + urllib.parse.urlencode(query)))
        ns = page.tag.split("}")[0] + "}"
        out += [(c.find(ns + "Key").text, int(c.find(ns + "Size").text)) for c in page.findall(ns + "Contents")]
        more = page.find(ns + "NextContinuationToken")
        if more is None:
            return out
        token = more.text


def available(release: str) -> str:
    """``release`` while Overture Maps still offers it, otherwise the newest one: each stays for some weeks only."""
    page = ET.fromstring(_get(BUCKET + "?" + urllib.parse.urlencode({"list-type": "2", "prefix": "release/",
                                                                     "delimiter": "/"})))
    names = sorted(e.text.split("/")[1] for e in page.iter() if e.tag.endswith("Prefix") and e.text != "release/")
    if release in names or not names:
        return release
    print(f"release {release} is not offered any more, taking {names[-1]}")
    return names[-1]


def fetch(kind: str, bbox, columns: list[str], release: str = RELEASE) -> list[dict]:
    """The records of a kind ("transportation/type=segment") that touch south, west, north, east."""
    s, w, n, e = bbox

    def parts(file):
        """The row groups of a file that may hold something in the area."""
        meta = pq.ParquetFile(_Remote(BUCKET + file[0], file[1])).metadata
        names = [meta.schema.column(i).path for i in range(meta.num_columns)]
        at = {k: names.index("bbox." + k) for k in ("xmin", "xmax", "ymin", "ymax")}
        found = []
        for g in range(meta.num_row_groups):
            b = {k: meta.row_group(g).column(i).statistics for k, i in at.items()}
            if b["xmin"].min <= e and b["xmax"].max >= w and b["ymin"].min <= n and b["ymax"].max >= s:
                found.append(g)
        return file, found

    with ThreadPoolExecutor(16) as pool:
        hits = [h for h in pool.map(parts, _files(f"release/{release}/theme={kind}/")) if h[1]]
    tables = []
    for (key, size), groups in hits:
        table = pq.ParquetFile(_Remote(BUCKET + key, size)).read_row_groups(groups, columns=columns + ["bbox"])
        box = {k: pc.struct_field(table["bbox"].combine_chunks(), k) for k in ("xmin", "xmax", "ymin", "ymax")}
        inside = pc.and_(pc.and_(pc.less_equal(box["xmin"], e), pc.greater_equal(box["xmax"], w)),
                         pc.and_(pc.less_equal(box["ymin"], n), pc.greater_equal(box["ymax"], s)))
        tables.append(table.filter(inside))
    if not tables:
        raise SystemExit("nothing found there in the Overture data")
    return pa.concat_tables(tables).to_pylist()


# ------------------------------------------------------------------- roads
def _flagged(road: dict, flag: str) -> list[tuple[float, float]]:
    return [tuple(f["between"] or (0.0, 1.0)) for f in road["road_flags"] or [] if flag in f["values"]]


def _one_way(road: dict) -> bool:
    """True if driving against the direction of the line is forbidden to everyone."""
    for r in road["access_restrictions"] or []:
        when = r["when"] or {}
        if r["access_type"] == "denied" and when.get("heading") == "backward" \
                and not when.get("mode") and not when.get("vehicle"):
            return True
    return False


def ground_roads(roads: list[dict]) -> list[tuple[LineString, dict]]:
    """The stretches of the roads that lie on the ground (lines in degrees)."""
    kept, elevated = [], []
    for road in roads:
        if road["subtype"] != "road" or road["class"] not in ROADS:
            continue
        line = shapely.from_wkb(road["geometry"])
        above = [tuple(r["between"] or (0.0, 1.0)) for r in road["level_rules"] or [] if r["value"] >= 1]
        pieces = [(0.0, 1.0)]
        for a, b in above + _flagged(road, "is_bridge"):
            if (b - a) * line.length * DEGREE < ELEVATED:
                continue
            elevated.append(substring(line, a, b, normalized=True))
            pieces = [p for x, y in pieces for p in ((x, min(y, a)), (max(x, b), y)) if p[1] - p[0] > 1e-6]
        kept += [(line if p == (0.0, 1.0) else substring(line, *p, normalized=True), road) for p in pieces]
    # a one-way road that only an elevated road led to is the foot of a ramp, and nobody can reach it now
    while elevated:
        ends = Counter(c for line, _ in kept for c in {_key(p) for p in line.coords})
        feet = [k for k, (line, road) in enumerate(kept)
                if _one_way(road) and ends[_key(line.coords[0])] == 1
                and any(e.distance(Point(line.coords[0])) * DEGREE < 1.0 for e in elevated)]
        if not feet:
            break
        elevated += [kept[k][0] for k in feet]
        kept = [r for k, r in enumerate(kept) if k not in feet]
    return kept


def elevated_roads(roads: list[dict]) -> list[tuple[LineString, dict, int]]:
    """The long raised stretches that ``ground_roads`` leaves out, with their level."""
    out = []
    for road in roads:
        if road["subtype"] != "road" or road["class"] not in ROADS:
            continue
        line = shapely.from_wkb(road["geometry"])
        rules = road["level_rules"] or []
        spans = [tuple(r["between"] or (0.0, 1.0)) for r in rules if r["value"] >= 1] + _flagged(road, "is_bridge")
        spans = [s for s in spans if (s[1] - s[0]) * line.length * DEGREE >= ELEVATED]
        if not spans:
            continue
        a, b = min(s[0] for s in spans), max(s[1] for s in spans)
        out.append((substring(line, a, b, normalized=True), road, max([r["value"] for r in rules], default=1)))
    return out


def _key(p) -> tuple[float, float]:
    return round(p[0], 7), round(p[1], 7)


def write_osm(roads: list[tuple[LineString, dict]], bbox, path: Path) -> None:
    """The part of the roads inside the area as an OpenStreetMap file for netconvert."""
    s, w, n, e = bbox
    nodes: dict[tuple[float, float], int] = {}
    ways = []
    for line, road in roads:
        tags = {"highway": road["class"]}
        if _flagged(road, "is_link") and road["class"] not in SMALL:
            tags["highway"] += "_link"
        names = road["names"] or {}
        name = dict(names.get("common") or []).get("en") or names.get("primary")
        if name:
            tags["name"] = name
        if _one_way(road):
            tags["oneway"] = "yes"
        run = []
        for p in [*line.coords, None]:
            if p is not None and w <= p[0] <= e and s <= p[1] <= n:
                run.append(nodes.setdefault(_key(p), len(nodes) + 1))
                continue
            if len(run) > 1:
                ways.append((run, tags))
            run = []
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6">\n')
        for (x, y), i in nodes.items():
            f.write(f'<node id="{i}" lat="{y}" lon="{x}" version="1"/>\n')
        for k, (run, tags) in enumerate(ways, 1):
            f.write(f'<way id="{k}" version="1">' + "".join(f'<nd ref="{i}"/>' for i in run)
                    + "".join(f"<tag k={quoteattr(a)} v={quoteattr(b)}/>" for a, b in tags.items()) + "</way>\n")
        f.write("</osm>\n")


# --------------------------------------------------------------- buildings
def to_network(net_path: Path):
    """The function that turns longitudes and latitudes into places of a converted network."""
    with open(net_path, encoding="utf-8") as f:
        head = f.read(20_000)
    dx, dy = (float(v) for v in re.search(r'netOffset="([^"]+)"', head).group(1).split(","))
    project = pyproj.Proj(re.search(r'projParameter="([^"]+)"', head).group(1))

    def place(coords) -> list[list[float]]:
        points = [project(c[0], c[1]) for c in coords]
        return [[round(x + dx, 2), round(y + dy, 2)] for x, y in points]

    return place


def write_scenery(roads, places, water, land_use, net_path: Path, path: Path) -> dict[str, int]:
    """What stands beside the roads of a network, for ``hpr.video.scenery``."""
    place = to_network(net_path)
    out = {"elevated": [], "places": [], "water": [], "green": []}
    for line, road, level in elevated_roads(roads):
        out["elevated"].append({"line": place(line.coords), "level": level, "width": 8.5 if _one_way(road) else 14.0})
    for p in places:
        name = (p["names"] or {}).get("primary") or ""
        if p["basic_category"] in SHOPS and (p["confidence"] or 0.0) >= 0.5 and name.isascii() and 3 <= len(name) <= 40:
            out["places"].append({"at": place(shapely.from_wkb(p["geometry"]).coords)[0], "name": name,
                                  "kind": p["basic_category"]})
    for key, records in (("water", water), ("green", land_use)):
        for r in records:
            if key == "green" and r["class"] not in GREEN:
                continue
            shape = shapely.from_wkb(r["geometry"])
            out[key] += [place(g.exterior.coords) for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon"]
    path.write_text(json.dumps(out), encoding="utf-8")
    return {k: len(v) for k, v in out.items()}


def write_buildings(buildings: list[dict], net_path: Path, path: Path) -> int:
    """Outlines in the coordinates of the network; heights only where the data has them."""
    place, out = to_network(net_path), []
    for b in buildings:
        shape = shapely.from_wkb(b["geometry"])
        height = b["height"] or (b["num_floors"] * FLOOR if b["num_floors"] else None)
        for part in getattr(shape, "geoms", [shape]):
            out.append({"outline": place(part.exterior.coords[:-1]), "height": height})
    path.write_text(json.dumps(out), encoding="utf-8")
    return len(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--preset", choices=sorted(PRESETS))
    where.add_argument("--bbox", help="south,west,north,east in degrees")
    ap.add_argument("--name", help="output name (default: the preset)")
    ap.add_argument("--out-dir", default="maps")
    ap.add_argument("--release", default=RELEASE, help="Overture release (the newest one once this is no longer offered)")
    ap.add_argument("--right-hand", action="store_true", help="right-hand traffic")
    a = ap.parse_args()
    bbox = PRESETS[a.preset] if a.preset else tuple(float(v) for v in a.bbox.split(","))
    if len(bbox) != 4:
        raise SystemExit("--bbox needs four numbers: south,west,north,east")
    out, name = Path(a.out_dir), a.name or a.preset or "area"
    out.mkdir(parents=True, exist_ok=True)
    osm, net = out / f"{name}.osm", out / f"{name}.net.xml"

    a.release = available(a.release)
    print("downloading roads ...")
    roads = fetch("transportation/type=segment", bbox,
                  ["geometry", "subtype", "class", "names", "access_restrictions", "road_flags", "level_rules"], a.release)
    write_osm(ground_roads(roads), bbox, osm)
    convert(str(osm), str(net), lefthand=not a.right_hand)
    print("downloading buildings ...")
    buildings = fetch("buildings/type=building", bbox, ["geometry", "height", "num_floors"], a.release)
    print(f"saved {write_buildings(buildings, net, out / f'{name}.buildings.json')} buildings")
    print("downloading shops, water and parks ...")
    places = fetch("places/type=place", bbox, ["geometry", "names", "basic_category", "confidence"], a.release)
    water, land_use = (fetch(f"base/type={k}", bbox, ["geometry", "class"], a.release) for k in ("water", "land_use"))
    print("saved", write_scenery(roads, places, water, land_use, net, out / f"{name}.scenery.json"))


if __name__ == "__main__":
    main()
