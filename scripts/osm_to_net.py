"""Convert OpenStreetMap roads into a SUMO lane network the simulator can load.

Needs SUMO's netconvert. The simplest way on Windows, macOS or Linux is the
pip package, which ships the binaries:

    pip install eclipse-sumo

Examples (from the repository folder):

    # download an area by bounding box (south,west,north,east) and convert it
    python scripts/osm_to_net.py --bbox 11.018,76.995,11.032,77.015 --name avinashi_road

    # one of the ready-made areas
    python scripts/osm_to_net.py --preset avinashi_road_peelamedu

    # convert an .osm file exported from openstreetmap.org (Export button)
    python scripts/osm_to_net.py --osm my_area.osm --name my_area

The result is written to maps/<name>.net.xml and can be loaded with
``load_map("maps/<name>.net.xml")``. Maps default to left-hand traffic, as in
India; pass --right-hand for other countries.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# south, west, north, east (approximate; check the area on openstreetmap.org)
PRESETS = {
    "avinashi_road_peelamedu": (11.018, 76.995, 11.032, 77.015),
    "gandhipuram": (11.010, 76.958, 11.024, 76.975),
}

# roads a car can use; footpaths, tracks and service lanes are left out
HIGHWAYS = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|"
            "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link|living_street")

NETCONVERT_OPTIONS = [
    "--geometry.remove", "--roundabouts.guess", "--ramps.guess",
    "--junctions.join", "--junctions.corner-detail", "5",
    "--tls.guess-signals", "--tls.discard-simple", "--tls.join",
    "--remove-edges.isolated", "--keep-edges.by-vclass", "passenger",
    "--output.street-names", "--output.original-names",
    "--osm.lane-access", "false",
]


def find_netconvert() -> str:
    """netconvert from PATH, SUMO_HOME, or the eclipse-sumo pip package."""
    exe = shutil.which("netconvert")
    if exe:
        return exe
    homes = [os.environ.get("SUMO_HOME")]
    try:
        import sumo  # the eclipse-sumo pip package
        homes.append(sumo.SUMO_HOME)
    except ImportError:
        pass
    for home in filter(None, homes):
        for name in ("netconvert", "netconvert.exe"):
            cand = os.path.join(home, "bin", name)
            if os.path.isfile(cand):
                return cand
    sys.exit("netconvert not found. Install SUMO with:  pip install eclipse-sumo")


def download_osm(bbox: tuple[float, float, float, float], out_path: str) -> None:
    s, w, n, e = bbox
    query = (f'[out:xml][timeout:120];(way["highway"~"^({HIGHWAYS})$"]({s},{w},{n},{e}););'
             "(._;>;);out body;")
    data = urllib.parse.urlencode({"data": query}).encode()
    req = urllib.request.Request(OVERPASS_URL, data=data,
                                 headers={"User-Agent": "hpr-osm-to-net/1.0"})
    print(f"downloading OpenStreetMap roads for {bbox} ...")
    with urllib.request.urlopen(req, timeout=180) as r, open(out_path, "wb") as f:
        shutil.copyfileobj(r, f)
    print(f"saved {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)")


def convert(osm_path: str, net_path: str, lefthand: bool = True) -> None:
    cmd = [find_netconvert(), "--osm-files", osm_path, "-o", net_path, *NETCONVERT_OPTIONS]
    if lefthand:
        cmd.append("--lefthand")
    print("running netconvert ...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"netconvert failed:\n{r.stderr[-3000:]}")
    print(f"saved {net_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--bbox", help="south,west,north,east in degrees")
    src.add_argument("--preset", choices=sorted(PRESETS))
    src.add_argument("--osm", help="an .osm file you already have")
    ap.add_argument("--name", help="output name (default: preset or file name)")
    ap.add_argument("--out-dir", default="maps")
    ap.add_argument("--right-hand", action="store_true", help="right-hand traffic")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.osm:
        name = args.name or os.path.splitext(os.path.basename(args.osm))[0]
        osm_path = args.osm
    else:
        bbox = PRESETS[args.preset] if args.preset else tuple(float(v) for v in args.bbox.split(","))
        if len(bbox) != 4:
            sys.exit("--bbox needs four numbers: south,west,north,east")
        name = args.name or args.preset or "area"
        osm_path = os.path.join(args.out_dir, f"{name}.osm")
        download_osm(bbox, osm_path)

    net_path = os.path.join(args.out_dir, f"{name}.net.xml")
    convert(osm_path, net_path, lefthand=not args.right_hand)

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from hpr.env import load_map
    m = load_map(net_path)
    print(m)


if __name__ == "__main__":
    main()
