r"""Record a trained agent in MetaDrive's 3D world: a video of whole drives, one per obstacle mix.

    python scripts/record_demo.py                                       # needs a trained agent in outputs/agents
    python scripts/record_demo.py --drives only_static:19 only_dynamic:7 --workers 2
    xvfb-run -a -s "-screen 0 2200x1300x24" python scripts/record_demo.py      # on a computer without a display

    # and drives on a real road, converted by scripts/overture_to_net.py
    python scripts/record_demo.py --map maps/avinashi_road_peelamedu.net.xml --place "Avinashi Road, Coimbatore" \
        --map-drives mostly_dynamic:3

Each drive is a test episode (seed and mix, as in scripts/evaluate_agent.py), driven first without
any pictures and saved, then filmed from the record. Both are kept in ``--out``, and a second run only
does what is missing. Needs ffmpeg and the packages of ``pip install -e ".[metadrive,rl,video]"``.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpr.rl.scenarios import MIX_NAMES  # noqa: E402
from hpr.video.captions import annotate, captions  # noqa: E402
from hpr.video.film import SIZE, film, introduction, join, still, title_card  # noqa: E402
from hpr.video.hud import describe  # noqa: E402
from hpr.video.recording import SHOWN, Drive  # noqa: E402
from hpr.video.results import agent_page, comparison_page  # noqa: E402

ABOUT = {
    "only_static": ("Standing obstacles only", ["Parked cars, barriers and traffic cones stand on the road.",
                                                "Watch how the car finds its way around them."]),
    "mostly_static": ("Mostly standing obstacles", ["Parked cars and barriers, and a few moving vehicles.",
                                                    "Watch how the car goes around the one without getting in the way of the other."]),
    "mostly_dynamic": ("Mostly moving vehicles", ["Traffic on every lane, and a few parked cars.",
                                                  "Watch how the car keeps its distance and still gets ahead."]),
    "only_dynamic": ("Moving vehicles only", ["Everything around the car moves.",
                                              "Watch the predicted paths, and how the car leaves room for them."]),
}
DRIVES = ("only_static:19", "mostly_static:13", "mostly_dynamic:26", "only_dynamic:7")


CREDITS = "Map: © OpenStreetMap contributors, Overture Maps Foundation. Buildings also from Google and Microsoft."


def record(folder: str, method: str, train_seed: int, seed: int, mix: str, path: str, road: str | None) -> None:
    """Drive one episode and save it (in a process of its own: MetaDrive allows one simulator each)."""
    logging.disable(logging.INFO)
    from hpr.rl.evaluation import Trained, make_driver
    from hpr.rl.scenarios import MetaDriveScenarios
    from hpr.video.recording import record_drive
    if road:
        from hpr.env.metadrive_roads import RealRoadScenarios
        scenarios = RealRoadScenarios(road)
    else:
        scenarios = MetaDriveScenarios(fresh=True)
    env, driver = make_driver(Trained(method, train_seed, folder), scenarios)
    drive = record_drive(env, driver, seed, mix)
    drive.save(path)
    env.close()
    out = drive.outcome
    print(f"{mix}, {'place' if road else 'test road'} {seed}: {out['outcome']} after {out['time']:.1f} s", flush=True)


def pairs(drives: list[str]) -> list[tuple[str, int]]:
    out = [(mix, int(seed)) for mix, seed in (d.split(":") for d in drives)]
    unknown = {mix for mix, _ in out} - set(MIX_NAMES)
    if unknown:
        raise SystemExit(f"unknown obstacle mix {', '.join(unknown)}; choose from {', '.join(MIX_NAMES)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", default="outputs/agents", help="folder of trained agents")
    ap.add_argument("--method", default="hybrid")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--drives", nargs="*", default=DRIVES, metavar="MIX:SEED", help="on MetaDrive's own roads")
    ap.add_argument("--map", help="a road network (.net.xml) for --map-drives; <name>.buildings.json beside it is shown")
    ap.add_argument("--map-drives", nargs="*", default=(), metavar="MIX:SEED", help="on the roads of --map")
    ap.add_argument("--place", default="Real road network", help="what the place of --map is called")
    ap.add_argument("--notes", nargs="*", default=(), help="lines on the page before the drives on --map")
    ap.add_argument("--results", default="docs/results/comparison",
                    help="folder with normal.md and dense.md for the last pages; empty for none")
    ap.add_argument("--workers", type=int, default=3, help="processes filming at once")
    ap.add_argument("--mark", default="", help="a name for the corner of the film")
    ap.add_argument("--size", type=int, nargs=2, default=SIZE, metavar=("WIDTH", "HEIGHT"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default="outputs/demo")
    a = ap.parse_args()
    if a.map_drives and not a.map:
        ap.error("--map-drives needs --map")
    folder = Path(a.agents) / a.method / f"seed_{a.train_seed}"
    if not (folder / "policy.npz").exists():
        raise SystemExit(f"no trained agent in {folder}; train one with scripts/train_agent.py")
    out, size = Path(a.out), tuple(a.size)

    def clip_of(mix: str, seed: int, road: str | None) -> Path:
        name = f"{Path(road).name.removesuffix('.net.xml')}_{mix}_{seed}" if road else f"{mix}_{seed}"
        record_file, clip = out / "drives" / f"{name}.pkl.gz", out / f"{name}.mp4"
        if not record_file.exists():
            job = mp.get_context("spawn").Process(
                target=record, args=(str(folder), a.method, a.train_seed, seed, mix, str(record_file), road))
            job.start()
            job.join()
            if job.exitcode:
                raise SystemExit(f"driving {name} failed")
        if not clip.exists():
            t0, how = time.time(), {}
            if road:
                from hpr.video.road_scene import RoadScene
                buildings = Path(road.removesuffix(".net.xml") + ".buildings.json")
                how = dict(title=a.place, make_scene=partial(RoadScene, map=road, buildings=str(buildings)
                                                             if buildings.exists() else None),
                           note=f"{mix.replace('_', ' ').capitalize()}: "
                                f"{describe(Drive.load(record_file), SHOWN)} met")
            film(record_file, clip, a.workers, size, a.fps, **how)
            print(f"{clip} filmed in {time.time() - t0:.0f} s", flush=True)
        return clip

    said: set[str] = set()

    def told(clip: Path) -> Path:
        """The clip with captions."""
        lines = captions(Drive.load(out / "drives" / f"{clip.stem}.pkl.gz"), said)
        return annotate(clip, out / f"{clip.stem}_captions.mp4", lines, a.mark, size, a.fps)

    clips, drives = introduction(out, size, a.fps, a.mark), pairs(a.drives)
    for k, (mix, seed) in enumerate(drives, 1):
        title, lines = ABOUT[mix]
        page = title_card(title, [f"Drive {k} of {len(drives)}, on a test road in MetaDrive", "", *lines], size=size,
                          mark=a.mark)
        clips += [still(page, 6.0, out / f"about_{mix}.mp4", a.fps), told(clip_of(mix, seed, None))]
    if a.map_drives:
        page = title_card(a.place, ["A real road network, driven by the same agent without further training",
                                    "The traffic is simulated", *a.notes], CREDITS, size=size,
                          mark=a.mark)
        clips.append(still(page, 4.0 + 1.5 * len(a.notes), out / "place.mp4", a.fps))
        clips += [told(clip_of(mix, seed, a.map)) for mix, seed in pairs(a.map_drives)]
    if a.results:
        pages = [agent_page(a.results, size, a.mark),
                 comparison_page(Path(a.results) / "normal.md", "Compared with published methods: normal traffic", [
                     "Conformal MPC is slightly ahead in success. The proposed agent reaches the goal about 4 s earlier."],
                     size, a.mark),
                 comparison_page(Path(a.results) / "dense.md", "Compared with published methods: denser traffic", [
                     "The proposed agent reaches the most goals. It and conformal MPC have the fewest collisions."],
                     size, a.mark)]
        clips += [still(page, 14.0, out / f"results_{k}.mp4", a.fps) for k, page in enumerate(pages, 1)]
    print(join(clips, out / "demo.mp4"))


if __name__ == "__main__":
    main()
