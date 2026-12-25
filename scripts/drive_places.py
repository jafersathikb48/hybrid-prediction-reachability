r"""Test a trained agent on real roads past well-known places of a city, and film some of the drives.

    python scripts/overture_to_net.py --preset gandhipuram           # once for every place, see hpr/env/places.py
    python scripts/drive_places.py --workers 3                       # all routes, all obstacle mixes, 5 drives each
    python scripts/drive_places.py --routes town_hall --film town_hall:mostly_dynamic:200
    xvfb-run -a -s "-screen 0 2200x1300x24" python scripts/drive_places.py --film ...    # without a display

The routes are those of ``hpr.env.places.ROUTES``. Every drive is saved in ``--out``/drives and a second run
only does what is missing; ``results.json`` has the outcomes, ``places.mp4`` the film. The agent is not trained
on any of these roads. Filming needs ffmpeg and ``pip install -e ".[metadrive,rl,video]"``.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpr.env.places import ROUTES  # noqa: E402
from hpr.rl.scenarios import MIX_NAMES  # noqa: E402

CREDITS = "Map: © OpenStreetMap contributors, Overture Maps Foundation. Buildings also from Google and Microsoft."
CARS = " Cars: mononofu, soujagah (CC BY 4.0)."


def drive(job) -> None:
    """The drives of one route and mix (in a process of its own: MetaDrive allows one simulator each)."""
    agent, maps, out, name, mix, seeds, busy = job
    logging.disable(logging.INFO)
    from hpr.env.metadrive_roads import route_scenarios
    from hpr.rl.evaluation import Trained, make_driver
    from hpr.video.recording import record_drive
    env, driver = make_driver(Trained(*agent), route_scenarios(ROUTES[name], maps, busy))
    for seed in seeds:
        d = record_drive(env, driver, seed, mix)
        d.save(record_of(out, name, mix, seed))
        print(f"{name}, {mix}, {seed}: {d.outcome['outcome']} after {d.outcome['time']:.1f} s", flush=True)
    env.close()


def record_of(out, name: str, mix: str, seed: int) -> Path:
    return Path(out) / "drives" / f"{name}_{mix}_{seed}.pkl.gz"


def summary(rows: list[dict]) -> dict:
    """Counts and averages of some drives; time is that of the drives that arrived."""
    reached = [r["time"] for r in rows if r["outcome"] == "goal"]
    return {"drives": len(rows), "arrived": len(reached),
            "collisions": sum(r["outcome"] == "collision" for r in rows),
            "off_road": sum(r["outcome"] == "off_road" for r in rows),
            "time_out": sum(r["outcome"] == "timeout" for r in rows),
            "time": round(float(np.mean(reached)), 1) if reached else None,
            "min_distance": round(float(np.mean([r["min_gap"] for r in rows if np.isfinite(r["min_gap"])])), 2),
            "interventions": round(float(np.mean([r["interventions"] for r in rows])), 3)}


SCENARIOS = {"only_static": "only static ({standing}, no traffic)",
             "mostly_static": "mostly static ({standing} and a few moving vehicles)",
             "mostly_dynamic": "mostly dynamic ({road} and {standing})",
             "only_dynamic": "only dynamic ({road}, nothing standing)"}


def scenario_text(drive, busy: bool) -> str:
    """The scenario of a filmed drive in words, with the standing obstacles the car really came by."""
    from hpr.video.recording import SHOWN
    met = {i for m in drive.moments for i, o in m.obstacles.items()
           if drive.sizes[i][0] != "vehicle" and np.hypot(o[0] - m.ego[0], o[1] - m.ego[1]) <= SHOWN}
    standing = f"{len(met) or 'no'} standing obstacle{'s' * (len(met) != 1)}"
    return SCENARIOS[drive.mix].format(standing=standing, road="busy road" if busy else "traffic")


def scenario_page(rows: list[dict], size, mark: str):
    """The metrics of the drives at all places, for each obstacle mix."""
    from hpr.rl.evaluation import episode_means
    from hpr.video.film import title_card
    table = [("Scenario", "Success\n(%)", "Collision\n(%)", "Average\nreward", "Path\nlength (m)", "Time to\ngoal (s)",
              "Minimum\ndistance (m)", "Changed by\nshield (%)")]
    for mix in (*MIX_NAMES, None):
        m = episode_means([r for r in rows if mix in (None, r["mix"])])
        table.append((mix.replace("_", " ").capitalize() if mix else "All drives",
                      f"{100 * m['success']:.1f}", f"{100 * m['collision']:.1f}", f"{m['reward']:.1f}",
                      f"{m['length']:.0f}", f"{m['time']:.1f}", f"{m['min_gap']:.2f}", f"{100 * m['interventions']:.1f}"))
    return title_card("Metrics for each scenario", [f"The same {len(rows)} test drives on the roads of Coimbatore"],
                      "The reward includes a term for the agent's own safety margins.", size=size, table=table, mark=mark)


def make_film(a, results: dict, rows: list[dict], out: Path) -> Path:
    from hpr.env.metadrive_roads import from_degrees
    from hpr.video.captions import annotate, captions
    from hpr.video.film import film, introduction, join, still, title_card
    from hpr.video.hud import describe
    from hpr.video.recording import SHOWN, Drive
    from hpr.video.road_scene import RoadScene
    from hpr.video.scene import View
    size = tuple(a.size)
    page = title_card(a.title, ["The car now drives on real road layouts, past places people of the city know.",
                                "The agent was trained on generated roads only and has never seen these.",
                                "Each place shows one scenario, from standing obstacles only to moving vehicles only.",
                                "From open map data: roads, buildings, flyovers, names of shops and landmarks.",
                                "Simulated: all traffic. Drawn from imagination: house fronts, trees, most heights.",
                                *(["The recorded drives are drawn again in Blender, with every vehicle where it was."]
                                  if a.look == "blender" else [])],
                      CREDITS + (CARS if a.look == "blender" else ""), size=size, mark=a.mark, points=True)
    clips, said = [*introduction(out, size, a.fps, a.mark), still(page, 11.0, out / "opening.mp4", a.fps)], set()
    for k, (name, mix, seed) in enumerate((f.split(":") for f in a.film), 1):
        route, record = ROUTES[name], record_of(out, name, mix, int(seed))
        clip, base = out / f"{name}_{mix}_{seed}.mp4", f"{a.maps}/{route.place}"
        at = from_degrees(f"{base}.net.xml", [m[1:3] for m in route.landmarks])
        landmarks = tuple((m[0], *p, m[3]) for m, p in zip(route.landmarks, at))
        met = f"{describe(Drive.load(record), SHOWN)} met"
        if not clip.exists():
            t0 = time.time()
            scene = RoadScene
            if a.look == "blender":
                from hpr.video.blender_scene import BlenderScene
                scene = partial(BlenderScene, threads=max(1, (os.cpu_count() or 4) // a.film_workers))
            scene = partial(scene, map=f"{base}.net.xml", buildings=f"{base}.buildings.json",
                            scenery=f"{base}.scenery.json", view=View(behind=13.5, height=5.6, ahead=14.0, fov=62.0),
                            landmarks=landmarks)
            film(record, clip, a.film_workers, size, a.fps, title=route.title, make_scene=scene,
                 piece=3.0 if a.look == "blender" else None,
                 note=f"{mix.replace('_', ' ').capitalize()}: {met}")
            print(f"{clip} filmed in {time.time() - t0:.0f} s", flush=True)
        page = title_card(route.title, [f"Place {k} of {len(a.film)}", route.about, "", f"Scenario: {scenario_text(Drive.load(record), a.busy > 1.0)}"],
                          CREDITS, size=size, mark=a.mark)
        clips += [still(page, 5.0, out / f"about_{name}.mp4", a.fps),
                  annotate(clip, out / f"{clip.stem}_captions.mp4", captions(Drive.load(record), said, landmarks),
                           a.mark, size, a.fps, "Simulation, drawn in Blender" if a.look == "blender" else "Simulation")]
    table = [("", "Drives", "Arrived", "Collisions", "Got stuck")]
    for name, r in results.items():
        table.append((ROUTES[name].title if name in ROUTES else "All places",
                      *(r[k] for k in ("drives", "arrived", "collisions", "time_out"))))
    page = title_card("All test drives at these places",
                      ["One trained agent, with standing obstacles, moving vehicles and mixes of both"], CREDITS,
                      size=size, table=table, mark=a.mark)
    clips += [still(page, 10.0, out / "results.mp4", a.fps),
              still(scenario_page(rows, size, a.mark), 12.0, out / "scenarios.mp4", a.fps)]
    if a.results:
        from hpr.video.results import agent_page
        clips.append(still(agent_page(a.results, size, a.mark), 14.0, out / "metrics.mp4", a.fps))
    return join(clips, out / "places.mp4")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", default="outputs/agents", help="folder of trained agents")
    ap.add_argument("--method", default="hybrid")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--maps", default="maps", help="folder with the files of scripts/overture_to_net.py")
    ap.add_argument("--routes", nargs="*", default=list(ROUTES), choices=list(ROUTES), metavar="ROUTE")
    ap.add_argument("--first-seed", type=int, default=200)
    ap.add_argument("--drives", type=int, default=5, help="drives per route and obstacle mix")
    ap.add_argument("--busy", type=float, default=1.0,
                    help="times the usual number of moving vehicles in the dynamic mixes; give each value its own --out")
    ap.add_argument("--workers", type=int, default=3, help="processes driving at once")
    ap.add_argument("--film", nargs="*", default=(), metavar="ROUTE:MIX:SEED", help="drives to film, in this order")
    ap.add_argument("--film-workers", type=int, default=3, help="processes filming at once, about 2.5 GB each")
    ap.add_argument("--look", choices=("metadrive", "blender"), default="metadrive",
                    help="what draws the film; blender (pip install bpy OpenEXR) looks far more real but takes hours")
    ap.add_argument("--title", default="On the roads of Coimbatore")
    ap.add_argument("--results", default="docs/results/comparison",
                    help="folder with normal.md and dense.md for the last page; empty for none")
    ap.add_argument("--mark", default="", help="a name for the corner of the film")
    ap.add_argument("--size", type=int, nargs=2, default=(1920, 1080), metavar=("WIDTH", "HEIGHT"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default="outputs/places")
    a = ap.parse_args()
    folder = Path(a.agents) / a.method / f"seed_{a.train_seed}"
    out, seeds = Path(a.out), range(a.first_seed, a.first_seed + a.drives)
    (out / "drives").mkdir(parents=True, exist_ok=True)

    jobs = []
    for mix in MIX_NAMES:
        for name in a.routes:
            missing = [s for s in seeds if not record_of(out, name, mix, s).exists()]
            if missing:
                jobs.append(((a.method, a.train_seed, str(folder)),
                             a.maps, str(out), name, mix, missing, a.busy))
    needed = {n for *_, n, _, _, _ in jobs} | {f.split(":")[0] for f in a.film}
    maps = sorted({ROUTES[n].place for n in needed if not Path(a.maps, f"{ROUTES[n].place}.net.xml").exists()})
    if maps:
        raise SystemExit("no map of " + ", ".join(maps) + "; make each with scripts/overture_to_net.py --preset <name>")
    if jobs and not (folder / "policy.npz").exists():
        raise SystemExit(f"no trained agent in {folder}; use --agents models/agents or scripts/train_agent.py")
    if jobs:
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            pool.map(drive, jobs, chunksize=1)

    from hpr.video.recording import Drive
    rows = {n: [{"mix": m, "seed": s, **Drive.load(record_of(out, n, m, s)).outcome} for m in MIX_NAMES for s in seeds]
            for n in a.routes}
    results = {n: summary(r) for n, r in rows.items()}
    results["all"] = summary([r for rs in rows.values() for r in rs])
    mixes = {m: summary([r for rs in rows.values() for r in rs if r["mix"] == m]) for m in MIX_NAMES}
    (out / "results.json").write_text(json.dumps({"routes": results, "mixes": mixes}, indent=2), encoding="utf-8")
    for name, r in {**results, **mixes}.items():
        print(f"{name:15s}", r)
    if a.film:
        print(make_film(a, results, [r for rs in rows.values() for r in rs], out))


if __name__ == "__main__":
    main()
