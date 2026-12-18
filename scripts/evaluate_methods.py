"""Compare the hybrid method with the baselines end to end, over many closed-loop drives.

    python scripts/evaluate_methods.py                                  # built-in maps, all methods
    python scripts/evaluate_methods.py --runs 2                         # quick check
    python scripts/evaluate_methods.py --methods hybrid worst_case --seeds 200-209
    python scripts/evaluate_methods.py --maps gandhipuram peelamedu_psg_tech --seeds 200-209 --workers 4
    python scripts/evaluate_methods.py --out docs/results/evaluation --prefix builtin_ --replot

For every map, prediction first watches traffic on warm-up scenarios (the
simple reference driver drives them), so its margins are learned. Then every
method drives every evaluation scenario from start to goal with the same
planner and controller. See hpr/evaluation for the methods and the scores.

Writes <prefix>results.md, <prefix>results.json and charts to --out.
Drives already finished are kept in <out>/<prefix>drives.jsonl, so a run that
is stopped carries on where it left off.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hpr.env.places import PLACES  # noqa: E402
from hpr.evaluation import METHODS, plot_all, report, run_drive, summarise_all  # noqa: E402
from hpr.planning.evaluation import scenario_for, warm_up  # noqa: E402
from hpr.prediction import TrafficMemory  # noqa: E402

MAPS = ["sample_grid", "sample_area", "four_way_intersection", "straight_road"]


def seed_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def _warm_job(job) -> str:
    map_name, level, runs, cache = job
    path = os.path.join(cache, f"{map_name}_{level or 'default'}_{runs}.npz")
    if not os.path.exists(path):
        mem = TrafficMemory()
        warm_up(map_name, runs, mem, level=level)
        mem.save(path)
    return path


def _drive_job(job) -> dict:
    map_name, seed, method, level, duration, memory_path = job
    t0 = time.perf_counter()
    mem = TrafficMemory.load(memory_path)
    res = run_drive(map_name, seed, method, scenario_for(map_name, level, duration), mem).to_dict()
    res["wall_s"] = time.perf_counter() - t0
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", nargs="+", default=MAPS, help="built-in names, maps/ names (places) or .net.xml files")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--seeds", default="200-239", help="evaluation scenarios (kept apart from tuning seeds)")
    ap.add_argument("--runs", type=int, default=None, help="use only the first N seeds (quick check)")
    ap.add_argument("--warmup", type=int, default=6, help="scenarios per map that only teach prediction")
    ap.add_argument("--level", default=None, help="traffic level for every map (light, moderate, heavy, peak)")
    ap.add_argument("--duration", type=float, default=90.0, help="seconds per drive at most")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel processes (default: all cores on built-in maps, at most 4 on real roads)")
    ap.add_argument("--cache", default=os.path.join("outputs", "evaluation_memory"))
    ap.add_argument("--out", default=os.path.join("outputs", "evaluation"))
    ap.add_argument("--prefix", default="", help="prefix of the output file names (e.g. builtin_)")
    ap.add_argument("--replot", action="store_true", help="rewrite the report and charts from the saved drives")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, f"{args.prefix}drives.jsonl")
    seeds = seed_range(args.seeds)[:args.runs] if args.runs else seed_range(args.seeds)
    header = (f"Maps: {', '.join(args.maps)}. Scenarios (seeds) {seeds[0]}-{seeds[-1]} on every map, "
              f"{len(seeds) * len(args.maps)} per method; traffic level " + (args.level or "each map's own")
              + f"; warm-up {args.warmup} scenarios per map; realistic sensing; {args.duration:.0f} s per drive "
              "at most.")
    rows: list[dict] = []
    if os.path.exists(log_path):
        with open(log_path) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    if not args.replot:
        from multiprocessing import get_context
        cores = os.cpu_count() or 1
        workers = args.workers or (cores if all(m not in PLACES for m in args.maps) else min(cores, 4))
        os.makedirs(args.cache, exist_ok=True)
        t0 = time.time()
        done = {(r["map"], r["seed"], r["method"]) for r in rows}
        jobs = [(m, s, meth, args.level, args.duration) for m in args.maps for s in seeds for meth in args.methods
                if (m, s, meth) not in done]
        with get_context("spawn").Pool(min(workers, max(len(jobs), 1))) as pool:
            print(f"warming up prediction on {len(args.maps)} maps ...", flush=True)
            paths = dict(zip(args.maps, pool.map(_warm_job, [(m, args.level, args.warmup, args.cache)
                                                            for m in args.maps], chunksize=1)))
            print(f"{len(done)} drives already done; driving {len(jobs)} with {workers} processes ...", flush=True)
            with open(log_path, "a") as fh:
                for k, res in enumerate(pool.imap_unordered(_drive_job, [j + (paths[j[0]],) for j in jobs]), 1):
                    fh.write(json.dumps(res, default=float) + "\n")
                    fh.flush()
                    rows.append(res)
                    if k % 20 == 0 or k == len(jobs):
                        rate = (time.time() - t0) / k
                        print(f"  {k}/{len(jobs)} drives, about {rate * (len(jobs) - k) / 60:.0f} min left",
                              flush=True)
    keep = set(args.maps)
    rows = [r for r in rows if r["map"] in keep and r["seed"] in set(seeds) and r["method"] in args.methods]
    rows.sort(key=lambda r: (args.maps.index(r["map"]), r["seed"], args.methods.index(r["method"])))
    summary = summarise_all(rows)
    hours = sum(r.get("wall_s", 0.0) for r in rows) / 3600.0
    text = report(summary, header + f" {len(rows)} drives in all ({hours:.1f} process-hours).")
    with open(os.path.join(args.out, f"{args.prefix}results.json"), "w") as fh:
        json.dump({"maps": args.maps, "methods": args.methods, "seeds": args.seeds, "warmup": args.warmup,
                   "level": args.level, "duration": args.duration, "summary": summary,
                   "drives": [{k: v for k, v in r.items() if k != "compute_samples"} for r in rows]},
                  fh, indent=1, default=float)
    with open(os.path.join(args.out, f"{args.prefix}results.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    figs = plot_all(summary, args.out, args.prefix)
    print(text)
    print("wrote", f"{args.prefix}results.md", "and", ", ".join(os.path.basename(f) for f in figs))


if __name__ == "__main__":
    main()
