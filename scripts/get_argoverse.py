"""Download part of the Argoverse 2 motion forecasting data set.

    python scripts/get_argoverse.py                          # all 24,988 validation recordings, 6 GB
    python scripts/get_argoverse.py --split train --count 20000

Recordings go to outputs/argoverse2/<split>. The data set is published by Argoverse under
CC BY-NC-SA 4.0 (https://www.argoverse.org/av2.html).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hpr.benchmarks.argoverse import download  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "val"], default="val")
    ap.add_argument("--count", type=int, default=None, help="stop after this many recordings (default: all)")
    ap.add_argument("--data", default=os.path.join("outputs", "argoverse2"))
    args = ap.parse_args()
    t0 = time.time()

    def progress(n: int) -> None:
        if n % 1000 == 0:
            print(f"  {n:,} recordings, {time.time() - t0:.0f} s", flush=True)

    n = download(args.data, args.split, args.count, progress)
    print(f"{n:,} recordings in {os.path.join(args.data, args.split)}")


if __name__ == "__main__":
    main()
