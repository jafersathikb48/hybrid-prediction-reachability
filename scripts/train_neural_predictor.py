"""Train the neural trajectory refinement used by the prediction module.

    python scripts/train_neural_predictor.py
    python scripts/train_neural_predictor.py --maps sample_grid gandhipuram:0-9 --seeds 0-79
    python scripts/train_neural_predictor.py --argoverse outputs/argoverse2 --out outputs/argoverse2/neural.npz
    python scripts/train_neural_predictor.py --metadrive outputs/agents/hybrid/seed_0 --out models/driving_predictor.npz

1. Random scenarios are driven with the realistic sensor (recordings are
   cached in outputs/prediction_runs and shared with evaluate_prediction.py).
2. Each one is replayed through the statistical predictor; every prediction
   towards the destination a vehicle really took becomes one training row:
   the network's input, and where the vehicle really was as along-path and
   sideways shifts from the physics roll-out.
3. A small network (about 90k weights) is trained with PyTorch, on the GPU
   when there is one. Validation uses whole runs that training never saw.
4. The weights are written as a plain .npz (run in NumPy while driving, so
   PyTorch is only needed here) with a JSON report next to it.

With ``--argoverse`` the rows come from real traffic instead: the Argoverse 2
training recordings that evaluate_argoverse.py does not use, over its 6 s horizon.
With ``--metadrive`` they come from MetaDrive's traffic around a trained agent.

Keep the seeds apart from the ones used to evaluate (evaluate_prediction.py
calibrates on 60-79 and tests on 100 and up by default).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hpr.env.generator import ScenarioConfig  # noqa: E402
from hpr.env.sensors import REALISTIC  # noqa: E402
from hpr.prediction.evaluation import cached_run, run_jobs  # noqa: E402
from hpr.prediction.neural import FEATURE_NAMES, save_weights, training_rows  # noqa: E402

MAPS = ["sample_grid", "sample_area", "four_way_intersection", "straight_road"]


def seed_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def _rows_job(job):
    map_name, seed, cache = job
    run = cached_run(map_name, seed, ScenarioConfig(sensor=REALISTIC), cache)
    rows = training_rows(run)
    rows["run"] = np.full(len(rows["x"]), seed, dtype=np.int32)
    return map_name, rows


def map_seeds(maps: list[str], default: str) -> list[tuple[str, list[int]]]:
    """``name`` or ``name:seeds`` (e.g. gandhipuram:0-9) for each map."""
    out = []
    for item in maps:
        name, _, seeds = item.partition(":")
        out.append((name, seed_range(seeds or default)))
    return out


def collect(maps, default_seeds, cache, workers):
    plan = map_seeds(maps, default_seeds)
    jobs = [(m, s, cache) for m, seeds in plan for s in seeds]
    index = {m: i for i, (m, _) in enumerate(plan)}
    t0 = time.time()
    out = run_jobs(_rows_job, jobs, workers)
    data = {k: np.concatenate([r[k] for _, r in out]) for k in ("x", "y", "mask", "run")}
    data["map"] = np.concatenate([np.full(len(r["x"]), index[m]) for m, r in out])
    print(f"{len(jobs)} runs -> {len(data['x']):,} training rows in {time.time() - t0:.0f} s")
    return data


def collect_argoverse(root, workers):
    from hpr.benchmarks.forecasting import collect_rows, training_parts, warm_up

    t0 = time.time()
    first, _, folders = training_parts(root)
    if not folders:
        sys.exit("not enough training recordings: run scripts/get_argoverse.py --split train --count 34000")
    memory_path = os.path.join(root, "warm_up.npz")
    if not os.path.exists(memory_path):
        warm_up(first).save(memory_path)
    data = collect_rows(folders, memory_path, workers=workers)
    data["map"] = np.zeros(len(data["x"]), dtype=int)
    print(f"{len(folders):,} recordings -> {len(data['x']):,} training rows in {time.time() - t0:.0f} s")
    return data, len(folders)


def collect_metadrive(folder, seeds, workers):
    from hpr.rl.evaluation import Trained
    from hpr.rl.neural_paths import traffic_rows
    from hpr.rl.scenarios import MetaDriveScenarios

    t0 = time.time()
    folder = os.path.normpath(folder)
    agent = Trained(os.path.basename(os.path.dirname(folder)), int(folder.rsplit("_", 1)[1]), folder)
    data = traffic_rows(agent, MetaDriveScenarios(), seeds, workers or 4)
    data["map"] = np.zeros(len(data["x"]), dtype=int)
    print(f"{len(seeds)} episodes -> {len(data['x']):,} training rows in {time.time() - t0:.0f} s")
    return data


def position_errors(res: np.ndarray, mask: np.ndarray, K: int) -> dict:
    """Mean distance (m) between prediction and truth at the reported steps; ``res`` = truth - prediction."""
    out = {}
    for k in range(5, K + 1, 5):         # every second
        ok = mask[:, k - 1] & mask[:, K + k - 1]
        d = np.hypot(res[ok, k - 1], res[ok, K + k - 1])
        out[f"{k * 0.2:g} s"] = float(d.mean()) if len(d) else float("nan")
    return out


def train(data, args):
    import torch
    from torch import nn

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    K = data["y"].shape[1] // 2

    # validation: whole runs (seed and map) that training never sees
    keys = np.unique(np.stack([data["map"], data["run"]], axis=1), axis=0)
    val_keys = keys[rng.random(len(keys)) < args.val_share]
    is_val = np.zeros(len(data["x"]), dtype=bool)
    for m, r in val_keys:
        is_val |= (data["map"] == m) & (data["run"] == r)
    tr, va = ~is_val, is_val

    x_mean = data["x"][tr].mean(0)
    x_std = np.maximum(data["x"][tr].std(0), 0.05)
    masked = np.where(data["mask"][tr], data["y"][tr], np.nan)
    out_scale = np.maximum(np.nanstd(masked, axis=0), 0.05).astype(np.float32)

    def tensors(sel):
        return (torch.tensor((data["x"][sel] - x_mean) / x_std, dtype=torch.float32, device=device),
                torch.tensor(data["y"][sel], dtype=torch.float32, device=device),
                torch.tensor(data["mask"][sel], dtype=torch.float32, device=device))

    xt, yt, mt = tensors(tr)
    xv, yv, mv = tensors(va)
    scale_t = torch.tensor(out_scale, device=device)

    layers = []
    width = len(FEATURE_NAMES)
    for _ in range(args.layers):
        layers += [nn.Linear(width, args.hidden), nn.SiLU()]
        width = args.hidden
    head = nn.Linear(width, 2 * K)
    nn.init.zeros_(head.weight)       # start exactly at the physics roll-out
    nn.init.zeros_(head.bias)
    net = nn.Sequential(*layers, head).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, int(np.ceil(len(xt) / args.batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)

    def loss_fn(pred, y, m):
        # Huber loss in metres on the observed steps
        err = nn.functional.smooth_l1_loss(pred * scale_t, y, reduction="none", beta=1.0)
        return (err * m).sum() / m.sum().clamp(min=1.0)

    def evaluate():
        net.eval()
        with torch.no_grad():
            preds = [net(xv[i:i + 65536]) * scale_t for i in range(0, len(xv), 65536)]
            pred = torch.cat(preds) if preds else torch.zeros_like(yv)
            loss = float(loss_fn(pred / scale_t, yv, mv))
        net.train()
        return loss, pred.cpu().numpy()

    print(f"training on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}): "
          f"{len(xt):,} rows, {len(xv):,} validation rows, {n_params:,} weights")
    best = (np.inf, None, 0)
    history = []
    t0 = time.time()
    for epoch in range(args.epochs):
        perm = torch.randperm(len(xt), device=device)
        total = 0.0
        for i in range(0, len(xt), args.batch):
            idx = perm[i:i + args.batch]
            loss = loss_fn(net(xt[idx]), yt[idx], mt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        val, _ = evaluate()
        history.append({"epoch": epoch + 1, "train": total / len(xt), "val": val})
        if val < best[0]:
            best = (val, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, epoch + 1)
        if (epoch + 1) % max(1, args.epochs // 10) == 0 or epoch == 0:
            print(f"  epoch {epoch + 1:3d}  train {total / len(xt):.4f}  validation {val:.4f}")
    train_s = time.time() - t0
    net.load_state_dict(best[1])
    _, pred_val = evaluate()

    linears = [m for m in net if isinstance(m, nn.Linear)]
    weights = [(m.weight.detach().cpu().numpy().T, m.bias.detach().cpu().numpy()) for m in linears]
    y_val, m_val = data["y"][va], data["mask"][va]
    report = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "rows": {"train": int(tr.sum()), "validation": int(va.sum())},
        "weights": n_params, "hidden": args.hidden, "layers": args.layers,
        "epochs": args.epochs, "best_epoch": best[2], "train_seconds": round(train_s, 1),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else 0.0,
        "validation_error_m": {
            "statistical": position_errors(y_val, m_val, K),
            "statistical + neural": position_errors(y_val - pred_val, m_val, K),
        },
        "history": history,
    }
    return weights, x_mean, x_std, out_scale, K, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", nargs="+", default=MAPS,
                    help="built-in names, maps/ names (places) or .net.xml files; name:seeds for other seeds")
    ap.add_argument("--seeds", default="0-59", help="scenario seeds per map, e.g. 0-59")
    ap.add_argument("--argoverse", metavar="FOLDER", default=None,
                    help="train on the Argoverse 2 recordings in this folder instead of simulated traffic")
    ap.add_argument("--metadrive", metavar="AGENT", default=None,
                    help="train on MetaDrive's traffic around the trained agent in this folder (episodes 2000-2239)")
    ap.add_argument("--cache", default=os.path.join("outputs", "prediction_runs"),
                    help="folder for cached recordings ('' to keep none)")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: all cores)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--val-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto")
    ap.add_argument("--out", default=os.path.join("models", "neural_predictor.npz"))
    args = ap.parse_args()

    if args.argoverse:
        data, n = collect_argoverse(args.argoverse, args.workers)
        source = {"source": "Argoverse 2 motion forecasting, training split", "recordings": n}
    elif args.metadrive:
        data = collect_metadrive(args.metadrive, range(2000, 2240), args.workers)
        source = {"source": "MetaDrive traffic around a trained agent", "episodes": "2000-2239"}
    else:
        data = collect(args.maps, args.seeds, args.cache or None, args.workers)
        source = {"maps": args.maps, "seeds": args.seeds}
    weights, x_mean, x_std, out_scale, K, report = train(data, args)
    report.update(source)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_weights(args.out, weights, x_mean, x_std, out_scale, K,
                 {k: v for k, v in report.items() if k != "history"})
    with open(os.path.splitext(args.out)[0] + ".json", "w") as fh:
        json.dump(report, fh, indent=2)
    print("validation error (m):")
    for name, errs in report["validation_error_m"].items():
        print(f"  {name:22s} " + "  ".join(f"{k}: {v:.2f}" for k, v in errs.items()))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
