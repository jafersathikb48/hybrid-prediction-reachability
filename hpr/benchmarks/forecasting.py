"""Score the prediction module on Argoverse 2: distance errors and margin coverage.

The module runs exactly as it does in the car, one update every 0.2 s over the
observed 5 s, only with a 6 s horizon. The forecast made at the last observed
instant is kept and compared with the 6 s that followed.

Three separate sets of recordings are used, so that nothing is tested on what
it was learned from:

1. ``warm_up``: a few training recordings give the memory the typical short
   errors the module needs to tell a hard-to-predict vehicle from an ordinary
   one. After this the memory no longer changes how forecasts are made.
2. ``learn_margins``: forecasts on further training recordings are checked and
   their errors stored, one forecast per vehicle, which gives the margins.
3. ``score``: forecasts on the validation recordings are compared with these
   margins, which stay as they are.

Every recording is another place, so there are no margins per single
destination here: the most specific group is the type of move at a speed band.

**Which destination was taken** is not part of the data set. It is decided from
the recorded track the way the module decides it on the road
(``hpr.prediction.outcomes``): by the path that fits it, then by the lane the
vehicle comes out on.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np

from hpr.env.lane_map import MOVE_TYPES
from hpr.prediction import (POLICIES, MemoryConfig, PathFollowingModel, PredictionConfig, Predictor,
                            RolloutConfig, RouteIndex, TrafficMemory, constant_velocity, ctra)
from hpr.prediction.failures import INTENT, mode_distance
from hpr.prediction.neural import N_FEATURES, NeuralTrajectoryModel, RecordingModel
from hpr.prediction.outcomes import PendingMode, PendingPrediction, resolve

from .argoverse import FUTURE_STEPS, OBSERVED_STEPS, RATE, Recording, load_recording, recordings

STRIDE = 2                                         # samples per planning step (0.2 s)
MARK = OBSERVED_STEPS - 1                          # the last observed sample
MISS = 2.0                                         # m: a forecast ending further off than this is a miss
POLICY_ORDER = ("fixed", "pooled", "by_destination", "personal", "full")
FOCAL, SCORED, ALL = "focal", "scored", "all"      # which vehicles are forecast


WARM_UP, LEARN = 40, 4000                          # training recordings used for steps 1 and 2 above


def training_parts(root: str) -> tuple[list[str], list[str], list[str]]:
    """The downloaded training recordings, split into three parts that share nothing: for the
    warm-up, for learning margins, and (the rest) for training the network."""
    folders = recordings(root, "train")
    return folders[:WARM_UP], folders[WARM_UP: WARM_UP + LEARN], folders[WARM_UP + LEARN:]


def rollout_config(horizon: float = 6.0) -> RolloutConfig:
    return RolloutConfig(horizon=horizon)


def new_predictor(rec: Recording, memory: TrafficMemory, horizon: float, model=None, **settings) -> Predictor:
    """The module set up for one recording. Its paths go on far enough for the longer horizon."""
    rc = rollout_config(horizon)
    predictor = Predictor(rec.map, PredictionConfig(rollout=rc, **settings), memory=memory, model=model)
    predictor.routes = RouteIndex(rec.map, extend=rc.max_speed * horizon + 10.0)
    return predictor


def new_memory(horizon: float = 6.0) -> TrafficMemory:
    return TrafficMemory(MemoryConfig(steps=rollout_config(horizon).steps))


# ---------------------------------------------------------------- forecasts
@dataclass
class Forecast:
    """One vehicle's forecast at one instant, compared with what it did next.

    ``M`` destinations, ``K`` planning steps ahead. Distances are in metres, NaN where the
    vehicle was not seen."""

    recording: str
    vehicle: str
    time: float                    # when it was made (s into the recording)
    kind: str                      # type of road user
    category: int
    v0: float
    scale: float                   # personal margin factor
    failure: str | None
    fallback: bool                 # handed to worst-case reachability: its prediction is not trusted
    destinations: list[str]        # most likely first
    moves: list[str]               # type of move of each
    probs: np.ndarray              # (M,)
    dist: np.ndarray               # (M, K) true position to the forecast position
    reach: np.ndarray              # (M, K) the same, to the along-path envelope after a speed failure
    errors: dict[str, np.ndarray]  # "cv", "ctra": (T,), "modes": (M, T), every 0.1 s
    realized: int | None           # the destination taken (None: no path fits what the vehicle did)
    ties: list[int]                # destinations that fit as well
    how: str                       # how that was decided
    closest: np.ndarray            # (K,) error for the destination taken, or for the nearest path


def _exit_lane(predictor: Predictor, rec: Recording, i: int, step: int, anchor: str | None,
               lane: str | None) -> str | None:
    """The first normal lane other than ``anchor`` that the vehicle drives on after ``step``."""
    if anchor is None:
        return None
    for j in range(step + STRIDE, rec.steps, STRIDE):
        if not rec.seen[i, j]:
            continue
        match = predictor.routes.match(*rec.xy[i, j], rec.yaw[i, j], previous=lane)
        if match is None:
            continue
        lane = match.lane.id
        if not match.lane.in_junction and lane != anchor:
            return lane
    return None


def _forecast(rec: Recording, i: int, step: int, predictor: Predictor, pred) -> Forecast | None:
    rc = predictor.config.rollout
    T = min(FUTURE_STEPS, int(round(rc.horizon * RATE)))
    future = np.full((T, 2), np.nan)
    ahead = rec.xy[i, step + 1: step + 1 + T]
    future[: len(ahead)] = ahead
    grid = future[STRIDE - 1:: STRIDE]                       # at the planning steps
    ok = ~np.isnan(grid[:, 0])
    if not ok.any() or not pred.modes:
        return None
    fine = np.arange(1, T + 1) / RATE

    def errors(xy):
        pts = np.column_stack([np.interp(fine, rc.times, xy[:, 0]), np.interp(fine, rc.times, xy[:, 1])])
        return np.linalg.norm(pts - future, axis=1).astype(np.float32)

    modes = pred.modes
    dist = np.stack([np.linalg.norm(m.xy[1:] - grid, axis=1) for m in modes])
    reach = dist.copy()
    for j, m in enumerate(modes):
        if m.along is not None:
            for k in np.nonzero(ok)[0]:
                reach[j, k] = mode_distance(m.xy, m.s, m.along, m.path, int(k) + 1, *grid[k])[0]
    track = predictor.tracks[rec.ids[i]]
    pending = PendingPrediction(pred.time, pred.kinematics.v, pred.scale, track.anchor, [
        PendingMode(m.destination, m.probability, m.in_set, m.xy, m.s, m.margin, m.path) for m in modes])
    out = resolve(pred.id, pending, grid, _exit_lane(predictor, rec, i, step, track.anchor, track.lane), final=True)
    index = {id(m): j for j, m in enumerate(pending.modes)}
    kin = pred.kinematics
    return Forecast(
        rec.id, pred.id, step / RATE, rec.types[i], int(rec.category[i]), kin.v, pred.scale, pred.failure, pred.fallback,
        [m.id for m in modes], [m.move for m in modes], np.array([m.probability for m in modes]), dist, reach,
        {"cv": errors(constant_velocity(kin.x, kin.y, kin.yaw, kin.v, rc)),
         "ctra": errors(ctra(kin.x, kin.y, kin.yaw, kin.v, kin.accel, kin.yaw_rate, rc)),
         "modes": np.stack([errors(m.xy) for m in modes])},
        None if out.realized is None else index[id(out.realized)], [index[id(m)] for m in out.tie], out.how,
        out.errors)


def _targets(rec: Recording, which: str) -> list[int]:
    if which == FOCAL:
        return [rec.focal] if rec.is_vehicle(rec.focal) else []
    rows = [i for i in range(len(rec.ids)) if rec.is_vehicle(i)]
    return [i for i in rows if rec.category[i] >= 2] if which == SCORED else rows


def forecast(rec: Recording, memory: TrafficMemory, which: str = FOCAL, model=None, horizon: float = 6.0,
             marks: tuple = (MARK,)) -> tuple[list[Forecast], Predictor]:
    """Forecasts at the samples ``marks`` for the chosen vehicles of one recording. The module
    sees nothing after the last mark, and ``memory`` is not changed."""
    # earlier predictions are kept (``record_outcomes``): the personal scale and the failure checks need them
    predictor = new_predictor(rec, memory, horizon, model, learn=False, predict_all=False, record_outcomes=True)
    rows = _targets(rec, which)
    chosen = SimpleNamespace(for_prediction=[SimpleNamespace(id=rec.ids[i]) for i in rows])
    out = []
    if rows:
        for step in range(max(marks) % STRIDE, max(marks) + 1, STRIDE):
            result = predictor.update(rec.state(step), chosen)
            if step in marks:
                for i in rows:
                    pred = result.get(rec.ids[i])
                    f = None if pred is None else _forecast(rec, i, step, predictor, pred)
                    if f is not None:
                        out.append(f)
    return out, predictor


def warm_up(folders: list[str], horizon: float = 6.0, weights: str | None = None) -> TrafficMemory:
    """Let the module drive through some recordings, learning from every vehicle as it does in the
    car, with the network ``weights`` if forecasts will use it. Of what it learned, forecasts later
    use the typical short errors by speed and how common each type of move is."""
    memory = new_memory(horizon)
    for folder in folders:
        rec = load_recording(folder)
        memory.start_map(rec.id)
        model = NeuralTrajectoryModel(weights, rec.map) if weights else None
        predictor = new_predictor(rec, memory, horizon, model)
        for step in range(MARK % STRIDE, rec.steps, STRIDE):
            predictor.update(rec.state(step))
        predictor.reset()
    memory.start_map("none")
    return memory


# ------------------------------------------------------- many at once
_worker: dict = {}


def _start_worker(memory_path: str, which: str, weights: str | None, horizon: float) -> None:
    _worker.update(memory=TrafficMemory.load(memory_path), which=which, weights=weights, horizon=horizon)


def _forecast_job(folder: str) -> list[Forecast]:
    rec = load_recording(folder)
    model = NeuralTrajectoryModel(_worker["weights"], rec.map) if _worker["weights"] else None
    memory = _worker["memory"]
    memory.start_map(rec.id)
    return forecast(rec, memory, _worker["which"], model, _worker["horizon"])[0]


def forecast_many(folders: list[str], memory_path: str, which: str = FOCAL, weights: str | None = None,
                  horizon: float = 6.0, workers: int | None = None) -> list[Forecast]:
    """``forecast`` over many recordings in parallel processes, results in the order of ``folders``."""
    args = (memory_path, which, weights, horizon)
    workers = min(workers or os.cpu_count() or 1, len(folders))
    if workers <= 1:
        _start_worker(*args)
        return [f for folder in folders for f in _forecast_job(folder)]
    with get_context("spawn").Pool(workers, _start_worker, args) as pool:
        return [f for part in pool.imap(_forecast_job, folders, chunksize=16) for f in part]


# ------------------------------------------------------------ learning
def _margins(memory: TrafficMemory, f: Forecast, mode: int | None, policy=POLICIES["full"]):
    move = None if mode is None or f.moves[mode] == "unmapped" else f.moves[mode]
    margin, group = memory.margins(None, move, f.v0, f.scale, policy)
    return margin[1:], group


def _in_set(f: Forecast, beta: float) -> np.ndarray:
    """Destinations passed on to planning: the most likely ones up to the learned level, or
    every one after a wrong guess of the destination (the module's intent-failure response)."""
    before = np.concatenate([[0.0], np.cumsum(f.probs)[:-1]])
    return (before < 1.0 - beta) | ((f.failure == INTENT) & (f.probs >= 1e-3))


def learn_margins(forecasts: list[Forecast], horizon: float = 6.0) -> TrafficMemory:
    """A memory holding the errors of ``forecasts``, filed as the module files them (see
    ``Predictor``): under the type of move taken, divided by the vehicle's own scale."""
    memory = new_memory(horizon)
    for f in forecasts:
        seen = ~np.isnan(f.closest)
        r = f.realized
        if r is None or f.moves[r] == "unmapped":
            memory.add(None, None, f.v0, f.closest, f.scale)
        else:
            margin, group = _margins(memory, f, r)
            if group != "cold start":
                memory.feedback(f.moves[r], float(np.mean(f.closest[seen] > margin[seen])))
            memory.add(None, f.moves[r], f.v0, f.closest, f.scale)
            if f.how == "most likely":      # not seen choosing: every path it was on counts
                for j in f.ties:
                    if j != r:
                        memory.add(None, f.moves[j], f.v0, f.dist[j], f.scale, pooled=False)
        if f.how != "most likely":
            inside = _in_set(f, memory.beta_t)
            memory.set_feedback(not any(inside[j] for j in f.ties))
    return memory


# ------------------------------------------------------------- scoring
@dataclass
class Accuracy:
    """Distance errors over forecasts with a complete future."""

    n: int = 0
    ade: float = 0.0
    fde: float = 0.0
    miss: float = 0.0
    curve: np.ndarray = field(default_factory=lambda: np.zeros(0))      # mean error every 0.1 s


def _accuracy(rows: list[np.ndarray]) -> Accuracy:
    e = np.stack(rows)
    return Accuracy(len(e), float(e.mean()), float(e[:, -1].mean()), float((e[:, -1] > MISS).mean()), e.mean(0))


def accuracy(forecasts: list[Forecast]) -> dict[str, Accuracy]:
    """Average and final distance error and miss rate: constant velocity, constant turn rate and
    acceleration, the most likely destination (``k1``), the best destination of up to six (``k6``:
    the one that ends nearest, as the benchmark counts it) and the destination taken (``taken``)."""
    full = [f for f in forecasts if not np.isnan(f.errors["cv"]).any()]
    if not full:
        return {}
    out = {"cv": _accuracy([f.errors["cv"] for f in full]), "ctra": _accuracy([f.errors["ctra"] for f in full]),
           "k1": _accuracy([f.errors["modes"][0] for f in full])}
    best = [f.errors["modes"][:6] for f in full]
    out["k6"] = _accuracy([e[np.argmin(e[:, -1])] for e in best])
    # the benchmark takes the lowest average and the lowest final error separately
    out["k6"].ade = float(np.mean([e.mean(1).min() for e in best]))
    taken = [f.errors["modes"][f.realized] for f in full if f.realized is not None]
    if taken:
        out["taken"] = _accuracy(taken)
    return out


def coverage(forecasts: list[Forecast], memory: TrafficMemory, policies: tuple = POLICY_ORDER) -> dict:
    """How often the true position lies inside the learned margins, which stay fixed.

    ``policies``: per policy, the coverage of the margin around the destination taken, overall,
    per type of move and per step, with the mean margin. ``set``: the share of true positions
    inside the margin of any destination passed on to planning (full method). ``off_map``: vehicles on
    no lane, such as parked ones, which have a single motion-based path; ``unexplained``: vehicles
    that followed none of their predicted paths."""
    K = memory.config.steps
    totals = {p: defaultdict(lambda: np.zeros((3, K))) for p in policies}      # covered, seen, margin sum
    joint = defaultdict(lambda: np.zeros((2, K)))
    sizes, shares, unexplained, off_map, how = [], [], 0, 0, defaultdict(int)
    for f in forecasts:
        seen = ~np.isnan(f.closest)
        how[f.how] += 1
        r = f.realized
        if f.moves[0] == "unmapped":
            off_map += 1
        elif r is None:
            unexplained += 1
        else:
            for p in policies:
                margin, _ = _margins(memory, f, r, POLICIES[p])
                with np.errstate(invalid="ignore"):
                    row = np.stack([f.closest <= margin, seen, np.where(seen, margin, 0.0)]).astype(float)
                for key in ("all", f.moves[r]):
                    totals[p][key] += row
        inside = np.nonzero(_in_set(f, memory.beta_t))[0]
        sizes.append(len(inside))
        covered = np.zeros(K, dtype=bool)
        for j in inside:
            margin, _ = _margins(memory, f, int(j))
            with np.errstate(invalid="ignore"):
                covered |= f.reach[j] <= margin
        shares.append((covered & seen).sum() / seen.sum())
        for key in ("all", "worst case" if f.fallback else "predicted"):
            joint[key] += np.stack([covered & seen, seen])

    def share(t):
        return float(t[0].sum() / t[1].sum()) if t[1].sum() else float("nan")

    result = {"forecasts": len(forecasts), "unexplained": unexplained / max(1, len(forecasts)),
              "off_map": off_map / max(1, len(forecasts)), "decided_by": dict(how),
              "set": {k: share(t) for k, t in joint.items()},
              "set_error": float(np.std(shares) / np.sqrt(len(shares))) if shares else 0.0,     # standard error
              "set_curve": (joint["all"][0] / np.maximum(joint["all"][1], 1)).tolist(),
              "set_size": float(np.mean(sizes)) if sizes else 0.0,
              "fallback": float(np.mean([f.fallback for f in forecasts])) if forecasts else 0.0, "policies": {}}
    for p in policies:
        t = totals[p]
        moves = {m: {"coverage": share(t[m]), "margin": float(t[m][2].sum() / t[m][1].sum()),
                     "vehicles": int(t[m][1].max())} for m in MOVE_TYPES if m in t and t[m][1].sum()}
        every = np.maximum(t["all"][1], 1)
        result["policies"][p] = {
            "coverage": share(t["all"]), "margin": float(t["all"][2].sum() / every.sum()), "moves": moves,
            "curve": (t["all"][0] / every).tolist(), "margin_curve": (t["all"][2] / every).tolist()}
    return result


# ------------------------------------------------- rows for the network
def training_rows(folder: str, memory: TrafficMemory, horizon: float = 6.0,
                  marks: tuple = (19, 29, 39, 49), max_offset: float = 4.0) -> dict[str, np.ndarray]:
    """Inputs and targets for the neural refinement (``hpr.prediction.neural``) from one recording:
    for each scored vehicle, how far it was ahead of and beside the roll-out towards the
    destination it took, at every step."""
    rec = load_recording(folder)
    memory.start_map(rec.id)
    model = RecordingModel(PathFollowingModel(rec.map), rec.map)
    done, predictor = forecast(rec, memory, SCORED, model, horizon, marks)
    K = predictor.config.rollout.steps
    made = {(vid, t, dest): (x, s, e, path) for vid, t, dest, x, s, e, path in model.rows}
    row_of = {vid: i for i, vid in enumerate(rec.ids)}
    X, Y, M = [], [], []
    for f in done:
        r = f.realized
        if r is None or f.moves[r] == "unmapped":
            continue
        x, s, e, path = made[f.vehicle, round(f.time, 3), f.destinations[r]]
        step = int(round(f.time * RATE))
        track = rec.xy[row_of[f.vehicle], step + STRIDE: step + 1 + K * STRIDE: STRIDE]
        future = np.full((K, 2), np.nan)
        future[: len(track)] = track
        ok = ~np.isnan(future[:, 0])
        s_true, e_true = path.path.project_window_many(*future[ok].T, s[0] - 5.0, s[0] + 200.0)
        if np.any(np.abs(e_true) > max_offset):
            continue
        y = np.zeros(2 * K, dtype=np.float32)
        y[:K][ok] = s_true - s[1:][ok]
        y[K:][ok] = e_true - e[1:][ok]
        X.append(x)
        Y.append(y)
        M.append(np.concatenate([ok, ok]))
    return {"x": np.array(X, np.float32).reshape(-1, N_FEATURES), "y": np.array(Y, np.float32).reshape(-1, 2 * K),
            "mask": np.array(M, bool).reshape(-1, 2 * K)}


def _rows_job(folder: str) -> dict[str, np.ndarray]:
    return training_rows(folder, _worker["memory"], _worker["horizon"])


def collect_rows(folders: list[str], memory_path: str, horizon: float = 6.0,
                 workers: int | None = None) -> dict[str, np.ndarray]:
    """``training_rows`` of many recordings; ``run`` tells which recording a row came from."""
    workers = min(workers or os.cpu_count() or 1, len(folders))
    with get_context("spawn").Pool(workers, _start_worker, (memory_path, SCORED, None, horizon)) as pool:
        parts = []
        for part in pool.imap(_rows_job, folders, chunksize=16):
            parts.append(part)
            if len(parts) % 5000 == 0:
                print(f"  {len(parts):,} of {len(folders):,} recordings", flush=True)
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("x", "y", "mask")}
    data["run"] = np.repeat(np.arange(len(parts)), [len(p["x"]) for p in parts])
    return data


__all__ = ["training_parts", "collect_rows", "Forecast", "forecast", "forecast_many", "warm_up", "learn_margins",
           "accuracy", "coverage", "Accuracy",
           "training_rows", "new_memory", "FOCAL", "SCORED", "ALL", "POLICY_ORDER"]
