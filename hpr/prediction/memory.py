"""Shared error memory: safety margins learned from passing traffic.

Every prediction is checked later against where the vehicle really went
(see ``outcomes.py``). The distances between the predicted and the observed
positions at each step of the horizon are kept here, grouped by the
destination the vehicle actually took. Safety margins are then conformal
quantiles of those errors.

How a margin is chosen
----------------------
For a predicted trajectory towards destination ``d`` (move type ``m``) of a
vehicle moving at speed ``v``, the margin at horizon step ``k`` is

    margin_k = scale_i * Q_{1 - alpha_m}( errors_k / scale  in group g )

* **Group** ``g`` is the most specific of these with enough data
  (``min_samples``): this destination at this speed band, this move type
  at this speed band, this move type, everything. Keeping separate groups
  is Mondrian (group-conditional) conformal prediction: coverage holds
  within each group, so turns and lane changes get the larger margins they
  need while straight driving gets tighter ones.
* **Personal scale** ``scale_i`` is how large this vehicle's recent short
  term errors are compared with the typical vehicle (1 = typical). Errors
  are stored divided by the scale the vehicle had at the time, so the
  memory is shared by all vehicles and each car still gets its own margin.
* **Adaptive level** ``alpha_m`` starts at the target miss rate ``alpha``
  and is nudged after every checked prediction (adaptive conformal
  inference): up when predictions of that move type were covered more
  often than needed, down when they were missed. This keeps coverage on
  target when traffic changes. The level stays within ``[alpha / 2, 2 alpha]``
  and only learned margins (not the cold-start one) adapt it, so the misses
  of the first minutes are not paid back with wide margins for a long time.

With ``Q`` the finite-sample conformal quantile (the ``ceil((n+1)(1-a))``-th
smallest of ``n`` scores) and exchangeable errors within a group, a new
vehicle taking that destination is inside its margin with probability at
least ``1 - alpha`` at each step.

The memory also keeps the destination-set level: the set of destinations
passed on to planning is the most likely ones whose probabilities add up to
``1 - beta_t``, with ``beta_t`` adapted the same way so that the true
destination is in the set ``1 - beta`` of the time.

``Policy`` switches parts of this off, which is how the evaluation compares
it with a fixed margin and with a single pooled conformal margin.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from hpr.env.lane_map import MOVE_TYPES

from .intent import DestinationPrior

SPEED_BANDS = (3.0, 8.0)          # m/s: slow / urban / fast


def speed_band(v: float) -> int:
    return int(sum(v >= b for b in SPEED_BANDS))


@dataclass(frozen=True)
class Policy:
    """Which parts of the margin method are used (for comparisons)."""

    name: str = "full"
    grouped: bool = True         # per destination / move type (False: one pooled group)
    personal: bool = True        # divide errors by the vehicle's personal scale
    adaptive: bool = True        # adapt the level online
    fixed: tuple | None = None   # (a, b): margin = a + b * t, no learning at all


FULL = Policy()
POLICIES = {
    "fixed": Policy("fixed", fixed=(1.0, 0.5)),
    "pooled": Policy("pooled", grouped=False, personal=False, adaptive=False),
    "by_destination": Policy("by_destination", personal=False, adaptive=False),
    "personal": Policy("personal", adaptive=False),
    "full": FULL,
}


class ScoreBuffer:
    """Most recent ``capacity`` error rows (one per checked prediction, ``K`` steps each)."""

    def __init__(self, steps: int, capacity: int):
        self.raw = np.full((capacity, steps), np.nan, dtype=np.float32)
        self.norm = np.full((capacity, steps), np.nan, dtype=np.float32)
        self.capacity, self.steps = capacity, steps
        self.n = 0            # rows stored (<= capacity)
        self.head = 0
        self.version = 0
        self._cache: dict = {}

    def add(self, raw: np.ndarray, scale: float) -> None:
        self.raw[self.head] = raw
        self.norm[self.head] = raw / scale
        self.head = (self.head + 1) % self.capacity
        self.n = min(self.capacity, self.n + 1)
        self.version += 1

    def count(self, k: int | None = None) -> int:
        if k is None:
            return self.n
        col = self.raw[: self.n, k]
        return int(np.count_nonzero(~np.isnan(col)))

    def quantile(self, level: float, normalised: bool, min_samples: int) -> np.ndarray | None:
        """Conformal quantile per step (``nan`` where there are too few errors for the level).

        Recomputed only after about 2 % new rows, since a few new errors barely move it.
        """
        key = (round(level, 4), normalised)
        hit = self._cache.get(key)
        if hit is not None and self.version - hit[0] <= max(0, self.n // 50):
            return hit[1]
        data = (self.norm if normalised else self.raw)[: self.n]
        out = np.full(self.steps, np.nan)
        for k in range(self.steps):
            col = data[:, k]
            col = col[~np.isnan(col)]
            n = len(col)
            if n < min_samples:
                continue
            rank = math.ceil((n + 1) * level)
            if rank > n:
                continue     # too few errors for this level: a broader group is used
            out[k] = float(np.partition(col, rank - 1)[rank - 1])
        if np.all(np.isnan(out)):
            self._cache[key] = (self.version, None)
            return None
        # a later step is never more certain than an earlier one
        missing = np.isnan(out)
        out = np.fmax.accumulate(np.where(missing, -np.inf, out))
        out[missing] = np.nan
        self._cache[key] = (self.version, out)
        return out


@dataclass
class MemoryConfig:
    steps: int = 20                # horizon steps (4 s at 0.2 s)
    dt: float = 0.2
    alpha: float = 0.05            # target miss rate of each margin
    beta: float = 0.05             # target miss rate of the destination set
    capacity: int = 4000           # errors kept per group (oldest dropped)
    min_samples: int = 60          # a group needs this many errors before it is used
    gamma: float = 0.002           # adaptation rate of the levels
    alpha_range: tuple = (0.025, 0.10)     # the level moves within [alpha / 2, 2 alpha]
    beta_range: tuple = (0.01, 0.15)
    floor: float = 0.3             # smallest margin (m): sensor noise
    cold_start: tuple = (1.5, 0.8)     # margin a + b*t (m) before any group has data
    scale_range: tuple = (0.7, 3.0)


class TrafficMemory:
    """What the ego has learned from passing traffic: prediction errors by
    destination, destination frequencies per lane, and the adaptive levels.

    One instance can be shared by many predictors and kept across drives
    (``save`` / ``load``), like a fleet memory.
    """

    def __init__(self, config: MemoryConfig | None = None):
        self.config = c = config or MemoryConfig()
        self.groups: dict[tuple, ScoreBuffer] = {}
        self.alpha_t: dict[str, float] = {m: c.alpha for m in MOVE_TYPES}
        self.alpha_t["unexplained"] = c.alpha
        self.beta_t = c.beta
        self.prior = DestinationPrior()
        self.short_errors: dict[int, list[float]] = {0: [], 1: [], 2: []}
        self._short_ref: dict[int, tuple[int, float]] = {}
        self.checked = 0
        self.map_name: str | None = None

    def start_map(self, name: str) -> None:
        """Going to drive on the map ``name``. Lanes and destinations belong to one map, so on a
        new one what was learned about them is dropped; what was learned per type of move stays."""
        if self.map_name is not None and name != self.map_name:
            self.groups = {k: b for k, b in self.groups.items() if k[0] != "dest"}
            self.prior.dest_counts.clear()
            self.prior.lane_counts.clear()
        self.map_name = name

    # --------------------------------------------------------- grouping
    @staticmethod
    def keys(dest_id: str | None, move: str | None, band: int) -> list[tuple]:
        """Groups from most to least specific."""
        out = []
        if dest_id is not None:
            out.append(("dest", dest_id, band))
        if move is not None:
            out.append(("move", move, band))
            out.append(("move", move))
        out.append(("all",))
        return out

    def _buffer(self, key: tuple) -> ScoreBuffer:
        buf = self.groups.get(key)
        if buf is None:
            buf = self.groups[key] = ScoreBuffer(self.config.steps, self.config.capacity)
        return buf

    # ----------------------------------------------------------- margins
    def times(self) -> np.ndarray:
        return np.arange(self.config.steps + 1) * self.config.dt

    def level(self, move: str | None, policy: Policy = FULL) -> float:
        a = self.alpha_t.get(move or "unexplained", self.config.alpha) if policy.adaptive else self.config.alpha
        return 1.0 - a

    def margins(self, dest_id: str | None, move: str | None, v: float, scale: float = 1.0,
                policy: Policy = FULL) -> tuple[np.ndarray, str]:
        """Margin (m) at each of the ``K + 1`` horizon times, and the group it came from."""
        c = self.config
        t = self.times()
        if policy.fixed is not None:
            a, b = policy.fixed
            return a + b * t, "fixed"
        level = round(self.level(move, policy) * 400.0) / 400.0     # 0.25 % steps keep the cache useful
        keys = self.keys(dest_id, move, speed_band(v)) if policy.grouped else [("all",)]
        normalised = policy.personal
        scale = min(c.scale_range[1], max(c.scale_range[0], scale)) if normalised else 1.0
        for key in keys:
            buf = self.groups.get(key)
            if buf is None or buf.n < c.min_samples:
                continue
            q = buf.quantile(level, normalised, c.min_samples)
            if q is None:
                continue
            out = np.empty(c.steps + 1)
            out[1:] = q * scale
            # steps without enough data (end of horizon on a young group): grow linearly
            bad = np.isnan(out[1:])
            if bad.any():
                good = np.nonzero(~bad)[0]
                if good.size == 0:
                    continue
                last = good[-1]
                rate = out[1 + last] / (last + 1)
                for k in np.nonzero(bad)[0]:
                    out[1 + k] = out[1 + last] + rate * (k - last) if k > last else out[1 + good[0]]
            out[0] = c.floor * scale
            return np.maximum(out, c.floor), "/".join(str(x) for x in key)
        a, b = c.cold_start
        return a + b * t, "cold start"

    # ---------------------------------------------------------- learning
    def add(self, dest_id: str | None, move: str | None, v: float, errors: np.ndarray,
            scale: float = 1.0, pooled: bool = True) -> None:
        """Store the errors (``K`` values, NaN where not observed) of one checked prediction.
        ``pooled=False`` leaves out the everything-group (for a second mode of the same check)."""
        scale = min(self.config.scale_range[1], max(self.config.scale_range[0], scale))
        errors = np.asarray(errors, dtype=np.float32)
        for key in self.keys(dest_id, move, speed_band(v)):
            if key == ("all",) and not pooled:
                continue
            self._buffer(key).add(errors, scale)
        if pooled:
            self.checked += 1

    def feedback(self, move: str | None, missed_share: float) -> None:
        """Adaptive conformal step for the margin level of ``move``."""
        c = self.config
        key = move or "unexplained"
        a = self.alpha_t.get(key, c.alpha) + c.gamma * (c.alpha - missed_share)
        self.alpha_t[key] = min(c.alpha_range[1], max(c.alpha_range[0], a))

    def set_feedback(self, missed: bool) -> None:
        """Adaptive conformal step for the destination-set level."""
        c = self.config
        b = self.beta_t + c.gamma * (c.beta - float(missed))
        self.beta_t = min(c.beta_range[1], max(c.beta_range[0], b))

    # ------------------------------------------------- short-term errors
    def add_short_error(self, v: float, error: float) -> None:
        """Typical 1 s error by speed band, the reference for personal scales."""
        lst = self.short_errors[speed_band(v)]
        lst.append(float(error))
        if len(lst) > 3000:
            del lst[: len(lst) - 3000]

    def short_reference(self, v: float) -> float | None:
        band = speed_band(v)
        lst = self.short_errors[band]
        if len(lst) < 50:
            return None
        hit = self._short_ref.get(band)
        if hit is None or len(lst) - hit[0] > 100 or len(lst) < hit[0]:
            hit = (len(lst), float(np.median(lst)))
            self._short_ref[band] = hit
        return max(hit[1], 0.05)

    # ------------------------------------------------------------ storage
    def stats(self) -> dict:
        return {"checked": self.checked, "groups": len(self.groups),
                "alpha_t": {k: round(v, 4) for k, v in self.alpha_t.items()},
                "beta_t": round(self.beta_t, 4)}

    def save(self, path: str) -> None:
        """Keep what was learned (errors, levels, destination counts) in one ``.npz`` file."""
        arrays = {}
        meta = {"config": self.config.__dict__, "alpha_t": self.alpha_t, "beta_t": self.beta_t,
                "prior": self.prior.to_dict(), "short": self.short_errors, "checked": self.checked,
                "map": self.map_name, "groups": []}
        for i, (key, buf) in enumerate(self.groups.items()):
            meta["groups"].append({"key": list(key), "n": buf.n, "head": buf.head})
            arrays[f"raw{i}"] = buf.raw[: buf.n]
            arrays[f"norm{i}"] = buf.norm[: buf.n]
        arrays["meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        np.savez_compressed(path, **arrays)

    @staticmethod
    def load(path: str) -> "TrafficMemory":
        data = np.load(path)
        meta = json.loads(bytes(data["meta"]).decode("utf-8"))
        cfg = dict(meta["config"])
        for k in ("alpha_range", "beta_range", "cold_start", "scale_range"):
            cfg[k] = tuple(cfg[k])
        mem = TrafficMemory(MemoryConfig(**cfg))
        mem.alpha_t.update(meta["alpha_t"])
        mem.beta_t = meta["beta_t"]
        mem.prior.load_dict(meta["prior"])
        mem.short_errors = {int(k): list(v) for k, v in meta["short"].items()}
        mem.checked = meta["checked"]
        mem.map_name = meta.get("map")
        for i, g in enumerate(meta["groups"]):
            key = tuple(g["key"])
            if key[0] in ("dest", "move") and len(key) == 3:
                key = (key[0], key[1], int(key[2]))
            buf = mem._buffer(key)
            n = g["n"]
            buf.raw[:n], buf.norm[:n] = data[f"raw{i}"], data[f"norm{i}"]
            buf.n, buf.head = n, g["head"]
            buf.version += 1
        return mem


__all__ = ["SPEED_BANDS", "speed_band", "Policy", "POLICIES", "FULL", "ScoreBuffer", "MemoryConfig",
           "TrafficMemory"]
