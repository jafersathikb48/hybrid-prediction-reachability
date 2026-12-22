"""The planner: pick the best safe way forward every 0.2 s.

One planning step (``Planner.plan(state, reach)``):

1. **Where the ego is** on its route (distance along it, offset, heading).
   New paths start from where the last plan said the ego would be, so plans
   join up smoothly, unless the ego has drifted off it.
2. **Candidate paths** (``paths.py``): keep the lane, nudge left or right,
   change to a lane beside it (normal and quick), go back to the route lane
   and, only when a parked car or barrier blocks the lane, borrow the
   oncoming lane.
3. **Right of way** at junctions: vehicles waiting at a junction mouth give
   way to an ego that is already in the junction, or that reached its stop
   line first and has waited there; their sets are held where they are.
   Vehicles joining behind the ego are left out, like those behind it in its
   own lane.
4. **Clearance tables** (``table.py``): for each path, the gap between the
   ego's body at every station and the reachable sets of every interval. For
   paths that stay in the ego's lane, two responsibility rules apply (as in
   responsibility-sensitive safety): vehicles beside or behind the ego in the
   next lanes are left out, since moving over into the ego from there is
   theirs to avoid and braking would not help; and traffic in the other lanes
   is taken to keep to its own lane, so the room its sets leave for drifting
   over the line stops at the ego's lane line. Their lane changes and turns
   into the ego's lane, and static objects, count in full, and paths that
   leave the lane see every set as it is.
5. **Candidate speed profiles** (``speed.py``) on every path: a share of
   the speed limit at three comfort levels, keeping the current speed,
   crawling, stopping, stopping just
   before the first place the path is blocked, and stopping at the stop line
   of a junction. Each profile is read off its path's table, and so are its
   **fail-safe branches** (the same motion for one planning period, then
   braking to a stop, comfortably or hard).
6. **Safe candidates**, in tiers. First choice: profiles that stay clear of
   every set for the whole horizon, and profiles whose comfortable branch
   stays clear while the profile itself only runs into moving traffic (whose
   sets may yet clear). Next: profiles that would drive at something that
   stays where it is (a parked car, a stopped vehicle ahead, a vehicle held
   at a junction, or the junction itself once the ego has decided to wait at
   its stop line) and rely on the comfortable stop. Then: profiles whose
   hard branch stays clear. No profile may come to rest with the ego's body
   in a junction or on the oncoming lane; only once the body is in a
   junction may a fail-safe branch stop there (a queue may block the way
   out, and there is nowhere else to stop).
7. **Cost.** Among the candidates of the first non-empty tier the cheapest
   wins: shortfall from the speed limit, acceleration, jerk and sideways
   acceleration, staying off the route lane or off the lane line, starting
   or switching a lane change, small gaps to the sets, following closer than
   a time gap to the vehicle ahead, stopping past a stop line, how soon a
   fail-safe profile would itself run into a set, and changes from the last
   plan.
8. **Fallback.** When no candidate is safe, emergency braking, braking,
   keeping speed and speeding up are tried on every path, and the one that
   runs into a set latest (then: with the largest gap, at the lowest speed)
   is taken. The plan is marked ``fallback`` so evaluation can count these
   moments.

Planning never reads simulator internals: only the world state, the route
and the reachability result of the step.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from hpr.env.geometry import Path, wrap_angle
from hpr.env.interface import WorldState
from hpr.env.lane_map import LaneMap
from hpr.env.vehicle import VehicleParams
from hpr.reachability.geometry import capsule_bounds
from hpr.reachability.reachability import FREE, STATIC, STOPPED

from .paths import (KEEP, NUDGE_LEFT, NUDGE_RIGHT, ONCOMING, CandidatePath, PathConfig, PathGenerator, current_lane,
                    lane_offsets)
from .reference import Frenet, RouteReference
from .speed import Profile, Profiles, SpeedConfig, emergency_family, failsafe, integrate, profile_family
from .table import BLOCKED, ClearanceTable, LaneKeeping, reach_band

CLEAR = "clear"                  # the profile stays clear of every set for the whole horizon
FAIL_SAFE = "fail-safe"          # it can still be followed by a comfortable stop that stays clear
HARD_BRAKE = "fail-safe (hard)"  # only a hard stop (``failsafe_decel``) stays clear
FALLBACK = "fallback"            # nothing was safe: least bad option
STATUSES = (CLEAR, FAIL_SAFE, HARD_BRAKE, FALLBACK)


@dataclass
class CostWeights:
    speed: float = 1.5             # shortfall from the speed limit (share of the limit, linear + squared)
    accel: float = 0.08            # (a / 2 m/s^2)^2
    jerk: float = 0.01             # (j / 2 m/s^3)^2
    lateral: float = 0.25          # (sideways acceleration / 2.5 m/s^2)^2
    offset: float = 0.15           # (target offset from the route lane / 3.5 m)^2, every step it is held
    change: float = 0.2            # starting a lane change away from the route lane
    switch: float = 0.1            # aiming for another lane than the last plan did
    nudge: float = 0.08            # shifting within the lane
    oncoming: float = 0.8          # using the oncoming lane
    lane_end: float = 2.0          # staying in a lane off the route as it runs out (grows to this at its end)
    deviation: float = 0.3         # (offset from the lane line / 1 m)^2 over the next 20 m of a path that
                                   # stays in its lane: comes back to the line soon rather than late
    headway: float = 1.0           # following closer than the time gap to the vehicle ahead in the path
                                   # (share short of the wanted gap, linear + squared)
    rest_zone: float = 1.0         # profile that comes to rest past a junction's stop line (grows over the
                                   # clearance kept before the junction), or ends the horizon there too slowly
    clearance: float = 0.6         # gaps below ``comfort_clearance``
    conflict: float = 4.0          # fail-safe candidate whose own profile meets a set before ``conflict_time``
    conflict_time: float = 2.5     # s: meeting a set later than this is normal following
    conflict_late: float = 0.3     # small cost for meeting a set at all (decays with time)
    consistency: float = 0.15      # change of speed against the last plan ((dv / 2 m/s)^2)


@dataclass
class PlannerConfig:
    paths: PathConfig = field(default_factory=PathConfig)
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    weights: CostWeights = field(default_factory=CostWeights)
    horizon: float = 4.0
    dt: float = 0.2                    # planning period and interval length (s)
    buffer: float = 0.15               # m: below this clearance a candidate is in conflict
    comfort_clearance: float = 1.0     # m
    oncoming: bool = True              # may borrow the oncoming lane around a parked car or barrier
    block_range: float = 40.0          # m ahead in which a static object is checked for blocking the lane
    stop_margin: float = 1.0           # m left before a blocked place when stopping
    max_paths: int = 10
    restart_offset: float = 0.5        # m off the last plan's path before new paths start from the measured pose
    restart_heading: float = 0.2       # rad, likewise
    # right of way at junctions (see ``Planner._give_way``)
    right_of_way: bool = True
    hold_speed: float = 1.0            # m/s: below this (and not speeding up) a vehicle at a junction mouth is waiting
    hold_accel: float = 1.0            # m/s^2
    mouth: float = 8.0                 # m between a waiting vehicle's front and its junction
    queue_gap: float = 8.0             # m: a waiting vehicle this close behind a held one is held too
    junction_patience: float = 2.0     # s the ego waits at its stop line before taking its turn
    hold_steps: int = 1                # a held vehicle may still creep as far as in this many intervals
    # vehicles level with or behind the ego in the next lanes give way to it (see ``Planner._alongside``)
    alongside: bool = True
    alongside_reach: float = 8.0       # m sideways (two lanes over)
    alongside_behind: float = 40.0     # m behind the ego
    alongside_heading: float = math.radians(45.0)
    alongside_overlap: float = 0.5     # m lengthways the vehicle must overlap the ego to count as beside
    # traffic in the other lanes keeps to its lane (see ``table.LaneKeeping``)
    lane_keeping: bool = True
    lane_spill: float = 0.1            # m past its lane line a vehicle alongside may still reach
    # following distance (a cost: the sets keep it safe, this keeps it comfortable)
    time_gap: float = 1.5              # s
    standstill_gap: float = 2.0        # m


@dataclass
class Plan:
    """The chosen trajectory and why."""

    time: float
    status: str                        # CLEAR, FAIL_SAFE or FALLBACK
    path: CandidatePath
    profile: Profile
    t: np.ndarray                      # (F + 1,) s from ``time``
    sigma: np.ndarray                  # (F + 1,) distance along ``path``
    v: np.ndarray
    a: np.ndarray
    branch_sigma: np.ndarray           # fail-safe branch of the profile
    branch_v: np.ndarray
    clearance: np.ndarray              # (K,) clearance of the profile in each interval
    branch_clearance: np.ndarray       # (K,) of its fail-safe branch
    nearest: list                      # (K,) obstacle closest in each interval
    cost: float
    reason: str = ""
    counts: dict = field(default_factory=dict)       # candidates tried, safe, clear
    candidates: list = field(default_factory=list)   # (path index, xy, status, kind) per path, for drawing
    paths: list = field(default_factory=list)
    compute_time: float = 0.0
    timing: dict = field(default_factory=dict)
    gives_way: list = field(default_factory=list)    # vehicles taken to wait for the ego (right of way)

    def sample(self, t: float) -> tuple[float, float, float]:
        """Distance along the path, speed and acceleration ``t`` seconds after planning."""
        t = min(max(t, 0.0), float(self.t[-1]))
        return (float(np.interp(t, self.t, self.sigma)), float(np.interp(t, self.t, self.v)),
                float(np.interp(t, self.t, self.a)))

    def poses(self, times: np.ndarray) -> np.ndarray:
        """Ego poses (n, 3) at ``times`` (s from planning)."""
        sg = np.interp(times, self.t, self.sigma)
        xy, h = self.path.at(sg)
        return np.column_stack([xy, h])

    @property
    def first_conflict(self) -> float:
        bad = np.nonzero(self.clearance < 0.0)[0]
        return float(bad[0]) * (self.t[-1] / max(len(self.clearance), 1)) if len(bad) else math.inf

    def intended_path(self) -> Path:
        """The path the ego intends to follow (what screening's time to collision runs along)."""
        return Path(self.path.xy)


class Planner:
    """Samples candidate paths and speed profiles, checks them against the reachable sets,
    and returns the cheapest safe one (or the least bad when none is safe)."""

    def __init__(self, lane_map: LaneMap, route: Path, lane_ids: list[str] | None = None,
                 config: PlannerConfig | None = None, ego_params: VehicleParams | None = None):
        self.config = cfg = config or PlannerConfig()
        self.lane_map = lane_map
        self.params = ego_params or VehicleParams()
        self.ref = RouteReference(lane_map, route, lane_ids)
        self.paths = PathGenerator(self.ref, cfg.paths, ego_width=self.params.width, ego_length=self.params.length)
        self.last: Plan | None = None
        self._s: float | None = None
        self.K = int(round(cfg.horizon / cfg.dt))
        self.times = np.arange(self.K + 1) * cfg.dt
        self.every = int(round(cfg.dt / cfg.speed.dt))
        self._slow_since: dict[str, float] = {}
        self._wait_since: float | None = None
        self._held: frozenset = frozenset()

    def reset(self) -> None:
        self.last = None
        self._s = None
        self._slow_since = {}
        self._wait_since = None
        self._held = frozenset()

    # ----------------------------------------------------------------- main
    def plan(self, state: WorldState, reach) -> Plan:
        t0 = time.perf_counter()
        cfg = self.config
        timing = {}
        e = state.ego
        fr = self.ref.locate(e.x, e.y, e.yaw, self._s)
        self._s = fr.s
        v = max(e.v, 0.0)
        d2 = self._carry_curvature(state.time, fr)
        fr = self._start_state(state.time, fr)
        allow_oncoming = cfg.oncoming and self._lane_blocked(state, fr)
        paths = self.paths.generate(fr, v, d2=d2, allow_oncoming=allow_oncoming)[:cfg.max_paths]
        timing["paths"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        p = self.params
        band = reach_band(v, self.times, p.max_accel, p.max_decel, max(p.max_speed, v))
        held = self._give_way(state, reach, paths[0]) if paths else frozenset()
        behind = self._followers(state, reach, fr)
        stacks = self._held_stacks(reach, held, behind) if (held or behind) else None
        # paths that stay in the ego's lane leave out vehicles level with or behind it in the next lanes:
        # if one of them cuts in, it is the one that has to keep its distance (braking would not help)
        beside = self._alongside(state, reach) - behind if cfg.alongside else frozenset()
        lane_now = current_lane(self.ref, fr.s, fr.d)
        stacks_keep = self._held_stacks(reach, held, behind | beside) if beside else stacks
        if cfg.lane_keeping and any(self._stays(path, lane_now) for path in paths):
            stacks_keep = self._keeping_stacks(state, reach, stacks_keep, fr.s, lane_now, band)
        tables = []
        for path in paths:
            if self._stays(path, lane_now):
                tables.append(ClearanceTable(path, reach, band, stacks=stacks_keep))
            else:
                tables.append(ClearanceTable(path, reach, band, stacks=stacks))
        timing["tables"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        a0 = float(np.clip(e.accel, -p.max_decel, p.max_accel))
        rows = []           # (path index, profile index in that path's family)
        specs_all, offsets = [], []
        for j, (path, tab) in enumerate(zip(paths, tables)):
            stops = self._stops(path, tab)
            specs = profile_family(cfg.speed, v, stops)
            for q, sp in enumerate(specs):
                rows.append((j, q))
                specs_all.append(sp)
                offsets.append(j)
        nom, fs = self._rollout(paths, specs_all, np.array(offsets), v, a0)
        timing["profiles"] = time.perf_counter() - t2

        t3 = time.perf_counter()
        clear_n, who_n, clear_f = self._evaluate(tables, nom, fs, np.array(offsets))
        buf = cfg.buffer
        off = np.array(offsets)
        cb = self._comfort
        clear_c = self._evaluate_one(tables, cb, off)
        # where the body would be in a junction (or on the oncoming lane) no profile may come to rest;
        # the clearance kept in front of a junction is a cost (a stop a little past the line is fine)
        ok_n = (clear_n >= buf).all(axis=1) & ~self._rests_badly(paths, nom, off, moving=True, strict=True)
        # once the body is in a junction, stopping in it is still a fail-safe (there is nowhere else to stop)
        ok_c = (clear_c >= buf).all(axis=1) & ~self._rests_badly(paths, cb, off, strict=True, inside_ok=True)
        ok_f = (clear_f >= buf).all(axis=1) & ~self._rests_badly(paths, fs, off, strict=True, inside_ok=True)
        # first choice: clear, or still able to stop comfortably while the profile itself only meets
        # sets that may yet clear (moving traffic); then: driving at something that stays put (a parked
        # car, a stopped or waiting vehicle) and relying on the comfortable stop; then: able to stop hard
        certain = self._certain_conflicts(state, reach, held, paths, nom, off, clear_n, who_n)
        if self._stopping_at_line():
            # the ego has decided to wait at a stop line: it moves into the junction only once that is
            # clear, not on the strength of a fail-safe stop (which by then has no room left before it)
            certain |= self._enters_no_rest(paths, nom, off)
        tier1 = ok_n | (ok_c & ~certain)
        # waiting in a junction the ego is already in comes only after the first-choice ways out of it
        waits = self._rests_badly(paths, nom, off, strict=True)
        safe = next((t for t in (tier1 & ~waits, tier1, ok_c, ok_f) if t.any()), ok_f)
        age = state.time - self.last.time if self.last is not None else None
        cost = self._costs(paths, nom, off, clear_n, fr, v, age)
        cost += cfg.weights.headway * self._following(state, paths, nom, off)
        cost += cfg.weights.rest_zone * self._past_line(paths, nom, off)
        timing["check"] = time.perf_counter() - t3

        self.debug = {"specs": specs_all, "rows": rows, "clear_n": clear_n, "who_n": who_n, "clear_c": clear_c,
                      "clear_f": clear_f, "ok_n": ok_n, "ok_c": ok_c, "ok_f": ok_f, "cost": cost, "nom": nom}
        counts = {"candidates": len(specs_all), "safe": int((ok_n | ok_c | ok_f).sum()), "clear": int(ok_n.sum()),
                  "comfortable": int((ok_n | ok_c).sum()), "paths": len(paths)}
        if safe.any():
            cand = np.nonzero(safe)[0]
            i = int(cand[np.argmin(cost[cand])])
            status = CLEAR if ok_n[i] else (FAIL_SAFE if ok_c[i] else HARD_BRAKE)
            plan = self._make_plan(state, paths, rows, specs_all, nom, fs, clear_n, clear_f, who_n, i, status,
                                   float(cost[i]), reach)
        else:
            plan = self._fallback(state, paths, tables, v, a0, reach)
        plan.counts = {**counts, **plan.counts}
        plan.candidates = self._summaries(paths, off, ok_n | ok_c | ok_f, ok_n)
        plan.paths = paths
        plan.gives_way = sorted(held)
        plan.timing = timing
        plan.compute_time = time.perf_counter() - t0
        self.last = plan
        return plan

    # -------------------------------------------------------- right of way
    def _give_way(self, state: WorldState, reach, path: CandidatePath) -> frozenset:
        """Vehicles taken to wait for the ego at a junction.

        Worst-case sets let a car waiting at a junction mouth pull out at any
        moment, so with traffic waiting on every arm nobody could ever go: the
        ego would wait for them while they wait for it. Drivers settle this by
        right of way, and so does the planner: a vehicle that is waiting (slow
        and not speeding up) within ``mouth`` metres of the junction gives way

        * to an ego already inside the junction (it must clear it), and
        * to an ego that reached its stop line first and has waited there for
          ``junction_patience`` seconds (first come, first served).

        Such a vehicle's set is held where it is (plus a short creep) instead of
        sweeping across the junction. The moment it moves off, it is no longer
        waiting and its full set counts again; vehicles already moving in the
        junction always count in full.
        """
        cfg = self.config
        now = state.time
        e = state.ego
        waiting = {o.id: self._slow_since.get(o.id, now) for o in state.obstacles
                   if o.kind != "static" and o.v < cfg.hold_speed}
        self._slow_since = waiting
        if not cfg.right_of_way or not path.no_rest.any():
            self._wait_since = None
            self._held = frozenset()
            return self._held
        inside = bool(path.no_rest[0])
        to_zone = float(path.sigma[int(np.argmax(path.no_rest))]) if not inside else 0.0
        if not inside and e.v < 0.3 and to_zone < 4.0:
            self._wait_since = now if self._wait_since is None else self._wait_since
        elif not inside:
            self._wait_since = None
        turn = self._wait_since is not None and now - self._wait_since >= cfg.junction_patience
        if not inside and not turn:
            self._held = frozenset()
            return self._held
        # the junction the ego is in or at: its stations on the path
        zone = path.xy[path.no_rest]
        before = self._held
        queues: dict[str, list] = {}
        for occ in reach.occupancies:
            o = next((x for x in state.obstacles if x.id == occ.id), None)
            if o is None or o.kind == "static" or occ.rear:
                continue
            # waiting: slow and not pulling away (a little more leeway once known to be waiting)
            v_cap, a_cap = (cfg.hold_speed, cfg.hold_accel) if o.id not in before else \
                (1.5 * cfg.hold_speed, 2.0 * cfg.hold_accel)
            if o.v >= v_cap or o.accel > a_cap:
                continue
            if not inside and waiting.get(o.id, now) < self._wait_since - 0.5:
                continue                   # it was waiting before the ego arrived: its turn first
            if np.min(np.hypot(zone[:, 0] - o.x, zone[:, 1] - o.y)) > 40.0:
                continue                   # not at this junction
            hit = self.lane_map.nearest_lane(o.x, o.y, o.yaw)
            if hit is None:
                continue
            lane, s, _ = hit
            if lane.in_junction:
                continue
            if not any(self.lane_map.lanes[n].in_junction for n in lane.successors if n in self.lane_map.lanes):
                continue
            queues.setdefault(lane.id, []).append((lane.length - s - o.length / 2.0, o.length, o.id))
        held = set()
        for queue in queues.values():
            # the first waiting vehicle at the mouth, and the queue right behind it
            reach_to = cfg.mouth
            for gap, length, oid in sorted(queue):
                if gap > reach_to:
                    break
                held.add(oid)
                reach_to = gap + length + cfg.queue_gap
        self._held = frozenset(held)
        return self._held

    def _followers(self, state: WorldState, reach, fr) -> frozenset:
        """Vehicles about to join the ego's lane from behind (out of a junction or a slip lane).

        Reachability already leaves out vehicles behind the ego *in* its lane:
        they keep their distance (responsibility-sensitive safety). A car
        turning in behind the ego is not in its lane yet, so its set still
        runs up the lane after the ego and would stop the ego from driving
        away. Here such a car counts as a follower too: it is behind the ego,
        heading roughly the same way, on a lane that leads into the ego's lane.
        """
        lm = self.lane_map
        e = state.ego
        lane_id = self.ref.lane_at(fr.s)
        if lane_id is None or lane_id not in lm.lanes:
            return frozenset()
        feeders = {lid for lid, lane in lm.lanes.items() if lane_id in lane.successors}
        cy, sy = math.cos(e.yaw), math.sin(e.yaw)
        out = set()
        for occ in reach.occupancies:
            if occ.rear:
                continue
            o = next((x for x in state.obstacles if x.id == occ.id), None)
            if o is None or o.kind == "static":
                continue
            along = (o.x - e.x) * cy + (o.y - e.y) * sy
            if along > -(e.length + o.length) / 2.0 or along < -60.0:
                continue
            if math.cos(o.yaw - e.yaw) < math.cos(math.radians(100.0)):
                continue                   # coming the other way
            for lid in feeders:
                lane = lm.lanes[lid]
                s_o, d_o = lane.centerline.project(o.x, o.y)
                if -1.0 < s_o < lane.length + 1.0 and abs(d_o) < lane.width / 2.0 + 0.5 and \
                        abs(wrap_angle(lane.centerline.heading_at(s_o) - o.yaw)) < math.radians(40.0):
                    out.add(o.id)
                    break
        return frozenset(out)

    def _alongside(self, state: WorldState, reach) -> frozenset:
        """Vehicles in the next lanes, heading the same way, beside the ego or behind it.

        Their worst-case and lane-keeping sets cover the edge of the ego's lane
        next to them (in a narrow lane a bus beside the ego always does), so a
        queue in the next lane would hold the ego where it is although nothing
        ahead of it is in the way, and braking could not keep clear of them
        anyway. A vehicle that moves over into the ego's lane from beside or
        behind has to give way (as in responsibility-sensitive safety), so for
        paths that stay in the ego's lane these sets are left out, just as
        reachability leaves out vehicles behind the ego in its own lane. A
        vehicle counts as beside once it overlaps the ego lengthways by
        ``alongside_overlap``; one wholly ahead still counts, and lane changes
        see them all.
        """
        cfg = self.config
        e = state.ego
        cy, sy = math.cos(e.yaw), math.sin(e.yaw)
        by_id = {o.id: o for o in state.obstacles}
        out = set()
        for occ in reach.occupancies:
            if occ.rear:
                continue
            o = by_id.get(occ.id)
            if o is None or o.kind == "static":
                continue
            dx, dy = o.x - e.x, o.y - e.y
            along = dx * cy + dy * sy
            side = -dx * sy + dy * cy
            if along - o.length / 2.0 > e.length / 2.0 - cfg.alongside_overlap or along < -cfg.alongside_behind:
                continue                   # wholly ahead of the ego (braking keeps clear of it), or far behind
            if not (e.width + o.width) / 2.0 + 0.2 < abs(side) < cfg.alongside_reach:
                continue                   # not in a next lane (or overlapping the ego, which never helps)
            if abs(wrap_angle(o.yaw - e.yaw)) > cfg.alongside_heading:
                continue                   # crossing or coming the other way
            out.add(o.id)
        return frozenset(out)

    def _owner_info(self, state: WorldState, reach, s_ego: float, lane: int) -> tuple:
        """Per occupancy: how far its body reaches over the ego lane's line now, its heading,
        whether it is a road user (not a static object), and whether its set is the worst case off
        the lane map (a vehicle that follows no lane)."""
        ref = self.ref
        by_id = {o.id: o for o in state.obstacles}
        n = len(reach.occupancies)
        over, yaw, movable = np.full(n, np.inf), np.zeros(n), np.zeros(n, dtype=bool)
        off_map = np.array([occ.kind == FREE for occ in reach.occupancies], dtype=bool)
        found = [(i, by_id[occ.id]) for i, occ in enumerate(reach.occupancies) if occ.id in by_id]
        if found:
            xs = np.array([o.x for _, o in found])
            ys = np.array([o.y for _, o in found])
            s_o, d_o = ref.path.project_window_many(xs, ys, s_ego - 80.0, s_ego + 200.0)
            idx = np.asarray(ref.index(s_o), dtype=int)
            centre = lane_offsets(ref, idx, lane)
            for j, (i, o) in enumerate(found):
                yaw[i], movable[i] = o.yaw, o.kind != "static"
                gap = abs(d_o[j] - centre[j]) - ref.width[idx[j]] / 2.0 - o.width / 2.0
                if np.isfinite(gap):
                    over[i] = max(0.0, -gap)
        return over, yaw, movable, off_map

    def _keeping_stacks(self, state: WorldState, reach, stacks, s_ego: float, lane: int, band: np.ndarray) -> list:
        """Per interval, the sets a path keeping to lane ``lane`` is checked against: other lanes'
        sets trimmed at that lane's lines (``table.LaneKeeping``)."""
        keeping = LaneKeeping(self.ref, lane, *self._owner_info(state, reach, s_ego, lane),
                              allowance=self.config.lane_spill)
        out = []
        for k in range(reach.steps):
            caps, owners, bounds = stacks[k] if stacks is not None else reach.stacked(k)
            if len(caps):
                r = keeping.trim(caps, owners, s_ego + band[k, 0] - 25.0, s_ego + band[k, 1] + 25.0)
                if (r < caps[:, 4]).any():
                    caps = caps.copy()
                    caps[:, 4] = r
            out.append((caps, owners, bounds))        # bounds of the untrimmed sets: a superset
        return out

    @staticmethod
    def _stays(path: CandidatePath, lane_now: int) -> bool:
        """Does the path stay in the lane the ego is in (keeping or nudging over within it)?"""
        return path.kind in (KEEP, NUDGE_LEFT, NUDGE_RIGHT) and path.lane == lane_now

    def _held_stacks(self, reach, held: frozenset, behind: frozenset = frozenset()) -> list:
        """Per interval: every set, with the sets of vehicles that give way held where they are
        and those of vehicles joining behind the ego left out."""
        cfg = self.config
        idx = [i for i, occ in enumerate(reach.occupancies) if occ.id in held and occ.id not in behind]
        out = []
        for k in range(reach.steps):
            caps, owners, _ = reach.stacked(k, ignore=held | behind)
            parts, own = [caps], [owners]
            for i in idx:
                c = reach.occupancies[i].sets[min(k, cfg.hold_steps)]
                if len(c):
                    parts.append(c)
                    own.append(np.full(len(c), i))
            caps = np.vstack(parts) if len(parts) > 1 else caps
            owners = np.concatenate(own) if len(own) > 1 else owners
            out.append((caps, owners, capsule_bounds(caps)))
        return out

    # ---------------------------------------------------------- candidates
    def _start_state(self, now: float, fr):
        """Where the new paths start sideways: on the last plan's path while the ego tracks it well.

        Starting each new path from the measured offset and heading would feed
        every bit of steering lag into the next plan, and in a long bend the
        ego would drift outwards plan after plan. As in Werling et al. (2010),
        the new paths continue the last one (offset and slope at the ego's
        station); the controller corrects the small tracking error, and a large
        one (a skid, a swerve) restarts from the measured state.
        """
        last = self.last
        cfg = self.config
        if last is None or now - last.time > 0.5 or len(last.path.s) < 3:
            return fr
        path = last.path
        if not path.s[0] <= fr.s <= path.s[-1]:
            return fr
        d = float(np.interp(fr.s, path.s, path.d))
        slope = float(np.interp(fr.s, path.s, np.gradient(path.d, path.s)))
        he = math.atan(slope)
        if abs(d - fr.d) > cfg.restart_offset or abs(he - fr.heading_error) > cfg.restart_heading:
            return fr
        return Frenet(fr.s, d, he)

    def _carry_curvature(self, now: float, fr) -> float:
        """Second derivative of the offset in the last plan at the ego's place (smooth replans)."""
        last = self.last
        if last is None or now - last.time > 0.5:
            return 0.0
        path = last.path
        if len(path.s) < 3:
            return 0.0
        j = int(np.clip(np.searchsorted(path.s, fr.s), 1, len(path.s) - 2))
        ds = path.s[j + 1] - path.s[j]
        d2 = (path.d[j + 1] - 2.0 * path.d[j] + path.d[j - 1]) / max(ds * ds, 1e-6)
        return float(np.clip(d2, -0.2, 0.2))

    def _lane_blocked(self, state: WorldState, fr) -> bool:
        """Is a parked car or barrier in the ego's lane just ahead (or beside it)?"""
        ref = self.ref
        e = state.ego
        lane = current_lane(ref, fr.s, fr.d)
        i = int(ref.index(fr.s))
        centre = 0.0 if lane == 0 else (ref.left_offsets[i][lane - 1] if lane > 0 else ref.right_offsets[i][-lane - 1])
        half = ref.width[i] / 2.0
        for o in state.obstacles:
            if o.kind != "static":
                continue
            if abs(o.x - e.x) > self.config.block_range + 10.0 or abs(o.y - e.y) > self.config.block_range + 10.0:
                continue
            fo = ref.locate(o.x, o.y, o.yaw, fr.s)
            ahead = fo.s - fr.s
            if ahead < -(e.length + o.length) / 2.0 or ahead > self.config.block_range:
                continue
            if abs(fo.d - centre) < half + o.width / 2.0 - 0.3:
                return True
        return False

    def _stops(self, path: CandidatePath, tab: ClearanceTable) -> list[float]:
        """Distances to stop at on this path: before the first place any set or the road blocks it."""
        cfg = self.config
        free = (tab.clear >= cfg.buffer).all(axis=0)
        out = []
        if not free.all():
            first = int(np.argmin(free))
            if first > 0:
                s_stop = float(path.sigma[first - 1]) - cfg.stop_margin
                if s_stop > 0.3:
                    out.append(s_stop)
        fb = path.first_blocked
        if math.isfinite(fb) and (not out or fb - cfg.stop_margin < out[0] - 0.5):
            if fb - cfg.stop_margin > 0.3:
                out.append(fb - cfg.stop_margin)
        # the stop line: just before the first place the ego may not stop in (a junction)
        line = path.rest_line - 0.15
        if math.isfinite(line) and line > 0.3 and all(abs(line - o) > 0.5 for o in out):
            out.append(line)
        # where the path's speed limit comes down to zero: the end of the route, or of a lane beside it
        end = path.end_stop
        if math.isfinite(end) and end > 0.3 and all(abs(end - o) > 0.5 for o in out):
            out.append(end)
        return out

    def _rollout(self, paths, specs, offsets, v, a0) -> tuple[Profiles, Profiles]:
        """All profiles of all paths in one vectorised roll-out (paths are laid end to end)."""
        cfg = self.config.speed
        gap = 1.0e4
        sig = np.concatenate([p.sigma + j * gap for j, p in enumerate(paths)])
        vmax = np.concatenate([p.v_max for p in paths])
        vlane = np.concatenate([p.v_lane for p in paths])
        base = offsets * gap
        # stop_at is relative to each path's start
        shifted = [replace(s, stop_at=s.stop_at + o * gap) if math.isfinite(s.stop_at) else s
                   for s, o in zip(specs, offsets)]
        ends = np.array([paths[o].sigma[-1] + o * gap for o in offsets])
        nom = integrate(v, a0, sig, vmax, shifted, cfg.horizon, cfg.dt, sigma0=base, path_vlane=vlane)
        nom.sigma = np.minimum(nom.sigma, ends[:, None]) - base[:, None]
        nom.specs = list(specs)
        fs = failsafe(nom, cfg.commit, cfg.failsafe_decel, cfg.failsafe_jerk)
        self._comfort = failsafe(nom, cfg.commit, cfg.comfort_decel, cfg.comfort_jerk)
        return nom, fs

    @staticmethod
    def _rests_badly(paths, pr: Profiles, offsets, moving: bool = False, exit_time: float = 4.0,
                     strict: bool = False, inside_ok: bool = False) -> np.ndarray:
        """(P,) True for profiles that come to rest where the ego must not stop (inside a junction).
        With ``moving``, also those that end the horizon inside such a place too slowly to leave it
        within ``exit_time`` (they would have to stop there next). ``strict`` only counts places where
        the body is really in the way, without the clearance kept in front of a junction (for fail-safe
        stops: a stop a little past the line is acceptable, one in the junction is not). With
        ``inside_ok``, a stop in the stretch the body is already in is allowed (for fail-safe branches:
        once in a junction, the ego can only stop where it is if the way out is not clear)."""
        out = np.zeros(len(pr.specs), dtype=bool)
        v_end = pr.v[:, -1]
        for j, path in enumerate(paths):
            zone = path.no_rest_strict if strict else path.no_rest
            if not zone.any():
                continue
            rows = np.nonzero(offsets == j)[0]
            if not len(rows):
                continue
            i = path.station(pr.sigma[rows, -1])
            inside = path.rests_in(pr.sigma[rows, -1], strict)
            stopped = v_end[rows] <= 0.05
            bad = inside & stopped
            if inside_ok and zone[0]:
                out_k = int(np.argmax(~zone)) if not zone.all() else len(zone)
                end = float(path.sigma[out_k]) if out_k < len(zone) else math.inf
                bad &= pr.sigma[rows, -1] >= end
            if moving:
                left = path.exit_distance(strict)[i]
                bad |= inside & ~stopped & (left > v_end[rows] * exit_time + 1.0)
            out[rows] = bad
        return out

    def _following(self, state: WorldState, paths, nom: Profiles, offsets) -> np.ndarray:
        """(P,) how far each profile falls short of the wanted gap (``standstill_gap`` + ``time_gap`` x speed)
        to the nearest vehicle ahead in its path, averaged over the horizon (share, linear + squared).
        The vehicle ahead keeps its speed, or keeps braking to a stop if it is braking hard."""
        cfg = self.config
        out = np.zeros(len(nom.specs))
        moving = [o for o in state.obstacles if o.kind != "static"]
        if not moving:
            return out
        ox = np.array([[o.x, o.y] for o in moving])
        half = np.array([o.width for o in moving]) / 2.0 + self.params.width / 2.0 + 0.3
        t = nom.t - nom.t[0]
        for j, path in enumerate(paths):
            rows = np.nonzero(offsets == j)[0]
            if not len(rows):
                continue
            dist = np.linalg.norm(path.xy[None, :, :] - ox[:, None, :], axis=2)     # (M, n)
            i = np.argmin(dist, axis=1)
            lat = dist[np.arange(len(moving)), i]
            ahead = []
            for m, o in enumerate(moving):
                if lat[m] > half[m] or i[m] == 0 or i[m] == len(path.sigma) - 1:
                    continue
                dyaw = wrap_angle(o.yaw - float(path.yaw[i[m]]))
                if abs(dyaw) > math.radians(60.0):
                    continue
                gap = float(path.sigma[i[m]]) - 0.5 * (o.length + self.params.length)
                if gap > -0.5:
                    ahead.append((gap, max(o.v * math.cos(dyaw), 0.0), o.accel))
            if not ahead:
                continue
            gap0, vl, al = min(ahead)
            if al < -2.0 and vl > 0.0:          # braking hard: until it stops
                ts = vl / -al
                tc = np.minimum(t, ts)
                s_lead = gap0 + vl * tc + 0.5 * al * tc * tc
            else:
                s_lead = gap0 + vl * t
            want = cfg.standstill_gap + cfg.time_gap * nom.v[rows]
            short = np.clip((want - (s_lead[None, :] - nom.sigma[rows])) / want, 0.0, 1.0)
            out[rows] = (short + short * short).mean(axis=1)
        return out

    def _past_line(self, paths, nom: Profiles, offsets) -> np.ndarray:
        """(P,) 0..1: how far past a junction's stop line (into the clearance before it) a profile comes
        to rest, as a share of the clearance; 1 for profiles that end the horizon there too slowly."""
        clearance = max(self.config.paths.rest_clearance, 0.1)
        out = np.zeros(len(nom.specs))
        soft = self._rests_badly(paths, nom, offsets, moving=True)
        for j, path in enumerate(paths):
            rows = np.nonzero((offsets == j) & soft)[0]
            if len(rows):
                over = (nom.sigma[rows, -1] - path.rest_line) / clearance
                out[rows] = np.where(nom.v[rows, -1] <= 0.05, 0.3 + 0.7 * np.clip(over, 0.0, 1.0), 1.0)
        return out

    def _stopping_at_line(self, within: float = 25.0) -> bool:
        """The last plan came to rest short of a place the ego may not stand in (a junction ahead)."""
        last = self.last
        if last is None or last.status == FALLBACK or last.v[-1] > 0.05 or not last.path.no_rest.any():
            return False
        zone = last.path.rest_line
        return 0.0 < zone < math.inf and last.sigma[-1] < zone and zone - last.sigma[0] < within

    @staticmethod
    def _enters_no_rest(paths, nom: Profiles, offsets) -> np.ndarray:
        """(P,) profiles that reach a junction (or other no-rest place) ahead within the horizon."""
        out = np.zeros(len(nom.specs), dtype=bool)
        for j, path in enumerate(paths):
            if not path.no_rest.any() or path.no_rest[0]:
                continue
            rows = np.nonzero(offsets == j)[0]
            out[rows] = nom.sigma[rows, -1] >= path.rest_line
        return out

    def _certain_conflicts(self, state: WorldState, reach, held: frozenset, paths, nom: Profiles, offsets,
                           clear_n: np.ndarray, who_n: np.ndarray) -> np.ndarray:
        """(P,) candidates whose own profile first meets something that stays where it is: a parked car
        or barrier, a vehicle held at a junction mouth, or a stopped vehicle facing the ego's way (the
        queue ahead; a stopped vehicle across the path may only *pull out*, which is uncertain)."""
        occ = reach.occupancies
        yaw = {o.id: o.yaw for o in state.obstacles}
        bad = clear_n < self.config.buffer
        P = len(clear_n)
        first = np.argmax(bad, axis=1)
        owner = who_n[np.arange(P), first]
        out = np.zeros(P, dtype=bool)
        sn, _ = nom.at_steps(self.every)
        for i in np.nonzero(bad.any(axis=1) & (owner >= 0))[0]:
            o = occ[owner[i]]
            if o.kind == STATIC or o.id in held:
                out[i] = True
            elif o.kind == STOPPED and o.id in yaw:
                path = paths[offsets[i]]
                heading = float(np.interp(sn[i, first[i] + 1], path.sigma, np.unwrap(path.yaw)))
                out[i] = abs(wrap_angle(yaw[o.id] - heading)) < math.radians(45.0)
        return out

    def _evaluate_one(self, tables, pr: Profiles, offsets) -> np.ndarray:
        out = np.full((len(pr.specs), self.K), math.inf)
        sn, vn = pr.at_steps(self.every)
        for j, tab in enumerate(tables):
            rows = np.nonzero(offsets == j)[0]
            if len(rows):
                out[rows], _ = tab.evaluate(sn[rows], vn[rows])
        return out

    def _evaluate(self, tables, nom: Profiles, fs: Profiles, offsets):
        P = len(nom.specs)
        K = self.K
        clear_n = np.full((P, K), math.inf)
        clear_f = np.full((P, K), math.inf)
        who_n = np.full((P, K), -1, dtype=int)
        sn, vn = nom.at_steps(self.every)
        sf, vf = fs.at_steps(self.every)
        for j, tab in enumerate(tables):
            rows = np.nonzero(offsets == j)[0]
            if not len(rows):
                continue
            c, w = tab.evaluate(sn[rows], vn[rows])
            clear_n[rows], who_n[rows] = c, w
            clear_f[rows], _ = tab.evaluate(sf[rows], vf[rows])
        return clear_n, who_n, clear_f

    # ---------------------------------------------------------------- cost
    def _costs(self, paths, nom: Profiles, offsets, clear_n, fr, v, age: float | None = None) -> np.ndarray:
        cfg = self.config
        w = cfg.weights
        dt = nom.t[1] - nom.t[0]
        T = nom.t[-1] - nom.t[0]
        P = len(nom.specs)
        cost = np.zeros(P)
        v_lane = np.zeros_like(nom.v)
        kap = np.zeros_like(nom.v)
        for j, path in enumerate(paths):
            rows = offsets == j
            v_lane[rows] = np.interp(nom.sigma[rows], path.sigma, path.v_lane)
            kap[rows] = np.interp(nom.sigma[rows], path.sigma, path.kappa)
        # shortfall from the lane's own limit: bends slow every candidate alike, stopping is always costly
        v_ref = max(float(np.max(v_lane[:, 0])), 3.0)
        short = np.clip(v_lane - nom.v, 0.0, None) / v_ref
        cost += w.speed * ((short + short * short).sum(axis=1) * dt / T)
        cost += w.accel * ((nom.a / 2.0) ** 2).sum(axis=1) * dt / T
        jerk = np.diff(nom.a, axis=1) / dt
        cost += w.jerk * ((jerk / 2.0) ** 2).sum(axis=1) * dt / T
        lat = nom.v * nom.v * kap
        cost += w.lateral * ((lat / 2.5) ** 2).sum(axis=1) * dt / T
        lane_now = current_lane(self.ref, fr.s, fr.d)
        last_lane = self.last.path.lane if self.last is not None else lane_now
        last_kind = self.last.path.kind if self.last is not None else KEEP
        for j, path in enumerate(paths):
            rows = offsets == j
            c = w.offset * (path.target / 3.5) ** 2
            if abs(path.lane) > abs(lane_now) or (path.lane * lane_now < 0):
                c += w.change                  # moving away from the route lane (back towards it is free)
            if path.lane != last_lane or (path.kind == ONCOMING) != (last_kind == ONCOMING):
                c += w.switch
            if path.kind in (NUDGE_LEFT, NUDGE_RIGHT):
                c += w.nudge
            if path.kind == ONCOMING:
                c += w.oncoming
            if path.lane != 0 and math.isfinite(path.room):
                need = 40.0 + 8.0 * v
                c += w.lane_end * max(0.0, 1.0 - path.room / need) ** 2
            if path.lane == lane_now and path.kind != ONCOMING:
                # off the lane line over the next 20 m (a nudge pays for its shift here too)
                shift = {NUDGE_LEFT: cfg.paths.nudge, NUDGE_RIGHT: -cfg.paths.nudge}.get(path.kind, 0.0)
                near = path.sigma <= 20.0
                c += w.deviation * float(np.mean(((path.d[near] - path.target + shift) / 1.0) ** 2))
            cost[rows] += c
        # small gaps, and how soon a fail-safe candidate's own profile meets a set
        times = self.times[:-1]
        weight_t = 1.0 / (1.0 + times)
        cc = cfg.comfort_clearance
        gap = np.clip(clear_n, cfg.buffer, None)
        cost += w.clearance * ((np.clip(cc - gap, 0.0, None) / cc) ** 2 * weight_t).sum(axis=1) / len(times)
        bad = clear_n < cfg.buffer
        first = np.where(bad.any(axis=1), np.argmax(bad, axis=1), -1)
        t_first = np.where(first >= 0, times[np.maximum(first, 0)], math.inf)
        early = np.clip((w.conflict_time - t_first) / w.conflict_time, 0.0, None)
        cost += np.where(first >= 0, w.conflict * early * early + w.conflict_late * np.exp(-t_first / 2.0), 0.0)
        # consistency with the last plan
        if self.last is not None and age is not None:
            prev_v = np.interp(nom.t + age, self.last.t, self.last.v)
            cost += w.consistency * (((nom.v - prev_v[None, :]) / 2.0) ** 2).sum(axis=1) * dt / T
        return cost

    # ------------------------------------------------------------ fallback
    def _fallback(self, state, paths, tables, v, a0, reach) -> Plan:
        """No safe candidate: emergency options on every path; the one that meets a set latest."""
        cfg = self.config
        fam = emergency_family(cfg.speed)
        specs, offsets, rows = [], [], []
        for j in range(len(paths)):
            for q, sp in enumerate(fam):
                specs.append(sp)
                offsets.append(j)
                rows.append((j, q))
        offsets = np.array(offsets)
        nom, fs = self._rollout(paths, specs, offsets, v, a0)
        clear_n, who_n, clear_f = self._evaluate(tables, nom, fs, offsets)
        # an emergency option is judged by itself (it is already the branch)
        clear = clear_n
        bad = clear < cfg.buffer
        first = np.where(bad.any(axis=1), np.argmax(bad, axis=1), self.K)
        t_first = first * cfg.dt
        P = len(specs)
        sn, vn = nom.at_steps(self.every)
        v_hit = vn[np.arange(P), np.minimum(first, self.K)]
        min_gap = np.clip(np.where(np.isfinite(clear), clear, 10.0), BLOCKED, 10.0)
        upto = np.minimum(first + 1, self.K)
        early_gap = np.array([min_gap[i, :max(1, upto[i])].min() for i in range(P)])
        keep = np.array([paths[o].kind == KEEP for o in offsets])
        # standing in a junction is bad, but never worth driving into something for
        bad_rest = self._rests_badly(paths, nom, offsets, moving=True, strict=True) & ~bad.any(axis=1)
        score = t_first + 0.05 * np.clip(early_gap, -2.0, 2.0) - 0.03 * v_hit + 0.3 * keep - 0.5 * bad_rest
        i = int(np.argmax(score))
        plan = self._make_plan(state, paths, rows, specs, nom, fs, clear_n, clear_f, who_n, i, FALLBACK,
                               float(-score[i]), reach)
        what = f"no safe option: {specs[i].name} on '{paths[offsets[i]].kind}'"
        if first[i] < self.K:
            if clear[i, first[i]] <= BLOCKED / 2.0:
                why = next(iter(paths[offsets[i]].reasons), "blocked")
                what += f", path {why} at {t_first[i]:.1f} s"
            else:
                hit = plan.nearest[first[i]]
                what += f", first conflict at {t_first[i]:.1f} s" + (f" with {hit}" if hit else "")
        elif bad_rest[i]:
            what += ", stopping where the ego must not stand"
        plan.reason = what
        plan.counts = {"fallback_options": P}
        return plan

    # ------------------------------------------------------------- outputs
    def _make_plan(self, state, paths, rows, specs, nom, fs, clear_n, clear_f, who_n, i, status, cost,
                   reach) -> Plan:
        j, _ = rows[i]
        names = [o.id for o in reach.occupancies]
        nearest = [names[k] if k >= 0 else None for k in who_n[i]]
        plan = Plan(state.time, status, paths[j], specs[i], nom.t.copy(), nom.sigma[i].copy(), nom.v[i].copy(),
                    nom.a[i].copy(), fs.sigma[i].copy(), fs.v[i].copy(), clear_n[i].copy(), clear_f[i].copy(),
                    nearest, cost)
        if status == CLEAR:
            plan.reason = f"{specs[i].name} on '{paths[j].kind}'"
        elif status in (FAIL_SAFE, HARD_BRAKE) and not (clear_n[i] < self.config.buffer).any():
            plan.reason = (f"{specs[i].name} on '{paths[j].kind}' (waiting in the junction the ego is already "
                           f"in: the way out is not clear yet)")
        elif status in (FAIL_SAFE, HARD_BRAKE):
            bad = np.nonzero(clear_n[i] < self.config.buffer)[0]
            k = int(bad[0]) if len(bad) else 0
            who = next((nearest[b] for b in bad if nearest[b] is not None), None)
            how = "comfortable" if status == FAIL_SAFE else "hard"
            if who is None or clear_n[i, k] <= BLOCKED / 2.0:
                meet = f"reach where the path is {next(iter(paths[j].reasons), 'blocked')}"
            else:
                meet = f"meet {who}"
            plan.reason = (f"{specs[i].name} on '{paths[j].kind}' ({how} stop stays clear; the profile itself "
                           f"would {meet} at {k * self.config.dt:.1f} s)")
        return plan

    def _summaries(self, paths, offsets, safe, ok_n) -> list:
        out = []
        for j, path in enumerate(paths):
            rows = offsets == j
            st = CLEAR if ok_n[rows].any() else (FAIL_SAFE if safe[rows].any() else FALLBACK)
            out.append((j, path.xy, st, path.kind))
        return out


__all__ = ["Planner", "PlannerConfig", "CostWeights", "Plan", "CLEAR", "FAIL_SAFE", "HARD_BRAKE", "FALLBACK",
           "STATUSES"]
