"""Random, reactive background traffic for any lane map.

Unlike the scripted vehicles in ``obstacles.py``, these vehicles react to
what is around them:

* **Car following** with the Intelligent Driver Model (IDM): they keep a
  gap to the vehicle ahead on their route, the ego included.
* **Lane changes** when the next lane lets them go faster and the gap is
  safe (a simplified MOBIL rule). Aggressive drivers accept small gaps, which
  produces realistic cut-ins.
* **Junctions**: a vehicle reserves its path through a junction before it
  enters and waits while a crossing path is taken. Impatient drivers stop
  waiting after a few seconds, as happens on Indian roads.
* **Random hard braking** at a low rate per driver.
* **Mixed vehicle types** with their own size and dynamics: car,
  two-wheeler, auto-rickshaw, bus and truck.

Routes are random chains of destinations, so every vehicle has a true
destination at every moment (``true_destination``, logged in
``destination_log``). The evaluation uses it to score destination predictions; the planner never
sees it. Vehicles that leave the map are respawned at a free entry lane, so
traffic density stays steady. Everything is driven by one seed.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from .geometry import Path, blend_paths, box_corners, boxes_overlap
from .lane_map import LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT, U_TURN, LaneMap
from .obstacles import Obstacle, ObstacleState
from .vehicle import VehicleState


@dataclass(frozen=True)
class VehicleType:
    name: str
    length: float
    width: float
    max_accel: float          # m/s^2
    comfort_decel: float      # m/s^2
    speed_range: tuple[float, float]   # desired speed as a fraction of the speed limit
    min_gap: float            # standstill gap (m)
    lane_change_rate: float   # how keen the driver is to change lanes (0..1)


VEHICLE_TYPES = {
    "car": VehicleType("car", 4.4, 1.8, 2.0, 3.0, (0.85, 1.15), 2.0, 0.5),
    "two_wheeler": VehicleType("two_wheeler", 2.0, 0.8, 2.5, 4.0, (0.85, 1.2), 1.2, 0.9),
    "auto_rickshaw": VehicleType("auto_rickshaw", 2.8, 1.4, 1.5, 3.0, (0.6, 0.85), 1.5, 0.7),
    "bus": VehicleType("bus", 11.0, 2.6, 1.0, 2.5, (0.7, 0.95), 3.0, 0.2),
    "truck": VehicleType("truck", 8.5, 2.5, 0.8, 2.5, (0.6, 0.85), 3.0, 0.15),
}

# rough mix on an Indian city road
INDIAN_MIX = {"car": 0.42, "two_wheeler": 0.33, "auto_rickshaw": 0.12, "bus": 0.07, "truck": 0.06}


@dataclass
class TrafficConfig:
    """Settings for the background traffic. Distances in m, times in s."""

    n_vehicles: int | None = None       # None: set from the map size with ``density``
    density: float = 25.0               # vehicles per km of lane when n_vehicles is None
    max_vehicles: int = 60
    mix: dict | None = None             # vehicle type -> share; default INDIAN_MIX
    aggressive_share: float = 0.25      # drivers who accept small gaps and wait less
    hard_brake_rate: float = 0.5        # hard-brake events per driver per minute
    hard_brake_decel: tuple[float, float] = (4.0, 7.0)
    time_headway: tuple[float, float] = (0.8, 1.8)
    route_length: float = 400.0         # metres of route planned ahead
    lane_change_length: tuple[float, float] = (15.0, 35.0)
    decision_period: float = 1.0        # how often lane changes are considered
    junction_patience: tuple[float, float] = (4.0, 9.0)   # seconds before forcing a junction
    respawn: bool = True
    min_spawn_gap: float = 12.0
    focus_radius: float = 250.0         # with a focus (the ego route), traffic lives within this
                                        # distance of it; vehicles that drive further away are
                                        # replaced near its edge. Keeps big maps dense where it matters
    focus_falloff: float = 150.0        # the smaller, the more of the traffic is on the ego's own road
    pace: float = 1.0                   # below 1 for crowded roads, where nobody drives as fast as allowed
    crowded: bool = False               # vehicles start side by side too, and whatever leaves is replaced for sure
    respawn_clearance: float = 90.0     # new vehicles appear at least this far from the ego
    turn_taking: bool = False           # crowded junctions keep flowing: whoever has waited longest goes next,
                                        # nobody enters without room to leave, and drivers stop far enough
                                        # behind something that stands in their lane to steer round it
    smoothing: float = 0.0              # m of path either side over which corners of the map are rounded


ROUNDING = np.arange(-4, 5) / 4.0                          # places, as a share of the reach, ...
ROUNDING_WEIGHTS = (5 - np.abs(np.arange(-4, 5))) / 25.0   # ... and their weights


# ---------------------------------------------------------------- helpers
def _curve_limit(path: Path, s: float, v: float, lat_accel: float, decel: float) -> float:
    horizon = max(10.0, v * 3.0)
    ds = np.arange(0.0, horizon, 2.0)
    k = np.abs(path.curvature_many(s + ds, ds=2.0))
    bend = k > 1e-3
    if not bend.any():
        return math.inf
    return float(np.min(np.sqrt(lat_accel / k[bend] + 2.0 * decel * ds[bend])))


class _Segment:
    """Part of a vehicle's path: which lane it is on and what its true destination is."""

    __slots__ = ("s0", "s1", "lane_id", "dest_id", "in_junction")

    def __init__(self, s0, s1, lane_id, dest_id, in_junction):
        self.s0, self.s1, self.lane_id, self.dest_id, self.in_junction = s0, s1, lane_id, dest_id, in_junction


# --------------------------------------------------------------- vehicle
class TrafficVehicle(Obstacle):
    """One reactive vehicle. Created and updated by ``TrafficManager``."""

    def __init__(self, manager: "TrafficManager", vid: str, vtype: VehicleType, rng: random.Random):
        self.manager, self.id, self.type, self.rng = manager, vid, vtype, rng
        self.length, self.width = vtype.length, vtype.width
        cfg = manager.config
        self.aggressive = rng.random() < cfg.aggressive_share
        self.headway = rng.uniform(*cfg.time_headway) * (0.7 if self.aggressive else 1.0)
        self.speed_factor = manager.config.pace * rng.uniform(*vtype.speed_range) * (1.1 if self.aggressive else 1.0)
        self.patience = rng.uniform(*cfg.junction_patience) * (0.5 if self.aggressive else 1.0)
        self.active = True
        self.v = 0.0
        self.accel = 0.0
        self.s = 0.0
        self.path: Path | None = None
        self.segments: list[_Segment] = []
        self.destination_log: list[tuple[float, str | None]] = []
        self._brake_until = -1.0
        self._brake_decel = 0.0
        self._next_decision = rng.uniform(0.0, cfg.decision_period)
        self._changing_until_s = -1.0
        self._wait_since: float | None = None
        self._reserved: tuple[str, ...] | None = None
        self._reserved_end = 0.0
        self._wants: tuple[str, ...] = ()        # junction lanes it waits for
        self._asking: str | None = None          # lane it wants to join because something stands in its own
        self._asking_since = 0.0
        self._moved = 0.0                        # when it last drove at more than walking pace
        self._passing: dict[str, float] = {}     # standing drivers it steers past, and until when
        self._next_look = 0.0                    # when it looks for a gap in the crossing traffic again
        self._full = False                       # there is no room to leave the next junction
        self._letting: dict[str, float] = {}     # such drivers it waits for, and since when

    # ----------------------------------------------------------- route
    def _random_route(self, start_lane: str, length: float) -> list[tuple[list[str], str]]:
        """Random chain of destinations from ``start_lane``: [(lane ids, dest id), ...]."""
        m = self.manager.lane_map
        chain: list[tuple[list[str], str]] = []
        lane, total = start_lane, 0.0
        for _ in range(30):
            options = [d for d in m.destinations_from(lane)
                       if d.move not in (LANE_CHANGE_LEFT, LANE_CHANGE_RIGHT)
                       and not (d.move == U_TURN and self.length > 5.0)]   # buses and trucks do not U-turn
            if not options:
                break
            if self.manager.config.turn_taking:      # nobody drives in circles where there is another way
                been = {i for ids, _ in chain for i in ids} | {start_lane}
                onward = [o for o in options if been.isdisjoint(o.lane_ids[1:])]
                options = [o for o in onward if o.move != U_TURN] or onward or options
            d = self.rng.choices(options, [self.manager.route_weight(lane, o) for o in options])[0]
            chain.append((d.lane_ids, d.id))
            total += sum(m.lanes[i].length for i in d.lane_ids[1:]) if len(d.lane_ids) > 1 else m.lanes[lane].length
            if d.lane_ids[-1] == lane:   # dead end: the destination is the lane itself
                break
            lane = d.lane_ids[-1]
            if total >= length:
                break
        return chain

    def _build(self, chain: list[tuple[list[str], str]], s_offset: float = 0.0
               ) -> tuple[list[str], list[_Segment]]:
        """Lane sequence and segments for a destination chain (first lane included once)."""
        m = self.manager.lane_map
        lanes: list[str] = []
        segs: list[_Segment] = []
        s = s_offset
        for lane_ids, dest_id in chain:
            for lid in lane_ids:
                if lanes and lanes[-1] == lid:
                    continue
                lane = m.lanes[lid]
                lanes.append(lid)
                segs.append(_Segment(s, s + lane.length, lid, dest_id, lane.in_junction))
                s += lane.length
        # a lane belongs to the destination that starts on it: shift truth to the next
        # destination once the vehicle is on that destination's first lane
        for i, seg in enumerate(segs[:-1]):
            if not seg.in_junction and i > 0:
                nxt = next((x for x in segs[i:] if x.dest_id != segs[i - 1].dest_id), None)
                if nxt is not None and segs[i - 1].in_junction:
                    seg.dest_id = nxt.dest_id
        return lanes, segs

    def place(self, lane_id: str, s: float, v: float) -> None:
        chain = self._random_route(lane_id, self.manager.config.route_length)
        m = self.manager.lane_map
        lanes, segs = self._build(chain or [([lane_id], f"{lane_id}:end")])
        self.path = m.lane_path(lanes)
        self.segments = segs
        self.s, self.v = s, v
        self._log_destination(self.manager.time)

    def _extend_route(self) -> None:
        """Plan further ahead once the planned route is running out."""
        last = self.segments[-1]
        chain = self._random_route(last.lane_id, self.manager.config.route_length)
        if not chain or (len(chain) == 1 and chain[0][0] == [last.lane_id]):
            return
        m = self.manager.lane_map
        keep_from = max(0.0, self.s - 5.0)
        head = self.path.sub_path(keep_from, self.path.length, step=0.5)
        lanes, segs = self._build(chain, s_offset=0.0)
        tail_lanes = lanes[1:]           # first lane is the current last lane
        if not tail_lanes:
            return
        tail = m.lane_path(tail_lanes)
        new = Path.concat([head, tail])
        shift = keep_from
        old = [_Segment(x.s0 - shift, x.s1 - shift, x.lane_id, x.dest_id, x.in_junction)
               for x in self.segments if x.s1 - shift > 0]
        base = head.length
        for seg in segs[1:]:
            off = seg.s0 - segs[1].s0
            old.append(_Segment(base + off, base + off + (seg.s1 - seg.s0), seg.lane_id, seg.dest_id,
                                seg.in_junction))
        # destination for the old last lane comes from the newly planned chain
        if old:
            for x in old:
                if x.lane_id == last.lane_id and not x.in_junction:
                    x.dest_id = chain[0][1]
        self.path, self.segments, self.s = new, old, self.s - shift
        if self.manager.config.turn_taking:
            self._reserved_end -= shift          # distances start anew: without this it holds the junction too long

    def segment(self, s: float | None = None) -> _Segment:
        s = self.s if s is None else s
        for seg in self.segments:
            if seg.s0 - 1e-6 <= s < seg.s1:
                return seg
        return self.segments[-1]

    @property
    def lane_id(self) -> str:
        return self.segment().lane_id

    @property
    def true_destination(self) -> str | None:
        return self.segment().dest_id if self.segments else None

    def _log_destination(self, t: float) -> None:
        d = self.true_destination
        if not self.destination_log or self.destination_log[-1][1] != d:
            self.destination_log.append((round(t, 3), d))

    # ------------------------------------------------------------ state
    def xy(self) -> np.ndarray:
        key = (id(self.path), self.s)
        if getattr(self, "_xy_key", None) != key:
            self._xy_key, self._xy = key, self._rounded(self.s)
        return self._xy

    def _rounded(self, s: float) -> np.ndarray:
        """The place at ``s``, with the corners of the path rounded off (``TrafficConfig.smoothing``)."""
        reach = self.manager.config.smoothing
        if reach <= 0.0:
            return self.path.point_at(s)
        reach = max(min(reach, s, self.path.length - s), 0.1)       # evenly to both sides, also near the ends
        path, at = self.path, s + ROUNDING * reach
        i = np.minimum(path.s.searchsorted(at, side="right") - 1, len(path.points) - 2).clip(0)
        return ROUNDING_WEIGHTS @ (path.points[i] + path._seg_dir[i] * (at - path.s[i])[:, None])

    def _heading(self, s: float | None = None) -> float:
        s = self.s if s is None else s
        if self.manager.config.smoothing <= 0.0:
            return self.path.heading_at(s)
        a = max(min(s, self.path.length - 0.5) - 0.5, 0.0)
        d = self._rounded(a + 1.0) - self._rounded(a)
        return math.atan2(d[1], d[0])

    def state(self) -> ObstacleState:
        x, y = self.xy()
        return ObstacleState(self.id, "vehicle", float(x), float(y), self._heading(),
                             self.v, self.accel, self.length, self.width, self.type.name)

    def clears(self, x: float, y: float, yaw: float, length: float, width: float, s_past: float) -> bool:
        """Whether its body passes a box that never moves without touching it, up to ``s_past`` on its path."""
        box = box_corners(x, y, yaw, length + 0.4, width + 0.4)
        for s in np.arange(self.s, min(s_past, self.path.length), 1.0):
            if boxes_overlap(box, box_corners(*self._rounded(s), self._heading(s), self.length, self.width)):
                return False
        return True

    # -------------------------------------------------------- behaviour
    def desired_speed(self) -> float:
        lane = self.manager.lane_map.lanes[self.lane_id]
        return lane.speed_limit * self.speed_factor

    def idm(self, v0: float, gap: float | None, v_lead: float) -> float:
        a, b = self.type.max_accel, self.type.comfort_decel
        acc = a * (1.0 - (self.v / max(v0, 0.1)) ** 4)
        if gap is not None:
            dv = self.v - v_lead
            s_star = self.type.min_gap + self.v * self.headway + self.v * dv / (2.0 * math.sqrt(a * b))
            acc -= a * (max(s_star, 0.0) / max(gap, 0.1)) ** 2
        return acc

    def update(self, t: float, dt: float) -> None:
        if not self.active:
            return
        mgr, cfg = self.manager, self.manager.config
        if self.path.length - self.s < 120.0 and self._changing_until_s < self.s:
            self._extend_route()
        if t >= self._next_decision:
            self._next_decision = t + cfg.decision_period * self.rng.uniform(0.7, 1.3)
            self._maybe_lane_change(t)
            if self._brake_until < t and self.rng.random() < cfg.hard_brake_rate / 60.0 * cfg.decision_period:
                self._brake_until = t + self.rng.uniform(1.0, 2.5)
                self._brake_decel = self.rng.uniform(*cfg.hard_brake_decel)

        v0 = min(self.desired_speed(),
                 _curve_limit(self.path, self.s, self.v, 2.5, self.type.comfort_decel))
        gap, v_lead = mgr.leader(self)
        if cfg.turn_taking:
            fixed = mgr.fixed_ahead(self)
            if fixed is not None and fixed < 60.0:
                room = max(fixed - self.type.min_gap - self.room_to_pass, 0.0)
                if gap is None or room < gap:
                    gap, v_lead = room + (self.type.min_gap if room <= 0.0 else 0.0), 0.0
            let_in = mgr.let_in(self, t)
            if let_in is not None and (gap is None or let_in < gap):
                gap, v_lead = let_in, 0.0
        stop = self._junction_stop(t, gap, v_lead)
        if stop is not None and (gap is None or stop < gap):
            gap, v_lead = stop, 0.0
        if self.path.length - self.s < 60.0 and not mgr.can_continue(self):
            end_gap = self.path.length - self.s - 1.0
            if gap is None or end_gap < gap:
                gap, v_lead = end_gap, 0.0
        acc = self.idm(v0, gap, v_lead)
        if t < self._brake_until:
            acc = min(acc, -self._brake_decel)
        acc = max(-8.0, min(self.type.max_accel, acc))
        v_new = max(0.0, self.v + acc * dt)
        self.accel = (v_new - self.v) / dt
        self.s += 0.5 * (self.v + v_new) * dt
        self.v = v_new
        if v_new > 1.0:
            self._moved = t
        self._release_junction()
        self._log_destination(t + dt)
        if self.s >= self.path.length - 0.5:
            mgr.vehicle_left(self)

    # --------------------------------------------------------- junctions
    def _next_junction(self) -> list[_Segment]:
        """The next run of junction lanes on the route (SUMO may split one
        path through a junction into several lanes), or [] if none ahead."""
        run: list[_Segment] = []
        for seg in self.segments:
            if seg.s1 <= self.s and not run:
                continue
            if seg.in_junction:
                run.append(seg)
            elif run:
                if self.manager.config.turn_taking and seg.s1 - seg.s0 < self.length + 4.0 and \
                        seg.s1 - run[0].s0 < 45.0:
                    continue          # no room to wait between two junctions: they are passed as one
                break
        return run

    @property
    def room_to_pass(self) -> float:
        """Metres a driver needs behind something standing to steer round it at walking pace."""
        return max(8.0, 1.7 * self.length)

    def _junction_stop(self, t: float, gap: float | None = None, v_lead: float = 0.0) -> float | None:
        """Distance to a stop point if this vehicle must wait before a junction; ``gap`` and ``v_lead``
        of the road user ahead tell whether there is room to leave it again."""
        run = self._next_junction()
        fair = self.manager.config.turn_taking
        if fair and self._reserved is not None:          # what it may already pass is settled; ask for the rest
            run = [x for x in run if x.lane_id not in self._reserved or x.s0 > self._reserved_end - 0.1]
        if fair and self._wait_since is not None and t - self._wait_since > 1.5 * self.patience:
            # junctions close together were to be passed in one go; it stays full, so go one at a time
            run = [x for i, x in enumerate(run) if all(q.s0 < p.s1 + 0.1 for p, q in zip(run[:i], run[1:i + 1]))]
        if not run:
            self._wait_since = None
            return None
        lanes = self._wants = tuple(x.lane_id for x in run)
        dist = run[0].s0 - self.s - self.length / 2.0
        if self._reserved is not None and set(lanes) <= set(self._reserved):
            return None           # committed: part way through a junction drawn as several lanes
        if fair and self._reserved is not None and dist > 0.0 and not any(
                x.lane_id in self._reserved for x in self.segments
                if x.s1 > self.s - self.length / 2.0 and x.s0 < self._reserved_end):
            self.manager.release(self, self._reserved)     # it changed lanes and goes another way now
            self._reserved = None
        if dist < -0.5:           # past the stop point (just spawned, or overshot)
            if self.manager.reserve(self, lanes):
                self._take(lanes, run[-1].s1)
                return None
            if dist > -3.0:
                if fair and self._waited(t) and self.manager.can_force(self, lanes):
                    self.manager.force_reserve(self, lanes)
                    self._take(lanes, run[-1].s1)
                    return None
                return 0.0        # not committed yet: brake hard and wait
            self.manager._hold(self, lanes)      # already inside: clear the junction
            self._take(lanes, run[-1].s1)
            return None
        look = self.v * self.v / (2.0 * self.type.comfort_decel) + 10.0
        if dist > look:
            return None
        if fair and gap is not None and gap < dist and v_lead < 0.5:
            self._wait_since = None
            return None                   # whoever stands in front goes first
        full = fair and gap is not None and gap > dist > 0.5 and \
            gap + v_lead ** 2 / 6.0 < run[-1].s1 - self.s + self.length / 2.0 + 1.0
        if full and self._wait_since is not None and t - self._wait_since > 3.0 * self.patience:
            full = False                  # everybody waits for everybody: close up, so that somebody can move
        self._full = full
        if full:                          # no room to leave the junction: do not block it, but keep the turn
            if self._wait_since is None:
                self._wait_since = t
            return max(0.0, dist - 2.5)
        if self.manager.reserve(self, lanes):
            self._take(lanes, run[-1].s1)
            return None
        if self._wait_since is None:
            self._wait_since = t
        if t - self._wait_since > self.patience and self.manager.can_force(self, lanes):
            # impatient: go once the drivers holding the crossing paths are not in it
            self.manager.force_reserve(self, lanes)
            self._take(lanes, run[-1].s1)
            return None
        return max(0.0, dist - 2.5)       # stop a little back from the junction mouth

    def _waited(self, t: float) -> bool:
        """Whether its patience is over; starts the clock when it is not running."""
        if self._wait_since is None:
            self._wait_since = t
        return t - self._wait_since > self.patience

    def _take(self, lanes: tuple[str, ...], s_end: float) -> None:
        if self._reserved and self.manager.config.turn_taking:
            lanes = tuple(dict.fromkeys(self._reserved + lanes))       # it may still be in the one before
        elif self._reserved and self._reserved != lanes:
            self.manager.release(self, self._reserved)
        self._reserved, self._reserved_end = lanes, s_end
        self._wait_since = None

    def _release_junction(self) -> None:
        if self._reserved is None:
            return
        if self.manager.config.turn_taking:          # let go of every lane as soon as it is behind
            rear = self.s - self.length / 2.0
            left = {x.lane_id for x in self.segments if rear < x.s1 and x.s0 < self._reserved_end}
            self.manager.release(self, tuple(i for i in self._reserved if i not in left))
        if self.s - self.length / 2.0 > self._reserved_end:
            self.manager.release(self, self._reserved)
            self._reserved = None

    # ------------------------------------------------------- lane change
    def _maybe_lane_change(self, t: float) -> None:
        if self.s < self._changing_until_s and not (
                self.manager.config.turn_taking and self.v < 0.1 and t - self._moved > 5.0):
            return                    # (who got stuck halfway may think again)
        seg = self.segment()
        fixed = self.manager.fixed_ahead(self) if self.manager.config.turn_taking else None
        blocked = fixed is not None and fixed < 60.0          # something stands in the lane: it has to get round
        if not blocked:
            self._asking = None
        if not blocked and (seg.in_junction or seg.s1 - self.s < 40.0):
            return
        if self.rng.random() > self.type.lane_change_rate and not blocked:
            return
        m = self.manager.lane_map
        lane = m.lanes[seg.lane_id]
        gap, v_lead = self.manager.leader(self)
        here = self.idm(self.desired_speed(), gap, v_lead)
        best = None
        safe_decel = 6.0 if self.aggressive else 3.5
        gain_needed = 0.1 if self.aggressive else 0.4
        for nb, move in ((lane.left_id, LANE_CHANGE_LEFT), (lane.right_id, LANE_CHANGE_RIGHT)):
            if nb is None:
                continue
            nb_lane = m.lanes[nb]
            s_nb, _ = nb_lane.centerline.project(*self.xy())
            if nb_lane.length - s_nb < 50.0 and not (blocked and nb_lane.successors):
                continue
            if self.manager.config.turn_taking and \
                    self.manager.fixed_on(nb_lane, s_nb, fixed + 25.0 if blocked else 80.0):
                continue
            lead, follow = self.manager.neighbours_on_lane(self, nb, s_nb)
            if blocked and self.v < 1.0 and self._asking != nb:
                self._asking, self._asking_since = nb, t
            if lead is not None and lead[0] < self.length:
                continue
            if not self.ego_allows_change(nb_lane, s_nb, safe_decel):
                continue
            if follow is not None:
                f_gap, f = follow
                crawling = blocked and self.manager.config.turn_taking and f.v < 2.0 and self.v < 1.0
                if f_gap < (1.0 + f.v ** 2 / 2.0 if crawling else f.length * 0.5 + (0.0 if self.aggressive else 3.0)):
                    continue
                f_acc = f.idm(f.desired_speed(), f_gap, self.v)
                if f_acc < -safe_decel:
                    continue
            there = self.idm(self.desired_speed(), lead[0] if lead else None, lead[1] if lead else 0.0)
            gain = there - here + self.rng.uniform(-0.1, 0.1)
            if (gain > gain_needed or blocked) and (best is None or gain > best[0]):
                best = (gain, nb, move, s_nb)
        if best is not None:
            self._asking = None
            self._change_to(best[1], best[2], best[3], t, fixed if blocked else None)

    def ego_allows_change(self, lane, s_here: float, safe_decel: float) -> bool:
        """Drivers check their mirror for the ego too: no change into ``lane`` while the ego is
        alongside or close behind on it, or when it would have to brake harder than
        ``safe_decel`` for the vehicle moving in. (The ego ahead counts as a leader.)"""
        e = self.manager.ego
        if e is None:
            return True
        so, d = lane.centerline.project_window(e.x, e.y, s_here - 60.0, s_here + 60.0)
        if abs(d) > (lane.width + e.width) / 2.0 or so >= s_here or so <= 0.0:
            return True
        gap = s_here - so - (self.length + e.length) / 2.0
        if self.manager.config.turn_taking and self._asking is not None and self.v < 1.0 and e.v < 0.3 and gap > 1.0:
            return True               # the ego stands and waits behind it: pull out in front of it
        if gap < e.length * 0.5 + (0.0 if self.aggressive else 3.0):
            return False
        closing = e.v - self.v
        return closing <= 0.0 or closing * closing / (2.0 * gap) <= safe_decel

    def _change_to(self, nb: str, move: str, s_nb: float, t: float, within: float | None = None) -> None:
        """Move over to lane ``nb``; ``within`` this many metres, if something stands in the way."""
        m = self.manager.lane_map
        cfg = self.manager.config
        from_lane = self.lane_id
        chain = self._random_route(nb, cfg.route_length)
        lanes, segs = self._build(chain or [([nb], f"{nb}:end")])
        lo, hi = cfg.lane_change_length
        length = max(lo, min(hi, self.v * self.rng.uniform(1.5, 3.0)))
        if self.aggressive:
            length = max(lo, length * 0.7)
        length = max(length, 3.0 * self.length)     # long vehicles change lanes gently
        if within is not None:
            length = max(min(length, within + 1.0), self.room_to_pass - 1.0)
        # blend onto the neighbour lane alone (a longer route could loop back
        # past this spot), then continue along the rest of the new route
        k = 1
        while within is not None and k < len(lanes) and sum(m.lanes[i].length for i in lanes[:k]) < s_nb + length + 10.0:
            k += 1                                  # the lane may end before the vehicle has moved over
        nb_line = m.lane_path(lanes[:k])
        head = blend_paths(self.path, nb_line, self.s, length)
        new = Path.concat([head, m.lane_path(lanes[k:])]) if len(lanes) > k else head
        s_new, _ = new.project_window(*self.xy(), self.s - 5.0, self.s + 5.0)
        offset = head.length - nb_line.length    # arc length on the new path = offset + s on the route
        end_change = s_new + length
        new_segs = [_Segment(0.0, end_change, from_lane, f"{from_lane}:{move}", False)]
        for seg in segs:
            s0, s1 = offset + seg.s0, offset + seg.s1
            if s1 <= end_change:
                continue
            new_segs.append(_Segment(max(s0, end_change), s1, seg.lane_id, seg.dest_id, seg.in_junction))
        if len(new_segs) == 1:
            return
        if cfg.turn_taking:
            self._reserved_end += s_new - self.s
        self.path, self.s, self.segments = new, s_new, new_segs
        self._changing_until_s = end_change
        self.manager.lane_changes += 1
        self._log_destination(t)


def nb_upcoming(veh: "TrafficVehicle", lane_id: str, count: int = 3) -> bool:
    """True when ``lane_id`` is among the next few lanes on the vehicle's route."""
    ahead = [x.lane_id for x in veh.segments if x.s1 > veh.s][:count]
    return lane_id in ahead


# --------------------------------------------------------------- manager
class TrafficManager:
    """Owns all background vehicles, spawns and respawns them, and answers
    the questions vehicles ask about each other (leader, gaps, junctions)."""

    def __init__(self, lane_map: LaneMap, config: TrafficConfig | None = None, seed: int = 0,
                 keep_clear: list[tuple[float, float]] | None = None, static: list | None = None,
                 focus: list[tuple[float, float]] | None = None):
        self.lane_map = lane_map
        self.config = config or TrafficConfig()
        self.rng = random.Random(seed)
        self.time = 0.0
        self.vehicles: list[TrafficVehicle] = []
        self.ego: VehicleState | None = None
        self.seen = None                     # tells whether a place is in the picture: nothing comes or goes there
        self.static = list(static or [])     # parked vehicles and other fixed objects
        self.reservations: dict[str, list[TrafficVehicle]] = {}   # junction lane -> holders
        self.lane_changes = 0
        self.respawns = 0
        self._count = 0
        self._focus = None
        if focus is not None and len(focus) and self.config.focus_radius:
            self._focus = np.asarray(focus, dtype=float).reshape(-1, 2)
        self._ending = self._ending_lanes() if self.config.turn_taking else set()
        self._normal = self._usable_lanes()
        if self._focus is not None and not self._normal:
            self._focus = None                # the focus misses every road: use the whole map
            self._normal = self._usable_lanes()
        preds = {s for l in lane_map.lanes.values() for s in l.successors}
        if self._focus is not None:
            # new vehicles enter near the edge of the focus area, out of the ego's sight
            r = self.config.focus_radius
            self._entries = [lid for lid in self._normal
                             if self._focus_distance(lane_map.lanes[lid].centerline.point_at(0.0)) > 0.5 * r]
            self._entries += [lid for lid in self._normal if lid not in preds]
            self._entries = self._entries or self._normal
        else:
            self._entries = [lid for lid in self._normal if lid not in preds] or self._normal
        self._conflicts = self._junction_conflicts()
        ranks = sorted((lane_map.road_rank(l)[:2] for l in self._normal), reverse=True)
        self._main_rank = ranks[max(0, len(ranks) // 3 - 1)] if ranks else (0, 1)
        self._spawn_w = {lid: self._lane_weight(lid) for lid in set(self._normal) | set(self._entries)}
        mix = self.config.mix or INDIAN_MIX
        self._types = [VEHICLE_TYPES[k] for k in mix]
        self._weights = [mix[k] for k in mix]
        clear = list(keep_clear or [])
        n = self.config.n_vehicles
        if n is None:
            km = sum(lane_map.lanes[l].length for l in self._normal) / 1000.0
            n = int(min(self.config.max_vehicles, max(3, round(self.config.density * km))))
        self.n_target = n
        for _ in range(n):
            self._spawn(self._normal, clear, initial=True)

    # ------------------------------------------------------------ spawning
    def route_weight(self, lane_id: str, d) -> float:
        """How likely a vehicle on ``lane_id`` takes destination ``d``: drivers mostly
        stay on roads at least as big as the current one, and inside the focus area."""
        if self._focus is None:
            return 1.0
        m = self.lane_map
        end = d.lane_ids[-1]
        w = 3.0 if m.road_rank(end)[:2] >= m.road_rank(lane_id)[:2] else 1.0
        if not self._in_focus(m.lanes[end].centerline.point_at(m.lanes[end].length)):
            w *= 0.3
        if end in self._ending:
            w *= 0.05                         # that way the road soon ends, and so does the map
        return w

    def _ending_lanes(self) -> set[str]:
        """Lanes that lead nowhere but to a place where the map ends."""
        lanes, ending = self.lane_map.lanes, set()
        while True:
            more = {l.id for l in lanes.values() if l.id not in ending and ending.issuperset(l.successors)}
            if not more:
                return ending
            ending |= more

    def _lane_weight(self, lid: str) -> float:
        """Spawn weight of a lane: its length, more on big roads and near the focus."""
        lane = self.lane_map.lanes[lid]
        w = lane.length * (0.05 if lid in self._ending else 1.0)
        if self._focus is not None:
            w *= 1.0 + 2.0 * (self.lane_map.road_rank(lid)[:2] >= self._main_rank)
            w *= math.exp(-self._focus_distance(lane.centerline.point_at(lane.length / 2.0)) / self.config.focus_falloff)
        return w

    # --------------------------------------------------------------- focus
    def _usable_lanes(self) -> list[str]:
        m = self.lane_map
        return [l.id for l in m.lanes.values()
                if not l.in_junction and m.destinations_from(l.id) and l.length > 15.0
                and self._in_focus(l.centerline.point_at(l.length / 2.0))]

    def _focus_distance(self, p) -> float:
        if self._focus is None:
            return 0.0
        return float(np.min(np.hypot(self._focus[:, 0] - p[0], self._focus[:, 1] - p[1])))

    def _in_focus(self, p, extra: float = 0.0) -> bool:
        return self._focus is None or self._focus_distance(p) <= self.config.focus_radius + extra

    def _new_vehicle(self) -> TrafficVehicle:
        vtype = self.rng.choices(self._types, self._weights)[0]
        self._count += 1
        sub = random.Random(self.rng.random())
        return TrafficVehicle(self, f"{vtype.name}_{self._count}", vtype, sub)

    def _spawn(self, lanes: list[str], clear: list[tuple[float, float]], initial: bool,
               far_from_ego: bool = False) -> bool:
        if not lanes:
            return False
        weights = [self._spawn_w.get(l, 1.0) for l in lanes] if self._focus is not None else None
        for _ in range(100 if self.config.crowded else 25):
            lid = self.rng.choices(lanes, weights)[0] if weights else self.rng.choice(lanes)
            lane = self.lane_map.lanes[lid]
            if initial:
                s = self.rng.uniform(0.0, max(0.0, lane.length - 15.0))
            else:
                s = min(5.0, lane.length / 2)
            p = lane.centerline.point_at(s)
            gap = self.config.min_spawn_gap
            if any(math.hypot(p[0] - x, p[1] - y) < gap for x, y in clear):
                continue
            if far_from_ego and self.ego is not None and \
                    math.hypot(p[0] - self.ego.x, p[1] - self.ego.y) < self.config.respawn_clearance:
                continue
            if not initial and self._in_sight(p):
                continue
            if self.config.turn_taking and self.static and self.fixed_on(lane, s, 40.0):
                continue
            if any(self._too_close(v.xy() - p, gap, lane.centerline.heading_at(s)) for v in self.vehicles if v.active):
                continue
            veh = self._new_vehicle()
            veh.place(lid, s, lane.speed_limit * veh.speed_factor * self.rng.uniform(0.6, 1.0))
            self.vehicles.append(veh)
            if not self.config.crowded:
                clear.append((float(p[0]), float(p[1])))
            return True
        return False

    def _in_sight(self, p) -> bool:
        return self.seen is not None and self.seen(p[0], p[1])

    def _too_close(self, to, gap: float, heading: float) -> bool:
        """Whether a vehicle at the offset ``to`` leaves no room for a new one; crowded roads fill lane by lane."""
        if not self.config.crowded:
            return bool(np.hypot(*to) < gap)
        c, s = math.cos(heading), math.sin(heading)
        return abs(to[0] * c + to[1] * s) < gap and abs(to[1] * c - to[0] * s) < 2.5

    def vehicle_left(self, veh: TrafficVehicle) -> None:
        veh.active = False
        if veh._reserved:
            self.release(veh, veh._reserved)
        if self.config.respawn:
            clear = []
            if self.ego is not None:
                # several points around the ego so that the clearance covers a wide circle
                r = self.config.respawn_clearance - self.config.min_spawn_gap
                clear = [(self.ego.x + r * math.cos(a), self.ego.y + r * math.sin(a))
                         for a in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)]
                clear.append((self.ego.x, self.ego.y))
            missing = self.n_target - sum(v.active for v in self.vehicles) if self.config.crowded else 1
            for _ in range(min(missing, 5)):
                if self._spawn(self._entries, list(clear), initial=False, far_from_ego=True):
                    self.respawns += 1

    def can_continue(self, veh: TrafficVehicle) -> bool:
        """False when the vehicle's route ends at a dead end it must stop at."""
        last = veh.segments[-1].lane_id
        return bool(self.lane_map.lanes[last].successors) or self.config.respawn

    # ------------------------------------------------------------- update
    def update(self, t: float, dt: float, ego: VehicleState | None = None) -> None:
        self.time, self.ego = t, ego
        check_focus = self._focus is not None and int(round(t / dt)) % 20 == 0     # once a second
        for v in list(self.vehicles):
            v.update(t, dt)
            if check_focus and v.active and not v._reserved and \
                    not self._in_focus(v.xy(), extra=50.0) and not self._in_sight(v.xy()):
                self.vehicle_left(v)          # drove out of the area of interest: replace it
        self.vehicles = [v for v in self.vehicles if v.active]

    def states(self) -> list[ObstacleState]:
        return [v.state() for v in self.vehicles if v.active]

    # ------------------------------------------------------------ queries
    def _snapshot(self):
        """Positions of every road user at the start of this step, as arrays, so the
        neighbour searches below can filter by distance without a Python loop."""
        key = (self.time, len(self.vehicles))
        if getattr(self, "_snap_key", None) == key:
            return self._snap
        rows, objs = [], []
        for o in self.vehicles:
            if o.active:
                x, y = o.xy()
                rows.append((x, y, o.v, o.length, o.width, math.nan))   # heading only needed for others
                objs.append(o)
        if self.ego is not None:
            e = self.ego
            rows.append((e.x, e.y, e.v, e.length, e.width, e.yaw))
            objs.append(None)
        for s in self.static:
            rows.append((s.x, s.y, 0.0, s.length, s.width, s.yaw))
            objs.append(None)
        arr = np.array(rows, dtype=float).reshape(-1, 6)
        self._snap_key, self._snap = key, (arr, objs)
        return self._snap

    def _others(self, veh: TrafficVehicle, radius: float = math.inf):
        """(x, y, v, length, width, yaw, object) of every other road user within ``radius``
        (box distance per axis) of ``veh``, ego and static objects included (``object`` None;
        ``yaw`` is given for those only)."""
        arr, objs = self._snapshot()
        if not len(arr):
            return
        px, py = veh.xy()
        near = np.nonzero((np.abs(arr[:, 0] - px) <= radius) & (np.abs(arr[:, 1] - py) <= radius))[0]
        for i in near:
            o = objs[i]
            if o is veh:
                continue
            if o is not None:
                if not o.active:
                    continue
                x, y = o.xy()                 # its current position
                yield x, y, o.v, o.length, o.width, None, o
            else:
                x, y, v, length, width, yaw = arr[i]
                yield x, y, v, length, width, yaw, None

    def leader(self, veh: TrafficVehicle, horizon: float = 80.0) -> tuple[float | None, float]:
        """Bumper-to-bumper gap and speed of the nearest road user ahead on the route."""
        px, py = veh.xy()
        best = None
        path, s = veh.path, veh.s
        near = [o for o in self._others(veh, horizon + 10.0)
                if abs(o[0] - px) <= horizon and abs(o[1] - py) <= horizon]
        if not near:
            return None, 0.0
        s_all, d_all = path.project_window_many([o[0] for o in near], [o[1] for o in near],
                                                s - 2.0, s + horizon)
        found = list(zip(near, s_all, d_all))
        if self.config.turn_taking:
            # a way that turns back passes a place twice: look at the next metres on their own too
            s_all, d_all = path.project_window_many([o[0] for o in near], [o[1] for o in near], s - 2.0, s + 15.0)
            found += [(o, so, d) for o, so, d in zip(near, s_all, d_all) if so < s + 14.9]
        reach = veh.width / 2.0 + 0.3
        for (x, y, v, length, width, yaw, obj), so, d in found:
            if so <= s + 0.1 or so - s > horizon:
                continue
            if obj is not None:           # traffic: bodies roughly along the path, as before
                if abs(d) > reach + width / 2.0:
                    continue
                gap = so - s - (veh.length + length) / 2.0
                if gap <= 0.0 and self.config.turn_taking and veh.v < 1.0 and v < 0.1 and veh.id < obj.id:
                    continue                  # side by side, each waiting for the other: one of them goes
                if self.config.turn_taking and gap < 15.0 and v < 0.1:
                    if self.time < veh._passing.get(obj.id, 0.0):
                        continue
                    if gap > 0.0 and self.time - veh._moved > 4.0 and \
                            veh.clears(x, y, obj._heading(), length, width, so + (veh.length + length) / 2.0):
                        veh._passing[obj.id] = self.time + 8.0
                        continue              # there is room to pass whoever stands there
            else:
                # the ego or a parked object may stand at an angle to the path (an ego caught
                # mid-turn): it reaches further across the path than its half width, and a
                # driver brakes for the corner that sticks out. In a bend a long vehicle's
                # ends also swing out past its lane (about length^2 x curvature / 8), so a
                # bus or truck turning keeps that much more room
                bend = max(abs(path.curvature_at(max(so - veh.length / 2.0, 0.0))), abs(path.curvature_at(so)))
                wide = reach + min(veh.length ** 2 * bend / 8.0, 1.5)
                if abs(d) > wide + (length + width) / 2.0:
                    continue
                a = yaw - path.heading_at(so)
                ca, sa = abs(math.cos(a)), abs(math.sin(a))
                if abs(d) > wide + sa * length / 2.0 + ca * width / 2.0:
                    continue
                gap = so - s - veh.length / 2.0 - (ca * length / 2.0 + sa * width / 2.0)
                if self.config.turn_taking and gap < 15.0 and self._never_moves(x, y) and \
                        veh.clears(x, y, yaw, length, width, so + (veh.length + length) / 2.0):
                    continue                           # it is steering round it already
                v = max(v * math.cos(a), 0.0)          # its speed along the path
            if best is None or gap < best[0]:
                best = (gap, v)
        return (None, 0.0) if best is None else (max(best[0], 0.0), best[1])

    def _never_moves(self, x: float, y: float) -> bool:
        return any(o.x == x and o.y == y for o in self.static)

    def fixed_ahead(self, veh: TrafficVehicle, horizon: float = 80.0) -> float | None:
        """Gap to the nearest thing that never moves (parked car, barrier) on the vehicle's path."""
        if not self.static:
            return None
        x, y = veh.xy()
        near = [o for o in self.static if abs(o.x - x) < horizon and abs(o.y - y) < horizon]
        if not near:
            return None
        s, d = veh.path.project_window_many([o.x for o in near], [o.y for o in near], veh.s, veh.s + horizon)
        gaps = [so - veh.s - (veh.length + o.length) / 2.0 for o, so, do in zip(near, s, d)
                if so > veh.s + 0.1 and abs(do) < (veh.width + o.width) / 2.0 + 0.3]
        return max(min(gaps), 0.0) if gaps else None

    def let_in(self, veh: TrafficVehicle, t: float) -> float | None:
        """Gap to keep behind a driver who has stood for some seconds next to the vehicle's lane and must
        join it, as drivers do where a lane is blocked."""
        if veh._asking is not None:
            return None
        x, y = veh.xy()
        best = None
        for w in self.vehicles:
            if w._asking is None or w is veh or not w.active or t - w._asking_since < 3.0 or \
                    abs(w.xy()[0] - x) > 30.0 or abs(w.xy()[1] - y) > 30.0 or \
                    not any(q.lane_id == w._asking for q in veh.segments if veh.s < q.s1 and q.s0 < veh.s + 30.0):
                continue
            so, d = veh.path.project_window(*w.xy(), veh.s, veh.s + 40.0)
            gap = so - veh.s - (veh.length + w.length) / 2.0
            if abs(d) > 5.0 or gap < 0.5 or gap < veh.v ** 2 / 5.0:
                continue                                     # beside it already, or too fast to stop kindly
            if gap < veh.length / 2.0 + 5.0 and t - veh._letting.setdefault(w.id, t) > 12.0:
                continue                                     # it does not come: go on
            gap = max(gap - veh.length / 2.0 - 3.5 + veh.type.min_gap, 0.1)    # with room to move over
            if best is None or gap < best:
                best = gap
        return best

    def fixed_on(self, lane, s_here: float, ahead: float) -> bool:
        """Whether something that never moves stands on ``lane`` within ``ahead`` metres of ``s_here``."""
        for o in self.static:
            s, d = lane.centerline.project(o.x, o.y)
            if s_here - 2.0 < s < s_here + ahead and abs(d) < (lane.width + o.width) / 2.0 - 0.3:
                return True
        return False

    def neighbours_on_lane(self, veh: TrafficVehicle, lane_id: str, s_here: float):
        """Nearest road user ahead and behind ``veh`` on lane ``lane_id``:
        ((gap, speed) or None, (gap, vehicle) or None)."""
        lane = self.lane_map.lanes[lane_id]
        lead = follow = None
        vx, vy = veh.xy()
        for x, y, v, length, width, _, obj in self._others(veh, 110.0):
            if math.hypot(x - vx, y - vy) > 100.0:
                continue
            so, d = lane.centerline.project_window(x, y, s_here - 100.0, s_here + 100.0)
            if abs(d) > lane.width / 2.0 + width / 2.0 or so <= 0.0:
                # not on the lane yet: still a follower if its route enters this lane soon
                if isinstance(obj, TrafficVehicle) and nb_upcoming(obj, lane_id):
                    sm, dm = obj.path.project_window(*veh.xy(), obj.s, obj.s + 100.0)
                    if sm > obj.s and abs(dm) < lane.width:
                        gap = sm - obj.s - (veh.length + length) / 2.0
                        if follow is None or gap < follow[0]:
                            follow = (gap, obj)
                continue
            gap = abs(so - s_here) - (veh.length + length) / 2.0
            if so >= s_here:
                if lead is None or gap < lead[0]:
                    lead = (gap, v)
            elif obj is not None and (follow is None or gap < follow[0]):
                follow = (gap, obj)
        return lead, follow

    # ------------------------------------------------------------ junctions
    def _junction_conflicts(self) -> dict[str, set[str]]:
        """Junction lanes whose paths cross or merge (and do not come from the same lane).

        Only lanes in the focus area are compared, and only with lanes that
        share a 20 m grid cell, so this stays fast on maps with thousands of
        junction lanes.
        """
        jl = [l for l in self.lane_map.lanes.values()
              if l.in_junction and self._in_focus(l.centerline.point_at(l.length / 2.0), extra=150.0)]
        pred: dict[str, set[str]] = {}
        for l in self.lane_map.lanes.values():
            for s in l.successors:
                pred.setdefault(s, set()).add(l.id)
        pts = {l.id: l.centerline.resample(1.0).points for l in jl}
        boxes = {k: (p.min(axis=0) - 2.0, p.max(axis=0) + 2.0) for k, p in pts.items()}
        out: dict[str, set[str]] = {l.id: set() for l in jl}
        cell = 20.0
        grid: dict[tuple[int, int], list[int]] = {}
        for i, l in enumerate(jl):
            lo, hi = boxes[l.id]
            for gx in range(int(lo[0] // cell), int(hi[0] // cell) + 1):
                for gy in range(int(lo[1] // cell), int(hi[1] // cell) + 1):
                    grid.setdefault((gx, gy), []).append(i)
        pairs = set()
        for members in grid.values():
            for k, i in enumerate(members):
                for j in members[k + 1:]:
                    pairs.add((i, j) if i < j else (j, i))
        for i, j in sorted(pairs):
            a, b = jl[i], jl[j]
            (a0, a1), (b0, b1) = boxes[a.id], boxes[b.id]
            if a0[0] > b1[0] or a0[1] > b1[1] or b0[0] > a1[0] or b0[1] > a1[1]:
                continue
            if pred.get(a.id, set()) & pred.get(b.id, set()):
                continue      # same approach lane: handled by car following
            if b.id in a.successors or a.id in b.successors:
                continue      # one path through the junction drawn as two lanes: car following too
            pa, pb = pts[a.id], pts[b.id]
            dmin = np.min(np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2))
            if dmin < (a.width + b.width) / 2.0 + 0.3:   # room for wide, turning vehicles
                out[a.id].add(b.id)
                out[b.id].add(a.id)
        return out

    def _holders(self, veh: TrafficVehicle, lanes: tuple[str, ...]):
        """Other vehicles holding a junction lane that crosses any of ``lanes``."""
        seen = []
        for lid in lanes:
            for other in self._conflicts.get(lid, ()):
                for holder in self.reservations.get(other, ()):
                    if holder is not veh and holder not in seen:
                        seen.append(holder)
        return seen

    def reserve(self, veh: TrafficVehicle, lanes: tuple[str, ...]) -> bool:
        if self._holders(veh, lanes):
            return False
        if self.ego is not None and any(self._ego_in(l) for l in lanes):
            return False
        if self.config.turn_taking and self._others_first(veh, lanes):
            return False
        self._hold(veh, lanes)
        return True

    def _others_first(self, veh: TrafficVehicle, lanes: tuple[str, ...]) -> bool:
        """Whether a driver whose way crosses ``lanes`` has stood at the junction longer than its patience,
        and longer than ``veh``, and could go now."""
        crossing = {c for lid in lanes for c in self._conflicts.get(lid, ())}
        mine = veh._wait_since if veh._wait_since is not None else self.time
        for w in self.vehicles:
            if w is veh or not w.active or w._wait_since is None or w._wait_since >= mine or w.v > 0.5 \
                    or w._full or self.time - w._wait_since < w.patience or crossing.isdisjoint(w._wants):
                continue
            gap, _ = self.leader(w, 12.0)
            if (gap is None or gap > 6.0) and not any(self._ego_in(l) for l in w._wants):
                return True
        return False

    def _hold(self, veh: TrafficVehicle, lanes: tuple[str, ...]) -> None:
        for lid in lanes:
            holders = self.reservations.setdefault(lid, [])
            if veh not in holders:
                holders.append(veh)

    def can_force(self, veh: TrafficVehicle, lanes: tuple[str, ...]) -> bool:
        """True when every driver holding a crossing path is still outside the
        junction (waiting or slow to arrive), so pushing in cannot hit them."""
        if self.config.turn_taking:
            return self._gap_to_go(veh, lanes)
        for holder in self._holders(veh, lanes):
            if not holder.active or not holder._reserved:
                continue
            start = next((x.s0 for x in holder.segments if x.lane_id == holder._reserved[0]), None)
            if start is None or holder.s + holder.length / 2.0 > start - 3.0:
                return False          # already in, or about to enter
        if self.ego is not None and any(self._ego_in(l) for l in lanes):
            return False
        return True

    def _gap_to_go(self, veh: TrafficVehicle, lanes: tuple[str, ...]) -> bool:
        """Whether ``veh`` can drive off now and stay clear of everybody who holds a crossing path, if they
        go on as they do or pick up speed; asked twice a second. Whoever has waited long looks less far ahead."""
        if self.time < veh._next_look:
            return False
        veh._next_look = self.time + 0.5
        long = veh._wait_since is not None and self.time - veh._wait_since > 2.0 * veh.patience
        times = np.arange(0.5, 3.1 if long else 8.1, 0.5)

        def boxes(v, top, extra, until=math.inf):
            top = max(top, 0.1)
            a = v.type.max_accel
            up = max(top - v.v, 0.0) / a             # s until it drives at ``top``
            run = np.where(times < up, v.v * times + a * times ** 2 / 2.0,
                           v.v * up + a * up ** 2 / 2.0 + top * (times - up))
            return [box_corners(*v._rounded(s), v._heading(s), v.length + extra, v.width + extra)
                    for s in np.minimum(v.s + np.minimum(run, until), v.path.length)]

        gap, v_lead = self.leader(veh)               # it closes up behind whoever is in front, no further
        until = math.inf if gap is None else max(gap - 2.0, 0.0) + v_lead * times
        mine = boxes(veh, min(veh.desired_speed(), 6.0), 1.2, until)
        for h in self._holders(veh, lanes):
            if not h.active:
                continue
            for top in ((0.0,) if h.v < 0.1 else (h.v, h.desired_speed())):
                if any(boxes_overlap(p, q) for p, q in zip(mine, boxes(h, top, 0.0))):
                    return False
        e = self.ego
        if e is not None and any(self._ego_in(l) for l in lanes):
            for t, p in zip(times, mine):
                go = e.v * t
                if boxes_overlap(p, box_corners(e.x + go * math.cos(e.yaw), e.y + go * math.sin(e.yaw), e.yaw,
                                                e.length + 1.0, e.width + 1.0)):
                    return False
        return True

    def force_reserve(self, veh: TrafficVehicle, lanes: tuple[str, ...]) -> None:
        for holder in self._holders(veh, lanes):
            if holder._reserved and self.config.turn_taking and (holder.v > 0.1 or any(
                    x.lane_id in holder._reserved and x.s0 < holder.s + holder.length / 2.0 and
                    x.s1 > holder.s - holder.length / 2.0 for x in holder.segments)):
                continue                                     # on its way through: both pass
            if holder._reserved:
                self.release(holder, holder._reserved)   # the waiting holder must ask again
                holder._reserved = None
        self._hold(veh, lanes)

    def release(self, veh: TrafficVehicle, lanes: tuple[str, ...]) -> None:
        for lid in lanes:
            holders = self.reservations.get(lid)
            if holders and veh in holders:
                holders.remove(veh)
                if not holders:
                    del self.reservations[lid]

    def _ego_in(self, lane_id: str, ahead: float = 5.0) -> bool:
        """True when the ego is on, or within ``ahead`` seconds of reaching,
        this junction lane or one that crosses it (the ego is given way to)."""
        e = self.ego
        points = [(e.x + math.cos(e.yaw) * e.v * t, e.y + math.sin(e.yaw) * e.v * t)
                  for t in np.arange(0.0, ahead + 1e-9, 0.5)]
        for lid in (lane_id, *self._conflicts.get(lane_id, ())):
            lane = self.lane_map.lanes[lid]
            # on this vehicle's own path only the ego's current position counts:
            # an ego queuing behind it will follow it through
            for x, y in (points[:1] if lid == lane_id else points):
                s, d = lane.centerline.project(x, y)
                if abs(d) < lane.width and -0.5 < s < lane.length + 0.5:
                    return True
        return False
