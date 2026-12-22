"""MetaDrive behind the same interface as the built-in simulator.

``MetaDriveSim`` runs MetaDrive's 3D physics (Bullet) and road blocks, and
answers the four calls the rest of the system uses: ``get_state``,
``get_map``, ``apply_control`` and ``step``. Steering angles and
accelerations are turned into MetaDrive's steering and throttle actions, so
the controller, the planner and the learning environment drive a MetaDrive
car just as they drive the built-in one::

    sim = MetaDriveSim(MetaDriveConfig(mix="mostly_dynamic"))
    sim.load(seed=7)                 # another road and other obstacles for every seed
    episode = drive(sim, DrivingStack.for_sim(sim))

Roads come from MetaDrive's own generator (``blocks`` random blocks per
scenario seed, as in its benchmark); the obstacles come from
``metadrive_traffic``. MetaDrive allows one simulator per process.

MetaDrive is optional: ``pip install metadrive-simulator`` and, once,
``python -m metadrive.pull_asset``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np

from .geometry import box_corners, boxes_overlap
from .interface import Goal, SimulatorInterface, StepResult, WorldState
from .lane_map import LaneMap
from .metadrive_map import lane_map_from_road_network, route_lanes
from .obstacles import ObstacleState
from .sensors import REALISTIC, SensorModel
from .vehicle import VehicleParams, VehicleState

DRAG_BRAKE = 2.0              # brake force MetaDrive keeps on each wheel while the throttle is open
WHEELS = 4
SIDE_SLIP = 0.009             # rad the car drifts outwards in a bend per m/s^2 sideways (measured)


@dataclass
class MetaDriveConfig:
    """Everything that defines an episode apart from the seed."""

    mix: str = "mostly_dynamic"           # obstacle mix, see ``metadrive_traffic.MIXES``
    blocks: int | str = 3                 # road blocks per map: a number (random blocks) or their letters, e.g. "SXC"
    lanes: int = 3                        # lanes per direction
    lane_width: float = 3.5
    speed_limit: float = 12.0             # m/s, for the ego and for predicting traffic
    start_speed: float = 6.0              # m/s of the ego at the start
    max_time: float = 100.0               # s an episode may take, ...
    min_pace: float = 4.0                 # ... or the time the route takes at this speed (m/s), if that is longer
    sensor: dict | None = field(default_factory=lambda: dict(REALISTIC))   # SensorModel fields; None = perfect
    obstacles: object | None = None       # ``metadrive_traffic.ObstacleConfig``; None = defaults
    max_decel: float = 8.0                # m/s^2 the ego may brake with (the tyres hold a little more)
    seeds: tuple = (0, 1_000_000)         # range of seeds that may be loaded
    render: bool = False                  # open MetaDrive's 3D window
    extra: dict = field(default_factory=dict)      # further MetaDrive settings


class MetaDriveSim(SimulatorInterface):
    """One MetaDrive world. ``load`` starts an episode, ``reset`` starts the same one again."""

    def __init__(self, config: MetaDriveConfig | None = None):
        self.config = cfg = config or MetaDriveConfig()
        self.env = _make_env(cfg)
        self.dt = self.env.config["physics_world_step_size"] * self.env.config["decision_repeat"]
        self.max_time = cfg.max_time
        self.seed: int | None = None
        self.mix = cfg.mix
        self.name = "metadrive"
        self._maps: dict[int, LaneMap] = {}
        self.sensor: SensorModel | None = None

    # ------------------------------------------------------------- episodes
    def load(self, seed: int, mix: str | None = None) -> WorldState:
        """Start the episode of ``seed`` with obstacle mix ``mix`` (default: the last one used)."""
        self.seed, self.mix = int(seed), mix or self.mix
        self.name = f"metadrive_{self.mix}_seed{self.seed}"
        return self.reset()

    def reset(self) -> WorldState:
        if self.seed is None:
            raise RuntimeError("load(seed) an episode first")
        cfg = self.config
        self.env.set_mix(self.mix)
        self.env.reset(seed=self.seed)
        car = self.env.agent
        self.lane_map = self._maps.get(self.seed)
        if self.lane_map is None:
            self.lane_map = lane_map_from_road_network(self.env.current_map.road_network,
                                                       name=f"metadrive_{self.seed}", speed_limit=cfg.speed_limit)
            if len(self._maps) >= 64:
                self._maps.pop(next(iter(self._maps)))
            self._maps[self.seed] = self.lane_map
        self.blocks = "".join(b.ID for b in self.env.current_map.blocks[1:])
        self.route_lanes = route_lanes(self.lane_map, car.navigation.checkpoints, int(car.lane_index[2]))
        self.route = self.lane_map.lane_path(self.route_lanes)
        gx, gy = self.route.end
        self.goal = Goal(float(gx), float(gy), None, tolerance=5.0)
        self.max_time = max(cfg.max_time, self.route.length / cfg.min_pace)
        self.model = SimpleNamespace(params=self._ego_params(car))
        self.sensor = SensorModel(**cfg.sensor, seed=self.seed) if cfg.sensor else None
        car.set_velocity([1.0, 0.0], cfg.start_speed, in_local_frame=True)
        self.time = 0.0
        self._cmd = (0.0, 0.0)
        self._speeds: dict[str, float] = {}
        self._ego_accel = 0.0
        self.last_result = StepResult(0.0)
        self.collisions: list[tuple[float, str]] = []
        self._truth = self._read_obstacles()
        return self.get_state()

    def close(self) -> None:
        self.env.close()

    # ------------------------------------------------------------ interface
    def get_state(self) -> WorldState:
        obstacles = [o.copy() for o in self._truth]
        ego = self.get_ego_state()
        if self.sensor is not None:
            obstacles = self.sensor.observe(ego, obstacles)
        return WorldState(self.time, ego, obstacles, replace(self.goal))

    def get_ego_state(self) -> VehicleState:
        car = self.env.agent
        x, y = car.position
        return VehicleState(float(x), float(y), float(car.heading_theta), self._forward_speed(car), car.LENGTH,
                            car.WIDTH, steer=self._cmd[0], accel=self._ego_accel)

    def get_map(self) -> LaneMap:
        return self.lane_map

    def apply_control(self, steer: float, accel: float) -> None:
        if not (math.isfinite(steer) and math.isfinite(accel)):
            raise ValueError("steer and accel must be finite numbers")
        p = self.model.params
        self._cmd = (max(-p.max_steer, min(p.max_steer, float(steer))),
                     max(-p.max_decel, min(p.max_accel, float(accel))))

    def action(self) -> np.ndarray:
        """The MetaDrive action (steering, throttle or brake; -1 to 1) for the current command."""
        steer, accel = self._cmd
        if accel >= -self._drag:
            pedal = (accel + self._drag) / self._per_throttle if accel > 0.0 else 0.0
            pedal = min(pedal, 1.0)
        else:
            pedal = max(accel / self._per_brake, -1.0)
        return np.array([steer / self.model.params.max_steer, pedal])

    def step(self) -> StepResult:
        if self.done:
            return self.last_result
        car = self.env.agent
        before = self._forward_speed(car)
        _, _, _, _, info = self.env.step(self.action())
        self.time = round(self.time + self.dt, 9)
        self._ego_accel = (self._forward_speed(car) - before) / self.dt
        self._truth = self._read_obstacles()
        crash = bool(info["crash_vehicle"] or info["crash_object"] or info["crash_building"] or info["crash_human"])
        hits = self._hits() if crash else []
        self.collisions += [(self.time, h) for h in hits]
        self.last_result = StepResult(self.time, crash, hits, bool(info["out_of_road"] or info["crash_sidewalk"]),
                                      bool(info["arrive_dest"]), self.time >= self.max_time - 1e-9)
        return self.last_result

    # --------------------------------------------------------------- extras
    @property
    def done(self) -> bool:
        """The episode ends at the goal, at a collision, off the road or when time runs out."""
        return self.last_result.done or self.last_result.off_road

    @property
    def ego(self) -> VehicleState:
        return self.get_ego_state()

    def true_obstacles(self) -> list[ObstacleState]:
        """Where every obstacle really is, without sensor noise (evaluation only)."""
        return [o.copy() for o in self._truth]

    def active_events(self) -> dict[str, str]:
        """What traffic is up to right now: obstacle id -> "sudden_brake" or "cut_in" (for videos and figures)."""
        engine = self.env.engine
        drivers = {engine.obstacle_manager.names[c.id]: engine.get_policy(c.name)
                   for c in engine.obstacle_manager.driving}
        return {i: d.event for i, d in drivers.items() if d.phase == "active"}

    def top_down(self, **kwargs) -> np.ndarray:
        """MetaDrive's top-down picture of the scene (H, W, 3)."""
        return self.env.render(mode="topdown", window=False, **kwargs)

    # ------------------------------------------------------------- reading
    @staticmethod
    def _forward_speed(car) -> float:
        return max(0.0, float(np.dot(car.velocity, car.heading)))

    def _ego_params(self, car) -> VehicleParams:
        """The car's limits, and what one unit of throttle and brake does to it."""
        force, brake = float(car.config["max_engine_force"]), float(car.config["max_brake_force"])
        step = float(self.env.config["physics_world_step_size"])
        self._per_throttle = WHEELS * force / car.MASS                      # m/s^2 at full throttle
        self._per_brake = WHEELS * brake / (car.MASS * step)                # brakes act as an impulse per step
        self._drag = WHEELS * DRAG_BRAKE / (car.MASS * step)
        base = car.FRONT_WHEELBASE + car.REAR_WHEELBASE
        return VehicleParams(length=car.LENGTH, width=car.WIDTH, wheelbase=base, lr=car.REAR_WHEELBASE,
                             max_steer=math.radians(float(car.config["max_steering"])),
                             max_accel=self._per_throttle, max_decel=min(self.config.max_decel, self._per_brake),
                             max_speed=float(car.max_speed_m_s), side_slip=SIDE_SLIP)

    def _read_obstacles(self) -> list[ObstacleState]:
        manager = self.env.engine.obstacle_manager
        out = []
        for obj in manager.static:
            car = hasattr(obj, "wheels")
            # cones and barriers report half their footprint or swap their sides: use their shape
            length, width = (obj.LENGTH, obj.WIDTH) if car else _footprint(obj)
            x, y = obj.position
            out.append(ObstacleState(manager.names[obj.id], "static", float(x), float(y), float(obj.heading_theta),
                                     0.0, 0.0, length, width, "parked_car" if car else type(obj).__name__))
        speeds = {}
        for car in manager.driving + manager.asleep:
            vid = manager.names[car.id]
            v = self._forward_speed(car)
            a = (v - self._speeds.get(vid, v)) / self.dt
            speeds[vid] = v
            x, y = car.position
            out.append(ObstacleState(vid, "vehicle", float(x), float(y), float(car.heading_theta), v, a, car.LENGTH,
                                     car.WIDTH, "car"))
        self._speeds = speeds
        return out

    def _hits(self) -> list[str]:
        """The obstacles the ego touches, nearest first (at least the nearest one)."""
        e = self.get_ego_state()
        near = sorted(self._truth, key=lambda o: math.hypot(o.x - e.x, o.y - e.y))
        ego = box_corners(e.x, e.y, e.yaw, e.length + 0.3, e.width + 0.3)
        hits = [o.id for o in near[:6] if boxes_overlap(ego, box_corners(o.x, o.y, o.yaw, o.length, o.width))]
        return hits or [o.id for o in near[:1]]


def _footprint(obj) -> tuple[float, float]:
    if type(obj).__name__ == "TrafficBarrier":
        return obj.WIDTH, obj.LENGTH          # it stands across its heading
    return 2.0 * obj.RADIUS, 2.0 * obj.RADIUS


def _make_env(cfg: MetaDriveConfig):
    """A MetaDrive environment with our obstacles instead of its default traffic."""
    try:
        from metadrive.component.map.base_map import BaseMap
        from metadrive.component.map.pg_map import MapGenerateMethod
        from metadrive.envs.metadrive_env import MetaDriveEnv
        from metadrive.obs.observation_base import DummyObservation
    except ImportError as err:
        raise ImportError("MetaDrive is not installed: pip install metadrive-simulator") from err
    from .metadrive_traffic import MIXES, ObstacleManager

    class ObstacleEnv(MetaDriveEnv):
        def set_mix(self, name: str) -> None:
            self.mix = MIXES[name]
            engine = getattr(self, "engine", None)
            if engine is not None and "obstacle_manager" in engine.managers:
                engine.obstacle_manager.mix = self.mix

        def setup_engine(self):
            super().setup_engine()
            self.engine.register_manager("obstacle_manager", ObstacleManager(self.mix, cfg.obstacles))

    by_number = isinstance(cfg.blocks, int)
    settings = dict(
        use_render=cfg.render, num_scenarios=cfg.seeds[1] - cfg.seeds[0], start_seed=cfg.seeds[0],
        traffic_density=0.0, accident_prob=0.0, horizon=None, log_level=logging.ERROR, store_map=False,
        agent_observation=DummyObservation, random_spawn_lane_index=True,
        map_config={BaseMap.GENERATE_TYPE: MapGenerateMethod.BIG_BLOCK_NUM if by_number
                    else MapGenerateMethod.BIG_BLOCK_SEQUENCE,
                    BaseMap.GENERATE_CONFIG: cfg.blocks, BaseMap.LANE_WIDTH: cfg.lane_width,
                    BaseMap.LANE_NUM: cfg.lanes, "exit_length": 50, "start_position": [0, 0]},
        # the ego ends an episode in ``MetaDriveSim.done``; these keep MetaDrive from removing the car first
        crash_vehicle_done=False, crash_object_done=False, out_of_road_done=False,
    )
    settings.update(cfg.extra)
    env = ObstacleEnv(settings)
    env.set_mix(cfg.mix)
    return env


__all__ = ["MetaDriveSim", "MetaDriveConfig"]
