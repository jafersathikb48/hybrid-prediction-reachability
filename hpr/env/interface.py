"""Simulator-agnostic interface used by screening, prediction, reachability and planning.

Any simulator (the built-in 2D one now, a MetaDrive adapter later) implements
``SimulatorInterface``. The planning loop only ever calls these methods, so
switching simulators means writing one adapter class and retuning the planner.

Typical loop (planner replans every 0.2 s, simulator steps every ``dt``)::

    sim = make_scenario("straight_sudden_brake")
    lane_map = sim.get_map()
    while not sim.done:
        state = sim.get_state()
        steer, accel = planner(state, lane_map)
        sim.apply_control(steer, accel)
        for _ in range(sim.steps_per(0.2)):
            sim.step()
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .lane_map import LaneMap
from .obstacles import ObstacleState
from .vehicle import VehicleState


@dataclass
class Goal:
    """Where the ego vehicle should go: a point, and the destination route when known."""

    x: float
    y: float
    destination_id: str | None = None
    tolerance: float = 3.0


@dataclass
class WorldState:
    """Everything the planner may observe at one instant."""

    time: float
    ego: VehicleState
    obstacles: list[ObstacleState]
    goal: Goal

    def obstacle(self, obstacle_id: str) -> ObstacleState | None:
        return next((o for o in self.obstacles if o.id == obstacle_id), None)


@dataclass
class StepResult:
    time: float
    collision: bool = False
    collided_with: list[str] = field(default_factory=list)
    off_road: bool = False
    goal_reached: bool = False
    timed_out: bool = False

    @property
    def done(self) -> bool:
        return self.collision or self.goal_reached or self.timed_out


class SimulatorInterface(ABC):
    """The four calls the rest of the system relies on, plus small helpers."""

    dt: float

    @abstractmethod
    def get_state(self) -> WorldState:
        """Current ego and obstacle states (copies; changing them does not affect the sim)."""

    @abstractmethod
    def get_map(self) -> LaneMap:
        """Lanes and possible destinations."""

    @abstractmethod
    def apply_control(self, steer: float, accel: float) -> None:
        """Set the ego command: front wheel angle (rad, + = left) and acceleration (m/s^2).

        The command is held until the next call.
        """

    @abstractmethod
    def step(self) -> StepResult:
        """Advance the simulation by ``dt`` seconds."""

    def get_ego_state(self) -> VehicleState:
        """The ego's own state only (localisation, available at every step). Controllers
        call this between planning steps; adapters may override it with something cheaper."""
        return self.get_state().ego

    def reset(self) -> WorldState:  # optional for adapters
        raise NotImplementedError

    def steps_per(self, period: float) -> int:
        """Number of ``step()`` calls that make up ``period`` seconds."""
        return max(1, round(period / self.dt))
