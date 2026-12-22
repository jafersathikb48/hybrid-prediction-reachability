"""Where the learning environment gets its episodes from.

A scenario source starts the episode of a seed and an obstacle mix and hands
back the simulator (``hpr.env.SimulatorInterface``). The learning environment
knows nothing else about the simulator, so another one only needs another
source. Sources hold settings only until the first episode, so they can be
sent to worker processes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

MIX_NAMES = ("only_static", "mostly_static", "mostly_dynamic", "only_dynamic")


def dense_traffic():
    """The harder test: up to twice as many obstacles as in training, and fewer crossing drivers
    that give way. No method is trained or adjusted on it."""
    from hpr.env.metadrive_sim import MetaDriveConfig
    from hpr.env.metadrive_traffic import ObstacleConfig
    return MetaDriveConfig(obstacles=ObstacleConfig(spacing=12.0, static_gap=14.0, polite_share=0.25))


@dataclass
class MetaDriveScenarios:
    """MetaDrive's random roads with the obstacle mixes of ``hpr.env.metadrive_traffic``.

    MetaDrive reuses vehicles and its physics world, so an episode differs a little with what was
    driven before it. With ``fresh`` the simulator is rebuilt for every episode, which then only
    depends on its seed and mix: slower to start, and what tests need."""

    config: object | None = None             # hpr.env.metadrive_sim.MetaDriveConfig
    fresh: bool = False
    _sim: object = field(default=None, repr=False)

    def start(self, seed: int, mix: str):
        if self.fresh:
            self.close()
        if self._sim is None:
            from hpr.env.metadrive_sim import MetaDriveSim
            self._sim = MetaDriveSim(self.config)
        self._sim.load(seed, mix)
        return self._sim

    def close(self) -> None:
        if self._sim is not None:
            self._sim.close()
            self._sim = None


@dataclass
class BuiltInScenarios:
    """The built-in 2D simulator's random traffic, for trying things out without MetaDrive.

    The mixes only differ in how dense the traffic is and how many vehicles are parked at the kerb.
    """

    maps: tuple = ("straight_road", "sample_grid")
    config: object | None = None             # hpr.env.ScenarioConfig
    _loaded: dict = field(default_factory=dict, repr=False)

    # vehicles per km of lane, parked vehicles
    TRAFFIC = {"only_static": (0.0, 12), "mostly_static": (6.0, 8), "mostly_dynamic": (18.0, 4),
               "only_dynamic": (25.0, 0)}

    def start(self, seed: int, mix: str):
        from hpr.env.generator import ScenarioConfig, random_scenario, sample_map
        from hpr.env.map_loader import BUILTIN_MAPS, load_map
        name = self.maps[seed % len(self.maps)]
        if name not in self._loaded:
            self._loaded[name] = load_map(name if name in BUILTIN_MAPS else sample_map(name))
        density, parked = self.TRAFFIC[mix]
        base = self.config or ScenarioConfig()
        cfg = replace(base, parked=parked, traffic=replace(base.traffic, density=density, max_vehicles=16,
                                                            focus_radius=120.0, respawn_clearance=60.0))
        return random_scenario(self._loaded[name], seed, cfg)

    def close(self) -> None:
        pass


__all__ = ["MIX_NAMES", "MetaDriveScenarios", "BuiltInScenarios", "dense_traffic"]
