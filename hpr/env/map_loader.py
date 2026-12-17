"""Map loading hook.

Every map, built-in or loaded from a file, ends up as a ``LaneMap``. Add new
formats by registering a loader for a file extension::

    @register_loader(".net.xml")
    def load_sumo(path, **kwargs) -> LaneMap: ...

Planned: real roads (PSG Tech area, Avinashi Road) exported from
OpenStreetMap and converted once with SUMO ``netconvert`` into a ``.net.xml``
lane network. A SUMO loader will read lane shapes and connections from that
file, build ``Lane`` objects and derive destinations with ``classify_turn``,
exactly as ``maps.four_way_intersection`` does. It is not built yet.
"""

from __future__ import annotations

from typing import Callable

from . import maps
from .lane_map import LaneMap

_LOADERS: dict[str, Callable[..., LaneMap]] = {}

BUILTIN_MAPS: dict[str, Callable[..., LaneMap]] = {
    "four_way_intersection": maps.four_way_intersection,
    "straight_road": maps.straight_road,
}


def register_loader(extension: str):
    """Decorator that registers a loader function for files ending in ``extension``."""
    def wrap(fn: Callable[..., LaneMap]) -> Callable[..., LaneMap]:
        _LOADERS[extension.lower()] = fn
        return fn
    return wrap


@register_loader(".json")
def _load_json(path: str, **_: object) -> LaneMap:
    return LaneMap.load_json(path)


@register_loader(".net.xml")
def _load_sumo(path: str, **_: object) -> LaneMap:
    raise NotImplementedError(
        "SUMO .net.xml loading is planned but not implemented yet. "
        "Convert OpenStreetMap data with netconvert, then add the parser here.")


def load_map(source: str, **kwargs) -> LaneMap:
    """Load a map by built-in name (``"straight_road"``) or by file path."""
    if source in BUILTIN_MAPS:
        return BUILTIN_MAPS[source](**kwargs)
    lower = source.lower()
    # longest extension first so ".net.xml" wins over ".xml"
    for ext in sorted(_LOADERS, key=len, reverse=True):
        if lower.endswith(ext):
            return _LOADERS[ext](source, **kwargs)
    raise ValueError(f"no map loader for {source!r}; known: {sorted(BUILTIN_MAPS) + sorted(_LOADERS)}")
