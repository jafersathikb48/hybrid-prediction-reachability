"""M1 Environment: 2D simulator with a kinematic bicycle ego vehicle,
lane maps with destinations, and scripted static and dynamic obstacles.

The rest of the system talks to it only through ``SimulatorInterface``
(``get_state``, ``get_map``, ``apply_control``, ``step``).
"""

from .geometry import Path

__all__ = [
    "Path",
]
