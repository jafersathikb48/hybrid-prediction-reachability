"""Evaluation: the hybrid method against its baselines over many closed-loop drives.

* ``methods.py``  the method and the baselines (constant velocity, worst case,
                  single margin, no error sharing, no screening)
* ``runner.py``   one drive with one method, scored
* ``summary.py``  rates with 95% intervals, drive-by-drive comparison, the report
* ``plots.py``    charts

Run it with ``scripts/evaluate_methods.py``.
"""

from .methods import METHODS, Method
from .plots import plot_all
from .runner import AREA_STEPS, DriveResult, build_stack, run_drive
from .summary import paired, report, summarise, summarise_all, wilson

__all__ = ["METHODS", "Method", "DriveResult", "run_drive", "build_stack", "AREA_STEPS", "summarise",
           "summarise_all", "paired", "report", "wilson", "plot_all"]
