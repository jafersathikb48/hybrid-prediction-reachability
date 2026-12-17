"""Hybrid prediction-reachability planner for autonomous vehicles.

Sub-packages, one per module of the planning loop:

* ``hpr.env``          - M1 environment (2D simulator, lane maps, scripted obstacles)
* ``hpr.screening``    - M2 obstacle screening
* ``hpr.prediction``   - M3 prediction and confidence (shared error memory)
* ``hpr.reachability`` - M4 adaptive reachability
* ``hpr.planning``     - M5 planning and control
* ``hpr.evaluation``   - M6 evaluation
"""

__version__ = "0.1.0"
