"""Hybrid prediction-reachability planner for autonomous vehicles.

Sub-packages, one per module of the planning loop:

* ``hpr.env``          - environment (2D simulator, lane maps, scripted obstacles)
* ``hpr.screening``    - obstacle screening
* ``hpr.prediction``   - prediction and confidence (shared error memory)
* ``hpr.reachability`` - adaptive reachability
* ``hpr.planning``     - planning and control
* ``hpr.evaluation``   - evaluation
"""

__version__ = "0.1.0"
