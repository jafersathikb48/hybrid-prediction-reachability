"""Hybrid reinforcement learning and prediction-reachability for autonomous vehicles.

Sub-packages:

* ``hpr.rl``           - the learning agent, its safety shield, training and testing
* ``hpr.env``          - environment (MetaDrive, 2D simulator, lane maps, traffic)
* ``hpr.screening``    - obstacle screening
* ``hpr.prediction``   - prediction and learned margins (shared error memory)
* ``hpr.reachability`` - adaptive reachability
* ``hpr.planning``     - route geometry, controllers, search-based planner
* ``hpr.evaluation``   - closed-loop comparison of the planner's variants
* ``hpr.benchmarks``   - prediction on recorded traffic (Argoverse 2)
* ``hpr.video``        - films of recorded drives
"""

__version__ = "0.1.0"
