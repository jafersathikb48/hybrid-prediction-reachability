# Hybrid prediction-reachability planner

A path planner for autonomous vehicles that avoids static and dynamic
obstacles. It learns a separate safety margin for each destination a
nearby vehicle may take (straight, left, right, lane change), using the
prediction errors of vehicles it has already observed, and combines those
margins with reachability analysis to find a safe path. The planning loop
runs every 0.2 s.

## Modules

| Module | Package | Status |
|---|---|---|
| M1 Environment: 2D simulator, lane maps, scripted obstacles | `hpr/env` | **done** |
| M2 Obstacle screening | `hpr/screening` | not started |
| M3 Prediction and confidence (shared error memory) | `hpr/prediction` | not started |
| M4 Adaptive reachability | `hpr/reachability` | not started |
| M5 Planning and control | `hpr/planning` | not started |
| M6 Evaluation | `hpr/evaluation` | not started |

## Setup on Windows

You need Python 3.9 or newer (3.11 or 3.12 recommended) from
[python.org](https://www.python.org/downloads/). No GPU is needed.

Open **PowerShell** in the repository folder and run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If PowerShell refuses to run `Activate.ps1`, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
In Command Prompt (cmd) use `.venv\Scripts\activate.bat` instead.

On Linux or macOS the same steps work with `source .venv/bin/activate`.

## Check that M1 works

**1. Run the tests** (about 3 seconds, all should pass):

```powershell
pytest
```

**2. Run the demo.** This drives the ego car through every scenario with a
simple reference driver and writes a PNG and an animated GIF per scenario
to `outputs\` (takes about a minute, mostly GIF writing):

```powershell
python examples\m1_demo.py
```

Expected console output, one line per scenario:

```
intersection_ego_turn    sim time  10.8 s | goal reached                 | min gap  6.06 m | ...
intersection_turns       sim time  15.4 s | goal reached                 | min gap  1.70 m | ...
straight_cut_in          sim time  21.4 s | goal reached                 | min gap  1.70 m | ...
straight_static          sim time  25.0 s | time limit reached           | min gap  2.50 m | ...
straight_sudden_brake    sim time  27.6 s | goal reached                 | min gap  4.62 m | ...
```

`straight_static` ends at the time limit on purpose: the reference driver
cannot change lanes, so it stops behind the parked car. Steering around it
is M5's job. A "min gap" of 1.70 m is a vehicle passing in the next lane.

Other options:

```powershell
python examples\m1_demo.py --scenario straight_cut_in --show   # live window
python examples\m1_demo.py --map-only                          # maps with destinations
python examples\m1_demo.py --traffic-side right                # right-hand traffic
python examples\m1_demo.py --no-gif                            # PNGs only, fast
```

**What to look for in the GIFs**

* `straight_sudden_brake`: the orange lead car brakes hard at 4 s; the blue
  ego car slows and stops behind it, then follows when it drives off at 9 s.
* `straight_cut_in`: the car in the next lane moves into the ego lane at
  2.5 s; the ego car drops back.
* `intersection_turns`: cars cross, turn across the ego path and turn away
  while the ego car goes straight through.
* `intersection_ego_turn`: the ego car takes the turn across oncoming traffic.
* The ego box turns red if it ever collides.

## Scenarios

| Name | Map | What happens |
|---|---|---|
| `straight_static` | 3 + 1 lane road | parked car in the ego lane, barrier in the next lane |
| `straight_sudden_brake` | 3 + 1 lane road | lead car brakes at 7 m/s² to a stop |
| `straight_cut_in` | 3 + 1 lane road | slower car cuts in from the next lane |
| `intersection_turns` | 4-way junction | crossing, turning-across and turning-away traffic |
| `intersection_ego_turn` | 4-way junction | ego turns across oncoming traffic |

Maps default to **left-hand traffic** (as on Indian roads). Pass
`traffic_side="right"` to any map or scenario for right-hand traffic. Turn
labels are worked out from the road geometry, so they are correct either way.

## Simulator interface

M2 to M5 only use these four calls, defined in `hpr/env/interface.py`, so a
MetaDrive adapter can replace the 2D simulator later without touching them.

| Call | Returns / does |
|---|---|
| `get_state()` | `WorldState`: time, ego `VehicleState`, list of `ObstacleState` (position, heading, speed, acceleration, size), goal |
| `get_map()` | `LaneMap`: lanes (centrelines, widths, neighbours, successors) and the possible destinations from each lane |
| `apply_control(steer, accel)` | front-wheel angle in rad (+ is left) and acceleration in m/s²; held until changed |
| `step()` | advances by `dt` (0.05 s) and returns a `StepResult` (collision, off road, goal reached, timed out) |

```python
from hpr.env import make_scenario

sim = make_scenario("straight_cut_in")
lane_map = sim.get_map()
while not sim.done:
    state = sim.get_state()
    steer, accel = my_planner(state, lane_map)   # M5 goes here
    sim.apply_control(steer, accel)
    for _ in range(sim.steps_per(0.2)):          # replan every 0.2 s
        sim.step()
```

Each scripted vehicle also records its true destination
(`sim.ground_truth()`), which M6 will use to score M3's predictions. The
planner does not see it.

## Maps

* `four_way_intersection()`: arms N, E, S, W; each incoming lane has
  `straight`, `left` and `right` destinations, e.g. `S_in_0:right`.
* `straight_road()`: three lanes one way and one the other; each lane has
  `straight` plus `lane_change_left` / `lane_change_right` where a
  neighbour exists.
* `load_map(name_or_path)` in `hpr/env/map_loader.py` loads a built-in map
  by name or a saved `.json` map. It is also the hook for real roads: maps
  exported from OpenStreetMap and converted with SUMO `netconvert` to a
  `.net.xml` file will get a loader there (planned, not built yet).

## Repository layout

```
hpr/
  env/            M1: geometry, vehicle model, lane map, maps, obstacles,
                  scenarios, 2D simulator, interface, rendering,
                  reference driver (demo only, not the planner)
  screening/      M2
  prediction/     M3
  reachability/   M4
  planning/       M5
  evaluation/     M6
examples/m1_demo.py
tests/
```
