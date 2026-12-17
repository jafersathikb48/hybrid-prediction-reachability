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
| M2 Obstacle screening | `hpr/screening` | **done** |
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

## Check that M2 works

M2 (obstacle screening) runs once per planning loop on the output of
`get_state()`. It drops obstacles that cannot reach the ego within the
planning horizon, labels the rest **static**, **low-risk** or **high-risk**,
and keeps a short motion history for every moving vehicle.

**1. Run the tests** (`pytest` runs M1 and M2 together, 55 tests):

```powershell
pytest tests\test_screening.py
```

**2. Run the demo.** It drives every scenario as the M1 demo does, screens
every 0.2 s and writes, per scenario, a GIF with each obstacle coloured by
its label and a timeline PNG of the labels (about a minute and a half):

```powershell
python examples\m2_demo.py
```

Colours: **red** high-risk (goes to M3; its recent track is drawn as dots
and the reason is written above it), **green** low-risk, **dark grey**
static (both go to M4), **faded with a dashed outline** dropped. The title
shows how many obstacles go to M3 and M4 at that moment.

The console prints when each obstacle changes label. Expected (shortened):

```
intersection_ego_turn   oncoming   low-risk -> 3.6s high-risk (TTC 1.9 s) -> 5.0s low-risk
intersection_turns      west_turn  low-risk -> 3.6s high-risk (TTC 1.9 s) -> 6.8s low-risk
                        oncoming_turn low-risk -> 8.8s high-risk (turning) -> 12.4s low-risk
                        parked_car dropped -> 0.2s static -> 13.4s dropped (ego has passed)
straight_cut_in         cutter     low-risk -> 2.8s high-risk (turning) -> 6.0s low-risk
straight_static         barrier    dropped the whole run (ego stops behind the parked car)
                        oncoming   dropped -> 2.6s low-risk
straight_sudden_brake   lead       low-risk -> 4.2s high-risk (TTC 3.5 s, braking hard)
                                   -> 7.8s static (stopped for 2 s) -> 9.2s low-risk
```

**What to look for**

* `m2_straight_sudden_brake.gif`: the lead car turns red the moment it
  brakes at 4 s, grey once it has stood still for 2 s, and green when it
  drives away.
* `m2_straight_cut_in.gif`: the cutter turns red as soon as it starts moving
  across at about 2.8 s; the car overtaking in the far lane stays green.
* `m2_intersection_turns.gif`: cars turn red only when they head into the
  ego's path; the parked car is faded until the ego gets close.
* `m2_straight_static.gif`: the barrier and the oncoming car start faded
  (too far to matter within 4 s).

Other options:

```powershell
python examples\m2_demo.py --scenario straight_cut_in --show   # live window
python examples\m2_demo.py --no-gif                            # timelines only, fast
python examples\m2_demo.py --horizon 3 --ttc-high 3            # try other thresholds
```

### How M2 decides

1. **Reach check.** Within the horizon (4 s) the ego can cover at most
   `d_ego` and the obstacle at most `d_obs` (current speed, full
   acceleration, speed cap). If the gap between the two bodies is larger
   than `d_ego + d_obs + 2 m`, they cannot meet and the obstacle is dropped.
2. **Static.** Static objects, and vehicles that have stayed below 0.3 m/s
   for 2 s.
3. **High-risk** if time to collision is 4 s or less, or it is moving within
   1 m, or it is within 30 m and turning (lane change, junction turn) or
   braking harder than 3.5 m/s². A high-risk label is held for 1 s.
   **Low-risk** otherwise.

Time to collision assumes the ego keeps its speed and turn rate and the
obstacle keeps its acceleration and turn rate (taken from its history).
Every obstacle is rechecked on every call. All thresholds are fields of
`ScreeningConfig` in `hpr/screening/screener.py`.

```python
from hpr.screening import ObstacleScreener, ScreeningConfig

screener = ObstacleScreener(ScreeningConfig(horizon=4.0, ttc_high=4.0),
                            ego_params=sim.model.params)
result = screener.update(sim.get_state())     # once per planning loop
result.to_m3        # high-risk obstacles, each with .history (MotionHistory)
result.to_m4        # static and low-risk obstacles
result.labels       # {"lead": "high_risk", ...}
result.get("lead").ttc, result.get("lead").reason
```

`MotionHistory.as_array()` gives the last 3 s as rows of
`t, x, y, yaw, v, accel`. Histories are kept for dropped vehicles too, so
M3 has data the moment a vehicle becomes high-risk.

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
  screening/      M2: screener (reach check, labels, time to collision),
                  motion history
  prediction/     M3
  reachability/   M4
  planning/       M5
  evaluation/     M6
examples/m1_demo.py, examples/m2_demo.py
tests/
```
