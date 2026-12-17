<div align="center">

# Hybrid Prediction-Reachability Planner

**Static and dynamic obstacle avoidance for autonomous vehicles. Safety margins are learned for each destination a nearby vehicle may take, from the prediction errors of vehicles already seen, and combined with reachability analysis to find a safe path every 0.2 s.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.9--3.12-3776AB?style=flat-square&logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square) ![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white) ![Status](https://img.shields.io/badge/Status-in%20development-orange?style=flat-square)

[Overview](#overview) · [Features](#features) · [Architecture](#architecture) · [Getting Started](#getting-started) · [Usage](#usage) · [Roadmap](#roadmap) · [Limitations](#limitations)

</div>

---

## Overview

A planner has to avoid parked cars and barriers, and also vehicles that brake, cut in or turn across its path. Predicting every vehicle in detail is slow, and a single fixed safety margin is either too tight for unusual drivers or too wide for normal ones.

This project screens out obstacles that cannot matter, predicts only the risky ones, and gives each likely destination of a vehicle (straight, left, right, lane change) its own safety margin. The margins are learned with adaptive conformal prediction from a memory of errors shared between vehicles that took the same kind of move, so a newly seen vehicle starts with a useful margin. Reachability analysis turns the predictions into areas to avoid, and the planner picks a safe path inside what is left.

The system is built module by module. **The environment and obstacle screening are done**; prediction, reachability, planning and evaluation are in progress (see [Roadmap](#roadmap)).

## Features

| Area | Capability |
|---|---|
| **2D simulator** | Kinematic bicycle ego car with steering, steering-rate, acceleration and speed limits; 0.05 s steps, planner every 0.2 s. |
| **Lane maps** | Four-way junction and a 3 + 1 lane road. Every lane lists its destinations; turn labels come from the road shape, so left-hand (default, as in India) and right-hand traffic both work. Maps save and load as JSON. |
| **Scripted obstacles** | Parked cars and barriers, and vehicles with timed sudden braking, speed changes and lane changes. Each vehicle keeps its true destination for scoring later. |
| **Scenarios** | Parked car, sudden brake, cut-in, junction turns and an ego turn across oncoming traffic. |
| **Simulator interface** | Everything else uses only `get_state`, `get_map`, `apply_control` and `step`, so a 3D simulator can be added with one adapter. |
| **Reach check** | Drops obstacles that cannot reach the ego within the planning horizon, using a worst-case distance check. |
| **Risk labels** | Labels the rest static, low-risk or high-risk from time to collision and recent motion (turning, hard braking). Every obstacle is rechecked on every loop. |
| **Motion history** | Keeps the last 3 s of every vehicle, so prediction can start the moment a vehicle becomes high-risk. |
| **Demos** | Animated GIFs and PNGs per scenario: the environment run, and the screening labels as colours plus a label timeline. |

## Screenshots

| Cut-in: the turning car is high-risk (red) | Junction: only the car heading into the ego path is red |
|---|---|
| <img src="docs/images/screening-cut-in.png" alt="Straight road where a car cutting into the ego lane is labelled high-risk"> | <img src="docs/images/screening-intersection.png" alt="Four-way junction with one turning car labelled high-risk and the rest low-risk or static"> |

| Label timeline, sudden brake scenario | Junction map with the destinations from one lane |
|---|---|
| <img src="docs/images/screening-timeline.png" alt="Timeline showing the lead car going from low-risk to high-risk to static to low-risk"> | <img src="docs/images/map-four-way-intersection.png" alt="Four-way junction map with the straight, left and right destinations of the south lane"> |

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.9 to 3.12 |
| Simulation and maths | NumPy |
| Plots and animation | Matplotlib, Pillow |
| Tests | pytest |
| Planned | MetaDrive (3D demo), SUMO `netconvert` (OpenStreetMap roads to lane networks) |

## Architecture

```mermaid
flowchart LR
  ENV[Environment] -->|states| SCR[Obstacle screening]
  SCR -->|high-risk + history| PRED[Prediction and margins]
  SCR -->|static + low-risk| REACH[Adaptive reachability]
  ENV -->|lane map| PRED
  PRED -->|destinations, paths, margins| REACH
  REACH -->|safe region| PLAN[Planning and control]
  PLAN -->|steering, acceleration| ENV
  ENV & SCR & PRED & REACH & PLAN -.->|logs, timing| EVAL[Evaluation]
```

### How screening decides

1. **Reach check.** Within the horizon (4 s) the ego can cover at most `d_ego` and the obstacle at most `d_obs` (current speed, full acceleration, speed cap). If the gap between the two bodies is larger than `d_ego + d_obs + 2 m`, they cannot meet and the obstacle is dropped.
2. **Static.** Static objects, and vehicles that have stayed below 0.3 m/s for 2 s.
3. **High-risk** if time to collision is 4 s or less, or it is moving within 1 m, or it is within 30 m and turning (lane change, junction turn) or braking harder than 3.5 m/s². A high-risk label is held for 1 s. **Low-risk** otherwise.

Time to collision assumes the ego keeps its speed and turn rate and the obstacle keeps its acceleration and turn rate (taken from its history). All thresholds are fields of `ScreeningConfig` in `hpr/screening/screener.py`.

### Project Structure

```text
hpr/
  env/            environment: geometry, vehicle model, lane map, maps, map loader,
                  obstacles, scenarios, 2D simulator, interface, rendering,
                  reference driver (demo only, not the planner)
  screening/      obstacle screening: screener (reach check, labels, time to collision),
                  motion history
  prediction/     prediction and confidence (in progress)
  reachability/   adaptive reachability (planned)
  planning/       planning and control (planned)
  evaluation/     evaluation (planned)
examples/         environment_demo.py, screening_demo.py
tests/            pytest suite
docs/images/      screenshots used in this README
```

### Design decisions and trade-offs

- **One small simulator interface:** the planning modules never touch simulator internals, which keeps modules testable on their own and makes the later 3D adapter a single class.
- **Worst-case reach check before anything else:** cheap and conservative; it only drops obstacles that physically cannot reach the ego in time.
- **Turning and hard braking count as high-risk:** time to collision alone missed a cut-in 18 m ahead (TTC about 7 s), which is exactly when prediction is needed.
- **History for every vehicle:** a few kilobytes of memory, so prediction never waits for data when a vehicle becomes risky.

## Getting Started

### Prerequisites

- Python 3.9 or newer (3.11 or 3.12 recommended) from [python.org](https://www.python.org/downloads/)
- No GPU is needed

### Installation

Open **PowerShell** in the folder where you keep projects:

```powershell
git clone https://github.com/jafersathikb48/hybrid-prediction-reachability.git
cd hybrid-prediction-reachability
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again. In Command Prompt use `.venv\Scripts\activate.bat`. On Linux or macOS use `source .venv/bin/activate`.

### Configuration

Nothing to configure for the 2D simulator. Screening thresholds are set in code:

```python
from hpr.screening import ScreeningConfig
config = ScreeningConfig(horizon=4.0, ttc_high=4.0, manoeuvre_range=30.0)
```

## Usage

### Simulator interface

| Call | Returns / does |
|---|---|
| `get_state()` | `WorldState`: time, ego `VehicleState`, list of `ObstacleState` (position, heading, speed, acceleration, size), goal |
| `get_map()` | `LaneMap`: lanes (centrelines, widths, neighbours, successors) and the possible destinations from each lane |
| `apply_control(steer, accel)` | front-wheel angle in rad (+ is left) and acceleration in m/s²; held until changed |
| `step()` | advances by `dt` (0.05 s) and returns a `StepResult` (collision, off road, goal reached, timed out) |

```python
from hpr.env import make_scenario
from hpr.screening import ObstacleScreener

sim = make_scenario("straight_cut_in")
lane_map = sim.get_map()
screener = ObstacleScreener(ego_params=sim.model.params)
while not sim.done:
    state = sim.get_state()
    screened = screener.update(state)            # obstacle screening
    # screened.for_prediction: high-risk obstacles, each with .history
    # screened.for_reachability: static and low-risk obstacles
    steer, accel = my_planner(state, lane_map)   # prediction, reachability, planning
    sim.apply_control(steer, accel)
    for _ in range(sim.steps_per(0.2)):          # replan every 0.2 s
        sim.step()
```

`sim.ground_truth()` gives each scripted vehicle's true destination for evaluation; the planner does not see it. `MotionHistory.as_array()` gives the last 3 s as rows of `t, x, y, yaw, v, accel`.

### Environment demo

Drives the ego through every scenario with a simple reference driver and writes a PNG and a GIF per scenario to `outputs\` (about a minute):

```powershell
python examples\environment_demo.py
python examples\environment_demo.py --scenario straight_cut_in --show   # live window
python examples\environment_demo.py --map-only                          # maps with destinations
python examples\environment_demo.py --traffic-side right                # right-hand traffic
python examples\environment_demo.py --no-gif                            # PNGs only, fast
```

Expected console output:

```
intersection_ego_turn    sim time  10.8 s | goal reached                 | min gap  6.06 m | ...
intersection_turns       sim time  15.4 s | goal reached                 | min gap  1.70 m | ...
straight_cut_in          sim time  21.4 s | goal reached                 | min gap  1.70 m | ...
straight_static          sim time  25.0 s | time limit reached           | min gap  2.50 m | ...
straight_sudden_brake    sim time  27.6 s | goal reached                 | min gap  4.62 m | ...
```

`straight_static` ends at the time limit on purpose: the reference driver cannot change lanes, so it stops behind the parked car (steering around it is the planner's job). A min gap of 1.70 m is a vehicle passing in the next lane. In the GIFs the ego is blue, other vehicles orange, static objects grey, and the ego turns red if it collides.

### Screening demo

Screens every 0.2 s in every scenario and writes, per scenario, a GIF with obstacles coloured by label and a timeline PNG (about a minute and a half):

```powershell
python examples\screening_demo.py
python examples\screening_demo.py --scenario straight_cut_in --show   # live window
python examples\screening_demo.py --no-gif                            # timelines only, fast
python examples\screening_demo.py --horizon 3 --ttc-high 3            # try other thresholds
```

Colours: **red** high-risk (goes to prediction; its recent track is drawn as dots and the reason is written above it), **green** low-risk, **dark grey** static (both go to reachability), **faded with a dashed outline** dropped.

Expected label changes (shortened):

```
intersection_ego_turn   oncoming      low-risk -> 3.6s high-risk (TTC 1.9 s) -> 5.0s low-risk
intersection_turns      west_turn     low-risk -> 3.6s high-risk (TTC 1.9 s) -> 6.8s low-risk
                        oncoming_turn low-risk -> 8.8s high-risk (turning) -> 12.4s low-risk
                        parked_car    dropped -> 0.2s static -> 13.4s dropped (ego has passed)
straight_cut_in         cutter        low-risk -> 2.8s high-risk (turning) -> 6.0s low-risk
straight_static         barrier       dropped the whole run (ego stops behind the parked car)
straight_sudden_brake   lead          low-risk -> 4.2s high-risk (TTC 3.5 s, braking hard)
                                      -> 7.8s static (stopped for 2 s) -> 9.2s low-risk
```

### Scenarios

| Name | Map | What happens |
|---|---|---|
| `straight_static` | 3 + 1 lane road | parked car in the ego lane, barrier in the next lane |
| `straight_sudden_brake` | 3 + 1 lane road | lead car brakes at 7 m/s² to a stop at 4 s, drives off at 9 s |
| `straight_cut_in` | 3 + 1 lane road | slower car cuts in from the next lane at 2.5 s |
| `intersection_turns` | 4-way junction | crossing, turning-across and turning-away traffic |
| `intersection_ego_turn` | 4-way junction | ego turns across oncoming traffic |

### Maps

- `four_way_intersection()`: arms N, E, S, W; each incoming lane has `straight`, `left` and `right` destinations, e.g. `S_in_0:right`.
- `straight_road()`: three lanes one way and one the other; each lane has `straight` plus `lane_change_left` / `lane_change_right` where a neighbour exists.
- `load_map(name_or_path)` in `hpr/env/map_loader.py` loads a built-in map by name or a saved `.json` map. It is also the hook for real roads (see [Roadmap](#roadmap)).

## Testing

```powershell
pytest                          # all 55 tests, a few seconds
pytest tests\test_screening.py  # screening only
```

The scenario tests check, for example, that the braking lead car becomes high-risk within 0.4 s of braking and that the cut-in car becomes high-risk within 0.7 s of starting to move across.

## Roadmap

| Module | Package | Status |
|---|---|---|
| Environment: 2D simulator, lane maps, scripted obstacles | `hpr/env` | **done** |
| Obstacle screening | `hpr/screening` | **done** |
| Prediction and confidence: Bayesian destination update, adaptive conformal margins, shared error memory | `hpr/prediction` | next |
| Adaptive reachability: obstacle areas and the safe region | `hpr/reachability` | planned |
| Planning and control: candidate paths, pure pursuit, PID speed control, fallback | `hpr/planning` | planned |
| Evaluation: batch runs, graphs, computation time | `hpr/evaluation` | planned |

Also planned: real roads in Coimbatore, such as Avinashi Road, exported from OpenStreetMap and converted with SUMO `netconvert` to a `.net.xml` lane network read by `load_map`, and a MetaDrive 3D demo on the same roads.

## Limitations

- Only the environment and screening exist so far; there is no planner yet, so the demos use a simple reference driver that follows its lane and never swerves.
- Scenarios are scripted test cases on two synthetic maps; real road maps are not loaded yet (the `.net.xml` loader is a stub).
- Time to collision uses constant turn rate and acceleration, which is only a rough guess of where a vehicle goes; the full prediction is the prediction module's job.
- Screening thresholds were set by hand on these five scenarios and have not been tuned on wider data.
- Obstacle states come straight from the simulator, with no sensor noise.
- Computation times (about 0.5 to 1 ms per screening call) were measured in a Linux container, not on the target laptop.

## License

Released under the [MIT License](LICENSE).

## Author

**Jafer Sathik B** · [@jafersathikb48](https://github.com/jafersathikb48)
