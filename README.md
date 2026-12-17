<div align="center">

# Hybrid Prediction-Reachability Planner

**Static and dynamic obstacle avoidance for autonomous vehicles. Safety margins are learned for each destination a nearby vehicle may take, from the prediction errors of vehicles already seen, and combined with reachability analysis to find a safe path every 0.2 s.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.10--3.13-3776AB?style=flat-square&logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square) ![SUMO](https://img.shields.io/badge/SUMO-netconvert-4CAF50?style=flat-square) [![Tests](https://img.shields.io/github/actions/workflow/status/jafersathikb48/hybrid-prediction-reachability/tests.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=Tests)](https://github.com/jafersathikb48/hybrid-prediction-reachability/actions/workflows/tests.yml) ![Status](https://img.shields.io/badge/Status-in%20development-orange?style=flat-square)

[Overview](#overview) · [Features](#features) · [Architecture](#architecture) · [Getting Started](#getting-started) · [Usage](#usage) · [Roadmap](#roadmap) · [Limitations](#limitations)

</div>

---

## Overview

A planner has to avoid parked cars and barriers, and also vehicles that brake, cut in or turn across its path. Predicting every vehicle in detail is slow, and a single fixed safety margin is either too tight for unusual drivers or too wide for normal ones.

This project screens out obstacles that cannot matter, predicts only the risky ones, and gives each likely destination of a vehicle (straight, left, right, lane change) its own safety margin. The margins are learned with adaptive conformal prediction from a memory of errors shared between vehicles that took the same kind of move, so a newly seen vehicle starts with a useful margin. Reachability analysis turns the predictions into areas to avoid, and the planner picks a safe path inside what is left.

Everything is tested on real road layouts from OpenStreetMap with reactive mixed traffic (cars, two-wheelers, auto-rickshaws, buses, trucks) and noisy sensors, and every module is measured against ground truth over hundreds of random runs.

The system is built module by module. **The environment and obstacle screening are done**; prediction, reachability, planning and evaluation are in progress (see [Roadmap](#roadmap)).

## Features

| Area | Capability |
|---|---|
| **2D simulator** | Kinematic bicycle ego car with steering, steering-rate, acceleration and speed limits; 0.05 s steps, planner every 0.2 s. |
| **Lane maps** | Four-way junction and a 3 + 1 lane road built in, plus any SUMO `.net.xml` road network. Every lane lists its destinations; turn labels come from the road shape, so left-hand (default, as in India) and right-hand traffic both work. Maps save and load as JSON. |
| **Real roads** | `scripts/osm_to_net.py` downloads an OpenStreetMap area (or reads a saved `.osm`) and converts it with SUMO `netconvert` into a lane network with junction connections. Works for any area; nine ready-made Coimbatore places cover city centres, arterial roads, an IT corridor, a highway stretch and quiet residential streets, each checked by its street names. |
| **Background traffic** | Reactive vehicles with an Indian traffic mix: car following (IDM), lane changes with safety checks, junction right-of-way, yielding to the ego, random hard braking, aggressive drivers, and respawning at map entries. Four traffic levels (light, moderate, heavy, peak) and vehicle mixes per kind of road. On large maps the traffic stays around the ego's route, so a whole district runs in real time. Each vehicle logs its true destination. |
| **Sensor model** | Position, heading, speed and acceleration noise, an 80 m range and missed detections; seeded, so runs repeat exactly. |
| **Random scenarios** | `random_scenario(map, seed)` builds a repeatable scenario: ego route, parked vehicles at the kerb, traffic and sensor noise. |
| **Scripted obstacles** | Parked cars and barriers, and vehicles with timed sudden braking, speed changes and lane changes. Each vehicle keeps its true destination for scoring later. |
| **Scenarios** | Parked car, sudden brake, cut-in, junction turns and an ego turn across oncoming traffic. |
| **Simulator interface** | Everything else uses only `get_state`, `get_map`, `apply_control` and `step`, so a 3D simulator can be added with one adapter. |
| **Reach check** | Drops obstacles that cannot reach the ego within the planning horizon, using a worst-case distance check. |
| **Risk labels** | Labels the rest static, low-risk or high-risk from time to collision along the ego's route, vehicles closing in from the side, and turning or hard braking near the ego's path. Turn rates are fitted over recent history, so sensor noise does not raise false alarms. |
| **Screening evaluation** | Replays recorded runs against ground truth (would this vehicle hit the ego if the ego kept going?) and reports caught dangers, warning time, wrongly dropped vehicles, load sent to prediction, false alarms and compute time. |
| **Motion history** | Keeps the last 3 s of every vehicle, so prediction can start the moment a vehicle becomes high-risk. |
| **Demos** | Animated GIFs and PNGs per scenario: the environment run, and the screening labels as colours plus a label timeline, on scripted scenarios or random traffic. |
| **Hardware check** | `python -m hpr.check_gpu` reports CPU cores, PyTorch and CUDA GPU (with a speed test), MetaDrive and SUMO. |

## Screenshots

| Cut-in: the turning car is high-risk (red) | Junction: only the car heading into the ego path is red |
|---|---|
| <img src="docs/images/screening-cut-in.png" alt="Straight road where a car cutting into the ego lane is labelled high-risk"> | <img src="docs/images/screening-intersection.png" alt="Four-way junction with one turning car labelled high-risk and the rest low-risk or static"> |

| Random traffic on a converted road network | Label timeline, sudden brake scenario |
|---|---|
| <img src="docs/images/screening-traffic.png" alt="Converted OpenStreetMap road with mixed traffic, one crossing vehicle labelled high-risk by time to collision"> | <img src="docs/images/screening-timeline.png" alt="Timeline showing the lead car going from low-risk to high-risk to static to low-risk"> |

**Screening measured on 200 random runs** (basic first version against the tuned version, same recordings):

<img src="docs/images/screening-evaluation.png" alt="Bar charts: dangers handled in time stay near 95 to 99 percent while vehicles sent to prediction drop from 3.06 to 0.86 per step and false alarms halve">

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.9 to 3.12 |
| Simulation and maths | NumPy |
| Road networks | OpenStreetMap, SUMO `netconvert` (`pip install eclipse-sumo`) |
| Parallel runs | `multiprocessing` |
| Plots and animation | Matplotlib, Pillow |
| Tests and CI | pytest, GitHub Actions (Windows and Linux) |
| Planned | MetaDrive (3D demo), PyTorch with CUDA (optional neural trajectory predictor) |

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
2. **Static.** Static objects, and vehicles that have stayed below 0.3 m/s for 2 s. Reachability keeps them as fixed obstacles.
3. **High-risk** if any of these hold, **low-risk** otherwise:
   - time to collision is 4 s or less: the ego follows its route at its current speed, the obstacle keeps its acceleration and its turn rate (a least-squares fit over the last 0.6 s);
   - it is moving within 1 m, or within 3 m and will be within 1 m in the next 2 s if both drive straight on (catches vehicles drifting into the ego's side; cars overtaking in the next lane keep their gap and are not flagged);
   - it is within 30 m and turning or braking harder than 3.5 m/s², and either within 6 m or its bent path comes within 3 m of the ego's path.

   A high-risk label is held for 0.6 s so prediction does not start and stop.

All thresholds are fields of `ScreeningConfig` in `hpr/screening/screener.py`; `BASIC_CONFIG` in `hpr/screening/evaluation.py` is the first version, kept for comparison.

### How screening is measured

At every planning step the ego is imagined to keep its speed along its route for 4 s. A vehicle is **dangerous** if its true future motion (from the simulator log, never shown to screening) brings it within 0.5 m of that imagined ego. A dangerous vehicle is handled correctly if it is labelled high-risk, or static when it is stopped. Results on 200 fresh random runs (seeds 100 to 124 on each of four maps, about 115 simulated minutes; thresholds were tuned on different seeds):

| Measure | Realistic sensor, basic | Realistic sensor, tuned | Perfect sensor, basic | Perfect sensor, tuned |
|---|---:|---:|---:|---:|
| Dangerous episodes handled before the conflict | 100.0% | 98.9% | 92.9% | 95.3% |
| ... handled at least 1 s before | 97.5% | 95.0% | 90.6% | 92.9% |
| Median warning time | 3.9 s | 3.9 s | 4.0 s | 4.0 s |
| Dangerous vehicles wrongly dropped | 0 | 0 | 0 | 0 |
| Vehicles sent to prediction per step | 3.06 | **0.86** | 0.68 | **0.28** |
| High-risk labels that were false alarms | 74.8% | **37.3%** | 68.7% | **42.6%** |
| Screening time per step (mean) | 2.8 ms | 4.0 ms | 10.3 ms | 11.4 ms |

The tuned version sends 72% fewer vehicles to prediction with realistic sensing and halves false alarms, at the cost of one more missed episode out of 93. With the 80 m sensor range the reach check rarely drops anything (0.5%), because at city speeds the worst-case reach is over 100 m; with unlimited range it drops 64% of checks. The full tables are written by `scripts/evaluate_screening.py`.

### Project Structure

```text
hpr/
  env/            environment: geometry, vehicle model, lane map, maps, map loader,
                  SUMO network reader, obstacles, background traffic, sensor model,
                  random scenario generator, scenarios, 2D simulator, interface,
                  rendering, reference driver (demo only, not the planner)
  screening/      obstacle screening: screener (reach check, labels, time to collision),
                  motion history, evaluation against ground truth
  prediction/     prediction and confidence (in progress)
  reachability/   adaptive reachability (planned)
  planning/       planning and control (planned)
  evaluation/     evaluation (planned)
  check_gpu.py    hardware report
examples/         environment_demo.py, screening_demo.py
scripts/          osm_to_net.py (OpenStreetMap to road network),
                  evaluate_screening.py (batch evaluation)
maps/             sample road networks (sample_grid, sample_area)
tests/            pytest suite
.github/          CI workflow
docs/images/      screenshots used in this README
```

### Design decisions and trade-offs

- **One small simulator interface:** the planning modules never touch simulator internals, which keeps modules testable on their own and makes the later 3D adapter a single class.
- **Worst-case reach check before anything else:** cheap and conservative; it only drops obstacles that physically cannot reach the ego in time.
- **Turning and hard braking count as high-risk, but only near the ego's path:** time to collision alone missed a cut-in 18 m ahead (TTC about 7 s). Flagging every manoeuvre within 30 m, though, sent turning traffic far from the ego to prediction; gating it on the bent path coming near the ego cut prediction load by more than half.
- **Measured, not guessed:** thresholds were tuned on 64 recorded runs and checked on 200 different ones. The reference driver does not use screening, so one recording can be re-scored with any setting in seconds.
- **The ego's own route, not its turn rate:** the planner knows where the ego is going, so time to collision follows the route. Extrapolating the ego's turn rate raised a false alarm for oncoming traffic in a junction turn that actually passes 6.7 m away.
- **History for every vehicle:** a few kilobytes of memory, so prediction never waits for data when a vehicle becomes risky.

## Getting Started

### Prerequisites

- Python 3.10 or newer (3.12 recommended) from [python.org](https://www.python.org/downloads/)
- No GPU is needed; an NVIDIA GPU is used, if present, by the optional neural predictor
- Optional, for converting real roads: SUMO `netconvert`, installed with `pip install eclipse-sumo`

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

Nothing to configure for the 2D simulator. Screening, traffic and scenario settings are dataclasses set in code:

```python
from hpr.screening import ScreeningConfig
from hpr.env.traffic import TrafficConfig
from hpr.env.generator import ScenarioConfig
from hpr.env.sensors import REALISTIC

screening = ScreeningConfig(horizon=4.0, ttc_high=4.0, manoeuvre_range=30.0)
scenario = ScenarioConfig(traffic=TrafficConfig(density=25, aggressive_share=0.25), sensor=REALISTIC)
```

To check the hardware (CPU cores for batch runs, CUDA GPU, MetaDrive, SUMO):

```powershell
python -m hpr.check_gpu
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
from hpr.env import ego_route, make_scenario
from hpr.screening import ObstacleScreener

sim = make_scenario("straight_cut_in")      # or random_scenario("sample_area", seed=3)
lane_map = sim.get_map()
route = ego_route(sim)
screener = ObstacleScreener(ego_params=sim.model.params)
while not sim.done:
    state = sim.get_state()
    screened = screener.update(state, route)     # obstacle screening
    # screened.for_prediction: high-risk obstacles, each with .history
    # screened.for_reachability: static and low-risk obstacles
    steer, accel = my_planner(state, lane_map)   # prediction, reachability, planning
    sim.apply_control(steer, accel)
    for _ in range(sim.steps_per(0.2)):          # replan every 0.2 s
        sim.step()
```

`sim.ground_truth()` gives each scripted or background vehicle's true destination for evaluation; the planner does not see it. `MotionHistory.as_array()` gives the last 3 s as rows of `t, x, y, yaw, v, accel`.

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
python examples\screening_demo.py --traffic sample_area --seed 3 --sensor realistic   # random traffic
python examples\screening_demo.py --traffic gandhipuram --level peak --sensor realistic  # a converted place
```

On a converted place the view follows the ego and only the roads it passes are drawn; a 40 s GIF takes one to a few minutes. Use `--no-gif` for quick runs.

Colours: **red** high-risk (goes to prediction; its recent track is drawn as dots and the reason is written above it), **green** low-risk, **dark grey** static (both go to reachability), **faded with a dashed outline** dropped.

Expected label changes (shortened):

```
intersection_ego_turn   oncoming      low-risk the whole run (passes 6.7 m from the ego's route)
intersection_turns      west_turn     low-risk -> 3.6s high-risk (TTC 1.9 s) -> 5.8s low-risk
                        oncoming_turn low-risk -> 8.8s high-risk (turning) -> 9.6s low-risk
                        parked_car    dropped -> 0.2s static -> 13.4s dropped (ego has passed)
straight_cut_in         cutter        low-risk -> 2.8s high-risk (turning) -> 3.4s low-risk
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
- `load_map(name_or_path)` in `hpr/env/map_loader.py` loads a built-in map by name, a saved `.json` map or a SUMO `.net.xml` network.
- `maps/sample_grid.net.xml` (3 x 3 grid of two-lane roads) and `maps/sample_area.net.xml` (a small hand-drawn area converted with `netconvert`) ship with the repository.

### Real roads from OpenStreetMap

```powershell
pip install eclipse-sumo
python scripts\osm_to_net.py --list                                # the ready-made places
python scripts\osm_to_net.py --preset avinashi_road_peelamedu      # download, convert and check one
python scripts\osm_to_net.py --all-presets                         # all of them (a few minutes)
python scripts\osm_to_net.py --bbox 11.018,76.995,11.032,77.015 --name my_area   # any other area
python scripts\osm_to_net.py --osm saved_area.osm --name my_area    # from a saved export
```

The network is written to `maps\<name>.net.xml` with left-hand traffic (add `--right-hand` for other countries) and loads with `load_map("maps/<name>.net.xml")`. Converted maps are not committed; each is 2 to 6 MB. For a preset the script also checks that the expected street names are in the network and warns if the box misses the place.

Ready-made places (`hpr/env/places.py`):

| Place | Roads | Traffic level | Mix |
|---|---|---|---|
| `avinashi_road_peelamedu` | busy arterial road with colleges and side streets | heavy | arterial |
| `avinashi_road_lakshmi_mills` | arterial road with a flyover and big junctions | heavy | arterial |
| `gandhipuram` | crowded city centre around the bus stands | peak | old city |
| `town_hall_ukkadam` | old city: narrow, crowded streets | peak | old city |
| `trichy_road` | arterial road with markets and signals | heavy | arterial |
| `saravanampatti` | IT corridor on Sathy Road | moderate | IT corridor |
| `airport_avinashi_road` | faster highway stretch with buses and trucks | moderate | highway |
| `race_course` | wide, calm roads around a park | light | city |
| `rs_puram` | residential streets with local shops | light | residential |

Traffic levels set the number of vehicles, their gaps and how many drive aggressively:

| Level | Vehicles per lane-km | At most | Faster than real time (container) |
|---|---|---|---|
| light | 10 | 30 | about 6x |
| moderate | 25 | 60 | about 4x |
| heavy | 45 | 80 | about 2.5x |
| peak | 60 | 100 | about 1.6x |

Any place can run at any level: `place_scenario("race_course", level="peak")`, or `--level` in the screening demo. The cap of 100 vehicles keeps peak traffic in real time on a mid-range laptop (Intel i5-12450H, 16 GB RAM; one run uses under 100 MB, and eight runs in parallel fit). A laptop on battery runs about half as fast as the figures above; plug it in and use the best-performance power mode for batch runs.

### Random traffic scenarios

```python
from hpr.env.generator import ScenarioConfig, random_scenario, sample_map
from hpr.env.sensors import REALISTIC

sim = random_scenario(sample_map("sample_area"), seed=7, config=ScenarioConfig(sensor=REALISTIC))

from hpr.env.places import place_scenario
sim = random_scenario("maps/gandhipuram.net.xml", seed=7, config=place_scenario("gandhipuram", sensor=REALISTIC))
```

The same seed always gives the same ego route, parked vehicles, traffic and sensor noise. The ego starts on one of the bigger roads of the map and mostly stays on them; traffic is spawned within 250 m of its route, replaced when it drives away, and new vehicles appear at least 90 m from the ego, out of sight around a corner rather than next to it.

### Evaluating screening

```powershell
python scripts\evaluate_screening.py              # 25 runs per map, both sensor settings, all cores
python scripts\evaluate_screening.py --runs 5     # quick check
```

Writes `results.md`, `results.json` and `results.png` to `outputs\screening_eval\`. Recording 100 runs takes about 6 to 8 minutes on 4 cores; recordings are cached, so re-scoring is quicker.

## Testing

```powershell
pytest                          # all 105 tests, about half a minute
pytest tests\test_screening.py  # screening only
```

GitHub Actions runs the suite on Windows and Linux with Python 3.10 and 3.13 on every push, and once with SUMO installed so the OpenStreetMap conversion is tested too.

The scenario tests check, for example, that the braking lead car becomes high-risk within 0.4 s of braking and that the cut-in car becomes high-risk within 0.7 s of starting to move across.

## Roadmap

| Module | Package | Status |
|---|---|---|
| Environment: 2D simulator, lane maps, scripted obstacles | `hpr/env` | **done** |
| Real roads, background traffic, sensor noise, random scenarios | `hpr/env`, `scripts` | **done** |
| Obstacle screening, measured on 200 runs | `hpr/screening` | **done** |
| Prediction and confidence: Bayesian destination update, adaptive conformal margins, shared error memory; optional neural trajectory predictor on GPU | `hpr/prediction` | next |
| Adaptive reachability: obstacle areas and the safe region | `hpr/reachability` | planned |
| Planning and control: candidate paths, pure pursuit, PID speed control, fallback | `hpr/planning` | planned |
| Evaluation: batch runs, graphs, computation time | `hpr/evaluation` | planned |

Also planned: a MetaDrive 3D demo on converted Coimbatore roads, and comparisons of the full planner with fixed-margin and pure worst-case reachability baselines.

## Limitations

- There is no planner yet, so the demos and the evaluation drive the ego with a simple reference driver that follows its lane, keeps a gap to the car ahead and never swerves.
- Screening flags a vehicle about to change lanes only once it starts to move across; a lane change that has not begun cannot be seen, and is the prediction module's job. With perfect sensing about half of the 13 imminent moving dangers in 100 runs were of this kind.
- Background vehicles occasionally overlap each other for a moment in dense traffic (long vehicles at junctions). It does not involve the ego and is rare.
- `maps/sample_area` is a hand-drawn test area, not a real place; real areas must be converted with `scripts/osm_to_net.py`, which needs internet access to the Overpass API.
- Timing figures were measured in a Linux container; the target laptop on battery was about half as fast.
- Road layouts come from OpenStreetMap, but the traffic on them is simulated: vehicle counts follow the chosen level, not measured counts for that road and hour, and traffic signals are treated as priority junctions.
- The place boxes are approximate. The street-name check catches a box that misses its place, not one that is slightly off.

## License

Released under the [MIT License](LICENSE).

## Author

**Jafer Sathik B** · [@jafersathikb48](https://github.com/jafersathikb48)
