<div align="center">

# Hybrid Prediction-Reachability Planner

**Static and dynamic obstacle avoidance for autonomous vehicles. Safety margins are learned for each destination a nearby vehicle may take, from the prediction errors of vehicles already seen, and combined with reachability analysis to find a safe path and speed every 0.2 s.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.10--3.13-3776AB?style=flat-square&logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square) ![SUMO](https://img.shields.io/badge/SUMO-netconvert-4CAF50?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-optional-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) [![Tests](https://img.shields.io/github/actions/workflow/status/jafersathikb48/hybrid-prediction-reachability/tests.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=Tests)](https://github.com/jafersathikb48/hybrid-prediction-reachability/actions/workflows/tests.yml) ![Status](https://img.shields.io/badge/Status-in%20development-orange?style=flat-square)

[Overview](#overview) · [Features](#features) · [Architecture](#architecture) · [Getting Started](#getting-started) · [Usage](#usage) · [Limitations](#limitations)

</div>

---

## Overview

A planner has to avoid parked cars and barriers, and also vehicles that brake, cut in or turn across its path. Predicting every vehicle in detail is slow, and a single fixed safety margin is either too tight for unusual drivers or too wide for normal ones.

This project screens out obstacles that cannot matter, predicts only the risky ones, and gives each likely destination of a vehicle (straight, left, right, lane change) its own safety margin. The margins are learned with adaptive conformal prediction from a memory of errors shared between vehicles that took the same kind of move, so a newly seen vehicle starts with a useful margin. Reachability analysis turns the predictions into areas to avoid, and the planner picks a safe path inside what is left.

Everything is tested on real road layouts from OpenStreetMap with reactive mixed traffic (cars, two-wheelers, auto-rickshaws, buses, trucks) and noisy sensors, and every module is measured against ground truth over hundreds of random runs.

The system is built module by module. **The environment, obstacle screening, prediction, reachability and planning are built and measured**, so the ego drives itself through random traffic with the whole system in the loop. `scripts/evaluate_methods.py` compares the whole system with fixed-margin, constant-velocity and pure worst-case baselines over many closed-loop drives.

## Features

| Area | Capability |
|---|---|
| **2D simulator** | Kinematic bicycle ego car with steering, steering-rate, acceleration and speed limits; 0.05 s steps, planner every 0.2 s. |
| **MetaDrive (3D physics)** | The same system drives in MetaDrive: roads from its random block generator (curves, junctions, T-junctions), Bullet physics at 0.02 s steps, and a new road for every seed. Its road network is read into the same lane map as every other road, so no other module changes. |
| **Obstacle mixes** | Four mixes in MetaDrive: only static, mostly static, mostly dynamic and only dynamic. Static obstacles are broken-down cars, barriers and rows of cones, half of them in the ego's lane; moving vehicles drive along, brake suddenly, cut in or enter junctions from another arm, and half of those crossing do not give way. A seed and a mix always give the same episode. |
| **Lane maps** | Four-way junction and a 3 + 1 lane road built in, plus any SUMO `.net.xml` road network. Every lane lists its destinations; turn labels come from the road shape, so left-hand (default, as in India) and right-hand traffic both work. Maps save and load as JSON. |
| **Real roads** | `scripts/osm_to_net.py` downloads an OpenStreetMap area (or reads a saved `.osm`) and converts it with SUMO `netconvert` into a lane network with junction connections. Works for any area; nine ready-made Coimbatore places cover city centres, arterial roads, an IT corridor, a highway stretch and quiet residential streets, each checked by its street names. |
| **Background traffic** | Reactive vehicles with an Indian traffic mix: car following (IDM), lane changes with safety checks, junction right-of-way, yielding to the ego, random hard braking, aggressive drivers, and respawning at map entries. Four traffic levels (light, moderate, heavy, peak) and vehicle mixes per kind of road. On large maps the traffic stays around the ego's route, so a whole district runs in real time. Each vehicle logs its true destination. |
| **Sensor model** | Position, heading, speed and acceleration noise, an 80 m range and missed detections; seeded, so runs repeat exactly. |
| **Random scenarios** | `random_scenario(map, seed)` builds a repeatable scenario: ego route, parked vehicles at the kerb, traffic and sensor noise. |
| **Scripted obstacles** | Parked cars and barriers, and vehicles with timed sudden braking, speed changes and lane changes. Each vehicle keeps its true destination for scoring later. |
| **Scenarios** | Parked car, sudden brake, cut-in, junction turns and an ego turn across oncoming traffic. |
| **Simulator interface** | Everything else uses only `get_state`, `get_map`, `apply_control` and `step`, so the 2D simulator and MetaDrive are interchangeable. |
| **Reach check** | Drops obstacles that cannot reach the ego within the planning horizon, using a worst-case distance check. |
| **Risk labels** | Labels the rest static, low-risk or high-risk from time to collision along the ego's route, vehicles closing in from the side, and turning or hard braking near the ego's path. Turn rates are fitted over recent history, so sensor noise does not raise false alarms. |
| **Screening evaluation** | Replays recorded runs against ground truth (would this vehicle hit the ego if the ego kept going?) and reports caught dangers, warning time, wrongly dropped vehicles, load sent to prediction, false alarms and compute time. |
| **Motion history** | Keeps the last 3 s of every vehicle, so prediction can start the moment a vehicle becomes high-risk. |
| **Destination prediction** | For every tracked vehicle, the destinations it may be heading for (straight, left, right, lane changes, U-turns) with probabilities updated by Bayes' rule every 0.2 s from its sideways offset, its heading towards each path, whether it could still take the bend ahead at its speed, and braking. A prior per lane is learned from the destinations passing vehicles took. |
| **Trajectories** | One 4 s trajectory per likely destination along that destination's lane path: the current acceleration fades out, the vehicle slows for bends, keeps a safe gap to the vehicle ahead (IDM) and pulls away towards the road's usual speed. Lane changes follow a smooth sideways profile. |
| **Learned safety margins** | Conformal margins learned from the prediction errors of vehicles already seen, kept per destination and move type at each speed band (group-conditional conformal prediction), scaled to each vehicle's own error level and adapted online. The destination set passed to planning holds the most likely destinations up to a learned level. |
| **Learning without ground truth** | Each prediction is checked once its 4 s have passed. The destination the vehicle took is decided from the ego's own observations: the path that fits the observed track, or, while paths still coincide, the lane the vehicle comes out on. |
| **Failure responses** | Four kinds of prediction failure, each with its own response: intent (took another destination: the destination set is widened), speed (sudden brake or start: an along-path envelope), behaviour (fits no lane path: worst-case reachability), tracking (new or broken track: worst-case reachability). |
| **Neural refinement** | Optional. A small network (about 90k weights) corrects each physics trajectory along and across its path. Trained with PyTorch on a laptop GPU, run in NumPy, so driving needs no PyTorch; margins are still learned from traffic, so coverage does not rely on it. |
| **Prediction evaluation** | Calibration then test scenarios per map, scored against ground truth: destination accuracy, lane-change detection, trajectory error against constant-velocity and CTRA baselines, margin coverage per move type for five margin policies side by side, failure responses, and statistical against statistical + neural. |
| **Adaptive reachable sets** | Every 0.2 s, the area each obstacle may occupy in each 0.2 s interval of the next 4 s, sized by what is known about it: averaged boxes for static objects; worst case along the lanes for low-risk vehicles in the first second, then their current motion with a margin; one set per likely destination for high-risk vehicles, grown by that destination's learned margin and kept to that destination's lanes; and the matching response after each kind of prediction failure. Braking, acceleration and turning limits depend on the vehicle type. |
| **Safety check** | Checks any number of ego paths against the sets at once and reports the clearance in every interval, the first conflict and the obstacle involved. Interval sets mean a conflict between two planning times cannot be missed. Vehicles behind the ego in its lane must keep their distance, so they do not forbid braking. Also gives the ego's own reachable area and the free part of it. |
| **Reachability evaluation** | Five ego options per step (speed up, keep speed, three braking strengths) checked against the sets and against the true future: conflicts caught, false alarms, steps with a safe option, whether the option picked really conflicts, and progress, for the hybrid sets, pure worst case, constant velocity and three ablations on the same recordings. |
| **Candidate paths** | Every 0.2 s, smooth paths along the route in road coordinates (quintic moves across the lane): keep the lane, nudge left or right, change to the lane beside it at normal or evasive speed, go back to the route lane, and borrow the oncoming lane only when a parked car or barrier blocks the lane. A path is blocked from the first place it leaves the road or bends tighter than the car can steer, and corners drawn too tight are widened only where needed. |
| **Speed profiles and fail-safe branches** | Each path gets shares of the speed limit at three comfort levels, keeping the current speed, crawling, stopping, stopping before the first blocked place and stopping at a junction's stop line. Every profile is checked with its fail-safe branches (the same motion for one planning period, then a comfortable or a hard stop), all read off one station-time clearance table per path, so hundreds of combinations cost one geometry pass per path. |
| **Safety tiers and fallback** | Candidates are ranked by how safe they are: clear for 4 s, clear while a comfortable stop stays possible, a comfortable stop before something that stays where it is, only a hard stop clear. The cheapest of the safest tier wins (progress, comfort, lane keeping, gaps, following distance, consistency). When nothing is safe, the option that meets a set latest is taken and the step is counted. |
| **Junctions and responsibility** | Right of way at junctions (first at the stop line, or already inside, goes first; vehicles giving way have their sets held at the mouth), never stopping inside a junction or on the oncoming lane, and entering only when the junction can be cleared. While the ego keeps its lane, vehicles beside or behind it in the next lanes, and the drifting room of traffic keeping to other lanes, are theirs to manage, as in responsibility-sensitive safety; lane changes and turns into the ego's lane count in full. |
| **Control** | Pure pursuit with a speed-dependent look-ahead steers along the chosen path, and a PID controller with the planned acceleration as feedforward and anti-windup tracks its speed, at every 0.05 s simulator step. |
| **Planning evaluation** | Closed-loop drives through random traffic with the whole system in the loop, against a reference driver on the same scenarios: goal reached, collisions, true gaps, progress, stops, hard brakes, jerk, sideways acceleration, decision tiers, tracking error and compute time per module. |
| **Demos** | Animated GIFs and PNGs per scenario: the environment run, the screening labels as colours plus a label timeline, the predictions (destination sets, margins, failures) plus destination probabilities over time, the reachable sets with the ego options that stay clear (alone or with the worst-case and constant-velocity sets side by side), and the planner driving: every candidate path coloured by whether it is safe, the chosen trajectory and the planned speed, on scripted scenarios or random traffic. |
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

<img src="docs/images/metadrive-mixes.png" alt="One MetaDrive road with two junctions and a curve, drawn four times with the only static, mostly static, mostly dynamic and only dynamic obstacle mixes">

**One MetaDrive road with each obstacle mix**, as the episodes start (`python scripts/show_scenarios.py --seed 3`).

### Prediction

| Junction: three possible destinations, each with its learned margin | Destination probabilities: a late turn picked up within 0.4 s |
|---|---|
| <img src="docs/images/prediction-intersection.png" alt="Car entering a junction with straight, right and left trajectories, each inside a shaded margin, probabilities 45, 45 and 10 percent"> | <img src="docs/images/prediction-probabilities.png" alt="Destination probabilities over time: right and straight near 50 percent, then left rises to 100 percent as the car turns left"> |

| Sudden brake: a speed failure and its along-path envelope | |
|---|---|
| <img src="docs/images/prediction-sudden-brake.png" alt="Lead car braking hard on a straight road, labelled speed failure, with a red band along its lane showing where it may be"> | The lead car brakes at 7 m/s². Its measured speed drops 2.2 m/s below the prediction within 0.4 s, so it is flagged as a **speed failure**: its margins grow and, for 2 s, it may be anywhere along the red stretch of its lane, from a full stop to speeding up. |

**Prediction measured on 250 random runs** (160 on the built-in maps, 90 on nine Coimbatore areas; realistic sensor):

<img src="docs/results/prediction/builtin_margin_coverage.png" alt="Coverage by move type for five margin policies: the fixed margin falls to 75 to 88 percent, one pooled margin covers lane changes only 89 percent, per-destination margins stay at or above 95 percent for every move">

<img src="docs/results/prediction/builtin_trajectory_error.png" alt="Trajectory error over 4 s: constant velocity and CTRA reach about 7 m, the statistical predictor 3.6 m and statistical plus neural 2.5 m; the learned margin shrinks from 4.3 to 3.2 m with the network at the same coverage">

### Reachability

| Cut-in: worst case and constant velocity leave no clear option, the hybrid sets leave braking | Sudden brake: the speed-failure envelope (red) and the per-destination set (orange) |
|---|---|
| <img src="docs/images/reachability-cut-in.png" alt="Three views of the same cut-in moment: worst case and constant velocity block all five ego options, the hybrid sets keep the two strongest braking options clear"> | <img src="docs/images/reachability-sudden-brake.png" alt="Straight road where the braking lead car has a red envelope along its lane and an orange destination set, and the other cars have green lane sets"> |

<img src="docs/images/reachability-traffic.png" alt="Random traffic on a grid map: worst case blocks every ego option after a junction turn, while constant velocity and the hybrid sets leave all five clear">

**Random traffic, the same moment with three kinds of set.** Pure worst case blocks every way forward because any car on the cross street could still turn into the ego's lane. Constant velocity and the hybrid sets both leave all five options clear; the hybrid sets still cover each car's lanes for the next second.

### Planning

| Parked car: the ego changes lane around it (green paths are clear) | Cut-in: the ego slows while only stopping stays clear (amber) |
|---|---|
| <img src="docs/images/planning-parked-car.png" alt="Straight road with a parked car ahead of the ego: a fan of green candidate paths, the chosen one changing to the left lane around the car, and the ego's speed below"> | <img src="docs/images/planning-cut-in.png" alt="Straight road where a red car cuts into the ego lane: lane changes to the left, where a car is coming up from behind, are not safe (red, dashed), the chosen path keeps the lane and the planned speed drops from 60 to 25 km/h"> |

| Junction turn: waiting for the oncoming car | ... and turning once it has passed |
|---|---|
| <img src="docs/images/planning-junction-wait.png" alt="Four-way junction: the ego waits at its stop line to turn across the oncoming lane while the oncoming car crosses in front of it"> | <img src="docs/images/planning-junction-go.png" alt="The same junction under three seconds later: the oncoming car has passed and the ego turns, its chosen path clear"> |

<img src="docs/images/planning-traffic.png" alt="The ego driving itself through random traffic on the grid map, turning a corner while a bus coming the other way turns beside it; the reachable sets of nearby vehicles are drawn and the ego's chosen path, slowed for the bend, stays clear">

**Planning measured on 80 drives** (4 built-in maps x 20 random scenarios, realistic sensor, the same scenarios driven by a simple reference driver):

<img src="docs/results/planning/builtin_outcomes.png" alt="Drives that reached the goal per map: four-way junction and straight road 100 percent for both drivers, grid 75 against 90 percent and area 65 percent for both; no collisions for either driver">

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.10 to 3.13 |
| Simulation and maths | NumPy |
| 3D simulation | MetaDrive (`pip install metadrive-simulator`, optional) |
| Road networks | OpenStreetMap, SUMO `netconvert` (`pip install eclipse-sumo`) |
| Parallel runs | `multiprocessing` |
| Plots and animation | Matplotlib, Pillow |
| Tests and CI | pytest, GitHub Actions (Windows and Linux) |
| Neural refinement | PyTorch with CUDA for training (optional); NumPy at run time |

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

### How prediction works

Prediction runs after screening at every planning step (`Predictor.update(state, screening)`), for every visible vehicle; the high-risk ones go on to planning.

1. **Lane and candidates.** The vehicle is matched to a lane by position and heading. Its candidate destinations are the moves that lane allows; inside a junction they narrow to the routes through it. Each destination's lane path is extended along the road ahead so a full 4 s trajectory always fits.
2. **Destination probabilities.** A Bayesian filter: a small switch rate towards the learned prior per lane, then each destination's likelihood from the vehicle's sideways offset from its path, its heading against the path a little ahead, whether it could still take that path's next bend at its speed without braking hard, and unexplained braking. A floor keeps every destination possible, so a late turn is picked up within a few steps.
3. **Trajectories.** One per likely destination (up to six), rolled out along its path: acceleration fading over 1 s, speed capped by the bends ahead, a safe gap to the vehicle or ego ahead on that path (IDM), and pulling away towards 85% of the speed limit after a stop. The optional network then shifts each one along and across its path.
4. **Margins.** For destination `d` of move type `m` at speed band `b`, the margin at step `k` is the vehicle's personal scale times the conformal quantile `Q_{1-alpha_m}` of the errors stored for the most specific group with at least 60 errors: `d` at band `b`, then `m` at band `b`, then `m`, then all traffic. Quantiles use the finite-sample rank `ceil((n + 1)(1 - alpha))`. The level `alpha_m` starts at 5% and moves within 2.5% to 10% with the misses seen (adaptive conformal inference). The destination set is the most likely destinations whose probabilities add up to a level adapted the same way.
5. **Failure checks.** Every observation is compared with the predictions made 0.6 and 1.2 s earlier, and the measured speed with the speed predicted 0.4 and 0.6 s earlier. Two misses in three checks, or one gross miss, starts a failure with its response for 2 to 3 s, and the vehicle's margins grow by 20 to 100% while it decays.
6. **Learning.** Once 4 s have passed, each prediction is checked: the destination taken is the path that fits the observed track within 0.5 m of the best, settled by the lane the vehicle comes out on when paths coincide. Its errors at every step go into the shared memory under that destination, move type and speed band, divided by the vehicle's scale. Clear-cut outcomes also teach the destination prior.

All settings are dataclasses: `PredictionConfig`, `IntentConfig`, `RolloutConfig`, `MemoryConfig` and `FailureConfig` in `hpr/prediction/`.

### How prediction is measured

For every map the ego first drives calibration scenarios, where the predictor only learns, then test scenarios, where every prediction of every visible vehicle is scored against the simulator's truth while the memory keeps learning. All margin policies are scored on the same predictions. Built-in maps: 4 maps, 20 calibration and 40 test scenarios each (290,112 scored predictions). Coimbatore: 9 places at their own traffic level, 5 calibration and 10 test scenarios each (163,243). The network was trained on other scenarios (seeds 0 to 59 on the built-in maps, 0 to 9 on the places).

**Safety margins.** Coverage is the share of horizon steps where the true position was inside the margin of the true destination's trajectory; the target is 95%. Worst move is the lowest coverage of any move type.

| Margin policy | Built-in: coverage | worst move | mean margin | Coimbatore: coverage | worst move | mean margin |
|---|---:|---:|---:|---:|---:|---:|
| Fixed (1 m + 0.5 m per second ahead) | 86.8% | 75.3% | 2.03 m | 83.7% | 67.1% | 2.03 m |
| One pooled conformal margin | 96.4% | 89.2% | 4.52 m | 96.8% | 86.7% | 5.33 m |
| Per destination and move type | 96.1% | 95.6% | 4.11 m | 96.1% | 86.7% | 4.98 m |
| ... with personal scaling | 95.8% | 95.4% | 4.09 m | 95.8% | 86.5% | 5.06 m |
| ... with the adaptive level (**used**) | 96.2% | 95.6% | 4.29 m | 96.2% | 87.5% | 5.27 m |
| Used, with the neural refinement | 96.1% | 95.9% | **3.21 m** | 96.1% | 87.6% | **4.22 m** |

A fixed margin misses one position in seven, and up to one in three during lane changes. One pooled margin reaches 96% overall by being too wide for straight driving and too narrow for lane changes (89%). Per-destination margins keep every move type at or above 95% on the built-in maps with a 9% smaller margin. With the neural refinement the same method learns 25% tighter margins (20% on the Coimbatore roads) at the same coverage. Taking every destination in the set with its margin, 96.5% of true positions are covered on both map sets.

**Trajectory error** (mean distance to the true position, metres):

| Model | 1 s | 2 s | 3 s | 4 s | 4 s, Coimbatore |
|---|---:|---:|---:|---:|---:|
| Constant velocity | 0.76 | 2.12 | 4.17 | 6.83 | 9.62 |
| Constant turn rate and acceleration (CTRA) | 0.62 | 1.81 | 3.92 | 6.91 | 9.67 |
| Statistical, most likely destination | 0.43 | 1.06 | 2.15 | 3.62 | 5.49 |
| Statistical + neural, most likely destination | **0.34** | **0.78** | **1.51** | **2.50** | **4.36** |
| Statistical + neural, true destination | 0.30 | 0.66 | 1.26 | 2.08 | 2.90 |

**Destinations, failures and learning:**

| Measure | Built-in | Coimbatore |
|---|---:|---:|
| Most likely path is the true path for the next 4 s | 95.5% | 89.4% |
| ... when the true path turns or changes lane | 87.7% | 81.0% |
| True destination in the destination set (mean set size) | 92.7% (1.93) | 86.9% (2.26) |
| Lane changes detected / median delay after they start | 94.4% / 0.8 s | 91.2% / 0.6 s |
| Coverage in the 1.2 s after a speed failure, with / without its response | 99.5% / 96.5% | 99.4% / 96.2% |
| Coverage in the 1.2 s after an intent failure, with / without its response | 99.4% / 97.6% | 98.5% / 97.1% |
| Vehicle-steps handed to worst-case reachability (behaviour, tracking) | 6.1% | 5.4% |
| Destination decided from observations agrees with the truth: path fit / exit lane | 90.3% / 90.1% | 93.6% / 99.3% |

**Neural refinement training** (`scripts/train_neural_predictor.py` on the laptop's RTX 3050, 4 GB): 330 scenarios gave 547,916 training rows; the 90,088-weight network trained in 89 s using 358 MB of GPU memory. On scenarios it never saw, the error at 4 s fell from 3.40 m to 2.26 m.

**Compute on the laptop** (i5-12450H, one process, two busy Coimbatore places, 748 planning steps; the planner replans every 200 ms):

| Prediction mode | Statistical: mean | slowest 1% | Statistical + neural: mean | slowest 1% |
|---|---:|---:|---:|---:|
| Every visible vehicle every step | 47 ms | 110 ms | 61 ms | 127 ms |
| Low-risk vehicles every third step (`background_every=3`) | **19 ms** | **53 ms** | **24 ms** | **59 ms** |

The used margin method covered 96.0 to 96.6% of positions in all four runs, and each run stayed under 0.4 GB of memory.

Full reports: [built-in maps](docs/results/prediction/builtin_maps.md) and [Coimbatore](docs/results/prediction/coimbatore.md).

### How reachability works

Reachability runs after prediction at every planning step (`Reachability.update(state, screening, prediction)`) and builds, for each obstacle screening kept, one set per 0.2 s interval of the next 4 s: every place its body may touch during that interval.

1. **Static objects** get their box, grown by the sensor error. Sightings are averaged, so the box tightens the longer the object is seen.
2. **Stopped vehicles** get their box plus the stretch of lane they could pull away into.
3. **Low-risk vehicles** get the worst case along the lane graph for any change that starts within the first second: from hard braking to full acceleration (limits per vehicle type, top speed 1.3 to 1.5 times the speed limit), into every lane reachable in their direction, including both turns at a junction. After that they keep doing what they do now, within 1 m + 0.5 m per second; a vehicle that is speeding up may keep speeding up until it reaches the road's speed. A vehicle already moving sideways or over its lane line also gets the neighbouring lane.
4. **Across the lane**, a lane set starts where the vehicle is now and widens only as fast as the vehicle could steer there over the distance it can cover (its tightest turning radius), so a slow or stopped vehicle does not fill its lane at once. **Along the lane** it is padded for sensor error: 0.3 m of position plus 0.3 m/s of speed error over time.
5. **High-risk vehicles** get one set per destination in their destination set: the body swept along that destination's trajectory and grown by its learned margin, kept across the path to the lanes the destination uses and never reaching behind where the vehicle is now. For the first 0.6 s they also get the worst case along their lanes, lane changes included, which covers sudden braking or moving across before prediction can notice it.
6. **Prediction failures** change the set: after a speed failure the destination's whole stretch of path from a full stop to full acceleration, padded for sensor error; after a behaviour failure the worst case off the lane map (a fan of arcs at the vehicle's turning limit); after a tracking failure or on a cold start the worst case along the lanes with lane changes.
7. **A vehicle the sensor misses for a moment** keeps the sets it had when last seen for up to 0.6 s, moved on in time: the set for the interval that has just begun is the one built for it then, and the last interval stretches the final set on the way the vehicle goes. A detection that drops out for a frame no longer clears the road.
8. **The check** sweeps the ego's body over each interval of each candidate path and measures its distance to every set at once. Vehicles behind the ego in its own lane are kept but left out of the check, since they must keep their distance.

All settings are in `ReachabilityConfig` and `ReachabilityPolicy` (`hpr/reachability/reachability.py`); motion limits per vehicle type in `DEFAULT_LIMITS` (`hpr/reachability/sets.py`).

### How reachability is measured

Reachability is scored on the same recordings as prediction: 4 built-in maps, 20 calibration and 40 test scenarios each, realistic sensor, 29,917 planning steps. At every step five ego options along the recorded route (accelerations +1.5, 0, -1.5, -3.5 and -6 m/s²) are checked against each policy's sets and against the true future of every vehicle; 11,356 of the 149,585 options truly touch another vehicle within 4 s. *Choice* is the fastest option a policy allows, or the hardest brake when it allows none.

| Policy | Conflicts caught | False alarms | Steps with a safe choice | Choice really in conflict | Distance in 4 s | Ego's reachable area occupied at 4 s |
|---|---:|---:|---:|---:|---:|---:|
| Worst case along lanes | 99.98% | 70.9% | 41.8% | 0.11% | 14.0 m | 65.2% |
| Constant velocity, fixed margin | 95.31% | 46.8% | 61.9% | 1.85% | 22.1 m | 20.4% |
| Hybrid, low-risk worst case over 4 s | 99.96% | 57.4% | 57.8% | 0.12% | 17.8 m | 51.5% |
| Hybrid, fixed margins | 99.65% | 45.9% | 70.4% | 0.20% | 19.5 m | 37.2% |
| Hybrid, one pooled margin | 99.95% | 46.8% | 69.9% | 0.09% | 19.2 m | 40.0% |
| **Hybrid, per-destination margins (used)** | **99.93%** | **46.8%** | **70.0%** | **0.10%** | **19.2 m** | **39.9%** |

The hybrid sets catch nearly every real conflict the pure worst case catches while leaving a safe option on 70% of steps instead of 42%, and the option they pick is really in conflict no more often than with the worst case (0.10% against 0.11% of steps). Most of those few steps had no clear option at all, and even the hardest brake could not keep clear of a vehicle closing in, which none of these policies avoids. Constant velocity looks free but misses 5% of conflicts and picks a conflicting option about 18 times as often. Fixed margins give about the same freedom but miss more conflicts and pick a conflicting option twice as often; their per-destination sets hold the true body only 90.2% of the time, against 95.8% with learned margins. One pooled margin scores the same as per-destination margins on these options; the two differ in coverage per move type (see [How prediction is measured](#how-prediction-is-measured)), where the pooled margin covers lane changes only 89% of the time.

| Map | Safe choice: worst case | constant velocity | hybrid | Conflicts caught: hybrid |
|---|---:|---:|---:|---:|
| sample_grid | 29.9% | 64.8% | 69.1% | 100% (4,140 of 4,140) |
| sample_area | 24.5% | 46.1% | 52.9% | 99.96% (5,477 of 5,479) |
| four_way_intersection | 77.1% | 82.8% | 89.4% | 99.8% (1,708 of 1,711) |
| straight_road | 73.5% | 73.9% | 93.4% | 88.5% (23 of 26) |

The true body stays inside its set in 95.8% of intervals for per-destination sets, 97.0% after a speed failure, 98.7% for static objects and 94.4% for low-risk lane sets; most lane-set misses are vehicles that start to speed up or move across more than a second later, which screening raises to high-risk before they matter. On the two busiest Coimbatore places, run on the laptop in one process (18 sets per step), building the sets took 21 ms on average (45 ms in the slowest 1%) and checking five options 7.5 ms; on those steps a safe option was left on 58% of steps, up from 18% before the sets were tightened for dense traffic, with every real conflict still caught. Building every lane stretch of a vehicle in one pass has since cut build time by about a third. Full report: [docs/results/reachability/builtin_maps.md](docs/results/reachability/builtin_maps.md).

<p align="center">
  <img src="docs/results/reachability/builtin_safety_and_freedom.png" alt="Bar charts of conflicts caught, false alarms, steps with a safe choice and distance travelled for the six policies">
</p>

### How planning works

Planning runs last at every planning step (`Planner.plan(state, reach)`), and the controller follows its plan until the next one. `DrivingStack` wires the five modules together; screening's time to collision runs along the path the ego intends to drive, so a lane change is screened along the new lane.

1. **Candidate paths.** The ego's place on its route is found, and new paths start from where the last plan said the ego would be, so plans join up smoothly. From there, quintic moves across the lane: keep the lane, nudge 0.75 m left or right, change to a lane beside it over 3 s or, to evade, 1.6 s, go back to the route lane and, only when a parked car or barrier blocks the lane within 40 m, borrow the oncoming lane. A path is blocked from the first place where the body leaves the road or the path bends tighter than the car can steer.
2. **Clearance tables.** For each path, the gap between the ego's body at every station (every 0.5 m) and the reachable sets of every 0.2 s interval. Any speed profile on that path is then checked by reading the table (path-velocity decomposition).
3. **Speed profiles.** On every path: 100% to 20% of the speed limit at three comfort levels, keeping the current speed, crawling at 1 or 2 m/s, stopping, stopping 1 m before the first blocked place, stopping at a junction's stop line, and stopping where the route ends or a lane beside it runs out. Each profile has two **fail-safe branches**: the same motion for one planning period, then braking to a stop at 3 m/s² (comfortable) or 6.5 m/s² (hard; the car can do 8).
4. **Tiers.** First choice: profiles clear of every set for 4 s, and profiles that only run into moving traffic while their comfortable branch stays clear (those sets may yet clear, and the next plan can still stop). Next: profiles that drive at something that stays where it is (a parked car, a stopped vehicle, a vehicle held at a junction) and rely on the comfortable stop. Last: profiles whose hard branch stays clear. A standing ego cannot cause a collision, so no set counts while it is at rest, but no profile may come to rest with its body in a junction or on the oncoming lane, or enter a junction at a speed that would not clear it within 4 s. Once the ego is in a junction and a queue blocks the way out, waiting where it is counts as a fail-safe stop, since there is nowhere else to stop.
5. **Cost.** The cheapest candidate of the first non-empty tier wins: shortfall from the speed limit, acceleration, jerk and sideways acceleration, being off the route lane, starting or switching a lane change, small gaps to the sets, following closer than 1.5 s, and changes from the last plan.
6. **Right of way.** A vehicle waiting within 8 m of a junction gives way to an ego already inside it, or to one that reached its stop line first and has waited 2 s; its set is held where it is until it moves off. Vehicles joining behind the ego are left out, like those behind it in its own lane.
7. **Responsibility while keeping the lane.** On paths that stay in the ego's lane, vehicles beside or behind the ego in the next lanes are left out (moving into the ego from there is theirs to avoid, and braking would not help), and the sets of traffic keeping to the other lanes, oncoming lanes included, stop 0.1 m past the ego's lane line. The lanes are measured across the route where each set lies, so this holds in bends and while the ego turns. Lane changes and turns into the ego's lane, vehicles swerving more than 10° off their lane, and static objects count in full; paths that leave the lane see every set as it is.
8. **Fallback.** When no candidate is safe, emergency braking, hard braking, keeping speed and speeding up are tried on every path, and the one that runs into a set latest (then with the largest gap, at the lowest speed) is taken.
9. **Control.** Pure pursuit steers the rear axle towards a point 0.7 s of travel ahead (3 to 18 m, shorter in tight bends). A PID loop tracks the planned speed with the planned acceleration as feedforward, corrected for how far the car is behind or ahead of the plan, with a clamped integral and the derivative on the filtered measured speed. Both run every 0.05 s.

All settings are dataclasses: `PlannerConfig`, `CostWeights`, `PathConfig` and `SpeedConfig` in `hpr/planning/`, and `PurePursuitConfig` and `PIDConfig` in `hpr/planning/control.py`.

### How planning is measured

The whole system drives random scenarios from start to goal in closed loop: 4 built-in maps x 20 scenarios (seeds 100 to 119), each map at its own traffic level, realistic sensor, at most 90 s per drive. Prediction first learns on 6 warm-up scenarios per map. The same scenarios are driven by the reference driver, which follows its route with a gap to the car ahead and does not give way at junctions (background traffic yields to the ego). Gaps are measured between true bodies; collisions come from the simulator.

| Measure | Planner | Reference driver |
|---|---:|---:|
| Reached the goal | 85.0% | 88.8% |
| Collisions | **0 of 80** | 0 of 80 |
| Timed out (90 s) | 15.0% | 11.2% |
| Route driven | **96.9%** | 96.7% |
| Smallest true gap, 5th percentile | **0.74 m** | 0.41 m |
| Mean speed | 24.7 km/h | 27.0 km/h |
| Time stopped | 12.5% | 11.4% |
| Hard brakes (below -4 m/s²) per km | 9.2 | 5.0 |
| RMS jerk | **3.00 m/s³** | 4.09 m/s³ |
| Sideways acceleration, 95th percentile | **0.99 m/s²** | 1.17 m/s² |

Planning steps were clear 59.4% of the time, fail-safe (only a comfortable stop clear) 39.3%, hard-stop only 0.3% and fallback 1.0%. Pure pursuit and the PID loop tracked the plans to 0.06 m RMS across the path and 0.01 m/s RMS in speed.

| Map | Goal: planner | Goal: reference | Fallback steps |
|---|---:|---:|---:|
| sample_grid | 75% | 90% | 1.9% |
| sample_area | 65% | 65% | 1.5% |
| four_way_intersection | 100% | 100% | 0.5% |
| straight_road | 100% | 100% | 0.2% |

Neither driver collided. The planner kept larger gaps and drove more smoothly, but it is more careful than the reference driver: it waits its turn at junctions and slows where the sets leave little room. 12 of its 80 drives ran out of time, against 9 for the reference driver; in 6 of those 12 the reference driver timed out in the same traffic too, and 6 of them ended with more than 90% of the route driven. The planner reached the goal on 3 scenarios where the reference driver did not. Of the remaining fallback steps on the two busy maps, 42% involved an oncoming vehicle whose set the ego was already inside, most often one turning across its path at a junction; 27% a vehicle ahead in the same direction, usually one the ego had closed up on in a queue, whose rounded destination set reaches about 2 m behind it once it turns high-risk; 18% were stops that could only have ended inside a junction; and 12% came from a vehicle the sensor had just lost, whose sets are kept and moved on for 0.6 s. In each case the fallback braked or kept going, whichever met a set latest.

| Compute per planning step (Linux container, 4 drives in parallel) | Mean | Worst drive's 99th percentile |
|---|---:|---:|
| Screening | 4.0 ms | 24.9 ms |
| Prediction | 12.7 ms | 101.3 ms |
| Reachability | 4.9 ms | 30.5 ms |
| Planning | 30.1 ms | 108.4 ms |
| Whole system | 51.6 ms | 232.1 ms |

Half of the drives kept the whole system's 99th percentile under 95 ms; the worst figures come from the busiest sample_area drive while three other drives shared the container's four cores.

Full report: [docs/results/planning/builtin_maps.md](docs/results/planning/builtin_maps.md).

### Project Structure

```text
hpr/
  env/            environment: geometry, vehicle model, lane map, maps, map loader,
                  SUMO network reader, MetaDrive (simulator, road reader, obstacle mixes), obstacles, background traffic, sensor model,
                  random scenario generator, scenarios, 2D simulator, interface,
                  rendering, reference driver (demo only, not the planner)
  screening/      obstacle screening: screener (reach check, labels, time to collision),
                  motion history, evaluation against ground truth
  prediction/     prediction and confidence: route index, destination filter, trajectories,
                  error memory (conformal margins), outcome checking, failure detection,
                  predictor, neural refinement, evaluation against ground truth
  reachability/   adaptive reachability: capsule geometry, worst-case and per-destination
                  sets, builder and safety check, evaluation against ground truth
  planning/       planning and control: route reference (Frenet), candidate paths, speed
                  profiles and fail-safe branches, clearance tables, planner (tiers, right
                  of way, fallback), pure pursuit and PID control, driving stack, evaluation
  evaluation/     closed-loop comparison with the baselines
  check_gpu.py    hardware report
examples/         environment_demo.py, screening_demo.py, prediction_demo.py,
                  reachability_demo.py, planning_demo.py
scripts/          osm_to_net.py (OpenStreetMap to road network),
                  show_scenarios.py (MetaDrive obstacle mixes as a figure),
                  evaluate_screening.py, evaluate_prediction.py,
                  evaluate_reachability.py, evaluate_planning.py (batch evaluation),
                  train_neural_predictor.py (neural refinement, PyTorch)
models/           trained neural refinement (.npz, NumPy) and its training report
maps/             sample road networks (sample_grid, sample_area)
tests/            pytest suite
.github/          CI workflow
docs/images/      screenshots used in this README
docs/results/     full evaluation reports and figures
```

### Design decisions and trade-offs

- **One small simulator interface:** the planning modules never touch simulator internals, which keeps modules testable on their own and let MetaDrive be added as a single class.
- **Worst-case reach check before anything else:** cheap and conservative; it only drops obstacles that physically cannot reach the ego in time.
- **Turning and hard braking count as high-risk, but only near the ego's path:** time to collision alone missed a cut-in 18 m ahead (TTC about 7 s). Flagging every manoeuvre within 30 m, though, sent turning traffic far from the ego to prediction; gating it on the bent path coming near the ego cut prediction load by more than half.
- **Measured, not guessed:** thresholds were tuned on 64 recorded runs and checked on 200 different ones. The reference driver does not use screening, so one recording can be re-scored with any setting in seconds.
- **The ego's own route, not its turn rate:** the planner knows where the ego is going, so time to collision follows the route. Extrapolating the ego's turn rate raised a false alarm for oncoming traffic in a junction turn that actually passes 6.7 m away.
- **History for every vehicle:** a few kilobytes of memory, so prediction never waits for data when a vehicle becomes risky.
- **Margins per destination, not one for everyone:** a single pooled margin is too wide for straight driving and too narrow for lane changes at the same time. Grouping errors by destination and move type keeps every group near its target, and a group that is still young borrows from the broader one above it.
- **Errors filed from the ego's own observations:** the simulator's truth is used only to score. When paths still coincide the check waits for the lane the vehicle comes out on, and a guessed label never teaches the destination prior or the set level, so wrong labels cannot reinforce themselves.
- **Predict every visible vehicle, plan with the high-risk ones:** all vehicles feed the memory, so margins are learned several times faster than from risky vehicles alone, at a few milliseconds per step.
- **A floor instead of pruning destinations:** a destination ruled out at 0.1% comes back within a few steps when the vehicle turns late; removing it would have meant a failure and a reset in every junction.
- **The adaptive level is bounded:** adaptive conformal inference pays back early misses with wider margins for a long time. Keeping the level within half to twice the target, and only adapting on learned margins, keeps it from swinging after the cold start.
- **The network corrects the physics, it does not replace it:** it starts at zero correction, cannot move a trajectory backwards along its path, and is bounded to 25 m along and 3 m across. Margins are still learned from traffic on top of it, so coverage holds even if the network is poor on a new kind of road.
- **Capsules, not polygons:** every set is a union of capsules (a segment with a radius). Distance and containment are exact and vectorised in NumPy, and a vehicle body swept over an interval is a handful of capsules, so building and checking stay within a few milliseconds without a geometry library.
- **Interval sets, not snapshots:** set `k` covers the whole interval from `t_k` to `t_k+1`. Checking positions only at planning times can let two fast vehicles pass through each other between them.
- **Worst case for low-risk vehicles only within the first second:** the full 4 s worst case of every low-risk car covered most of the road and left a safe option on only 58% of steps. Screening re-checks every vehicle every 0.2 s, so a change that starts later makes the vehicle high-risk before it matters. Keeping the worst case for changes that start within 1 s, then the vehicle's current motion with a margin, raised that to 70% while conflicts caught stayed at 99.9%.
- **Learned margins kept to the destination's lanes:** a margin of several metres at 4 s, grown in every direction, covered both neighbouring lanes. The margin is learned from errors that are mostly along the path, so across the path the set is clipped to the lanes the destination uses (both, during a lane change).
- **Lane changes from what the vehicle is doing:** a low-risk car already moving sideways or over its lane line gets the neighbouring lane in its set, even before screening raises it to high-risk.
- **A slow vehicle cannot slide sideways:** a stopped bus or a two-wheeler in a queue used to count as anywhere in its lane from the first instant, which blocked every option in dense traffic (on Town Hall a safe option was left on only 18% of steps). A vehicle has to drive to move across, so the sideways reach now grows with the distance it can cover at its tightest turn.
- **Flat ends instead of round ones:** a wide capsule chain's rounded end reaches its full radius past the vehicle, two to three metres. Wide lane sets are split into side-by-side chains of at most 1 m radius, with an explicit allowance for sensor error along the lane instead; destination sets keep their rounded ends, which hold bodies just past the learned margin.
- **No set behind a vehicle:** a large learned margin, grown in every direction, used to reach up to 34 m behind a vehicle's rear bumper and could cover a whole junction past the end of a path. Vehicles do not reverse along their path, so sets stop at their current position (less sensor error) and carry straight on past a path's end.
- **A lost detection does not clear the road:** the realistic sensor drops about 2% of detections, so now and then a vehicle a few metres away vanished from the check for one step, and nearly every option that was really in conflict came from such a step. Its sets from 0.2 s before, moved on one interval, are now kept for up to 0.6 s. That halved how often the chosen option was really in conflict (0.22% to 0.10% of steps) and raised conflicts caught from 99.5% to 99.9%, for 0.6 points of steps with a safe option. The last interval is stretched along the way the vehicle goes; widening it in every direction cost another point for no gain.
- **Vehicles behind keep their distance:** a car following the ego could always reach it if the ego brakes, so counting it would forbid braking. As in responsibility-sensitive safety, its set is kept but left out of the check unless asked for.
- **Path-velocity decomposition:** paths are generated first and speeds checked on them through one station-time clearance table per path, so hundreds of path and speed combinations cost one geometry pass per path instead of one per combination.
- **Fail-safe branches instead of a clear 4 s:** against worst-case sets, some vehicle can nearly always reach the ego's path within 4 s, so demanding a fully clear horizon would stop the ego whenever a car could turn in front of it. A candidate is taken when braking after the next planning period still stays clear; the plan is renewed every 0.2 s, so the ego never drives the rest of a profile it could not stop from.
- **Moving traffic and things that stay put are treated differently:** driving towards moving traffic on the strength of a comfortable stop is fine, since its sets may clear. Driving at a parked car or a stopped vehicle the same way is only a second choice, so the ego does not creep up to things that will not move.
- **Never stand in a junction:** a car stopped in a junction is in crossing traffic's way, and standing still there is not passively safe. The ego only enters a junction at a speed that lets it leave within 4 s, and otherwise waits at the stop line. If a queue still blocks the way out once it is inside, waiting there counts as a fail-safe stop, since there is nowhere else to stop, but only when no clear way out is left: ranking it with the others let the ego settle into waiting where it could have driven on.
- **Lanes that run out are hard stops:** after passing in a lane beside its route, an ego that found no gap back drove on to the end of the road in the wrong lane, crept past it and was hit by a bus that did not expect anyone there. The end of the route now has a speed limit of zero just before it, and a lane beside the route that runs out (at a junction, a narrowing or the route's end) slows the ego to a stop where the move back still fits. Slowing down lets the traffic beside it pass, which opens a gap; waiting there still costs what any stop costs, so the way back wins as soon as it is safe.
- **Right of way at junction mouths:** with worst-case sets, every car waiting at every arm could still pull out, so nobody could ever go. Vehicles that must give way have their sets held where they are, as drivers do, until they move off.
- **Responsibility rules only while keeping the lane:** counting vehicles alongside in the next lane, and the drifting room of traffic keeping to its own lane, froze the ego beside every queue. The rules apply only to paths that stay in the ego's lane, so a lane change or a swerve still sees every set in full.
- **Lanes measured where the sets are:** measuring lane lines from the ego path's own stations broke in bends: half way through a turn, oncoming traffic on the road ahead seemed to reach into the ego's lane, and the ego stopped and started at corners. Lanes are now measured across the route at each set's own place.
- **Drivable test routes:** 28 of the 60 sample_area evaluation routes contained U-turns only 3.2 m across, where the car needs 7.7 m (twice its 3.9 m turning radius), so no planner could follow them. Routes now leave out U-turns narrower than the car's turning circle, and the planner widens corners only where they are tighter than the car can steer.
- **Background traffic sees the ego as a driver would:** traffic measured its gap to the ego from the ego's centre, so an ego standing at an angle mid-turn could be hit on its corner; it checked its mirror for other traffic but not for the ego before changing lanes; and a turning bus or truck took no account of how far its ends swing out in a bend (about length² x curvature / 8), so one swept into an ego standing in a queue just past a junction. All three are fixed, with tests.

## Getting Started

### Prerequisites

- Python 3.10 or newer (3.12 recommended) from [python.org](https://www.python.org/downloads/)
- No GPU is needed; an NVIDIA GPU is used, if present, by the optional neural predictor
- Optional, for the MetaDrive scenarios: `pip install metadrive-simulator`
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

For the MetaDrive scenarios, install it and download its assets once (about 200 MB):

```powershell
pip install -e ".[metadrive]"
python -m metadrive.pull_asset
```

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

### Driving in MetaDrive

```python
from hpr.env.metadrive_sim import MetaDriveConfig, MetaDriveSim
from hpr.planning import DrivingStack, drive

sim = MetaDriveSim(MetaDriveConfig(blocks=3))          # three random road blocks per seed
for mix in ("only_static", "mostly_static", "mostly_dynamic", "only_dynamic"):
    sim.load(seed=1, mix=mix)                          # the road and obstacles of this seed
    episode = drive(sim, DrivingStack.for_sim(sim))
    print(mix, episode.outcome, round(episode.time, 1), "s")
sim.close()
```

An episode ends at the end of the route, at the first collision, when the car leaves the road or touches a solid line, or after 100 s. MetaDrive allows one simulator per process.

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

### Prediction

```python
from hpr.env import ego_route, make_scenario
from hpr.prediction import Predictor, TrafficMemory
from hpr.screening import ObstacleScreener

sim = make_scenario("intersection_turns")
route = ego_route(sim)
screener = ObstacleScreener(ego_params=sim.model.params)
predictor = Predictor(sim.get_map(), memory=TrafficMemory())   # or TrafficMemory.load("memory.npz")
while not sim.done:
    state = sim.get_state()
    screened = screener.update(state, route)
    result = predictor.update(state, screened)
    for p in result.for_planning:              # high-risk vehicles
        if p.fallback:                         # behaviour or tracking failure
            ...                                # use worst-case reachability for p.id
        for mode in p.destination_set:         # likely destinations
            mode.probability, mode.xy, mode.margin   # (K+1, 2) positions, (K+1,) margins in m
    ...                                        # plan, apply_control, step
predictor.memory.save("memory.npz")            # keep what was learned for the next drive
```

`p.failure` is `"intent"`, `"speed"`, `"behaviour"`, `"tracking"` or `None`, with a readable `p.failure_reason`. A mode with a speed failure has `mode.along`, the along-path interval the vehicle may be in at each step. To use the neural refinement, pass `model=NeuralTrajectoryModel("models/neural_predictor.npz", lane_map)` from `hpr.prediction.neural`.

### Prediction demo

Before each map's scenarios the ego drives a few random scenarios there, so its margins are learned from traffic (a few seconds each), then it writes a GIF, the destination probabilities over time and any stills you ask for:

```powershell
python examples\prediction_demo.py                                  # scripted scenarios
python examples\prediction_demo.py --scenario intersection_turns --view 28 --snapshot 4.2
python examples\prediction_demo.py --traffic sample_grid --seed 3   # random traffic
python examples\prediction_demo.py --traffic gandhipuram --seed 1  # a converted place
python examples\prediction_demo.py --traffic sample_area --neural models\neural_predictor.npz
python examples\prediction_demo.py --all --no-gif                   # every vehicle, no GIFs
```

Expected destination changes (shortened):

```
intersection_turns     west_turn      3.6s straight 59% -> 4.2s right 45% -> 4.4s left 84%
                                      -> 4.6s left 100% [intent: took left, not straight]
                       oncoming_turn  8.8s right 87% -> 9.2s right 99% [speed: sped up 2.5 m/s]
straight_sudden_brake  lead           4.2s straight 100% -> 4.6s [speed: braked 2.2 m/s below]
                                      -> 5.0s [speed: 3.5 m off along its path]
```

Each high-risk vehicle is drawn with the destinations in its set: the trajectory to each (thicker is more likely, coloured by move) inside its learned margin, darker for the first 2 s. Failures are written above the vehicle with their response; a speed failure also shows its along-path envelope in red, and vehicles handed to worst-case reachability get a dashed red ring.

### Evaluating prediction

```powershell
python scripts\evaluate_prediction.py                                          # 4 maps x (20 + 40) runs
python scripts\evaluate_prediction.py --neural models\neural_predictor.npz      # also statistical + neural
python scripts\evaluate_prediction.py --maps gandhipuram town_hall_ukkadam --calib-seeds 60-64 --test-seeds 100-109
```

Writes `results.md`, `results.json` and figures to `outputs\prediction_eval\`. Recordings are cached in `outputs\prediction_runs\` and shared with training. Runs go in parallel processes: one per CPU thread on the built-in maps and at most 4 on real roads, since a busy place needs about 1 GB per process (set `--workers`). `--background-every 3` predicts low-risk vehicles every third step, and `--replot` redraws the figures from a saved `results.json`.

### Reachability

```python
from hpr.env import ego_route, make_scenario
from hpr.prediction import Predictor
from hpr.reachability import Reachability
from hpr.screening import ObstacleScreener

sim = make_scenario("straight_cut_in")
route = ego_route(sim)
screener = ObstacleScreener(ego_params=sim.model.params)
predictor = Predictor(sim.get_map())
reach = Reachability(sim.get_map(), ego_params=sim.model.params)
while not sim.done:
    state = sim.get_state()
    screened = screener.update(state, route)
    predicted = predictor.update(state, screened)
    result = reach.update(state, screened, predicted)
    report = result.check(paths)          # paths: (C, K + 1, 3) ego x, y, heading on result.times
    report.safe                           # (C,) True where a path stays clear for 4 s
    report.clearance                      # (C, K) smallest gap in each 0.2 s interval (m)
    report.time_to_conflict()             # (C,) seconds until the first conflict
    report.conflict_with(0)               # id of the obstacle path 0 runs into
    region = result.safe_region(19)       # ego's reachable area and the free part of it at 4 s
    ...                                   # plan, apply_control, step
```

Each `result.occupancies` entry has the obstacle's `kind` of set, its `reason` (for example `high-risk: 2 destinations, speed failure`) and `sets[k]`, the capsules `[ax, ay, bx, by, r]` for interval `k`. Baselines and ablations are chosen with `ReachabilityConfig(policy=WORST_CASE)` (or `CONSTANT_VELOCITY`, `HYBRID_FIXED`, `HYBRID_POOLED`, `HYBRID_FULL_WORST`); motion limits per vehicle type are in `DEFAULT_LIMITS`.

### Reachability demo

```powershell
python examples\reachability_demo.py                                        # scripted scenarios
python examples\reachability_demo.py --scenario straight_cut_in --compare 3.4
python examples\reachability_demo.py --traffic sample_grid --seed 3 --compare 26
python examples\reachability_demo.py --traffic gandhipuram --seed 1 --no-gif --snapshot 12
```

Each obstacle's set is drawn by kind (darker for the first second): grey static boxes, green worst case along lanes, orange per-destination sets, red speed-failure envelopes, purple near-future and off-map worst cases. The ego's reachable area is light blue, and its five options along the route are green while clear and red from their first conflict. `--compare` saves one moment with worst case, constant velocity and the hybrid sets side by side.

### Evaluating reachability

```powershell
python scripts\evaluate_reachability.py                                     # 4 maps x (20 + 40) runs
python scripts\evaluate_reachability.py --maps gandhipuram rs_puram --calib-seeds 60-64 --test-seeds 100-109
```

Uses the same recordings as the prediction evaluation (`outputs\prediction_runs\`), so both modules are scored on the same traffic. Writes `results.md`, `results.json` and figures to `outputs\reachability_eval\`.

### Planning

```python
from hpr.env import make_scenario
from hpr.planning import DrivingStack, drive

sim = make_scenario("straight_static")
stack = DrivingStack.for_sim(sim)          # screening, prediction, reachability, planning, control
episode = drive(sim, stack)                # plans every 0.2 s, controls every simulator step
episode.outcome                            # "goal", "collision" or "timeout"
episode.share("fallback")                  # share of planning steps with no safe option
```

Or step by step, with the plan in hand:

```python
stack = DrivingStack.for_sim(sim)
while not sim.done:
    state = sim.get_state()
    plan = stack.plan(state)               # every 0.2 s
    plan.status, plan.reason               # "clear", "40% of speed limit on 'lane change left'"
    plan.path.kind                         # keep lane, nudge, lane change, back to the route lane, oncoming lane
    plan.t, plan.v                         # the planned speed over the next 4 s
    for i in range(sim.steps_per(0.2)):
        steer, accel = stack.control(sim.get_ego_state(), state.time + i * sim.dt)
        sim.apply_control(steer, accel)
        sim.step()
```

`Planner(lane_map, route, lane_ids).plan(state, reachability_result)` runs planning alone. Pass `memory=TrafficMemory()` to `DrivingStack.for_sim` to keep learned margins from one drive to the next, and `planner=PlannerConfig(...)` to change any planning setting.

### Planning demo

```powershell
python examples\planning_demo.py                                           # scripted scenarios
python examples\planning_demo.py --scenario straight_static --show
python examples\planning_demo.py --scenario intersection_ego_turn --view 32 --snapshot 5 --snapshot 9
python examples\planning_demo.py --traffic sample_grid --seed 101 --view 40
python examples\planning_demo.py --traffic gandhipuram --seed 1 --no-gif --snapshot 12
```

Every candidate path is drawn in the colour of its best speed profile: green when it stays clear, amber when only stopping stays clear, red when nothing on it is safe. The chosen trajectory is blue with a dot every second, and the sets are coloured by kind as in the reachability demo. Below, the ego's speed over the whole drive and the planned profile. Before the drive, prediction learns its margins on a few random scenarios of the same map (`--warmup`, or `--memory` to load saved ones).

### Evaluating planning

```powershell
python scripts\evaluate_planning.py                                        # 4 maps x 20 drives, planner and reference driver
python scripts\evaluate_planning.py --runs 3                               # quick check
python scripts\evaluate_planning.py --maps gandhipuram town_hall_ukkadam --seeds 100-109 --workers 4
python scripts\evaluate_planning.py --policy worst_case                    # plan on plain worst-case sets
```

Writes `results.md`, `results.json` and three figures (goal reached per map, decision tiers, compute per module) to `outputs\planning_eval\`; `--replot` redraws them. Learned margins from the warm-up drives are cached in `outputs\planning_memory\`.

### Training the neural refinement

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu132   # CUDA build; see pytorch.org for yours
python scripts\train_neural_predictor.py                               # built-in maps, seeds 0-59
python scripts\train_neural_predictor.py --maps sample_grid gandhipuram:0-9 --seeds 0-59
```

The script records scenarios, replays them through the statistical predictor to collect inputs and targets, trains on the GPU when there is one, and writes `models\neural_predictor.npz` with a JSON report. Validation uses whole scenarios that training never saw; evaluate on other seeds (the evaluation warns if they overlap).

## Testing

```powershell
pytest                          # all 247 tests, about two minutes (the MetaDrive ones only if it is installed)
pytest tests\test_screening.py  # screening only
```

GitHub Actions runs the suite on Windows and Linux with Python 3.10 and 3.13 on every push, and once with SUMO and MetaDrive installed so the OpenStreetMap conversion and the MetaDrive scenarios are tested too.

The scenario tests check, for example, that the braking lead car becomes high-risk within 0.4 s of braking, that the cut-in car becomes high-risk within 0.7 s of starting to move across and is predicted as a lane change, that a sudden brake is flagged as a speed failure within a second, that conformal margins cover new errors at the requested rate, that a parked car blocks driving through it but not stopping short of it, that the cut-in car's set reaches the ego lane while it moves across, that worst-case sets along a junction lane branch into every exit, that a stopped car's set widens only as fast as it could steer across, that destination sets hold every body their margin allows but never reach behind the vehicle, and that a vehicle the sensor misses for a moment keeps its sets, moved on in time. For planning, they check that every scripted scenario reaches its goal without a collision, that a parked car makes the ego change lanes or stop short of it, that the ego never comes to rest inside a junction unless a queue traps it there, that vehicles waiting at a junction give way to an ego that got there first, that a turning bus keeps room for its swing, that an ego unable to get back to its route lane waits on the road instead of driving past its end, that traffic keeping to its lane does not hold a lane-keeping path while a car cutting in still does, that pure pursuit and the PID loop hold a line and a speed, and that corners drawn tighter than the car can steer are widened only where needed.

## Limitations

- Screening, prediction and reachability are measured on recordings driven by the simple reference driver (what-if ego options along the recorded route), so all policies are scored on the same traffic. The planner's own closed-loop drives are measured separately (see [How planning is measured](#how-planning-is-measured)).
- Screening flags a vehicle about to change lanes only once it starts to move across; a lane change that has not begun cannot be seen, and is the prediction module's job. With perfect sensing about half of the 13 imminent moving dangers in 100 runs were of this kind.
- Reachability: a low-risk vehicle gets the neighbouring lane only once it moves sideways or crosses its lane line. On straight_road the 3 missed conflicts out of 26 were one two-wheeler changing into the ego's lane 3.6 to 4 s ahead; at the first two steps it had not started to move across, and at the third its heading still lagged. Pure worst case, which gives every vehicle every lane change, catches it at the cost of a safe option on 74% instead of 94% of steps there.
- Reachability: in dense traffic a vehicle stopped right beside the ego (a truck or bus 0.5 to 1 m away) can still leave no clear option, because its set may drift within its lane by 0.3 m plus sensor error. That is the honest worst case for a long vehicle that is badly aligned in its lane.
- Background vehicles occasionally overlap each other for a moment in dense traffic (long vehicles at junctions). It does not involve the ego and is rare.
- `maps/sample_area` is a hand-drawn test area, not a real place; real areas must be converted with `scripts/osm_to_net.py`, which needs internet access to the Overpass API.
- Prediction: on the Coimbatore roads, margins for left lane changes cover 87.5% of positions instead of 95%, with every margin method; every other move type, and every move on the built-in maps, reaches its target. Five calibration runs per place give few of these manoeuvres, but the cause is not yet pinned down.
- Prediction: when several destinations share the same path for the next 4 s, the most likely one is often the wrong lane further on (65% right on the built-in maps, 50% in Coimbatore). The most likely path is right 95% and 89% of the time, and planning uses the whole destination set.
- Prediction: only 35% (built-in maps) and 48% (Coimbatore) of hard brakes are flagged as speed failures within 1 s; a flag needs the speed to drop clearly below the prediction or two misses in a row.
- Prediction: about half of the destinations decided from observations are guesses, made when a vehicle left sight before choosing, and those are right only 45 to 48% of the time. Their errors are filed under every destination that fitted, so margins stay calibrated, but they never teach the destination prior.
- Prediction: the adaptive level keeps margins about 5% wider than the non-adaptive per-destination ones in steady traffic; that is the price of correcting itself when traffic changes.
- Prediction time grows with the number of vehicles in view, since every visible vehicle is predicted to feed the memory. On busy Coimbatore places it takes 47 ms per planning step on the laptop (110 ms in the slowest 1%), which fits the 200 ms step but leaves less room for reachability and planning. Predicting low-risk vehicles every third step brings it to 19 ms (53 ms), at the cost of slower learning and fewer failure checks for those vehicles: in a 24-run check, hard brakes caught fell from 40% to 13%.
- Planning: the planner reaches the goal within 90 s less often than the simple reference driver (85.0% against 88.8%) and brakes hard more often (9.2 against 5.0 times per km), because it waits its turn at junctions and slows wherever the sets leave little room. Most of its timeouts are long waits in queues at busy junctions, where background vehicles waiting to turn can be starved by the traffic model's junction rules; the ego keeps to its route and does not re-route around a jam.
- Planning: while the ego keeps its lane, vehicles beside or behind it in the next lanes, and the drifting room of traffic keeping to its own lane, are left to keep clear of it, as in responsibility-sensitive safety. A driver who cuts in from there without looking is covered only once it starts to move across.
- Planning: background traffic gives way to the ego, checks its mirror for it and keeps its distance, so it is more considerate than real traffic; the reference driver, which never gives way, relies on that.
- Planning compute: the whole system averages 52 ms per planning step in the container, but on the busiest drive the slowest 1% of steps took 232 ms, longer than the 0.2 s planning period, with four drives sharing four cores. Prediction and planning are the largest shares in those moments (see the prediction timing above for the option of predicting low-risk vehicles less often).
- The neural refinement is trained on simulated traffic only; on real sensor data it would need training again.
- Timing figures were measured in a Linux container unless they say laptop; the laptop on battery was about half as fast as when plugged in.
- Road layouts come from OpenStreetMap, but the traffic on them is simulated: vehicle counts follow the chosen level, not measured counts for that road and hour, and traffic signals are treated as priority junctions.
- The place boxes are approximate. The street-name check catches a box that misses its place, not one that is slightly off.

## License

Released under the [MIT License](LICENSE).

## Author

**Jafer Sathik B** · [@jafersathikb48](https://github.com/jafersathikb48)
