<div align="center">

# Hybrid Reinforcement Learning and Prediction-Reachability

**Static and dynamic obstacle avoidance for autonomous vehicles. A PPO agent decides speed and position on the road every 0.2 s from the predicted paths of nearby vehicles and safety margins learned per destination, and a reachability shield replaces any choice that could end in a collision.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.10--3.13-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-PPO-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![MetaDrive](https://img.shields.io/badge/MetaDrive-3D%20simulation-0A7E8C?style=flat-square) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) [![Tests](https://img.shields.io/github/actions/workflow/status/jafersathikb48/hybrid-prediction-reachability/tests.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=Tests)](https://github.com/jafersathikb48/hybrid-prediction-reachability/actions/workflows/tests.yml) ![Status](https://img.shields.io/badge/Status-in%20development-orange?style=flat-square)

[Overview](#overview) · [Demo](#demo) · [Results](#results) · [Architecture](#architecture) · [Getting Started](#getting-started) · [Usage](#usage) · [Limitations](#limitations)

</div>

---

## Overview

A car has to get past broken-down cars and barriers, and also cope with vehicles that brake, cut in or come out of a side road. A learned driver handles such mixtures well but gives no guarantee; a planner that only trusts worst cases is safe but often stands still.

This project combines the two. **Prediction** works out where each risky vehicle may be heading and how far off that prediction may be: the margins are conformal, kept per destination and learned from the errors made on vehicles seen before. **Reachability** turns this into the areas each obstacle may occupy. A **reinforcement-learning agent** (PPO) sees both and picks a target speed and a place across the road five times a second. Before the car moves, a **safety shield** rolls that choice out 2 s ahead, and if it could meet any reachable set, takes the closest choice that does not.

The agent is trained and tested in MetaDrive, on a new random road every episode, with four mixes of obstacles from only static to only moving.

## Demo

<img src="docs/images/demo.gif" alt="The agent drives on a MetaDrive road among moving vehicles, with their reachable sets and predicted paths drawn on the road">

The band in front of the car is its path for the next 2 s: green when the agent's own choice is safe, amber when the shield changed it. The first of the five agents below drives in both films, and every drive is uncut:

- [MetaDrive roads](docs/demo.mp4): one drive with each obstacle mix, on test roads.
- [Roads of Coimbatore](docs/coimbatore.mp4): one drive at each of six places, from standing obstacles only (Race Course) to moving vehicles only (Avinashi Road), with cars, buses, lorries, auto-rickshaws and two-wheelers. The drives were recorded in the simulator and drawn again in Blender, with every vehicle where it was.

The four pictures show the four scenarios, one on a generated MetaDrive road and three in Coimbatore:

| Only static: generated MetaDrive road | Mostly static: Big Bazaar Street, Town Hall |
|---|---|
| <img src="docs/images/demo-static.jpg" alt="The car passes standing cars and barriers, each with its safety margin drawn around it"> | <img src="docs/images/demo-town-hall.jpg" alt="The car on Big Bazaar Street in Coimbatore passes a parked car with its safety margin, with an oncoming bus and car"> |
| **Mostly dynamic: lake road, Ukkadam** | **Only dynamic: beside the flyover, Avinashi Road** |
| <img src="docs/images/demo-ukkadam.jpg" alt="The car at Ukkadam before a barrier, with a two-wheeler beside it and an auto-rickshaw ahead. The shield has changed its path"> | <img src="docs/images/demo-avinashi-road.jpg" alt="The car on Avinashi Road passes a slower car, with its predicted path and the area it can reach"> |

<sub>Map: © OpenStreetMap contributors, Overture Maps Foundation. Buildings also from Google and Microsoft. Car models: <a href="https://sketchfab.com/3d-models/130-d9485f5360224e9dbaafd24b2eec0f1a">130</a> by mononofu and <a href="https://sketchfab.com/3d-models/beetlefusca-version-1-cb6e82e73386448fb3b4e2dd25255a5e">Beetle/Fusca</a> by soujagah, CC BY 4.0, from MetaDrive.</sub>

## Features

| Area | Capability |
|---|---|
| **Learning agent** | PPO with two small networks. Its action is a target speed (0 to 12 m/s) and a lateral place on the road; pure pursuit and a PID controller drive it. |
| **What it sees** | The ego and the road ahead, the 6 nearest obstacles that matter with their predicted places 1 to 4 s ahead, the learned margin at each time and the kind of prediction failure, and 16 rays to the reachable sets. |
| **Safety shield** | Checks the swept body of the next 2 s against every reachable set and the road's edges. Unsafe actions are replaced by the closest safe one of up to about 100 alternatives; when none is safe, by the one most likely to stay clear longest, full braking included. |
| **Learned safety margins** | Conformal margins from the errors of vehicles already seen, per destination and type of move, scaled to each vehicle and adapted online. |
| **Failure responses** | Four kinds of prediction failure (wrong destination, sudden speed change, unexplained behaviour, lost track), each with its own reachable set. |
| **Obstacle screening** | Drops what cannot reach the ego and marks the rest static, low-risk or high-risk, so only risky vehicles are predicted in detail. |
| **MetaDrive scenarios** | A new road for every seed (curves, junctions, roundabouts, ramps), and four obstacle mixes: only static, mostly static, mostly dynamic, only dynamic. Moving vehicles brake suddenly, cut in and enter from side roads; half of those do not give way. |
| **Any simulator** | Everything goes through four calls (`get_state`, `get_map`, `apply_control`, `step`). A built-in 2D simulator with real OpenStreetMap roads runs the same agent without MetaDrive. |
| **Real roads in 3D** | MetaDrive's car drives on any OpenStreetMap area, with the same agent and obstacle mixes. |
| **Films of a drive** | A test drive is recorded first and filmed afterwards, with the reachable sets, predicted paths and the shield's decisions drawn into the scene. |
| **Fast training** | Every simulator process drives with its own copy of the policy, so none waits for the others; runs can be stopped and continued. |
| **Evaluation** | Success, collision, episodic reward, path length, time to goal, minimum obstacle distance and convergence speed over training seeds, per obstacle mix, with learning curves and trajectory plots. |

## Results

Five agents, trained with different random seeds, each drove the same 200 test episodes: 50 roads that were not used in training, each with the four obstacle mixes. Mean ± standard deviation over the five agents:

| Metric | Only static | Mostly static | Mostly dynamic | Only dynamic | All |
|---|---:|---:|---:|---:|---:|
| Success rate | 100.0 ± 0.0% | 99.2 ± 1.1% | 99.2 ± 1.1% | 98.8 ± 2.7% | 99.3 ± 0.8% |
| Collision rate | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.4 ± 0.9% | 0.4 ± 0.9% | 0.2 ± 0.3% |
| Average episodic reward | 40.7 ± 0.2 | 35.3 ± 0.6 | 32.5 ± 0.3 | 33.4 ± 1.2 | 35.5 ± 0.4 |
| Path length | 355 ± 0 m | 356 ± 2 m | 357 ± 2 m | 358 ± 1 m | 357 ± 1 m |
| Path length / route length | 0.970 ± 0.001 | 0.974 ± 0.001 | 0.976 ± 0.002 | 0.976 ± 0.003 | 0.974 ± 0.001 |
| Time to goal | 32.7 ± 0.1 s | 41.8 ± 0.9 s | 49.9 ± 1.9 s | 50.0 ± 2.4 s | 43.6 ± 1.3 s |
| Minimum obstacle distance | 1.04 ± 0.04 m | 0.90 ± 0.07 m | 1.24 ± 0.15 m | 3.52 ± 1.15 m | 1.67 ± 0.32 m |
| Actions changed by the shield | 17 ± 2% | 34 ± 4% | 29 ± 7% | 21 ± 8% | 25 ± 5% |

- **993 of 1,000 episodes reached the destination.** Of the other seven, two ended in a collision, two off the road and three out of time.
- **Convergence:** 127,000 ± 27,000 of 600,000 training decisions until the average reward reached 90% of its final value. The shield already prevents nearly all failures in the first episodes, so what the agent learns is to drive well inside it. In the first agent's training, from the first to the last tenth, the average speed rose from 7.0 to 8.5 m/s, the penalties for jerk and weaving fell by about two thirds, and the shield changed 16% of the actions instead of 24%.
- **Minimum obstacle distance** is the smallest gap between the two bodies in an episode, averaged over episodes. It is about 1 m where parked cars have to be passed; episodes without any obstacle nearby count as 10 m.
- These numbers belong to the agent and the shield together. Trained without the shield, it reaches 53% of the destinations.

<img src="docs/results/agent/trajectories.png" alt="Four test roads seen from above, one for each obstacle mix, with the path of the agent from source to destination around parked and moving vehicles">

<img src="docs/results/agent/learning.png" alt="Average reward and share of episodes that reach the goal over 600,000 training decisions, mean and spread over five training seeds">

All tables, with the numbers of each agent, are in [docs/results/agent](docs/results/agent/results.md).

### With and without the shield

The same method trained and tested with the shield and without it, five agents each. Every number is out of 1,000 test drives; the denser traffic is described [further down](#compared-with-published-methods):

| Traffic | Shield | Reached the goal | Collision | Off road | Time out |
|---|---|---:|---:|---:|---:|
| Normal | with | **993 (99.3%)** | **2 (0.2%)** | 2 | 3 |
| Normal | without | 529 (52.9%) | 360 (36.0%) | 88 | 23 |
| Denser | with | **937 (93.7%)** | **1 (0.1%)** | 2 | 60 |
| Denser | without | 248 (24.8%) | 490 (49.0%) | 123 | 139 |

### Compared with published methods

Five methods from recent papers, rebuilt on the same task, and three versions of this one with a part taken out. All drove the same 200 test episodes with five training seeds each:

| Method | Success | Collision | Reward | Path length | Time to goal | Minimum distance | Convergence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid RL (proposed) | 99.3 ± 0.8% | 0.2 ± 0.3% | 35.5 ± 0.4 | 357 ± 1 m | 43.6 ± 1.3 s | 1.67 ± 0.32 m | 127 ± 27k |
| PPO | 26.9 ± 10.5% | 26.8 ± 11.9% | 4.8 ± 5.2 | 346 ± 12 m | 52.6 ± 2.8 s | 3.18 ± 1.13 m | 352 ± 163k |
| CLS-TD3 | 41.9 ± 22.9% | 42.5 ± 3.2% | 6.6 ± 11.8 | 353 ± 14 m | 59.6 ± 15.2 s | 2.56 ± 1.14 m | 362 ± 195k |
| MPC + PPO | 95.3 ± 1.5% | 3.7 ± 1.3% | 29.3 ± 0.6 | 357 ± 1 m | 38.5 ± 0.2 s | 0.70 ± 0.03 m | 39 ± 8k |
| TD3 + zonotope shield | 78.9 ± 5.1% | 4.4 ± 1.8% | 18.7 ± 3.1 | 351 ± 4 m | 48.2 ± 4.9 s | 1.42 ± 0.49 m | 32 ± 13k |
| Conformal MPC | 99.9 ± 0.2% | 0.0 ± 0.0% | 26.9 ± 0.2 | 359 ± 0 m | 47.5 ± 0.1 s | 2.50 ± 0.08 m | – |
| No shield | 52.9 ± 6.2% | 36.0 ± 9.8% | 15.0 ± 2.2 | 348 ± 6 m | 48.3 ± 3.4 s | 1.84 ± 0.33 m | 299 ± 88k |
| Shared margin | 99.2 ± 0.8% | 0.3 ± 0.3% | 35.4 ± 0.4 | 356 ± 1 m | 43.3 ± 0.7 s | 1.58 ± 0.11 m | 133 ± 27k |
| No screening | 99.2 ± 0.3% | 0.5 ± 0.0% | 35.6 ± 0.2 | 356 ± 1 m | 42.7 ± 1.1 s | 1.43 ± 0.06 m | 128 ± 16k |

- **Safety.** Conformal MPC, which plans instead of learning to drive, is slightly ahead: it had no collision in 1,000 episodes, the proposed agent two. The difference is within the spread between seeds.
- **Pace.** The proposed agent arrives about 4 s before conformal MPC. MPC + PPO is 5 s faster still, with 37 collisions.
- **Reward** contains a term for the learned margins, which only the proposed method can see. Without it, MPC + PPO scores as high.
- **What the parts bring.** The shield prevents nearly all collisions. One shared margin, or no screening, makes no measurable difference to safety here; screening saves computing time.
- PPO and CLS-TD3 have no safeguard and are still far behind after the 600,000 training decisions every learning method gets here.

<img src="docs/results/comparison/trajectories.png" alt="Four test roads seen from above, one for each obstacle mix, with the paths of all six methods from source to destination; crosses mark collisions">

**In denser traffic**, on 50 other roads with 1.4 to 1.9 times as many obstacles and less give-way, the same agents without further training:

| Method | Success | Collision | Time out | Time to goal |
|---|---:|---:|---:|---:|
| Hybrid RL (proposed) | **93.7 ± 1.8%** | **0.1 ± 0.2%** | 6.0 ± 1.7% | 54.0 ± 1.6 s |
| MPC + PPO | 91.4 ± 1.5% | 6.1 ± 1.2% | 2.5 ± 1.2% | 45.1 ± 0.8 s |
| Conformal MPC | 89.6 ± 0.4% | 0.5 ± 0.4% | 9.9 ± 0.5% | 56.0 ± 0.2 s |
| TD3 + zonotope shield | 67.6 ± 4.4% | 4.7 ± 1.4% | 27.7 ± 4.1% | 51.3 ± 4.4 s |
| CLS-TD3 | 14.6 ± 8.0% | 68.8 ± 12.6% | 13.9 ± 19.2% | 60.7 ± 10.7 s |
| PPO | 12.3 ± 4.4% | 21.1 ± 6.0% | 46.2 ± 8.3% | 66.7 ± 4.2 s |

Here the proposed agent reaches the most destinations. Its failures are almost all time outs: it waits rather than taking a risk.

**With a neural predictor.** A small network, trained on MetaDrive traffic, brings the predicted paths from 3.4 to 2.3 m off after 4 s, but the driving stays the same: 997 instead of 993 of 1,000 episodes reach the goal in normal traffic, 929 instead of 937 in denser traffic, both within chance. It is therefore optional.

What each method keeps from its paper, the results per obstacle mix and the learning curves are on the page about the [comparison](docs/modules/comparison.md).

### On real road networks

The first of the five agents, without further training, on the roads of Coimbatore: real road networks, MetaDrive's car physics, simulated traffic with the vehicles of the place (two-wheelers, auto-rickshaws, buses, lorries and cars). Ten drives of 350 m with each obstacle mix past a known place, 240 in all. In the two mixes with mostly or only moving vehicles the roads are crowded, with 48 and 60 moving vehicles around the car, side by side and in slow streams:

| Place | Drives | Arrived | Collisions | Timed out | Time to goal | Changed by the shield |
|---|---:|---:|---:|---:|---:|---:|
| Avinashi Road, PSG Tech | 40 | 40 | 0 | 0 | 50.4 s | 22% |
| Bharathiyar Road, Gandhipuram | 40 | 30 | 0 | 10 | 59.1 s | 40% |
| Big Bazaar Street, Town Hall | 40 | 40 | 0 | 0 | 55.4 s | 23% |
| Bus stand and lake road, Ukkadam | 40 | 38 | 0 | 2 | 56.3 s | 29% |
| Near VOC Park, Race Course | 40 | 38 | 1 | 1 | 47.1 s | 30% |
| Thadagam Road, R.S. Puram | 40 | 29 | 0 | 11 | 45.6 s | 34% |
| **All** | **240** | **215 (90%)** | **1** | **24** | 52.3 s | 30% |

| Obstacle mix | Drives | Arrived | Collisions | Timed out | Time to goal |
|---|---:|---:|---:|---:|---:|
| Only static | 60 | 55 | 0 | 5 | 31.8 s |
| Mostly static | 60 | 54 | 1 | 5 | 41.9 s |
| Mostly dynamic, crowded | 60 | 54 | 0 | 6 | 65.5 s |
| Only dynamic, crowded | 60 | 52 | 0 | 8 | 71.3 s |

In the collision the car crept past a standing car at walking pace and touched its corner. Of the 24 drives that timed out, ten, all at R.S. Puram, ended in jammed traffic, nine of them around the same junction. The junctions have no signals, and a jam in view of the car is not cleared away. In nine more the car stopped right behind a parked car or a barrier, too close to steer round it, and the agent cannot reverse. In the other five, all at Gandhipuram, it stopped with no obstacle close ahead, and the shield allowed no way on from there.

An earlier test with cars and lorries only, on Avinashi Road at places drawn at random and not used while the scenarios were built, 40 episodes:

| Metric | Only static | Mostly static | Mostly dynamic | Only dynamic | All |
|---|---:|---:|---:|---:|---:|
| Success rate | 100% | 100% | 100% | 100% | 100% |
| Collision rate | 0% | 0% | 0% | 0% | 0% |
| Average episodic reward | 40.0 | 36.7 | 33.4 | 32.0 | 35.5 |
| Time to goal | 30.5 s | 38.6 s | 48.2 s | 54.9 s | 43.1 s |
| Minimum obstacle distance | 0.87 m | 0.79 m | 1.07 m | 1.87 m | 1.15 m |
| Actions changed by the shield | 13% | 27% | 16% | 5% | 15% |

With 40 episodes the true failure rate can still be up to about 7% (95% confidence). The road has two lanes per direction here, where the training roads have three, so the gaps to standing cars are smaller. Neither test says how the agent would do in the city's real traffic: vehicles follow the simulator's rules, there are no pedestrians or signals, and flyovers are only drawn, not driven on.

### Prediction on real traffic

The prediction module and its learned margins were also tested on [Argoverse 2](https://www.argoverse.org/av2.html), traffic recorded in six American cities: 5 s seen, the next 6 s predicted, on 23,113 vehicles from recordings used for nothing else.

| Prediction (most likely path) | ADE | FDE | True position inside the margins (target 95%) |
|---|---:|---:|---:|
| Constant velocity | 5.18 m | 13.27 m | |
| Statistical | 4.79 m | 11.72 m | 94.8% |
| Statistical + neural | **3.32 m** | **8.71 m** | 94.3% |

ADE is the average distance to the true position, FDE the distance at 6 s. The learned margins stay near their target at every step, where a fixed margin of 1 m plus 0.5 m per second covers 60 to 71%. Networks built only for this benchmark are more accurate (about 1.7 m and 4.3 m). Details, figures and comparisons are under [prediction and margins](docs/modules/prediction.md#tested-on-real-traffic-argoverse-2).

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.10 to 3.13 |
| Learning | Stable-Baselines3 (PPO), PyTorch, Gymnasium |
| Simulation | MetaDrive 0.5 (Bullet physics); built-in 2D simulator in NumPy |
| Prediction, reachability, shield | NumPy only |
| Road networks | MetaDrive's generator; OpenStreetMap or Overture Maps through SUMO `netconvert` (optional) |
| Films | MetaDrive's renderer (Panda3D), Pillow, FFmpeg (optional) |
| Plots | Matplotlib |
| Tests and CI | pytest, GitHub Actions (Windows and Linux) |

## Architecture

```mermaid
flowchart LR
  SIM[MetaDrive] -->|vehicles, obstacles| SCR[Obstacle screening]
  SCR -->|high-risk| PRED[Prediction and<br/>learned margins]
  SCR -->|static, low-risk| REACH[Reachable sets]
  PRED --> REACH
  PRED -->|paths, margins, failures| OBS[Observation]
  REACH -->|16 rays| OBS
  OBS --> PPO[PPO agent]
  PPO -->|speed, place on the road| SHIELD[Safety shield]
  REACH --> SHIELD
  SHIELD -->|safe action| CTRL[Pure pursuit and PID]
  CTRL -->|steering, acceleration| SIM
```

One decision takes 0.2 s of driving. The simulator runs at 0.1 s steps with its physics at 0.02 s.

### The agent

**Action.** Two numbers from -1 to 1: the target speed, 0 to 12 m/s, and where to be across the drivable road, right edge to left edge. Steering follows a point a short way ahead on the target line, moved over no faster than 3.5 m/s² of sideways acceleration allows; the speed target is capped by the bends ahead.

**Observation.** 186 numbers, all scaled to about -1 to 1:

| Group | Content |
|---|---|
| Ego and route (26) | junction ahead, speed, acceleration, place on the road, heading, steering, last action and how much the shield changed it, room to both edges now and 15 and 35 m ahead, speed the bends allow, distance to go, four points of the road ahead |
| Obstacles (6 x 24) | place and speed along and across the road, size, static or moving; predicted place and learned margin after 1, 2, 3 and 4 s on the likeliest destination; one flag per kind of prediction failure |
| Reachable sets (16) | distance to the nearest set along 16 rays, denser straight ahead, up to 50 m |

High-risk and static obstacles come first, as screening labels them; objects standing side by side with no way between them count as one.

**Reward per decision.**

| Term | Value |
|---|---|
| Progress | +0.1 per metre along the route |
| Destination | +10 |
| Collision, or leaving the road | -15 |
| Margin intrusion | down to -0.1, when the next 2 s come within 0.5 m of a reachable set |
| Jerk and hard braking | -0.004 per m/s³ (up to 15), -0.02 per m/s² beyond 3 m/s² of braking |
| Weaving | -0.05 times the share of the road the target moves |
| Time | -0.02 |
| Shield | -0.05 when it changes the action, and up to -0.1 more by how far |

**Hyperparameters** (`PPOSettings` in `hpr/rl/training.py`):

| Setting | Value | Setting | Value |
|---|---|---|---|
| Decisions in all | 600,000 | Discount | 0.99 |
| Parallel simulators | 8 | GAE lambda | 0.95 |
| Decisions per update | 8 x 256 | Clip range | 0.2 |
| Minibatch | 256 | Value loss weight | 0.5 |
| Epochs per update | 10 (stops at KL 0.03) | Entropy weight | 0 |
| Learning rate | 3e-4 falling to 5e-5 | Gradient clipping | 0.5 |
| Networks | two of 256 + 256, tanh | Starting spread (log std) | -0.5 |

An episode is cut off in training when the ego has not moved on for 25 s; its value is estimated rather than counted as an end.

### The safety shield

1. **Roll out.** The action is simulated 2 s ahead with the same control law that will drive it, on a bicycle model. In MetaDrive the car ends up within about 0.45 m of this in 95% of cases after 2 s, and it is renewed every 0.2 s.
2. **Check.** The body swept over each 0.2 s interval must stay 0.15 m clear of every reachable set of that interval, and inside the road. Static objects need less below 5 m/s: their sets have a margin of their own.
3. **Replace.** If it does not, other speeds are tried on every lane, on the current line and on the one asked for, and the safe action closest to the agent's is taken.
4. **Fail-safe.** If none is safe, the action is taken that meets a set latest and stays clear, for longest and by most, of where each vehicle will most likely be. Full braking is among the options.

Two rules keep it from freezing the car. Standing still is allowed even inside a set, and moving away from a set that is already too close is never forbidden; but a stopping place outside every set comes first, and when a vehicle is likely to run into the ego, standing or not, the shield looks for a way out. In the same way it keeps enough room behind a parked car to steer round it, since the ego does not reverse. While an action keeps to the ego's lane, traffic beside it is trusted to stay in its own lane until it starts to move over, as in responsibility-sensitive safety; an action that leaves the lane is checked against every set in full.

### Prediction, margins and reachable sets

| Module | In short | Measured |
|---|---|---|
| [Obstacle screening](docs/modules/screening.md) | worst-case reach check, then time to collision along the ego's route, closing in from the side, turning or hard braking near its path | 98.9% of dangers caught before the conflict on 200 random runs, 72% fewer vehicles sent to prediction than before tuning |
| [Prediction and margins](docs/modules/prediction.md) | Bayesian filter over destinations, one path per likely destination, conformal margins from a memory of errors shared between vehicles | margins cover 95% or more for every type of move on the built-in maps; one shared margin covers only 89% of lane changes |
| [Reachability](docs/modules/reachability.md) | one set of capsules per obstacle and 0.2 s interval: worst case along the lanes for low-risk vehicles, per destination with its margin for high-risk ones, wider after a prediction failure | 99.9% of real conflicts caught, with a safe option left on 70% of steps against 42% for the pure worst case |

These three were measured in the built-in simulator on random traffic; each page has the full tables. The repository also holds a [search-based planner](docs/modules/planner.md) that uses the same sets without learning; the agent shares its route geometry, lane rules and controllers. The simulators, maps and traffic are described under [environment](docs/modules/environment.md).

### Project Structure

```text
hpr/
  rl/             the learning agent: action model, safety shield, observation, reward,
                  Gymnasium environment, PPO training, evaluation, figures
    baselines/    published methods rebuilt for comparison: LSTM predictors, MPC, zonotope shield, TD3
  env/            MetaDrive scenarios and the built-in 2D simulator, maps, traffic, sensor model
  screening/      which obstacles matter
  prediction/     destinations, paths, learned margins, failure detection
  reachability/   reachable sets and the collision check against them
  planning/       route geometry, lane rules, pure pursuit and PID, search-based planner
  video/          recorded drives, the 3D scene, the display over it, films
  benchmarks/     recorded real traffic: Argoverse 2 reader and prediction test
  evaluation/     closed-loop comparison of the search-based planner's variants
scripts/          train_agent.py, evaluate_agent.py, show_scenarios.py, record_demo.py,
                  drive_places.py, evaluations per module, OpenStreetMap and Overture Maps conversion
examples/         animated demos per module
models/           a trained agent with its learned margins, and the two networks that correct predicted paths
maps/             two small road networks; converted places are saved here
docs/modules/     how each module works and how it was measured
docs/results/     evaluation reports and figures
tests/            pytest suite
```

### Design decisions

- **A place on the road, not a steering angle:** the agent chooses where to be and how fast, and a controller that is easy to simulate gets it there. The shield can then say exactly where an action leads, and exploration gives lane changes instead of a car that jitters.
- **The shield is part of the world the agent learns in:** it is on during training, so the agent never needs a crash to learn, and a small cost for every change teaches it to choose safe actions itself.
- **The closest safe action, not the brakes:** stopping is always the easy answer and often leaves the ego stuck behind an obstacle it could have passed.
- **Sets for the shield, predictions for the agent:** the shield must not miss anything, so it uses the full sets. The agent needs to know what is likely, so it sees the likeliest path, how far to trust it, and only the distance to the sets.
- **Places measured from the middle of the road:** an action or an obstacle's place means the same on every road and in every lane, which lets one policy drive roads it has never seen.
- **Margins travel, destinations do not:** every episode is another road. What was learned about a type of move is kept; what belongs to the lanes of one map is dropped.

## Getting Started

### Prerequisites

- Python 3.10 to 3.13 (3.12 recommended) from [python.org](https://www.python.org/downloads/)
- About 3 GB of disk space for PyTorch and MetaDrive on Windows, 7 GB on Linux, where PyTorch brings its CUDA libraries; no GPU is needed, the networks are small and train on the CPU
- Optional: SUMO `netconvert` for converting real roads (`pip install eclipse-sumo`), FFmpeg for films

### Installation

Open **PowerShell** in the folder where you keep projects:

```powershell
git clone https://github.com/jafersathikb48/hybrid-prediction-reachability.git
cd hybrid-prediction-reachability
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[metadrive,rl]"
python -m metadrive.pull_asset
```

The last line downloads MetaDrive's assets once (about 200 MB). If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again. On Linux or macOS use `source .venv/bin/activate`.

`python -m hpr.check_gpu` reports CPU cores, PyTorch, CUDA, MetaDrive and SUMO.

## Usage

### Try the trained agent

The first of the five agents in the results is in `models\agents`, so nothing has to be trained first. Eight test drives, two with each obstacle mix, take a minute or two:

```powershell
python scripts\evaluate_agent.py --agents models\agents --episodes 2 --out outputs\first_look
```

This writes the tables and a picture of four of the drives to `outputs\first_look`. The film and place scripts below take the same `--agents models\agents`.

### Training

```powershell
python scripts\train_agent.py                                 # the full method, training seed 0
python scripts\train_agent.py --seed 1 --simulators 10        # another seed, more processes
python scripts\train_agent.py --method no_shield              # a variant
```

| Method | What is different |
|---|---|
| `hybrid` | the full method |
| `no_shield` | the same agent without the shield |
| `shared_margin` | one learned margin for all vehicles instead of one per destination |
| `no_screening` | every obstacle predicted, none given priority |
| `neural_paths` | the predicted paths corrected by a small network; made from a trained `hybrid` agent with `scripts\refine_agent.py` |
| `ppo` | published: PPO on the present places and speeds of the obstacles |
| `cls_td3` | published: TD3 with trajectories predicted by a CM-LSTM and composite prioritised replay |
| `mpc_ppo` | published: PPO sets the speed a model predictive controller drives at |
| `td3_zonotope` | published: TD3 behind a shield of reachable zonotopes |
| `conformal_mpc` | published: model predictive control outside conformal prediction regions; only its predictors are trained |

The published methods are rebuilt on the same roads, traffic, reward and controllers; what each keeps from its paper and what had to change is on the page about the [comparison](docs/modules/comparison.md). `cls_td3` and `conformal_mpc` first record 240 episodes of traffic to train their predictors on, once, in about half an hour.

Agents are saved in `outputs\agents\<method>\seed_<n>`. The same command continues a run that was stopped. A run of 600,000 decisions, 33 hours of driving, takes about two hours on four CPU cores.

### Evaluation

```powershell
python scripts\evaluate_agent.py                              # all trained agents, 50 episodes per mix
python scripts\evaluate_agent.py --episodes 10 --workers 8
python scripts\evaluate_agent.py --dense --out outputs\evaluation_dense    # more obstacles, other roads
python scripts\evaluate_agent.py --replot                     # tables and figures from saved results
```

Test episodes use seeds from 0, training episodes from 1000, so no road is seen in both. The simulator is rebuilt for every test episode, which makes each one repeat exactly whatever was driven before it. Tables, learning curves and trajectory plots go to `outputs\evaluation`.

On a real road network:

```powershell
pip install -e ".[maps]"
python scripts\overture_to_net.py --preset avinashi_road_peelamedu
python scripts\evaluate_agent.py --map maps\avinashi_road_peelamedu.net.xml --first-seed 100 --episodes 10
```

### Films

```powershell
pip install -e ".[video]"                                     # and FFmpeg: winget install ffmpeg
python scripts\record_demo.py                                 # one test drive per obstacle mix
python scripts\record_demo.py --drives only_dynamic:7 --workers 1
python scripts\record_demo.py --map maps\avinashi_road_peelamedu.net.xml --place "Avinashi Road, Coimbatore" --map-drives mostly_dynamic:109
```

Test drives and a film at the six places in Coimbatore:

```powershell
python scripts\overture_to_net.py --preset gandhipuram         # likewise avinashi_road_peelamedu, town_hall_ukkadam, race_course, rs_puram
python scripts\drive_places.py --workers 3                    # results in outputs\places\results.json
python scripts\drive_places.py --film town_hall:mostly_dynamic:200 ukkadam:mostly_dynamic:200
```

`--busy 2` fills the roads as in the results above (use a new `--out` folder and `--drives 10`). `--look blender` draws the same recorded drives again with Blender's ray tracer, as in the film above; it needs Python 3.13 and `pip install -e ".[video,blender]"`, and takes a few hours for a drive of one minute on four CPU cores. An interrupted film goes on where it stopped.

Roads, building outlines, flyovers, water, and the names of shops and landmarks come from Overture Maps. Fronts, trees, most building heights and the shapes of temples, churches and clock towers are made up. Another place needs only an entry in `ROUTES` in `hpr/env/places.py`.

The films are written to `outputs\demo\demo.mp4` and `outputs\places\places.mp4`. Every worker takes about 2.5 GB of memory. Without a graphics card a second of film takes about a minute on four CPU cores; on a server without a display, start the script with `xvfb-run`.

### Driving with a trained agent

```python
from hpr.rl.evaluation import Trained, make_driver, run_episode
from hpr.rl.scenarios import MetaDriveScenarios

env, policy = make_driver(Trained("hybrid", 0, "models/agents/hybrid/seed_0"), MetaDriveScenarios())
print(run_episode(env, policy, seed=7, mix="mostly_dynamic"))
env.close()
```

`DrivingEnv` is a normal Gymnasium environment, so any other algorithm can be trained on the same task:

```python
from hpr.rl.env import DrivingConfig, DrivingEnv
from hpr.rl.scenarios import BuiltInScenarios, MetaDriveScenarios

env = DrivingEnv(MetaDriveScenarios(), DrivingConfig(shield=True))      # BuiltInScenarios() needs no MetaDrive
obs, info = env.reset(options={"seed": 3, "mix": "only_static"})
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

### Scenarios

```powershell
python scripts\show_scenarios.py --seed 3                     # one road with each obstacle mix, as a figure
```

<img src="docs/images/metadrive-mixes.png" alt="One MetaDrive road with two junctions and a curve, drawn four times with the only static, mostly static, mostly dynamic and only dynamic obstacle mixes">

Demos and evaluations of the single modules are listed on their pages under [docs/modules](docs/modules).

## Testing

```powershell
pytest                          # all 402 tests, about four minutes
pytest tests\test_rl_shield.py  # the safety shield only
```

GitHub Actions lints the code with `ruff check .` and runs the suite on Windows and Linux with Python 3.10 and 3.13 on every push, and once with MetaDrive, SUMO, PyTorch and Stable-Baselines3 installed; tests that need one of these are skipped where it is missing.

## Limitations

- **Simulated traffic only.** MetaDrive's drivers keep lanes, follow and yield by rules; they do not negotiate the way people do. In dense traffic two of them can overlap for a moment, away from the ego. The sensor model adds noise and missed detections but no wrong ones.
- **The shield is as good as its assumptions.** Cars may brake at up to 8 m/s² and steer to their limits, but one that drives into the ego's lane from right beside it is only counted once it moves over at 0.5 m/s, and then there may be no time left to avoid it.
- **Two seconds ahead.** The shield sees 2 s. At 12 m/s the ego needs up to 1.8 s to stop, so higher speeds would need a longer horizon.
- **The ego does not reverse.** The shield keeps room to steer round what stands in the way, but this is a preference: braking for something else can still leave the ego too close behind an obstacle, and it then waits until the time runs out.
- **Trained for MetaDrive.** The built-in simulator counts arrival only near a goal point in one lane, which the agent cannot see, so there it often reaches the end of the road beside the goal and the drive is not counted as a success. Results come from MetaDrive.
- **One road type.** Training roads have three lanes per direction, no traffic lights and no pedestrians.
- **Stuck traffic is removed.** On MetaDrive's roads, simulated vehicles that have stood still for 10 s, usually because two of them block each other, are taken off the road. On the real roads this happens only out of the camera's view.
- **It can get stuck.** On the real roads 24 of 240 drives ended with the car standing until the time ran out: ten times in jammed traffic, nine times too close behind an obstacle, five times with no obstacle close ahead but no way on that the shield allowed.
- **Real roads, simulated traffic.** The networks are real, but lane counts are defaults for the type of road, and the traffic on them is simulated.
- **Module measurements** (screening, prediction, reachability) come from the built-in simulator with mixed Indian traffic, not from MetaDrive; prediction is also tested on recorded traffic (Argoverse 2). Their own limits are listed on their pages.

## License

Released under the [MIT License](LICENSE).

## Author

**Jafer Sathik B** · [@jafersathikb48](https://github.com/jafersathikb48)
