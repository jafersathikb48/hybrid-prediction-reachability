# Prediction and learned margins

For every vehicle: where it may be heading, the path it would take, and how far off that prediction may be, learned from the errors made on vehicles before it. Part of the [driving system](../../README.md).

## Parts

| Part | What it does |
|---|---|
| **Destination prediction** | For every tracked vehicle, the destinations it may be heading for (straight, left, right, lane changes, U-turns) with probabilities updated by Bayes' rule every 0.2 s from its sideways offset, its heading towards each path, whether it could still take the bend ahead at its speed, and braking. A prior per lane is learned from the destinations passing vehicles took. |
| **Trajectories** | One 4 s trajectory per likely destination along that destination's lane path: the current acceleration fades out, the vehicle slows for bends, keeps a safe gap to the vehicle ahead (IDM) and pulls away towards the road's usual speed. Lane changes follow a smooth sideways profile. |
| **Learned safety margins** | Conformal margins learned from the prediction errors of vehicles already seen, kept per destination and move type at each speed band (group-conditional conformal prediction), scaled to each vehicle's own error level and adapted online. The destination set passed to planning holds the most likely destinations up to a learned level. |
| **Learning without ground truth** | Each prediction is checked once its 4 s have passed. The destination the vehicle took is decided from the ego's own observations: the path that fits the observed track, or, while paths still coincide, the lane the vehicle comes out on. |
| **Failure responses** | Four kinds of prediction failure, each with its own response: intent (took another destination: the destination set is widened), speed (sudden brake or start: an along-path envelope), behaviour (fits no lane path: worst-case reachability), tracking (new or broken track: worst-case reachability). |
| **Neural refinement** | Optional. A small network (about 90k weights) corrects each physics trajectory along and across its path. Trained with PyTorch on a laptop GPU, run in NumPy, so driving needs no PyTorch; margins are still learned from traffic, so coverage does not rely on it. |
| **Prediction evaluation** | Calibration then test scenarios per map, scored against ground truth: destination accuracy, lane-change detection, trajectory error against constant-velocity and CTRA baselines, margin coverage per move type for five margin policies side by side, failure responses, and statistical against statistical + neural. |

## Pictures

| Junction: three possible destinations, each with its learned margin | Destination probabilities: a late turn picked up within 0.4 s |
|---|---|
| <img src="../images/prediction-intersection.png" alt="Car entering a junction with straight, right and left trajectories, each inside a shaded margin, probabilities 45, 45 and 10 percent"> | <img src="../images/prediction-probabilities.png" alt="Destination probabilities over time: right and straight near 50 percent, then left rises to 100 percent as the car turns left"> |

| Sudden brake: a speed failure and its along-path envelope | |
|---|---|
| <img src="../images/prediction-sudden-brake.png" alt="Lead car braking hard on a straight road, labelled speed failure, with a red band along its lane showing where it may be"> | The lead car brakes at 7 m/s². Its measured speed drops 2.2 m/s below the prediction within 0.4 s, so it is flagged as a **speed failure**: its margins grow and, for 2 s, it may be anywhere along the red stretch of its lane, from a full stop to speeding up. |

**Prediction measured on 250 random runs** (160 on the built-in maps, 90 on nine Coimbatore areas; realistic sensor):

<img src="../results/prediction/builtin_margin_coverage.png" alt="Coverage by move type for five margin policies: the fixed margin falls to 75 to 88 percent, one pooled margin covers lane changes only 89 percent, per-destination margins stay at or above 95 percent for every move">

<img src="../results/prediction/builtin_trajectory_error.png" alt="Trajectory error over 4 s: constant velocity and CTRA reach about 7 m, the statistical predictor 3.6 m and statistical plus neural 2.5 m; the learned margin shrinks from 4.3 to 3.2 m with the network at the same coverage">

## How it works

Prediction runs after screening at every planning step (`Predictor.update(state, screening)`), for every visible vehicle; the high-risk ones go on to planning.

1. **Lane and candidates.** The vehicle is matched to a lane by position and heading. Its candidate destinations are the moves that lane allows; inside a junction they narrow to the routes through it. Each destination's lane path is extended along the road ahead so a full 4 s trajectory always fits.
2. **Destination probabilities.** A Bayesian filter: a small switch rate towards the learned prior per lane, then each destination's likelihood from the vehicle's sideways offset from its path, its heading against the path a little ahead, whether it could still take that path's next bend at its speed without braking hard, and unexplained braking. A floor keeps every destination possible, so a late turn is picked up within a few steps.
3. **Trajectories.** One per likely destination (up to six), rolled out along its path: acceleration fading over 1 s, speed capped by the bends ahead, a safe gap to the vehicle or ego ahead on that path (IDM), and pulling away towards 85% of the speed limit after a stop. The optional network then shifts each one along and across its path.
4. **Margins.** For destination `d` of move type `m` at speed band `b`, the margin at step `k` is the vehicle's personal scale times the conformal quantile `Q_{1-alpha_m}` of the errors stored for the most specific group with at least 60 errors: `d` at band `b`, then `m` at band `b`, then `m`, then all traffic. Quantiles use the finite-sample rank `ceil((n + 1)(1 - alpha))`. The level `alpha_m` starts at 5% and moves within 2.5% to 10% with the misses seen (adaptive conformal inference). The destination set is the most likely destinations whose probabilities add up to a level adapted the same way.
5. **Failure checks.** Every observation is compared with the predictions made 0.6 and 1.2 s earlier, and the measured speed with the speed predicted 0.4 and 0.6 s earlier. Two misses in three checks, or one gross miss, starts a failure with its response for 2 to 3 s, and the vehicle's margins grow by 20 to 100% while it decays.
6. **Learning.** Once 4 s have passed, each prediction is checked: the destination taken is the path that fits the observed track within 0.5 m of the best, settled by the lane the vehicle comes out on when paths coincide. Its errors at every step go into the shared memory under that destination, move type and speed band, divided by the vehicle's scale. Clear-cut outcomes also teach the destination prior.

All settings are dataclasses: `PredictionConfig`, `IntentConfig`, `RolloutConfig`, `MemoryConfig` and `FailureConfig` in `hpr/prediction/`.

## How it is measured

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

Full reports: [built-in maps](../results/prediction/builtin_maps.md) and [Coimbatore](../results/prediction/coimbatore.md).

## Tested on real traffic: Argoverse 2

Everything above is measured on simulated traffic. [Argoverse 2 motion forecasting](https://www.argoverse.org/av2.html) is recorded traffic from six American cities: a survey car's view of 11 s at a time, with the lane map. The module sees the first 5 s and predicts the next 6 s, on the lane map read into the same form as every other map. Its method and settings are the ones used in simulation; only the horizon is longer (6 s instead of 4 s) and the network is trained again on real traffic.

Three sets of recordings that share nothing are used: 29,960 from the training split to train the network, 4,000 to learn the margins, and all 24,988 of the validation split for the test, during which the margins stay as they are. The benchmark scores one chosen *focal* vehicle per recording, picked for being interesting (23,113 cars, buses and motorcycles; the 7.5% where it is a pedestrian or cyclist are left out).

<img src="../results/argoverse/examples.png" alt="Four recorded situations with the lanes in grey: straight on, a left turn, a right turn and a lane change; the predicted paths with their probabilities and growing margins lie close to what the vehicle did next">

The first fitting validation recording of each kind, not picked by result. In the third the module still gives the right turn only 5% at the moment of the forecast, a wrong first guess, but the turn is among its destinations.

**Distance error of the most likely destination** (ADE: average over the 6 s; FDE: at 6 s; miss: more than 2 m off at 6 s):

| Model | ADE | FDE | Miss rate | 1 s | 2 s | 4 s |
|---|---:|---:|---:|---:|---:|---:|
| Constant velocity | 5.18 m | 13.27 m | 90.7% | 0.81 m | 2.17 m | 6.78 m |
| Constant turn rate and acceleration (CTRA) | 5.28 m | 15.04 m | 90.8% | 0.71 m | 1.90 m | 6.73 m |
| Statistical | 4.79 m | 11.72 m | 85.0% | 0.96 m | 2.27 m | 6.22 m |
| Statistical + neural | **3.32 m** | **8.71 m** | **79.4%** | **0.58 m** | **1.39 m** | **4.24 m** |
| Statistical + neural, best of up to 6 destinations | 2.58 m | 6.42 m | 74.0% | 0.57 m | 1.28 m | 3.40 m |

**Learned margins** on the same vehicles, target 95%. The first column counts every vehicle, also those that followed none of their predicted paths; the others look at the margin around the destination taken.

| Model | Inside the margin of any destination passed on | Margin of the destination taken | Fixed margin (1 m + 0.5 m/s) for comparison | Mean margin at 1 / 2 / 4 s |
|---|---:|---:|---:|---:|
| Statistical | 94.8% | 94.1% | 60.4% | 2.1 / 5.3 / 15.2 m |
| Statistical + neural | 94.3% | 94.1% | 71.4% | 1.6 / 3.9 / 12.4 m |

<img src="../results/argoverse/error_and_coverage.png" alt="Three charts over 6 s: distance error, lowest for statistical plus neural; coverage, flat at 94 percent for both learned margins while the fixed margin falls to a third; mean margin, growing to 26 and 29 m">

What this shows:

- **The margins hold on real traffic.** Coverage stays between 93.8% and 94.2% at every whole second up to 6 s, on roads and drivers never seen, while the fixed margin falls to a third of the positions at 6 s. In everyday traffic (all 60,379 vehicles in 3,000 recordings, margins learned from all vehicles in 1,000 others) 95.6 to 95.9% of positions are covered.
- **Real drivers are harder to predict than simulated ones.** The statistical error at 4 s is 6.2 m against 3.6 m on the built-in maps, although the focal vehicles are also picked to be difficult. The error is mostly along the path: when a driver will brake, stop or pull away. So the margins are wide beyond about 3 s.
- **The network has to learn from real traffic.** Trained on Argoverse 2 it cuts the error at 4 s by 32%; the one trained in simulation manages only 9%.
- **The failure checks pick out the right vehicles.** Among moving vehicles in everyday traffic, the margins cover 97.4% for those whose prediction is trusted and only 68.7% for the 24% handed to worst-case reachability (just come into view, off the lanes, or behaving unlike any prediction).
- **Not everything in the method pays off here.** Margins per type of move alone reach 95.0% with 8.6 m on average (with the network). Scaling them to the vehicle and adapting the level gives 94.1% with 9.9 m: over 6 s, a vehicle's recent short errors say little about how it will be off later. In simulation the difference was small.

**Next to published results.** Networks built for this benchmark are far more accurate: QCNet reaches 1.69 m ADE and 4.32 m FDE for its single most likely path on the validation split ([Zhao et al., 2026](https://arxiv.org/abs/2608.03521), Table 1; all kinds of road users). The simple baselines in the [data set's own paper](https://arxiv.org/abs/2301.00493) (Table 5) are closer: 3.05 m and 8.28 m for an LSTM, 3.09 m and 7.71 m for WIMP; its constant-velocity figures (7.75 m and 17.44 m) are higher than the ones here, so the numbers are not directly comparable. This module is a small, explainable predictor that runs on a CPU inside a 0.2 s cycle, and what it adds is a margin that can be trusted. A stronger predictor could be plugged in under the same margins to make them smaller.

Full tables: [Argoverse 2 results](../results/argoverse/results.md).

## Usage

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

## Demo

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

## Running the evaluation

```powershell
python scripts\evaluate_prediction.py                                          # 4 maps x (20 + 40) runs
python scripts\evaluate_prediction.py --neural models\neural_predictor.npz      # also statistical + neural
python scripts\evaluate_prediction.py --maps gandhipuram town_hall_ukkadam --calib-seeds 60-64 --test-seeds 100-109
```

Writes `results.md`, `results.json` and figures to `outputs\prediction_eval\`. Recordings are cached in `outputs\prediction_runs\` and shared with training. Runs go in parallel processes: one per CPU thread on the built-in maps and at most 4 on real roads, since a busy place needs about 1 GB per process (set `--workers`). `--background-every 3` predicts low-risk vehicles every third step, and `--replot` redraws the figures from a saved `results.json`.

## Training the neural refinement

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu132   # CUDA build; see pytorch.org for yours
python scripts\train_neural_predictor.py                               # built-in maps, seeds 0-59
python scripts\train_neural_predictor.py --maps sample_grid gandhipuram:0-9 --seeds 0-59
```

The script records scenarios, replays them through the statistical predictor to collect inputs and targets, trains on the GPU when there is one, and writes `models\neural_predictor.npz` with a JSON report. Validation uses whole scenarios that training never saw; evaluate on other seeds (the evaluation warns if they overlap).

The driving agent has its own network, `models\driving_predictor.npz`, trained on MetaDrive's traffic: there, the network above makes the most likely paths slightly worse (5.28 m off after 4 s, 5.08 m without it). The rows are recorded from what a trained agent sees while driving:

```powershell
python scripts\train_neural_predictor.py --metadrive outputs\agents\hybrid\seed_0 --out models\driving_predictor.npz
python scripts\refine_agent.py                                         # margins for the new paths; the policy stays
python scripts\evaluate_agent.py --methods hybrid neural_paths
```

240 training episodes gave 186,338 rows. On 24 episodes it never saw, the error of the path to the true destination fell from 0.46 to 0.37 m after 1 s, from 1.07 to 0.79 m after 2 s and from 3.42 to 2.34 m after 4 s.

## Running the Argoverse 2 test

```powershell
pip install -e ".[argoverse]"
python scripts\get_argoverse.py --split train --count 34000       # first 34,000 training recordings, about 9 GB
python scripts\get_argoverse.py --split val                       # all validation recordings, 6 GB
python scripts\train_neural_predictor.py --argoverse outputs\argoverse2 --out outputs\argoverse2\neural.npz
python scripts\evaluate_argoverse.py --neural outputs\argoverse2\neural.npz --simulated models\neural_predictor.npz
```

On four CPU cores, preparing the training rows takes about 20 minutes, training one minute, and the whole test about 45 minutes. Forecasts are kept in `outputs\argoverse2\forecasts`, so a second run takes under a minute. For a quick look, `--recordings 2000 --everyday 200` tests on fewer.

The data is published under CC BY-NC-SA 4.0. It is not included here, and neither is the network trained on it.

## Design decisions

- **Margins per destination, not one for everyone:** a single pooled margin is too wide for straight driving and too narrow for lane changes at the same time. Grouping errors by destination and move type keeps every group near its target, and a group that is still young borrows from the broader one above it.
- **Errors filed from the ego's own observations:** the simulator's truth is used only to score. When paths still coincide the check waits for the lane the vehicle comes out on, and a guessed label never teaches the destination prior or the set level, so wrong labels cannot reinforce themselves.
- **Predict every visible vehicle, plan with the high-risk ones:** all vehicles feed the memory, so margins are learned several times faster than from risky vehicles alone, at a few milliseconds per step.
- **A floor instead of pruning destinations:** a destination ruled out at 0.1% comes back within a few steps when the vehicle turns late; removing it would have meant a failure and a reset in every junction.
- **The adaptive level is bounded:** adaptive conformal inference pays back early misses with wider margins for a long time. Keeping the level within half to twice the target, and only adapting on learned margins, keeps it from swinging after the cold start.
- **The network corrects the physics, it does not replace it:** it starts at zero correction, cannot move a trajectory backwards along its path, and is bounded to 25 m along and 3 m across. Margins are still learned from traffic on top of it, so coverage holds even if the network is poor on a new kind of road.

## Limitations

- Prediction: on the Coimbatore roads, margins for left lane changes cover 87.5% of positions instead of 95%, with every margin method; every other move type, and every move on the built-in maps, reaches its target. Five calibration runs per place give few of these manoeuvres, but the cause is not yet pinned down.
- Prediction: when several destinations share the same path for the next 4 s, the most likely one is often the wrong lane further on (65% right on the built-in maps, 50% in Coimbatore). The most likely path is right 95% and 89% of the time, and planning uses the whole destination set.
- Prediction: only 35% (built-in maps) and 48% (Coimbatore) of hard brakes are flagged as speed failures within 1 s; a flag needs the speed to drop clearly below the prediction or two misses in a row.
- Prediction: about half of the destinations decided from observations are guesses, made when a vehicle left sight before choosing, and those are right only 45 to 48% of the time. Their errors are filed under every destination that fitted, so margins stay calibrated, but they never teach the destination prior.
- Prediction: the adaptive level keeps margins about 5% wider than the non-adaptive per-destination ones in steady traffic; that is the price of correcting itself when traffic changes.
- Prediction time grows with the number of vehicles in view, since every visible vehicle is predicted to feed the memory. On busy Coimbatore places it takes 47 ms per planning step on the laptop (110 ms in the slowest 1%), which fits the 200 ms step but leaves less room for reachability and planning. Predicting low-risk vehicles every third step brings it to 19 ms (53 ms), at the cost of slower learning and fewer failure checks for those vehicles: in a 24-run check, hard brakes caught fell from 40% to 13%.
- Both networks in `models/` are trained on simulated traffic only, each on one simulator, and the one for the built-in simulator does not help in MetaDrive. On real traffic it helps little (9% at 4 s on Argoverse 2). New traffic needs training again.
- On Argoverse 2 the margins grow to 12 m at 4 s with the network; the errors behind them are mostly along the lane. A vehicle on a real road can stop or pull away in that time, and nothing the module sees tells which; it has no traffic lights and does not know about pedestrians crossing.
- Argoverse 2 tests forecasts on their own. It says nothing about how the car would drive, since recorded vehicles do not react to it.
- Timing figures were measured in a Linux container unless they say laptop; the laptop on battery was about half as fast as when plugged in.
