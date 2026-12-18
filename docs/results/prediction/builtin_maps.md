# Prediction evaluation

Maps: sample_grid, sample_area, four_way_intersection, straight_road. Per map: 20 calibration scenarios (memory learns only), then 40 test scenarios (seeds 100-139), realistic sensor. 29,987 planning steps, 290,112 vehicle predictions scored per model. Target miss rate alpha = 5 %. Run time 64.3 min.

## Destinations

| | statistical | statistical + neural |
|---|---|---|
| Most likely destination is the true one | 65.2% | 65.2% |
| Most likely path is the true path (4 s) | 95.5% | 95.5% |
| ... when the true path turns or changes lane | 87.7% | 87.6% |
| True destination in the destination set | 92.7% | 92.7% |
| Destinations in the set (mean) | 1.93 | 1.93 |
| Log loss of the true destination | 0.881 | 0.881 |
| Lane changes detected | 94.4% | 94.5% |
| ... median delay after they start (s) | 0.8 | 0.8 |

## Trajectory error (m, mean distance to the true position)

| Model | 1 s | 2 s | 3 s | 4 s |
|---|---|---|---|---|
| constant velocity | 0.76 | 2.12 | 4.17 | 6.83 |
| CTRA | 0.62 | 1.81 | 3.92 | 6.91 |
| statistical, most likely destination | 0.43 | 1.06 | 2.15 | 3.62 |
| statistical, true destination | 0.40 | 0.96 | 1.93 | 3.25 |
| statistical + neural, most likely destination | 0.34 | 0.78 | 1.51 | 2.50 |
| statistical + neural, true destination | 0.30 | 0.66 | 1.26 | 2.08 |

## Safety margins (statistical)

Coverage: share of horizon steps where the true position was inside the margin of the true destination's trajectory. Worst move: the lowest coverage of any move type.

| Policy | Coverage | Worst move | Mean margin (m) |
|---|---|---|---|
| Fixed margin | 86.8% | 75.3% | 2.03 |
| Pooled conformal | 96.4% | 89.2% | 4.52 |
| Per destination | 96.1% | 95.6% | 4.11 |
| Per destination + personal | 95.8% | 95.4% | 4.09 |
| Full (+ adaptive level) | 96.2% | 95.6% | 4.29 |

| Coverage by move | straight | left | right | lane_change_left | lane_change_right | u_turn |
|---|---|---|---|---|---|---|
| Fixed margin | 87.9% | 84.2% | 85.5% | 77.9% | 75.3% | 89.8% |
| Pooled conformal | 96.4% | 96.2% | 97.0% | 90.3% | 89.2% | 97.0% |
| Per destination | 96.2% | 96.3% | 96.1% | 97.2% | 96.9% | 95.6% |
| Per destination + personal | 96.0% | 95.8% | 95.8% | 97.0% | 97.0% | 95.4% |
| Full (+ adaptive level) | 96.0% | 96.4% | 96.5% | 97.0% | 97.0% | 95.6% |

Destination set as a whole (every destination in the set with its margin, failure responses on): 96.5% of true positions covered (96.0% for high-risk vehicles).

## Safety margins (statistical + neural)

Coverage: share of horizon steps where the true position was inside the margin of the true destination's trajectory. Worst move: the lowest coverage of any move type.

| Policy | Coverage | Worst move | Mean margin (m) |
|---|---|---|---|
| Fixed margin | 92.6% | 84.4% | 2.03 |
| Pooled conformal | 96.4% | 92.4% | 3.25 |
| Per destination | 96.0% | 95.8% | 3.00 |
| Per destination + personal | 95.8% | 95.7% | 3.01 |
| Full (+ adaptive level) | 96.1% | 95.9% | 3.21 |

| Coverage by move | straight | left | right | lane_change_left | lane_change_right | u_turn |
|---|---|---|---|---|---|---|
| Fixed margin | 92.4% | 91.7% | 93.1% | 88.0% | 84.4% | 94.5% |
| Pooled conformal | 96.0% | 96.4% | 96.9% | 94.4% | 92.4% | 97.2% |
| Per destination | 95.9% | 96.0% | 95.8% | 97.6% | 97.9% | 96.2% |
| Per destination + personal | 95.8% | 95.8% | 95.7% | 97.9% | 98.0% | 96.1% |
| Full (+ adaptive level) | 95.9% | 96.2% | 96.3% | 97.8% | 97.9% | 96.2% |

Destination set as a whole (every destination in the set with its margin, failure responses on): 96.2% of true positions covered (95.7% for high-risk vehicles).

## Prediction failures (statistical)

| | |
|---|---|
| Intent failures detected | 1516 |
| Speed failures detected | 1351 |
| Behaviour failures detected | 197 |
| Vehicle-steps handed to worst-case reachability | 6.1% |
| True hard brakes (below -3.5 m/s²) caught as speed failures within 1 s | 35.4% of 1866 |
| Coverage in the 1.2 s after a intent failure: with its response / without | 99.4% / 97.6% |
| Coverage in the 1.2 s after a speed failure: with its response / without | 99.5% / 96.5% |

## Learning without ground truth

Each prediction's errors are filed under the destination the predictor decided the vehicle took, from its own observations. Agreement with the simulator's truth:

| Decided by | Predictions | Agrees with truth |
|---|---|---|
| geometry | 135,404 | 90.3% |
| unexplained | 6,322 | – |
| exit lane | 18,520 | 90.1% |
| most likely | 129,866 | 47.7% |

## Per map

| Map | Model | Coverage (full) | Mean margin (m) | Error at 4 s, most likely (m) |
|---|---|---|---|---|
| four_way_intersection | statistical | 96.5% | 4.36 | 4.97 |
| four_way_intersection | statistical + neural | 96.4% | 3.02 | 3.48 |
| sample_area | statistical | 96.2% | 3.79 | 3.06 |
| sample_area | statistical + neural | 96.3% | 2.87 | 2.27 |
| sample_grid | statistical | 96.0% | 5.18 | 4.39 |
| sample_grid | statistical + neural | 95.8% | 3.78 | 2.74 |
| straight_road | statistical | 96.2% | 3.60 | 3.03 |
| straight_road | statistical + neural | 96.1% | 3.07 | 2.32 |

## Compute

| Model | Mean per planning step (ms) | 99th percentile (ms) |
|---|---|---|
| statistical | 64.2 | 204.8 |
| statistical + neural | 79.0 | 254.2 |
