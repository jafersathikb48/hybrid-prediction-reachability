# Prediction evaluation

Maps: avinashi_road_peelamedu, avinashi_road_lakshmi_mills, gandhipuram, town_hall_ukkadam, trichy_road, saravanampatti, airport_avinashi_road, race_course, rs_puram. Per map: 5 calibration scenarios (memory learns only), then 10 test scenarios (seeds 100-109), realistic sensor. 18,470 planning steps, 163,243 vehicle predictions scored per model. Target miss rate alpha = 5 %. Run time 43.2 min.

## Destinations

| | statistical | statistical + neural |
|---|---|---|
| Most likely destination is the true one | 50.1% | 50.1% |
| Most likely path is the true path (4 s) | 89.4% | 89.4% |
| ... when the true path turns or changes lane | 81.0% | 80.9% |
| True destination in the destination set | 86.9% | 86.9% |
| Destinations in the set (mean) | 2.26 | 2.26 |
| Log loss of the true destination | 1.211 | 1.211 |
| Lane changes detected | 91.2% | 89.7% |
| ... median delay after they start (s) | 0.6 | 0.8 |

## Trajectory error (m, mean distance to the true position)

| Model | 1 s | 2 s | 3 s | 4 s |
|---|---|---|---|---|
| constant velocity | 1.00 | 2.99 | 5.94 | 9.62 |
| CTRA | 0.76 | 2.46 | 5.46 | 9.67 |
| statistical, most likely destination | 0.56 | 1.59 | 3.27 | 5.49 |
| statistical, true destination | 0.49 | 1.28 | 2.53 | 4.14 |
| statistical + neural, most likely destination | 0.43 | 1.22 | 2.56 | 4.36 |
| statistical + neural, true destination | 0.35 | 0.86 | 1.73 | 2.90 |

## Safety margins (statistical)

Coverage: share of horizon steps where the true position was inside the margin of the true destination's trajectory. Worst move: the lowest coverage of any move type.

| Policy | Coverage | Worst move | Mean margin (m) |
|---|---|---|---|
| Fixed margin | 83.7% | 67.1% | 2.03 |
| Pooled conformal | 96.8% | 86.7% | 5.33 |
| Per destination | 96.1% | 86.7% | 4.98 |
| Per destination + personal | 95.8% | 86.5% | 5.06 |
| Full (+ adaptive level) | 96.2% | 87.5% | 5.27 |

| Coverage by move | straight | left | right | lane_change_left | lane_change_right | u_turn |
|---|---|---|---|---|---|---|
| Fixed margin | 85.0% | 82.3% | 83.9% | 67.3% | 67.1% | 83.2% |
| Pooled conformal | 96.2% | 96.5% | 97.0% | 86.7% | 94.6% | 97.7% |
| Per destination | 96.2% | 96.0% | 96.5% | 86.7% | 94.9% | 96.0% |
| Per destination + personal | 95.9% | 95.7% | 96.2% | 86.5% | 95.7% | 95.6% |
| Full (+ adaptive level) | 96.2% | 96.2% | 96.6% | 87.5% | 96.7% | 96.0% |

Destination set as a whole (every destination in the set with its margin, failure responses on): 96.5% of true positions covered (96.9% for high-risk vehicles).

## Safety margins (statistical + neural)

Coverage: share of horizon steps where the true position was inside the margin of the true destination's trajectory. Worst move: the lowest coverage of any move type.

| Policy | Coverage | Worst move | Mean margin (m) |
|---|---|---|---|
| Fixed margin | 89.1% | 70.3% | 2.03 |
| Pooled conformal | 96.2% | 83.4% | 4.10 |
| Per destination | 95.7% | 83.4% | 3.85 |
| Per destination + personal | 95.7% | 86.4% | 3.99 |
| Full (+ adaptive level) | 96.1% | 87.6% | 4.22 |

| Coverage by move | straight | left | right | lane_change_left | lane_change_right | u_turn |
|---|---|---|---|---|---|---|
| Fixed margin | 87.4% | 88.7% | 89.4% | 70.3% | 73.1% | 91.3% |
| Pooled conformal | 95.2% | 96.1% | 96.2% | 83.4% | 87.9% | 97.8% |
| Per destination | 95.5% | 95.3% | 95.4% | 83.4% | 88.3% | 96.6% |
| Per destination + personal | 95.5% | 95.4% | 95.4% | 86.4% | 91.9% | 96.5% |
| Full (+ adaptive level) | 96.0% | 95.9% | 96.1% | 87.6% | 94.7% | 96.3% |

Destination set as a whole (every destination in the set with its margin, failure responses on): 96.5% of true positions covered (96.4% for high-risk vehicles).

## Prediction failures (statistical)

| | |
|---|---|
| Speed failures detected | 1830 |
| Intent failures detected | 995 |
| Behaviour failures detected | 31 |
| Vehicle-steps handed to worst-case reachability | 5.4% |
| True hard brakes (below -3.5 m/s²) caught as speed failures within 1 s | 48.4% of 2377 |
| Coverage in the 1.2 s after a speed failure: with its response / without | 99.4% / 96.2% |
| Coverage in the 1.2 s after a intent failure: with its response / without | 98.5% / 97.1% |

## Learning without ground truth

Each prediction's errors are filed under the destination the predictor decided the vehicle took, from its own observations. Agreement with the simulator's truth:

| Decided by | Predictions | Agrees with truth |
|---|---|---|
| most likely | 79,193 | 44.9% |
| unexplained | 3,724 | – |
| geometry | 60,910 | 93.6% |
| exit lane | 19,416 | 99.3% |

## Per map

| Map | Model | Coverage (full) | Mean margin (m) | Error at 4 s, most likely (m) |
|---|---|---|---|---|
| airport_avinashi_road | statistical | 96.1% | 5.25 | 5.82 |
| airport_avinashi_road | statistical + neural | 95.6% | 4.19 | 4.85 |
| avinashi_road_lakshmi_mills | statistical | 96.3% | 4.81 | 4.54 |
| avinashi_road_lakshmi_mills | statistical + neural | 96.4% | 3.69 | 3.52 |
| avinashi_road_peelamedu | statistical | 96.4% | 5.42 | 5.60 |
| avinashi_road_peelamedu | statistical + neural | 96.1% | 4.42 | 4.52 |
| gandhipuram | statistical | 95.7% | 4.62 | 4.52 |
| gandhipuram | statistical + neural | 95.8% | 3.77 | 3.56 |
| race_course | statistical | 96.2% | 6.62 | 6.34 |
| race_course | statistical + neural | 96.0% | 5.22 | 4.95 |
| rs_puram | statistical | 96.1% | 6.57 | 7.42 |
| rs_puram | statistical + neural | 95.4% | 4.83 | 5.60 |
| saravanampatti | statistical | 96.5% | 5.31 | 5.66 |
| saravanampatti | statistical + neural | 95.9% | 4.15 | 4.56 |
| town_hall_ukkadam | statistical | 96.0% | 5.45 | 5.96 |
| town_hall_ukkadam | statistical + neural | 95.9% | 4.59 | 4.81 |
| trichy_road | statistical | 96.7% | 5.54 | 6.14 |
| trichy_road | statistical + neural | 96.7% | 4.47 | 4.84 |

## Compute

| Model | Mean per planning step (ms) | 99th percentile (ms) |
|---|---|---|
| statistical | 122.0 | 332.3 |
| statistical + neural | 144.6 | 393.7 |
