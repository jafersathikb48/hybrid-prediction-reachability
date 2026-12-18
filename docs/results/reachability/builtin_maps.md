# Reachability evaluation

Maps: sample_grid, sample_area, four_way_intersection, straight_road. Per map: 20 calibration scenarios (prediction learns only), then 40 test scenarios (seeds 100-139), realistic sensor. 29,827 planning steps, 149,135 candidate trajectories (5 per step: accelerations +1.5, +0, -1.5, -3.5, -6 m/s² along the route), of which 11,379 truly touch another vehicle within 4 s (on 8,629 steps). Run time 37.4 min.

## Safety and freedom

| Policy | Conflicts caught | Caught no later than they happen | False alarms | Steps with a safe choice | Choice really in conflict | Distance in 4 s (m) |
|---|---|---|---|---|---|---|
| Worst case along lanes | 99.8% | 99.4% | 71.1% | 41.2% | 0.47% | 14.0 |
| Constant velocity, fixed margin | 94.0% | 87.7% | 47.3% | 61.8% | 2.19% | 22.0 |
| Hybrid, low-risk worst case over 4 s | 99.6% | 98.6% | 57.3% | 57.3% | 0.43% | 18.0 |
| Hybrid, fixed margins | 99.0% | 97.7% | 46.0% | 70.0% | 0.53% | 19.9 |
| Hybrid, one pooled margin | 99.3% | 98.4% | 46.9% | 69.5% | 0.41% | 19.5 |
| Hybrid, per-destination margins (used) | 99.3% | 98.4% | 46.8% | 69.6% | 0.41% | 19.5 |

*Choice*: the fastest candidate the policy allows, or the hardest brake when it allows none.

## Size of the sets

Share of the ego's own reachable area that some set occupies (the ego's reachable area is 55 m² at 1 s, 180 m² at 2 s, 297 m² at 3 s, 425 m² at 4 s).

| Policy | 1 s | 2 s | 3 s | 4 s |
|---|---|---|---|---|
| Worst case along lanes | 5.8% | 23.2% | 42.4% | 60.4% |
| Constant velocity, fixed margin | 4.9% | 10.8% | 14.7% | 18.4% |
| Hybrid, low-risk worst case over 4 s | 5.5% | 16.1% | 30.8% | 47.2% |
| Hybrid, fixed margins | 5.7% | 13.7% | 22.8% | 33.9% |
| Hybrid, one pooled margin | 5.4% | 14.4% | 24.8% | 36.6% |
| Hybrid, per-destination margins (used) | 5.5% | 14.6% | 24.8% | 36.5% |

## Containment of the true motion

Share of (obstacle, 0.2 s interval) pairs where the obstacle's true body stayed inside its set, and share of true body points inside the ego's reachable area that were inside the set.

| Policy | Kind of set | Intervals | Whole body inside | Points near the ego inside |
|---|---|---|---|---|
| Worst case along lanes | all | | 98.5% | 99.66% |
| | lane | 5,334,651 | 98.5% | 99.64% |
| | static | 162,160 | 98.6% | 99.98% |
| | stopped | 160,016 | 99.2% | 99.92% |
| Constant velocity, fixed margin | all | | 70.5% | 77.59% |
| | constant velocity | 5,334,651 | 68.9% | 76.09% |
| | static | 162,160 | 98.6% | 99.98% |
| | stopped | 160,016 | 96.7% | 96.89% |
| Hybrid, low-risk worst case over 4 s | all | | 96.9% | 98.81% |
| | lane | 4,821,501 | 96.9% | 98.84% |
| | predicted | 466,755 | 95.5% | 98.46% |
| | static | 162,160 | 98.6% | 99.98% |
| | stopped | 160,016 | 99.2% | 99.92% |
| | envelope | 39,490 | 97.4% | 99.88% |
| | free | 6,905 | 99.3% | 99.96% |
| Hybrid, fixed margins | all | | 94.2% | 95.27% |
| | lane | 4,821,501 | 94.4% | 96.86% |
| | predicted | 466,755 | 89.8% | 92.15% |
| | static | 162,160 | 98.6% | 99.98% |
| | stopped | 160,016 | 96.7% | 96.89% |
| | envelope | 39,490 | 97.4% | 99.88% |
| | free | 6,905 | 99.3% | 99.96% |
| Hybrid, one pooled margin | all | | 94.7% | 97.59% |
| | lane | 4,821,501 | 94.4% | 96.86% |
| | predicted | 466,755 | 95.5% | 98.51% |
| | static | 162,160 | 98.6% | 99.98% |
| | stopped | 160,016 | 96.7% | 96.89% |
| | envelope | 39,490 | 97.4% | 99.88% |
| | free | 6,905 | 99.3% | 99.96% |
| Hybrid, per-destination margins (used) | all | | 94.7% | 97.58% |
| | lane | 4,821,501 | 94.4% | 96.86% |
| | predicted | 466,755 | 95.5% | 98.46% |
| | static | 162,160 | 98.6% | 99.98% |
| | stopped | 160,016 | 96.7% | 96.89% |
| | envelope | 39,490 | 97.4% | 99.88% |
| | free | 6,905 | 99.3% | 99.96% |

## Per map

| Map | Policy | Caught | False alarms | Safe choice | Distance (m) |
|---|---|---|---|---|---|
| sample_grid | Worst case along lanes | 99.9% | 82.5% | 28.7% | 10.4 |
| sample_grid | Constant velocity, fixed margin | 91.6% | 47.9% | 63.4% | 20.8 |
| sample_grid | Hybrid, per-destination margins (used) | 99.4% | 53.7% | 66.6% | 16.0 |
| sample_area | Worst case along lanes | 100.0% | 83.6% | 23.5% | 10.8 |
| sample_area | Constant velocity, fixed margin | 97.7% | 60.8% | 46.7% | 18.8 |
| sample_area | Hybrid, per-destination margins (used) | 99.5% | 59.8% | 54.2% | 16.4 |
| four_way_intersection | Worst case along lanes | 99.2% | 44.0% | 77.5% | 12.6 |
| four_way_intersection | Constant velocity, fixed margin | 89.0% | 30.3% | 83.3% | 17.9 |
| four_way_intersection | Hybrid, per-destination margins (used) | 98.9% | 34.3% | 88.8% | 13.9 |
| straight_road | Worst case along lanes | 100.0% | 46.7% | 73.9% | 29.2 |
| straight_road | Constant velocity, fixed margin | 53.8% | 31.9% | 74.3% | 35.1 |
| straight_road | Hybrid, per-destination margins (used) | 88.5% | 18.3% | 93.6% | 38.1 |

## Compute

| Policy | Sets per step | Build mean (ms) | Build 99th pct (ms) | Check of 5 candidates (ms) |
|---|---|---|---|---|
| Worst case along lanes | 9.9 | 23.7 | 117.4 | 10.1 |
| Constant velocity, fixed margin | 9.9 | 4.6 | 19.4 | 7.4 |
| Hybrid, low-risk worst case over 4 s | 9.9 | 16.2 | 80.0 | 9.1 |
| Hybrid, fixed margins | 9.9 | 12.7 | 53.3 | 8.2 |
| Hybrid, one pooled margin | 9.9 | 12.8 | 53.6 | 8.3 |
| Hybrid, per-destination margins (used) | 9.9 | 12.7 | 52.9 | 8.3 |
