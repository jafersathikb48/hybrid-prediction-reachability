# Reachability evaluation

Maps: sample_grid, sample_area, four_way_intersection, straight_road. Per map: 20 calibration scenarios (prediction learns only), then 40 test scenarios (seeds 100-139), realistic sensor. 29,917 planning steps, 149,585 candidate trajectories (5 per step: accelerations +1.5, +0, -1.5, -3.5, -6 m/s² along the route), of which 11,356 truly touch another vehicle within 4 s (on 8,688 steps). Run time 29.8 min.

## Safety and freedom

| Policy | Conflicts caught | Caught no later than they happen | False alarms | Steps with a safe choice | Choice really in conflict | Distance in 4 s (m) |
|---|---|---|---|---|---|---|
| Worst case along lanes | 100.0% | 99.9% | 70.9% | 41.8% | 0.11% | 14.0 |
| Constant velocity, fixed margin | 95.3% | 89.6% | 46.8% | 61.9% | 1.85% | 22.1 |
| Hybrid, low-risk worst case over 4 s | 100.0% | 99.8% | 57.4% | 57.8% | 0.12% | 17.8 |
| Hybrid, fixed margins | 99.6% | 99.2% | 45.9% | 70.4% | 0.20% | 19.5 |
| Hybrid, one pooled margin | 99.9% | 99.9% | 46.8% | 69.9% | 0.09% | 19.2 |
| Hybrid, per-destination margins (used) | 99.9% | 99.8% | 46.8% | 70.0% | 0.10% | 19.2 |

*Choice*: the fastest candidate the policy allows, or the hardest brake when it allows none.

## Size of the sets

Share of the ego's own reachable area that some set occupies (the ego's reachable area is 47 m² at 1 s, 159 m² at 2 s, 273 m² at 3 s, 400 m² at 4 s).

| Policy | 1 s | 2 s | 3 s | 4 s |
|---|---|---|---|---|
| Worst case along lanes | 7.2% | 26.2% | 46.4% | 65.2% |
| Constant velocity, fixed margin | 6.0% | 12.9% | 16.6% | 20.4% |
| Hybrid, low-risk worst case over 4 s | 6.1% | 18.4% | 34.1% | 51.5% |
| Hybrid, fixed margins | 6.7% | 15.7% | 25.4% | 37.2% |
| Hybrid, one pooled margin | 6.1% | 16.5% | 27.6% | 40.0% |
| Hybrid, per-destination margins (used) | 6.1% | 16.6% | 27.5% | 39.9% |

## Containment of the true motion

Share of (obstacle, 0.2 s interval) pairs where the obstacle's true body stayed inside its set, and share of true body points inside the ego's reachable area that were inside the set.

| Policy | Kind of set | Intervals | Whole body inside | Points near the ego inside |
|---|---|---|---|---|
| Worst case along lanes | all | | 98.6% | 99.61% |
| | lane | 5,797,637 | 98.5% | 99.58% |
| | stopped | 187,967 | 99.3% | 100.00% |
| | static | 164,000 | 98.7% | 99.98% |
| Constant velocity, fixed margin | all | | 70.9% | 77.82% |
| | constant velocity | 5,797,637 | 69.3% | 76.47% |
| | stopped | 187,967 | 97.0% | 97.16% |
| | static | 164,000 | 98.7% | 99.98% |
| Hybrid, low-risk worst case over 4 s | all | | 96.9% | 99.01% |
| | lane | 5,259,601 | 96.9% | 99.11% |
| | predicted | 498,426 | 95.8% | 98.63% |
| | stopped | 187,967 | 99.3% | 100.00% |
| | static | 164,000 | 98.7% | 99.98% |
| | envelope | 34,116 | 97.0% | 99.87% |
| | free | 5,494 | 99.4% | 99.90% |
| Hybrid, fixed margins | all | | 94.3% | 95.63% |
| | lane | 5,259,601 | 94.4% | 97.17% |
| | predicted | 498,426 | 90.2% | 92.76% |
| | stopped | 187,967 | 97.0% | 97.16% |
| | static | 164,000 | 98.7% | 99.98% |
| | envelope | 34,116 | 97.0% | 99.87% |
| | free | 5,494 | 99.4% | 99.90% |
| Hybrid, one pooled margin | all | | 94.7% | 97.91% |
| | lane | 5,259,601 | 94.4% | 97.17% |
| | predicted | 498,426 | 95.7% | 98.96% |
| | stopped | 187,967 | 97.0% | 97.16% |
| | static | 164,000 | 98.7% | 99.98% |
| | envelope | 34,116 | 96.9% | 99.87% |
| | free | 5,494 | 99.4% | 99.90% |
| Hybrid, per-destination margins (used) | all | | 94.8% | 97.79% |
| | lane | 5,259,601 | 94.4% | 97.17% |
| | predicted | 498,426 | 95.8% | 98.63% |
| | stopped | 187,967 | 97.0% | 97.16% |
| | static | 164,000 | 98.7% | 99.98% |
| | envelope | 34,116 | 97.0% | 99.87% |
| | free | 5,494 | 99.4% | 99.90% |

## Per map

| Map | Policy | Caught | False alarms | Safe choice | Distance (m) |
|---|---|---|---|---|---|
| sample_grid | Worst case along lanes | 100.0% | 81.8% | 29.9% | 10.8 |
| sample_grid | Constant velocity, fixed margin | 93.1% | 46.6% | 64.8% | 21.4 |
| sample_grid | Hybrid, per-destination margins (used) | 100.0% | 51.7% | 69.1% | 16.5 |
| sample_area | Worst case along lanes | 100.0% | 83.1% | 24.5% | 10.6 |
| sample_area | Constant velocity, fixed margin | 98.7% | 60.3% | 46.1% | 18.7 |
| sample_area | Hybrid, per-destination margins (used) | 100.0% | 61.3% | 52.9% | 15.1 |
| four_way_intersection | Worst case along lanes | 99.9% | 44.5% | 77.1% | 12.4 |
| four_way_intersection | Constant velocity, fixed margin | 90.2% | 31.0% | 82.8% | 17.7 |
| four_way_intersection | Hybrid, per-destination margins (used) | 99.8% | 34.2% | 89.4% | 13.8 |
| straight_road | Worst case along lanes | 100.0% | 47.3% | 73.5% | 29.0 |
| straight_road | Constant velocity, fixed margin | 53.8% | 32.3% | 73.9% | 34.9 |
| straight_road | Hybrid, per-destination margins (used) | 88.5% | 18.7% | 93.4% | 37.9 |

## Compute

| Policy | Sets per step | Build mean (ms) | Build 99th pct (ms) | Check of 5 candidates (ms) |
|---|---|---|---|---|
| Worst case along lanes | 10.8 | 6.9 | 23.0 | 5.8 |
| Constant velocity, fixed margin | 10.8 | 2.3 | 6.8 | 3.8 |
| Hybrid, low-risk worst case over 4 s | 10.8 | 5.9 | 19.7 | 5.1 |
| Hybrid, fixed margins | 10.8 | 5.8 | 18.1 | 4.5 |
| Hybrid, one pooled margin | 10.8 | 5.7 | 18.0 | 4.4 |
| Hybrid, per-destination margins (used) | 10.8 | 5.7 | 18.2 | 4.4 |
