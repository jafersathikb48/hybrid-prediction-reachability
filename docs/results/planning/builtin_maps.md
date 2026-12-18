# Planning and control evaluation

Maps: sample_grid, sample_area, four_way_intersection, straight_road. 80 drives with the planner and the same scenarios with the reference driver; reachability policy `hybrid`; traffic level each map's own; warm-up 6 scenarios per map; realistic sensing; 90 s per drive at most. Took 10.8 min.

## All maps

| | planner | reference |
|---|---|---|
| Reached the goal | 82.5% | 88.8% |
| Collisions (share of drives) | 0.0% | 0.0% |
| Timed out | 17.5% | 11.2% |
| Route driven | 95.8% | 96.7% |
| Smallest true gap, 5th percentile | 0.75 m | 0.41 m |
| Mean speed | 25.4 km/h | 27.0 km/h |
| Time stopped | 13.9% | 11.4% |
| Longest stop | 67.3 s | 28.8 s |
| Hard brakes (< -4 m/s²) per km | 7.8 | 5.0 |
| RMS jerk | 3.00 m/s³ | 4.09 m/s³ |
| Sideways acceleration, 95th percentile | 1.04 m/s² | 1.17 m/s² |

## Planner decisions and tracking

| Planning steps | share |
|---|---|
| clear | 57.6% |
| fail-safe | 41.2% |
| fail-safe (hard) | 0.2% |
| fallback | 1.0% |

Tracking: cross-track error 0.07 m RMS, speed error 0.01 m/s RMS.

| Compute per planning step | mean | worst drive's 99th percentile |
|---|---|---|
| screening | 4.0 ms | 21.7 ms |
| prediction | 12.4 ms | 115.4 ms |
| reachability | 4.7 ms | 29.4 ms |
| planning | 29.5 ms | 114.8 ms |
| total | 50.6 ms | 282.1 ms |

## Per map

| Map | driver | goal | collisions | route driven | mean speed | stopped | fallback steps |
|---|---|---|---|---|---|---|---|
| sample_grid | planner | 80.0% | 0.0% | 94.2% | 19.7 km/h | 23.1% | 1.8% |
| sample_grid | reference | 90.0% | 0.0% | 98.2% | 22.5 km/h | 16.0% |  |
| sample_area | planner | 50.0% | 0.0% | 88.8% | 21.3 km/h | 27.0% | 1.3% |
| sample_area | reference | 65.0% | 0.0% | 88.7% | 21.7 km/h | 25.6% |  |
| four_way_intersection | planner | 100.0% | 0.0% | 100.0% | 20.9 km/h | 5.4% | 0.5% |
| four_way_intersection | reference | 100.0% | 0.0% | 100.0% | 24.1 km/h | 4.1% |  |
| straight_road | planner | 100.0% | 0.0% | 100.0% | 39.9 km/h | 0.0% | 0.4% |
| straight_road | reference | 100.0% | 0.0% | 100.0% | 39.7 km/h | 0.0% |  |

## Figures

![Drives that reached the goal per map, planner and reference driver](builtin_outcomes.png)

![Share of planning steps per decision tier and map](builtin_decisions.png)

![Compute time per planning step, module by module](builtin_compute.png)

Compute times were measured in a Linux container with four drives running in parallel, so they are higher than for one drive on its own.
