# Planning and control evaluation

Maps: sample_grid, sample_area, four_way_intersection, straight_road. 80 drives with the planner and the same scenarios with the reference driver; reachability policy `hybrid`; traffic level each map's own; warm-up 6 scenarios per map; realistic sensing; 90 s per drive at most. Took 11.4 min.

## All maps

| | planner | reference |
|---|---|---|
| Reached the goal | 85.0% | 88.8% |
| Collisions (share of drives) | 0.0% | 0.0% |
| Timed out | 15.0% | 11.2% |
| Route driven | 96.9% | 96.7% |
| Smallest true gap, 5th percentile | 0.74 m | 0.41 m |
| Mean speed | 24.7 km/h | 27.0 km/h |
| Time stopped | 12.5% | 11.4% |
| Longest stop | 50.8 s | 28.8 s |
| Hard brakes (< -4 m/s²) per km | 9.2 | 5.0 |
| RMS jerk | 3.00 m/s³ | 4.09 m/s³ |
| Sideways acceleration, 95th percentile | 0.99 m/s² | 1.17 m/s² |

## Planner decisions and tracking

| Planning steps | share |
|---|---|
| clear | 59.4% |
| fail-safe | 39.3% |
| fail-safe (hard) | 0.3% |
| fallback | 1.0% |

Tracking: cross-track error 0.06 m RMS, speed error 0.01 m/s RMS.

| Compute per planning step | mean | worst drive's 99th percentile |
|---|---|---|
| screening | 4.0 ms | 24.9 ms |
| prediction | 12.7 ms | 101.3 ms |
| reachability | 4.9 ms | 30.5 ms |
| planning | 30.1 ms | 108.4 ms |
| total | 51.6 ms | 232.1 ms |

## Per map

| Map | driver | goal | collisions | route driven | mean speed | stopped | fallback steps |
|---|---|---|---|---|---|---|---|
| sample_grid | planner | 75.0% | 0.0% | 96.0% | 19.7 km/h | 20.1% | 1.9% |
| sample_grid | reference | 90.0% | 0.0% | 98.2% | 22.5 km/h | 16.0% |  |
| sample_area | planner | 65.0% | 0.0% | 91.4% | 21.5 km/h | 24.9% | 1.5% |
| sample_area | reference | 65.0% | 0.0% | 88.7% | 21.7 km/h | 25.6% |  |
| four_way_intersection | planner | 100.0% | 0.0% | 100.0% | 19.8 km/h | 5.3% | 0.5% |
| four_way_intersection | reference | 100.0% | 0.0% | 100.0% | 24.1 km/h | 4.1% |  |
| straight_road | planner | 100.0% | 0.0% | 100.0% | 37.9 km/h | 0.0% | 0.2% |
| straight_road | reference | 100.0% | 0.0% | 100.0% | 39.7 km/h | 0.0% |  |

## Figures

![Drives that reached the goal per map, planner and reference driver](builtin_outcomes.png)

![Share of planning steps per decision tier and map](builtin_decisions.png)

![Compute time per planning step, module by module](builtin_compute.png)

Compute times were measured in a Linux container with four drives running in parallel, so they are higher than for one drive on its own.
