# Prediction on Argoverse 2

Real traffic from six American cities: 5 s observed, 6 s predicted. Tested on 23,113 focal vehicles (cars, buses, motorcycles) from 24,988 validation recordings. Margins were learned on 4,000 other recordings from the training split and not changed during the test.

## Distance error (focal vehicles)

ADE: average distance to the true position over the 6 s. FDE: distance at 6 s. Miss: more than 2 m off at 6 s.

| Model | ADE (m) | FDE (m) | Miss rate | 1 s | 2 s | 3 s | 4 s | 5 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant velocity | 5.18 | 13.27 | 90.7% | 0.81 | 2.17 | 4.18 | 6.78 | 9.94 |
| Constant turn rate and acceleration | 5.28 | 15.04 | 90.8% | 0.71 | 1.90 | 3.89 | 6.73 | 10.48 |
| Statistical, most likely destination (K = 1) | 4.79 | 11.72 | 85.0% | 0.96 | 2.27 | 4.01 | 6.22 | 8.90 |
| Statistical, best of up to 6 destinations (K = 6) | 4.21 | 9.96 | 83.0% | 0.97 | 2.19 | 3.71 | 5.53 | 7.71 |
| Statistical, destination taken | 3.72 | 9.20 | 82.5% | 0.79 | 1.76 | 3.08 | 4.79 | 6.90 |
| Statistical + neural, most likely destination (K = 1) | 3.32 | 8.71 | 79.4% | 0.58 | 1.39 | 2.60 | 4.24 | 6.36 |
| Statistical + neural, best of up to 6 destinations (K = 6) | 2.58 | 6.42 | 74.0% | 0.57 | 1.28 | 2.23 | 3.40 | 4.83 |
| Statistical + neural, destination taken | 2.68 | 7.05 | 76.7% | 0.50 | 1.14 | 2.10 | 3.40 | 5.12 |

**Simulated or real training traffic** (most likely destination, mean error in metres; the network trained in simulation looks 4 s ahead):

| Model | 1 s | 2 s | 3 s | 4 s |
|---|---:|---:|---:|---:|
| Statistical | 0.96 | 2.27 | 4.01 | 6.22 |
| ... with the network trained on simulated traffic | 0.98 | 1.97 | 3.52 | 5.66 |
| ... with the network trained on Argoverse 2 | 0.58 | 1.39 | 2.60 | 4.24 |

## Learned margins (focal vehicles)

**Statistical.** Inside the margin of any destination passed on to planning: **94.8%** of true positions (standard error 0.12%, 23,113 vehicles, 1.68 destinations on average).

| Margin | Coverage | Worst move (50 vehicles or more) | Mean margin (m) |
|---|---:|---:|---:|
| Fixed (1 m + 0.5 m per second ahead) | 60.4% | 51.7% | 2.55 |
| One margin for all moves | 98.1% | 96.7% | 14.97 |
| Per type of move | 95.0% | 94.3% | 11.28 |
| ... scaled to the vehicle | 95.0% | 91.9% | 12.60 |
| ... with the adapted level (**used**) | 94.1% | 91.9% | 11.90 |

| Margin used | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s |
|---|---:|---:|---:|---:|---:|---:|
| Coverage | 93.8% | 94.2% | 94.1% | 94.2% | 93.9% | 93.9% |
| Mean margin (m) | 2.1 | 5.3 | 9.6 | 15.2 | 21.8 | 29.1 |

| Type of move | Vehicles | Coverage | One margin for all | Mean margin (m) |
|---|---:|---:|---:|---:|
| Straight | 16,602 | 94.1% | 98.1% | 11.54 |
| Left | 2,440 | 95.4% | 98.3% | 13.75 |
| Right | 1,665 | 91.9% | 99.0% | 11.14 |
| Lane change left | 250 | 96.0% | 96.7% | 16.74 |
| Lane change right | 291 | 94.6% | 97.0% | 17.01 |
| U turn | 7 | 100.0% | 99.0% | 20.15 |

The tables above need a destination, so they leave out vehicles that followed none of their predicted paths (7.5%) and vehicles on no lane, mostly parked (0.5%); the share in bold counts both. Prediction not trusted, worst-case reachability used instead: 5.5%.

**Statistical + neural.** Inside the margin of any destination passed on to planning: **94.3%** of true positions (standard error 0.12%, 23,113 vehicles, 1.68 destinations on average).

| Margin | Coverage | Worst move (50 vehicles or more) | Mean margin (m) |
|---|---:|---:|---:|
| Fixed (1 m + 0.5 m per second ahead) | 71.4% | 62.5% | 2.55 |
| One margin for all moves | 96.4% | 93.6% | 9.62 |
| Per type of move | 95.0% | 93.6% | 8.57 |
| ... scaled to the vehicle | 95.0% | 92.8% | 10.64 |
| ... with the adapted level (**used**) | 94.1% | 92.8% | 9.91 |

| Margin used | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s |
|---|---:|---:|---:|---:|---:|---:|
| Coverage | 93.9% | 93.8% | 94.2% | 94.2% | 94.2% | 94.1% |
| Mean margin (m) | 1.6 | 3.9 | 7.5 | 12.4 | 19.0 | 25.7 |

| Type of move | Vehicles | Coverage | One margin for all | Mean margin (m) |
|---|---:|---:|---:|---:|
| Straight | 17,061 | 94.2% | 96.5% | 9.63 |
| Left | 2,488 | 94.3% | 96.0% | 11.33 |
| Right | 1,686 | 94.1% | 97.4% | 9.88 |
| Lane change left | 253 | 93.2% | 93.6% | 13.00 |
| Lane change right | 310 | 92.8% | 94.6% | 11.81 |
| U turn | 7 | 100.0% | 96.7% | 18.11 |

The tables above need a destination, so they leave out vehicles that followed none of their predicted paths (5.3%) and vehicles on no lane, mostly parked (0.3%); the share in bold counts both. Prediction not trusted, worst-case reachability used instead: 2.3%.

## Learned margins (everyday traffic)

Every vehicle in 3,000 validation recordings, with margins learned from every vehicle in 1,000 training recordings.

**Statistical.** Inside the margin of any destination passed on to planning: **95.9%** of true positions (standard error 0.08%, 60,379 vehicles, 1.40 destinations on average).

| Margin | Coverage | Worst move (50 vehicles or more) | Mean margin (m) |
|---|---:|---:|---:|
| Fixed (1 m + 0.5 m per second ahead) | 76.8% | 54.0% | 2.43 |
| One margin for all moves | 95.9% | 90.8% | 9.29 |
| Per type of move | 95.0% | 92.5% | 8.17 |
| ... scaled to the vehicle | 95.2% | 91.7% | 8.98 |
| ... with the adapted level (**used**) | 95.4% | 91.2% | 9.18 |

| Margin used | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s |
|---|---:|---:|---:|---:|---:|---:|
| Coverage | 95.2% | 95.5% | 95.4% | 95.4% | 95.4% | 95.5% |
| Mean margin (m) | 2.4 | 4.9 | 8.3 | 12.7 | 18.1 | 23.9 |

| Type of move | Vehicles | Coverage | One margin for all | Mean margin (m) |
|---|---:|---:|---:|---:|
| Straight | 26,531 | 95.4% | 96.1% | 9.06 |
| Left | 2,886 | 95.5% | 95.6% | 9.40 |
| Right | 1,564 | 94.5% | 95.8% | 8.66 |
| Lane change left | 242 | 98.6% | 91.6% | 18.91 |
| Lane change right | 298 | 91.2% | 90.8% | 11.75 |
| U turn | 7 | 93.8% | 94.5% | 6.21 |

The tables above need a destination, so they leave out vehicles that followed none of their predicted paths (13.9%) and vehicles on no lane, mostly parked (33.9%); the share in bold counts both. Prediction not trusted, worst-case reachability used instead: 39.6%.

**Statistical + neural.** Inside the margin of any destination passed on to planning: **95.6%** of true positions (standard error 0.08%, 60,379 vehicles, 1.40 destinations on average).

| Margin | Coverage | Worst move (50 vehicles or more) | Mean margin (m) |
|---|---:|---:|---:|
| Fixed (1 m + 0.5 m per second ahead) | 80.3% | 62.9% | 2.43 |
| One margin for all moves | 95.1% | 89.9% | 8.31 |
| Per type of move | 95.0% | 92.6% | 8.32 |
| ... scaled to the vehicle | 95.0% | 93.3% | 9.38 |
| ... with the adapted level (**used**) | 94.2% | 93.9% | 8.32 |

| Margin used | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s |
|---|---:|---:|---:|---:|---:|---:|
| Coverage | 94.1% | 94.3% | 94.3% | 94.3% | 94.3% | 94.4% |
| Mean margin (m) | 2.7 | 5.0 | 8.1 | 11.4 | 15.8 | 18.4 |

| Type of move | Vehicles | Coverage | One margin for all | Mean margin (m) |
|---|---:|---:|---:|---:|
| Straight | 26,705 | 93.9% | 95.1% | 7.63 |
| Left | 2,906 | 96.0% | 96.1% | 10.37 |
| Right | 1,571 | 95.1% | 95.3% | 10.37 |
| Lane change left | 245 | 97.7% | 89.9% | 29.60 |
| Lane change right | 301 | 96.2% | 91.4% | 19.95 |
| U turn | 7 | 100.0% | 100.0% | 11.60 |

The tables above need a destination, so they leave out vehicles that followed none of their predicted paths (13.8%) and vehicles on no lane, mostly parked (33.6%); the share in bold counts both. Prediction not trusted, worst-case reachability used instead: 38.7%.

## Other checks

| Inside any passed-on margin | statistical | statistical + neural |
|---|---:|---:|
| Everyday traffic, moving vehicles only | 92.7% | 92.0% |
| ... those whose prediction is trusted | 96.2% | 97.4% |
| ... those handed to worst-case reachability instead | 79.6% | 68.7% |
| Focal vehicles, with margins learned from everyday traffic | 94.0% | 95.5% |
