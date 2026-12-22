200 test episodes per agent, 5 training seeds per method (mean ± standard deviation over the training seeds).

| Metric | Hybrid RL (proposed) |
|---|---|
| Success rate (%) | 99.3 ± 0.8 |
| Collision rate (%) | 0.2 ± 0.3 |
| Off road (%) | 0.2 ± 0.4 |
| Time out (%) | 0.3 ± 0.3 |
| Average episodic reward | 35.5 ± 0.4 |
| Path length (m) | 357 ± 1 |
| Path length / route length | 0.974 ± 0.001 |
| Time to goal (s) | 43.6 ± 1.3 |
| Minimum obstacle distance (m) | 1.67 ± 0.32 |
| Convergence (1000 steps) | 127 ± 27 |
| Actions changed by the shield (%) | 25.1 ± 5.1 |

**Success rate (%) per obstacle mix**

| Method | only static | mostly static | mostly dynamic | only dynamic |
|---|---|---|---|---|
| Hybrid RL (proposed) | 100.0 ± 0.0 | 99.2 ± 1.1 | 99.2 ± 1.1 | 98.8 ± 2.7 |

**Collision rate (%) per obstacle mix**

| Method | only static | mostly static | mostly dynamic | only dynamic |
|---|---|---|---|---|
| Hybrid RL (proposed) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.4 ± 0.9 | 0.4 ± 0.9 |

**Average episodic reward per obstacle mix**

| Method | only static | mostly static | mostly dynamic | only dynamic |
|---|---|---|---|---|
| Hybrid RL (proposed) | 40.7 ± 0.2 | 35.3 ± 0.6 | 32.5 ± 0.3 | 33.4 ± 1.2 |

**Minimum obstacle distance (m) per obstacle mix**

| Method | only static | mostly static | mostly dynamic | only dynamic |
|---|---|---|---|---|
| Hybrid RL (proposed) | 1.04 ± 0.04 | 0.90 ± 0.07 | 1.24 ± 0.15 | 3.52 ± 1.15 |


**The five training seeds** (200 test episodes each)

| Seed | Goal | Collision | Off road | Time out | Average reward | Time to goal (s) | Minimum obstacle distance (m) | Convergence (1000 steps) |
|---|---|---|---|---|---|---|---|---|
| 0 | 200 | 0 | 0 | 0 | 35.8 | 45.3 | 2.23 | 109 |
| 1 | 196 | 1 | 2 | 1 | 34.8 | 41.8 | 1.47 | 104 |
| 2 | 199 | 0 | 0 | 1 | 35.6 | 42.9 | 1.62 | 116 |
| 3 | 198 | 1 | 0 | 1 | 35.5 | 43.7 | 1.56 | 135 |
| 4 | 200 | 0 | 0 | 0 | 35.7 | 44.2 | 1.49 | 170 |

Seed 0 was tested on Linux, seeds 1 to 4 on Windows. Twelve drives with fixed actions were repeated on both systems: eight gave the same numbers; the other four also reached the goal, with times up to 7 s apart, probably because small rounding differences grow in dense traffic.
