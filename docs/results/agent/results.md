200 test episodes per agent, 1 training seed per method.

| Metric | Hybrid RL (proposed) |
|---|---|
| Success rate (%) | 100.0 |
| Collision rate (%) | 0.0 |
| Off road (%) | 0.0 |
| Time out (%) | 0.0 |
| Average episodic reward | 35.8 |
| Path length (m) | 357 |
| Path length / route length | 0.974 |
| Time to goal (s) | 45.3 |
| Minimum obstacle distance (m) | 2.23 |
| Convergence (1000 steps) | 109 |
| Actions changed by the shield (%) | 18.3 |

**Success rate (%) per obstacle mix**

| Method | only static | mostly static | mostly dynamic | only dynamic |
|---|---|---|---|---|
| Hybrid RL (proposed) | 100.0 | 100.0 | 100.0 | 100.0 |

**Collision rate (%) per obstacle mix**

| Method | only static | mostly static | mostly dynamic | only dynamic |
|---|---|---|---|---|
| Hybrid RL (proposed) | 0.0 | 0.0 | 0.0 | 0.0 |

**Average episodic reward per obstacle mix**

| Method | only static | mostly static | mostly dynamic | only dynamic |
|---|---|---|---|---|
| Hybrid RL (proposed) | 40.8 | 35.7 | 32.9 | 34.0 |

**Minimum obstacle distance (m) per obstacle mix**

| Method | only static | mostly static | mostly dynamic | only dynamic |
|---|---|---|---|---|
| Hybrid RL (proposed) | 1.05 | 1.00 | 1.34 | 5.53 |
