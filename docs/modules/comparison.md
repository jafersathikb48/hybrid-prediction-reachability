# Published methods for comparison

Five published methods, rebuilt on the same driving task as the proposed one, and what each rebuild keeps and changes. Part of the [driving system](../../README.md).

## The same conditions for all

Every method drives the same roads, traffic and sensor, decides every 0.2 s, gets the same reward and hands its decision (a target speed and a place across the road) to the same low-level controllers. Methods that learn get the same number of training decisions from the same kind of episodes. All are tested on the same roads, which none has seen in training.

The sensor misses an obstacle now and then. The proposed method's reachable sets outlast that by up to 0.6 s, so the published methods get a missed obstacle back for the same time, moved on at its last velocity. Their papers assume perfect detection and do not treat this.

| Method | Paper | What decides | What it knows about the future |
|---|---|---|---|
| `ppo` | Rahmani et al., 2026 | PPO | nothing: present places and speeds |
| `cls_td3` | Wang et al., 2026 | TD3 with composite prioritised replay | one CM-LSTM path per vehicle |
| `mpc_ppo` | Rahmani et al., 2026 | PPO for the speed, MPC for the rest | constant velocity |
| `td3_zonotope` | Raeesi et al., 2025 | TD3 behind a reachable-zonotope shield | constant velocity in the shield |
| `conformal_mpc` | Yang et al., 2025 | MPC, no learned policy | two LSTM predictors with conformal regions |

## Results

Five agents of each method, each from its own random seed and 600,000 training decisions (conformal MPC trains only its predictors), on the same 200 test episodes (50 unseen roads, each with the four obstacle mixes). Mean ± standard deviation over the five:

| Method | Success | Collision | Reward | Path length | Time to goal | Minimum distance | Convergence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid RL (proposed) | 99.3 ± 0.8% | 0.2 ± 0.3% | 35.5 ± 0.4 | 357 ± 1 m | 43.6 ± 1.3 s | 1.67 ± 0.32 m | 127 ± 27k |
| PPO | 26.9 ± 10.5% | 26.8 ± 11.9% | 4.8 ± 5.2 | 346 ± 12 m | 52.6 ± 2.8 s | 3.18 ± 1.13 m | 352 ± 163k |
| CLS-TD3 | 41.9 ± 22.9% | 42.5 ± 3.2% | 6.6 ± 11.8 | 353 ± 14 m | 59.6 ± 15.2 s | 2.56 ± 1.14 m | 362 ± 195k |
| MPC + PPO | 95.3 ± 1.5% | 3.7 ± 1.3% | 29.3 ± 0.6 | 357 ± 1 m | 38.5 ± 0.2 s | 0.70 ± 0.03 m | 39 ± 8k |
| TD3 + zonotope shield | 78.9 ± 5.1% | 4.4 ± 1.8% | 18.7 ± 3.1 | 351 ± 4 m | 48.2 ± 4.9 s | 1.42 ± 0.49 m | 32 ± 13k |
| Conformal MPC | 99.9 ± 0.2% | 0.0 ± 0.0% | 26.9 ± 0.2 | 359 ± 0 m | 47.5 ± 0.1 s | 2.50 ± 0.08 m | – |

- **Safety.** The proposed method and conformal MPC reach nearly every destination: 993 and 999 of 1,000 episodes, with 2 collisions and none. Conformal MPC is slightly ahead here; the difference is within the spread between seeds.
- **Pace and distance.** The proposed agent arrives about 4 s earlier than conformal MPC. It also keeps more distance from what it has to pass: 1.0 m against 0.6 m with only static obstacles, 1.2 against 0.7 m with mostly dynamic ones. With moving vehicles only, conformal MPC stays far behind them (8 m against 3.5 m), which is where its larger average comes from. MPC + PPO is the fastest and the closest, and collides more often.
- **Shields.** The zonotope shield prevents most collisions, but 17% of the episodes run out of time. In separate check drives the usual cause was that the car had stopped right behind an obstacle, where none of the shield's alternatives led out any more. The proposed shield prefers actions that keep room to steer.
- **Reward.** Part of the proposed method's lead in reward comes from the reward itself: it takes points off for coming close to the learned reachable sets, which only the proposed method can see. Without that term its lead over conformal MPC stays, but MPC + PPO draws level (36.9 points each, the first agent against the mean of five). Success, collisions, distance and time do not depend on the reward.
- **Learning without a safeguard** is far behind. PPO and CLS-TD3 have to learn collision avoidance from collisions alone, and 600,000 decisions (33 hours of driving) are few for that; PPO was still improving at the end. Their papers train on other tasks, so these numbers say nothing about the results reported there.
- **CLS-TD3 is unstable.** Four of its agents reach 43 to 54% of the destinations; one got worse from the middle of its training on and reached 2 of 200. All five are counted.

<img src="../results/comparison/trajectories.png" alt="Four test roads seen from above, one for each obstacle mix, with the paths of all six methods from source to destination; crosses mark collisions">

<img src="../results/comparison/metrics_published_normal.png" alt="Success rate, collision rate, reward and minimum obstacle distance of the six methods for each obstacle mix, with the spread over five training seeds">

<img src="../results/comparison/learning_published.png" alt="Average reward and share of episodes that reach the goal during training, for the five methods that learn to drive, mean and spread over five seeds">

All tables, per obstacle mix and per training seed: [docs/results/comparison/normal.md](../results/comparison/normal.md).

### Without parts of the method

| Method | Success | Collision | Reward | Path length | Time to goal | Minimum distance | Convergence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid RL (proposed) | 99.3 ± 0.8% | 0.2 ± 0.3% | 35.5 ± 0.4 | 357 ± 1 m | 43.6 ± 1.3 s | 1.67 ± 0.32 m | 127 ± 27k |
| No shield | 52.9 ± 6.2% | 36.0 ± 9.8% | 15.0 ± 2.2 | 348 ± 6 m | 48.3 ± 3.4 s | 1.84 ± 0.33 m | 299 ± 88k |
| Shared margin | 99.2 ± 0.8% | 0.3 ± 0.3% | 35.4 ± 0.4 | 356 ± 1 m | 43.3 ± 0.7 s | 1.58 ± 0.11 m | 133 ± 27k |
| No screening | 99.2 ± 0.3% | 0.5 ± 0.0% | 35.6 ± 0.2 | 356 ± 1 m | 42.7 ± 1.1 s | 1.43 ± 0.06 m | 128 ± 16k |

The shield makes the difference between about half and nearly all destinations. One margin for all vehicles instead of one per destination, or predicting every obstacle instead of screening them first, changes nothing that these tests can show. What learned margins per destination are worth is measured directly on [prediction and margins](prediction.md); screening saves computing time, not collisions.

<img src="../results/comparison/learning_ablation.png" alt="Average reward and share of episodes that reach the goal during training, for the proposed method and three versions of it without one part">

## PPO

The learning algorithm, networks and hyperparameters of the proposed method, but the agent sees only the ego, the road and the 6 nearest obstacles as they are now: no predicted places, margins, failure flags or reachable sets, no screening and no shield. The paper's PPO also steers directly; here it uses the shared controllers.

## CLS-TD3

*Kept from the paper.* The CM-LSTM predictor: two convolutions and max-pooling over a vehicle's last 4 s, LSTM layers of 128, 64 and 32 units and dense layers of 16 and 8. Its predicted places are part of the agent's state. TD3 with composite prioritised replay: a decision's priority is half the critics' error and half the size of its reward, each as a share of the largest, to the power of 0.6.

*Changed.* The predictor learns from traffic recorded in MetaDrive instead of Open ITS data, and looks 4 s ahead instead of 5 s, like the other methods here. It predicts the correction to going straight on, which trains better than bare places. The agent's action and reward are those of this task.

## MPC + PPO

*Kept.* The policy gives one number, the reference speed. A model predictive controller on a kinematic bicycle tracks it along the route, with costs on speed and position error, effort and its rate, and predicts other vehicles at constant velocity.

*Changed.* The paper's controller only slows down for others, which suits its junctions but would stop for good behind a parked car. Here it also keeps clear of predicted obstacles sideways. It searches a grid of about 100 plans with two stages each and refines the best one, instead of solving with IPOPT.

## TD3 with a zonotope shield

*Kept.* The planned motion, the body and a tracking error measured beforehand form a reachable zonotope for each interval of the next 2 s. If one meets an obstacle's zonotope, the other actions are gone through from the most to the least similar and the first safe one is taken. The shield is on in training, and the replay memory stores the action that was really driven. Three layers of 256 units, learning rate 0.001, batches of 256 and a target pace of 0.005 are the paper's values.

*Changed.* The paper assumes a safe action always exists; when there is none here, the action that stays clear longest is taken. Obstacles move on at their present velocity and are grown by 0.3 m.

## Conformal risk-aware MPC

*Kept.* A large LSTM predictor (two layers of 128) and a small one (one layer of 32). Split conformal prediction gives each a radius per step, so that a whole path stays inside with 95% probability. The chance that a vehicle comes near the ego's planned path decides which predictor it gets, and vehicles with a negligible chance are left out. The controller keeps at least the radius away from every predicted body.

*Changed.* The controller is the one of MPC + PPO at full reference speed, on the car's own model instead of a differential-drive robot. Regions are soft constraints with a high weight, because in traffic there is often no plan that respects all of them. The thresholds are not given in the paper; 1% and 20% are used.

This method does not learn to drive. Its five seeds differ in how the predictors were trained and in which recorded episodes they were trained and calibrated on.

## Settings

Both TD3 methods add a small penalty on the size of the policy's outputs before they are squashed into the action range (0.01 times their mean square). The papers do not mention one. Without it the policy of CLS-TD3 got stuck: after 60,000 decisions about two thirds of its actions were at full speed or full offset, and training no longer improved it.

TD3 settings are in `TD3Settings`, those of the controllers in `MPCConfig`, `ConformalConfig` and `ZonotopeConfig`, all in `hpr/rl/baselines/`. PPO uses `PPOSettings`.
