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
