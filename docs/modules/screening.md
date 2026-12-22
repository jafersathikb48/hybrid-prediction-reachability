# Obstacle screening

Sorts out what matters before anything expensive runs: obstacles that cannot reach the ego are dropped, the rest are static, low-risk or high-risk. Part of the [driving system](../../README.md).

## Parts

| Part | What it does |
|---|---|
| **Reach check** | Drops obstacles that cannot reach the ego within the planning horizon, using a worst-case distance check. |
| **Risk labels** | Labels the rest static, low-risk or high-risk from time to collision along the ego's route, vehicles closing in from the side, and turning or hard braking near the ego's path. Turn rates are fitted over recent history, so sensor noise does not raise false alarms. |
| **Motion history** | Keeps the last 3 s of every vehicle, so prediction can start the moment a vehicle becomes high-risk. |
| **Screening evaluation** | Replays recorded runs against ground truth (would this vehicle hit the ego if the ego kept going?) and reports caught dangers, warning time, wrongly dropped vehicles, load sent to prediction, false alarms and compute time. |

## Pictures

| Cut-in: the turning car is high-risk (red) | Junction: only the car heading into the ego path is red |
|---|---|
| <img src="../images/screening-cut-in.png" alt="Straight road where a car cutting into the ego lane is labelled high-risk"> | <img src="../images/screening-intersection.png" alt="Four-way junction with one turning car labelled high-risk and the rest low-risk or static"> |

| Random traffic on a converted road network | Label timeline, sudden brake scenario |
|---|---|
| <img src="../images/screening-traffic.png" alt="Converted OpenStreetMap road with mixed traffic, one crossing vehicle labelled high-risk by time to collision"> | <img src="../images/screening-timeline.png" alt="Timeline showing the lead car going from low-risk to high-risk to static to low-risk"> |

**Screening measured on 200 random runs** (basic first version against the tuned version, same recordings):

<img src="../images/screening-evaluation.png" alt="Bar charts: dangers handled in time stay near 95 to 99 percent while vehicles sent to prediction drop from 3.06 to 0.86 per step and false alarms halve">

## How it decides

1. **Reach check.** Within the horizon (4 s) the ego can cover at most `d_ego` and the obstacle at most `d_obs` (current speed, full acceleration, speed cap). If the gap between the two bodies is larger than `d_ego + d_obs + 2 m`, they cannot meet and the obstacle is dropped.
2. **Static.** Static objects, and vehicles that have stayed below 0.3 m/s for 2 s. Reachability keeps them as fixed obstacles.
3. **High-risk** if any of these hold, **low-risk** otherwise:
   - time to collision is 4 s or less: the ego follows its route at its current speed, the obstacle keeps its acceleration and its turn rate (a least-squares fit over the last 0.6 s);
   - it is moving within 1 m, or within 3 m and will be within 1 m in the next 2 s if both drive straight on (catches vehicles drifting into the ego's side; cars overtaking in the next lane keep their gap and are not flagged);
   - it is within 30 m and turning or braking harder than 3.5 m/s², and either within 6 m or its bent path comes within 3 m of the ego's path.

   A high-risk label is held for 0.6 s so prediction does not start and stop.

All thresholds are fields of `ScreeningConfig` in `hpr/screening/screener.py`; `BASIC_CONFIG` in `hpr/screening/evaluation.py` is the first version, kept for comparison.

## How it is measured

At every planning step the ego is imagined to keep its speed along its route for 4 s. A vehicle is **dangerous** if its true future motion (from the simulator log, never shown to screening) brings it within 0.5 m of that imagined ego. A dangerous vehicle is handled correctly if it is labelled high-risk, or static when it is stopped. Results on 200 fresh random runs (seeds 100 to 124 on each of four maps, about 115 simulated minutes; thresholds were tuned on different seeds):

| Measure | Realistic sensor, basic | Realistic sensor, tuned | Perfect sensor, basic | Perfect sensor, tuned |
|---|---:|---:|---:|---:|
| Dangerous episodes handled before the conflict | 100.0% | 98.9% | 92.9% | 95.3% |
| ... handled at least 1 s before | 97.5% | 95.0% | 90.6% | 92.9% |
| Median warning time | 3.9 s | 3.9 s | 4.0 s | 4.0 s |
| Dangerous vehicles wrongly dropped | 0 | 0 | 0 | 0 |
| Vehicles sent to prediction per step | 3.06 | **0.86** | 0.68 | **0.28** |
| High-risk labels that were false alarms | 74.8% | **37.3%** | 68.7% | **42.6%** |
| Screening time per step (mean) | 2.8 ms | 4.0 ms | 10.3 ms | 11.4 ms |

The tuned version sends 72% fewer vehicles to prediction with realistic sensing and halves false alarms, at the cost of one more missed episode out of 93. With the 80 m sensor range the reach check rarely drops anything (0.5%), because at city speeds the worst-case reach is over 100 m; with unlimited range it drops 64% of checks. The full tables are written by `scripts/evaluate_screening.py`.

## Demo

Screens every 0.2 s in every scenario and writes, per scenario, a GIF with obstacles coloured by label and a timeline PNG (about a minute and a half):

```powershell
python examples\screening_demo.py
python examples\screening_demo.py --scenario straight_cut_in --show   # live window
python examples\screening_demo.py --no-gif                            # timelines only, fast
python examples\screening_demo.py --horizon 3 --ttc-high 3            # try other thresholds
python examples\screening_demo.py --traffic sample_area --seed 3 --sensor realistic   # random traffic
python examples\screening_demo.py --traffic gandhipuram --level peak --sensor realistic  # a converted place
```

On a converted place the view follows the ego and only the roads it passes are drawn; a 40 s GIF takes one to a few minutes. Use `--no-gif` for quick runs.

Colours: **red** high-risk (goes to prediction; its recent track is drawn as dots and the reason is written above it), **green** low-risk, **dark grey** static (both go to reachability), **faded with a dashed outline** dropped.

Expected label changes (shortened):

```
intersection_ego_turn   oncoming      low-risk the whole run (passes 6.7 m from the ego's route)
intersection_turns      west_turn     low-risk -> 3.6s high-risk (TTC 1.9 s) -> 5.8s low-risk
                        oncoming_turn low-risk -> 8.8s high-risk (turning) -> 9.6s low-risk
                        parked_car    dropped -> 0.2s static -> 13.4s dropped (ego has passed)
straight_cut_in         cutter        low-risk -> 2.8s high-risk (turning) -> 3.4s low-risk
straight_static         barrier       dropped the whole run (ego stops behind the parked car)
straight_sudden_brake   lead          low-risk -> 4.2s high-risk (TTC 3.5 s, braking hard)
                                      -> 7.8s static (stopped for 2 s) -> 9.2s low-risk
```

## Running the evaluation

```powershell
python scripts\evaluate_screening.py              # 25 runs per map, both sensor settings, all cores
python scripts\evaluate_screening.py --runs 5     # quick check
```

Writes `results.md`, `results.json` and `results.png` to `outputs\screening_eval\`. Recording 100 runs takes about 6 to 8 minutes on 4 cores; recordings are cached, so re-scoring is quicker.

## Design decisions

- **Worst-case reach check before anything else:** cheap and conservative; it only drops obstacles that physically cannot reach the ego in time.
- **Turning and hard braking count as high-risk, but only near the ego's path:** time to collision alone missed a cut-in 18 m ahead (TTC about 7 s). Flagging every manoeuvre within 30 m, though, sent turning traffic far from the ego to prediction; gating it on the bent path coming near the ego cut prediction load by more than half.
- **Measured, not guessed:** thresholds were tuned on 64 recorded runs and checked on 200 different ones. The reference driver does not use screening, so one recording can be re-scored with any setting in seconds.
- **The ego's own route, not its turn rate:** the planner knows where the ego is going, so time to collision follows the route. Extrapolating the ego's turn rate raised a false alarm for oncoming traffic in a junction turn that actually passes 6.7 m away.
- **History for every vehicle:** a few kilobytes of memory, so prediction never waits for data when a vehicle becomes risky.

## Limitations

- Screening, prediction and reachability are measured on recordings driven by the simple reference driver (what-if ego options along the recorded route), so all policies are scored on the same traffic. The planner's own closed-loop drives are measured separately (see [How planning is measured](planner.md#how-it-is-measured)).
- Screening flags a vehicle about to change lanes only once it starts to move across; a lane change that has not begun cannot be seen, and is the prediction module's job. With perfect sensing about half of the 13 imminent moving dangers in 100 runs were of this kind.
