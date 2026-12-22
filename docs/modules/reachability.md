# Reachability

The area each obstacle may occupy in every 0.2 s of the time ahead, sized by what is known about it. Part of the [driving system](../../README.md).

## Parts

| Part | What it does |
|---|---|
| **Adaptive reachable sets** | Every 0.2 s, the area each obstacle may occupy in each 0.2 s interval of the next 4 s, sized by what is known about it: averaged boxes for static objects; worst case along the lanes for low-risk vehicles in the first second, then their current motion with a margin; one set per likely destination for high-risk vehicles, grown by that destination's learned margin and kept to that destination's lanes; and the matching response after each kind of prediction failure. Braking, acceleration and turning limits depend on the vehicle type. |
| **Safety check** | Checks any number of ego paths against the sets at once and reports the clearance in every interval, the first conflict and the obstacle involved. Interval sets mean a conflict between two planning times cannot be missed. Vehicles behind the ego in its lane must keep their distance, so they do not forbid braking. Also gives the ego's own reachable area and the free part of it. |
| **Reachability evaluation** | Five ego options per step (speed up, keep speed, three braking strengths) checked against the sets and against the true future: conflicts caught, false alarms, steps with a safe option, whether the option picked really conflicts, and progress, for the hybrid sets, pure worst case, constant velocity and three ablations on the same recordings. |

## Pictures

| Cut-in: worst case and constant velocity leave no clear option, the hybrid sets leave braking | Sudden brake: the speed-failure envelope (red) and the per-destination set (orange) |
|---|---|
| <img src="../images/reachability-cut-in.png" alt="Three views of the same cut-in moment: worst case and constant velocity block all five ego options, the hybrid sets keep the two strongest braking options clear"> | <img src="../images/reachability-sudden-brake.png" alt="Straight road where the braking lead car has a red envelope along its lane and an orange destination set, and the other cars have green lane sets"> |

<img src="../images/reachability-traffic.png" alt="Random traffic on a grid map: worst case blocks every ego option after a junction turn, while constant velocity and the hybrid sets leave all five clear">

**Random traffic, the same moment with three kinds of set.** Pure worst case blocks every way forward because any car on the cross street could still turn into the ego's lane. Constant velocity and the hybrid sets both leave all five options clear; the hybrid sets still cover each car's lanes for the next second.

## How it works

Reachability runs after prediction at every planning step (`Reachability.update(state, screening, prediction)`) and builds, for each obstacle screening kept, one set per 0.2 s interval of the next 4 s: every place its body may touch during that interval.

1. **Static objects** get their box, grown by the sensor error. Sightings are averaged, so the box tightens the longer the object is seen.
2. **Stopped vehicles** get their box plus the stretch of lane they could pull away into.
3. **Low-risk vehicles** get the worst case along the lane graph for any change that starts within the first second: from hard braking to full acceleration (limits per vehicle type, top speed 1.3 to 1.5 times the speed limit), into every lane reachable in their direction, including both turns at a junction. After that they keep doing what they do now, within 1 m + 0.5 m per second; a vehicle that is speeding up may keep speeding up until it reaches the road's speed. A vehicle already moving sideways or over its lane line also gets the neighbouring lane.
4. **Across the lane**, a lane set starts where the vehicle is now and widens only as fast as the vehicle could steer there over the distance it can cover (its tightest turning radius), so a slow or stopped vehicle does not fill its lane at once. **Along the lane** it is padded for sensor error: 0.3 m of position plus 0.3 m/s of speed error over time.
5. **High-risk vehicles** get one set per destination in their destination set: the body swept along that destination's trajectory and grown by its learned margin, kept across the path to the lanes the destination uses and never reaching behind where the vehicle is now. For the first 0.6 s they also get the worst case along their lanes, lane changes included, which covers sudden braking or moving across before prediction can notice it.
6. **Prediction failures** change the set: after a speed failure the destination's whole stretch of path from a full stop to full acceleration, padded for sensor error; after a behaviour failure the worst case off the lane map (a fan of arcs at the vehicle's turning limit); after a tracking failure or on a cold start the worst case along the lanes with lane changes.
7. **A vehicle the sensor misses for a moment** keeps the sets it had when last seen for up to 0.6 s, moved on in time: the set for the interval that has just begun is the one built for it then, and the last interval stretches the final set on the way the vehicle goes. A detection that drops out for a frame no longer clears the road.
8. **The check** sweeps the ego's body over each interval of each candidate path and measures its distance to every set at once. Vehicles behind the ego in its own lane are kept but left out of the check, since they must keep their distance.

All settings are in `ReachabilityConfig` and `ReachabilityPolicy` (`hpr/reachability/reachability.py`); motion limits per vehicle type in `DEFAULT_LIMITS` (`hpr/reachability/sets.py`).

## How it is measured

Reachability is scored on the same recordings as prediction: 4 built-in maps, 20 calibration and 40 test scenarios each, realistic sensor, 29,917 planning steps. At every step five ego options along the recorded route (accelerations +1.5, 0, -1.5, -3.5 and -6 m/s²) are checked against each policy's sets and against the true future of every vehicle; 11,356 of the 149,585 options truly touch another vehicle within 4 s. *Choice* is the fastest option a policy allows, or the hardest brake when it allows none.

| Policy | Conflicts caught | False alarms | Steps with a safe choice | Choice really in conflict | Distance in 4 s | Ego's reachable area occupied at 4 s |
|---|---:|---:|---:|---:|---:|---:|
| Worst case along lanes | 99.98% | 70.9% | 41.8% | 0.11% | 14.0 m | 65.2% |
| Constant velocity, fixed margin | 95.31% | 46.8% | 61.9% | 1.85% | 22.1 m | 20.4% |
| Hybrid, low-risk worst case over 4 s | 99.96% | 57.4% | 57.8% | 0.12% | 17.8 m | 51.5% |
| Hybrid, fixed margins | 99.65% | 45.9% | 70.4% | 0.20% | 19.5 m | 37.2% |
| Hybrid, one pooled margin | 99.95% | 46.8% | 69.9% | 0.09% | 19.2 m | 40.0% |
| **Hybrid, per-destination margins (used)** | **99.93%** | **46.8%** | **70.0%** | **0.10%** | **19.2 m** | **39.9%** |

The hybrid sets catch nearly every real conflict the pure worst case catches while leaving a safe option on 70% of steps instead of 42%, and the option they pick is really in conflict no more often than with the worst case (0.10% against 0.11% of steps). Most of those few steps had no clear option at all, and even the hardest brake could not keep clear of a vehicle closing in, which none of these policies avoids. Constant velocity looks free but misses 5% of conflicts and picks a conflicting option about 18 times as often. Fixed margins give about the same freedom but miss more conflicts and pick a conflicting option twice as often; their per-destination sets hold the true body only 90.2% of the time, against 95.8% with learned margins. One pooled margin scores the same as per-destination margins on these options; the two differ in coverage per move type (see [How prediction is measured](prediction.md#how-it-is-measured)), where the pooled margin covers lane changes only 89% of the time.

| Map | Safe choice: worst case | constant velocity | hybrid | Conflicts caught: hybrid |
|---|---:|---:|---:|---:|
| sample_grid | 29.9% | 64.8% | 69.1% | 100% (4,140 of 4,140) |
| sample_area | 24.5% | 46.1% | 52.9% | 99.96% (5,477 of 5,479) |
| four_way_intersection | 77.1% | 82.8% | 89.4% | 99.8% (1,708 of 1,711) |
| straight_road | 73.5% | 73.9% | 93.4% | 88.5% (23 of 26) |

The true body stays inside its set in 95.8% of intervals for per-destination sets, 97.0% after a speed failure, 98.7% for static objects and 94.4% for low-risk lane sets; most lane-set misses are vehicles that start to speed up or move across more than a second later, which screening raises to high-risk before they matter. On the two busiest Coimbatore places, run on the laptop in one process (18 sets per step), building the sets took 21 ms on average (45 ms in the slowest 1%) and checking five options 7.5 ms; on those steps a safe option was left on 58% of steps, up from 18% before the sets were tightened for dense traffic, with every real conflict still caught. Building every lane stretch of a vehicle in one pass has since cut build time by about a third. Full report: [docs/results/reachability/builtin_maps.md](../results/reachability/builtin_maps.md).

<p align="center">
  <img src="../results/reachability/builtin_safety_and_freedom.png" alt="Bar charts of conflicts caught, false alarms, steps with a safe choice and distance travelled for the six policies">
</p>

## Usage

```python
from hpr.env import ego_route, make_scenario
from hpr.prediction import Predictor
from hpr.reachability import Reachability
from hpr.screening import ObstacleScreener

sim = make_scenario("straight_cut_in")
route = ego_route(sim)
screener = ObstacleScreener(ego_params=sim.model.params)
predictor = Predictor(sim.get_map())
reach = Reachability(sim.get_map(), ego_params=sim.model.params)
while not sim.done:
    state = sim.get_state()
    screened = screener.update(state, route)
    predicted = predictor.update(state, screened)
    result = reach.update(state, screened, predicted)
    report = result.check(paths)          # paths: (C, K + 1, 3) ego x, y, heading on result.times
    report.safe                           # (C,) True where a path stays clear for 4 s
    report.clearance                      # (C, K) smallest gap in each 0.2 s interval (m)
    report.time_to_conflict()             # (C,) seconds until the first conflict
    report.conflict_with(0)               # id of the obstacle path 0 runs into
    region = result.safe_region(19)       # ego's reachable area and the free part of it at 4 s
    ...                                   # plan, apply_control, step
```

Each `result.occupancies` entry has the obstacle's `kind` of set, its `reason` (for example `high-risk: 2 destinations, speed failure`) and `sets[k]`, the capsules `[ax, ay, bx, by, r]` for interval `k`. Baselines and ablations are chosen with `ReachabilityConfig(policy=WORST_CASE)` (or `CONSTANT_VELOCITY`, `HYBRID_FIXED`, `HYBRID_POOLED`, `HYBRID_FULL_WORST`); motion limits per vehicle type are in `DEFAULT_LIMITS`.

## Demo

```powershell
python examples\reachability_demo.py                                        # scripted scenarios
python examples\reachability_demo.py --scenario straight_cut_in --compare 3.4
python examples\reachability_demo.py --traffic sample_grid --seed 3 --compare 26
python examples\reachability_demo.py --traffic gandhipuram --seed 1 --no-gif --snapshot 12
```

Each obstacle's set is drawn by kind (darker for the first second): grey static boxes, green worst case along lanes, orange per-destination sets, red speed-failure envelopes, purple near-future and off-map worst cases. The ego's reachable area is light blue, and its five options along the route are green while clear and red from their first conflict. `--compare` saves one moment with worst case, constant velocity and the hybrid sets side by side.

## Running the evaluation

```powershell
python scripts\evaluate_reachability.py                                     # 4 maps x (20 + 40) runs
python scripts\evaluate_reachability.py --maps gandhipuram rs_puram --calib-seeds 60-64 --test-seeds 100-109
```

Uses the same recordings as the prediction evaluation (`outputs\prediction_runs\`), so both modules are scored on the same traffic. Writes `results.md`, `results.json` and figures to `outputs\reachability_eval\`.

## Design decisions

- **Capsules, not polygons:** every set is a union of capsules (a segment with a radius). Distance and containment are exact and vectorised in NumPy, and a vehicle body swept over an interval is a handful of capsules, so building and checking stay within a few milliseconds without a geometry library.
- **Interval sets, not snapshots:** set `k` covers the whole interval from `t_k` to `t_k+1`. Checking positions only at planning times can let two fast vehicles pass through each other between them.
- **Worst case for low-risk vehicles only within the first second:** the full 4 s worst case of every low-risk car covered most of the road and left a safe option on only 58% of steps. Screening re-checks every vehicle every 0.2 s, so a change that starts later makes the vehicle high-risk before it matters. Keeping the worst case for changes that start within 1 s, then the vehicle's current motion with a margin, raised that to 70% while conflicts caught stayed at 99.9%.
- **Learned margins kept to the destination's lanes:** a margin of several metres at 4 s, grown in every direction, covered both neighbouring lanes. The margin is learned from errors that are mostly along the path, so across the path the set is clipped to the lanes the destination uses (both, during a lane change).
- **Lane changes from what the vehicle is doing:** a low-risk car already moving sideways or over its lane line gets the neighbouring lane in its set, even before screening raises it to high-risk.
- **A slow vehicle cannot slide sideways:** a stopped bus or a two-wheeler in a queue used to count as anywhere in its lane from the first instant, which blocked every option in dense traffic (on Town Hall a safe option was left on only 18% of steps). A vehicle has to drive to move across, so the sideways reach now grows with the distance it can cover at its tightest turn.
- **Flat ends instead of round ones:** a wide capsule chain's rounded end reaches its full radius past the vehicle, two to three metres. Wide lane sets are split into side-by-side chains of at most 1 m radius, with an explicit allowance for sensor error along the lane instead; destination sets keep their rounded ends, which hold bodies just past the learned margin.
- **No set behind a vehicle:** a large learned margin, grown in every direction, used to reach up to 34 m behind a vehicle's rear bumper and could cover a whole junction past the end of a path. Vehicles do not reverse along their path, so sets stop at their current position (less sensor error) and carry straight on past a path's end.
- **A lost detection does not clear the road:** the realistic sensor drops about 2% of detections, so now and then a vehicle a few metres away vanished from the check for one step, and nearly every option that was really in conflict came from such a step. Its sets from 0.2 s before, moved on one interval, are now kept for up to 0.6 s. That halved how often the chosen option was really in conflict (0.22% to 0.10% of steps) and raised conflicts caught from 99.5% to 99.9%, for 0.6 points of steps with a safe option. The last interval is stretched along the way the vehicle goes; widening it in every direction cost another point for no gain.
- **Vehicles behind keep their distance:** a car following the ego could always reach it if the ego brakes, so counting it would forbid braking. As in responsibility-sensitive safety, its set is kept but left out of the check unless asked for.

## Limitations

- Screening, prediction and reachability are measured on recordings driven by the simple reference driver (what-if ego options along the recorded route), so all policies are scored on the same traffic. The planner's own closed-loop drives are measured separately (see [How planning is measured](planner.md#how-it-is-measured)).
- Reachability: a low-risk vehicle gets the neighbouring lane only once it moves sideways or crosses its lane line. On straight_road the 3 missed conflicts out of 26 were one two-wheeler changing into the ego's lane 3.6 to 4 s ahead; at the first two steps it had not started to move across, and at the third its heading still lagged. Pure worst case, which gives every vehicle every lane change, catches it at the cost of a safe option on 74% instead of 94% of steps there.
- Reachability: in dense traffic a vehicle stopped right beside the ego (a truck or bus 0.5 to 1 m away) can still leave no clear option, because its set may drift within its lane by 0.3 m plus sensor error. That is the honest worst case for a long vehicle that is badly aligned in its lane.
