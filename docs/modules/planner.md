# Search-based planner

A planner without learning that uses the same reachable sets: it tries hundreds of paths and speeds every 0.2 s and takes the best safe one. The learning agent uses its route reference, its responsibility rules and its controllers. Part of the [driving system](../../README.md).

## Parts

| Part | What it does |
|---|---|
| **Candidate paths** | Every 0.2 s, smooth paths along the route in road coordinates (quintic moves across the lane): keep the lane, nudge left or right, change to the lane beside it at normal or evasive speed, go back to the route lane, and borrow the oncoming lane only when a parked car or barrier blocks the lane. A path is blocked from the first place it leaves the road or bends tighter than the car can steer, and corners drawn too tight are widened only where needed. |
| **Speed profiles and fail-safe branches** | Each path gets shares of the speed limit at three comfort levels, keeping the current speed, crawling, stopping, stopping before the first blocked place and stopping at a junction's stop line. Every profile is checked with its fail-safe branches (the same motion for one planning period, then a comfortable or a hard stop), all read off one station-time clearance table per path, so hundreds of combinations cost one geometry pass per path. |
| **Safety tiers and fallback** | Candidates are ranked by how safe they are: clear for 4 s, clear while a comfortable stop stays possible, a comfortable stop before something that stays where it is, only a hard stop clear. The cheapest of the safest tier wins (progress, comfort, lane keeping, gaps, following distance, consistency). When nothing is safe, the option that meets a set latest is taken and the step is counted. |
| **Junctions and responsibility** | Right of way at junctions (first at the stop line, or already inside, goes first; vehicles giving way have their sets held at the mouth), never stopping inside a junction or on the oncoming lane, and entering only when the junction can be cleared. While the ego keeps its lane, vehicles beside or behind it in the next lanes, and the drifting room of traffic keeping to other lanes, are theirs to manage, as in responsibility-sensitive safety; lane changes and turns into the ego's lane count in full. |
| **Control** | Pure pursuit with a speed-dependent look-ahead steers along the chosen path, and a PID controller with the planned acceleration as feedforward and anti-windup tracks its speed, at every 0.05 s simulator step. |
| **Planning evaluation** | Closed-loop drives through random traffic with the whole system in the loop, against a reference driver on the same scenarios: goal reached, collisions, true gaps, progress, stops, hard brakes, jerk, sideways acceleration, decision tiers, tracking error and compute time per module. |

## Pictures

| Parked car: the ego changes lane around it (green paths are clear) | Cut-in: the ego slows while only stopping stays clear (amber) |
|---|---|
| <img src="../images/planning-parked-car.png" alt="Straight road with a parked car ahead of the ego: a fan of green candidate paths, the chosen one changing to the left lane around the car, and the ego's speed below"> | <img src="../images/planning-cut-in.png" alt="Straight road where a red car cuts into the ego lane: lane changes to the left, where a car is coming up from behind, are not safe (red, dashed), the chosen path keeps the lane and the planned speed drops from 60 to 25 km/h"> |

| Junction turn: waiting for the oncoming car | ... and turning once it has passed |
|---|---|
| <img src="../images/planning-junction-wait.png" alt="Four-way junction: the ego waits at its stop line to turn across the oncoming lane while the oncoming car crosses in front of it"> | <img src="../images/planning-junction-go.png" alt="The same junction under three seconds later: the oncoming car has passed and the ego turns, its chosen path clear"> |

<img src="../images/planning-traffic.png" alt="The ego driving itself through random traffic on the grid map, turning a corner while a bus coming the other way turns beside it; the reachable sets of nearby vehicles are drawn and the ego's chosen path, slowed for the bend, stays clear">

**Planning measured on 80 drives** (4 built-in maps x 20 random scenarios, realistic sensor, the same scenarios driven by a simple reference driver):

<img src="../results/planning/builtin_outcomes.png" alt="Drives that reached the goal per map: four-way junction and straight road 100 percent for both drivers, grid 75 against 90 percent and area 65 percent for both; no collisions for either driver">

## How it works

Planning runs last at every planning step (`Planner.plan(state, reach)`), and the controller follows its plan until the next one. `DrivingStack` wires the five modules together; screening's time to collision runs along the path the ego intends to drive, so a lane change is screened along the new lane.

1. **Candidate paths.** The ego's place on its route is found, and new paths start from where the last plan said the ego would be, so plans join up smoothly. From there, quintic moves across the lane: keep the lane, nudge 0.75 m left or right, change to a lane beside it over 3 s or, to evade, 1.6 s, go back to the route lane and, only when a parked car or barrier blocks the lane within 40 m, borrow the oncoming lane. A path is blocked from the first place where the body leaves the road or the path bends tighter than the car can steer.
2. **Clearance tables.** For each path, the gap between the ego's body at every station (every 0.5 m) and the reachable sets of every 0.2 s interval. Any speed profile on that path is then checked by reading the table (path-velocity decomposition).
3. **Speed profiles.** On every path: 100% to 20% of the speed limit at three comfort levels, keeping the current speed, crawling at 1 or 2 m/s, stopping, stopping 1 m before the first blocked place, stopping at a junction's stop line, and stopping where the route ends or a lane beside it runs out. Each profile has two **fail-safe branches**: the same motion for one planning period, then braking to a stop at 3 m/s² (comfortable) or 6.5 m/s² (hard; the car can do 8).
4. **Tiers.** First choice: profiles clear of every set for 4 s, and profiles that only run into moving traffic while their comfortable branch stays clear (those sets may yet clear, and the next plan can still stop). Next: profiles that drive at something that stays where it is (a parked car, a stopped vehicle, a vehicle held at a junction) and rely on the comfortable stop. Last: profiles whose hard branch stays clear. A standing ego cannot cause a collision, so no set counts while it is at rest, but no profile may come to rest with its body in a junction or on the oncoming lane, or enter a junction at a speed that would not clear it within 4 s. Once the ego is in a junction and a queue blocks the way out, waiting where it is counts as a fail-safe stop, since there is nowhere else to stop.
5. **Cost.** The cheapest candidate of the first non-empty tier wins: shortfall from the speed limit, acceleration, jerk and sideways acceleration, being off the route lane, starting or switching a lane change, small gaps to the sets, following closer than 1.5 s, and changes from the last plan.
6. **Right of way.** A vehicle waiting within 8 m of a junction gives way to an ego already inside it, or to one that reached its stop line first and has waited 2 s; its set is held where it is until it moves off. Vehicles joining behind the ego are left out, like those behind it in its own lane.
7. **Responsibility while keeping the lane.** On paths that stay in the ego's lane, vehicles beside or behind the ego in the next lanes are left out (moving into the ego from there is theirs to avoid, and braking would not help), and the sets of traffic keeping to the other lanes, oncoming lanes included, stop 0.1 m past the ego's lane line. The lanes are measured across the route where each set lies, so this holds in bends and while the ego turns. Lane changes and turns into the ego's lane, vehicles swerving more than 10° off their lane, and static objects count in full; paths that leave the lane see every set as it is.
8. **Fallback.** When no candidate is safe, emergency braking, hard braking, keeping speed and speeding up are tried on every path, and the one that runs into a set latest (then with the largest gap, at the lowest speed) is taken.
9. **Control.** Pure pursuit steers the rear axle towards a point 0.7 s of travel ahead (3 to 18 m, shorter in tight bends). A PID loop tracks the planned speed with the planned acceleration as feedforward, corrected for how far the car is behind or ahead of the plan, with a clamped integral and the derivative on the filtered measured speed. Both run every 0.05 s.

All settings are dataclasses: `PlannerConfig`, `CostWeights`, `PathConfig` and `SpeedConfig` in `hpr/planning/`, and `PurePursuitConfig` and `PIDConfig` in `hpr/planning/control.py`.

## How it is measured

The whole system drives random scenarios from start to goal in closed loop: 4 built-in maps x 20 scenarios (seeds 100 to 119), each map at its own traffic level, realistic sensor, at most 90 s per drive. Prediction first learns on 6 warm-up scenarios per map. The same scenarios are driven by the reference driver, which follows its route with a gap to the car ahead and does not give way at junctions (background traffic yields to the ego). Gaps are measured between true bodies; collisions come from the simulator.

| Measure | Planner | Reference driver |
|---|---:|---:|
| Reached the goal | 85.0% | 88.8% |
| Collisions | **0 of 80** | 0 of 80 |
| Timed out (90 s) | 15.0% | 11.2% |
| Route driven | **96.9%** | 96.7% |
| Smallest true gap, 5th percentile | **0.74 m** | 0.41 m |
| Mean speed | 24.7 km/h | 27.0 km/h |
| Time stopped | 12.5% | 11.4% |
| Hard brakes (below -4 m/s²) per km | 9.2 | 5.0 |
| RMS jerk | **3.00 m/s³** | 4.09 m/s³ |
| Sideways acceleration, 95th percentile | **0.99 m/s²** | 1.17 m/s² |

Planning steps were clear 59.4% of the time, fail-safe (only a comfortable stop clear) 39.3%, hard-stop only 0.3% and fallback 1.0%. Pure pursuit and the PID loop tracked the plans to 0.06 m RMS across the path and 0.01 m/s RMS in speed.

| Map | Goal: planner | Goal: reference | Fallback steps |
|---|---:|---:|---:|
| sample_grid | 75% | 90% | 1.9% |
| sample_area | 65% | 65% | 1.5% |
| four_way_intersection | 100% | 100% | 0.5% |
| straight_road | 100% | 100% | 0.2% |

Neither driver collided. The planner kept larger gaps and drove more smoothly, but it is more careful than the reference driver: it waits its turn at junctions and slows where the sets leave little room. 12 of its 80 drives ran out of time, against 9 for the reference driver; in 6 of those 12 the reference driver timed out in the same traffic too, and 6 of them ended with more than 90% of the route driven. The planner reached the goal on 3 scenarios where the reference driver did not. Of the remaining fallback steps on the two busy maps, 42% involved an oncoming vehicle whose set the ego was already inside, most often one turning across its path at a junction; 27% a vehicle ahead in the same direction, usually one the ego had closed up on in a queue, whose rounded destination set reaches about 2 m behind it once it turns high-risk; 18% were stops that could only have ended inside a junction; and 12% came from a vehicle the sensor had just lost, whose sets are kept and moved on for 0.6 s. In each case the fallback braked or kept going, whichever met a set latest.

| Compute per planning step (Linux container, 4 drives in parallel) | Mean | Worst drive's 99th percentile |
|---|---:|---:|
| Screening | 4.0 ms | 24.9 ms |
| Prediction | 12.7 ms | 101.3 ms |
| Reachability | 4.9 ms | 30.5 ms |
| Planning | 30.1 ms | 108.4 ms |
| Whole system | 51.6 ms | 232.1 ms |

Half of the drives kept the whole system's 99th percentile under 95 ms; the worst figures come from the busiest sample_area drive while three other drives shared the container's four cores.

Full report: [docs/results/planning/builtin_maps.md](../results/planning/builtin_maps.md).

## Usage

```python
from hpr.env import make_scenario
from hpr.planning import DrivingStack, drive

sim = make_scenario("straight_static")
stack = DrivingStack.for_sim(sim)          # screening, prediction, reachability, planning, control
episode = drive(sim, stack)                # plans every 0.2 s, controls every simulator step
episode.outcome                            # "goal", "collision" or "timeout"
episode.share("fallback")                  # share of planning steps with no safe option
```

Or step by step, with the plan in hand:

```python
stack = DrivingStack.for_sim(sim)
while not sim.done:
    state = sim.get_state()
    plan = stack.plan(state)               # every 0.2 s
    plan.status, plan.reason               # "clear", "40% of speed limit on 'lane change left'"
    plan.path.kind                         # keep lane, nudge, lane change, back to the route lane, oncoming lane
    plan.t, plan.v                         # the planned speed over the next 4 s
    for i in range(sim.steps_per(0.2)):
        steer, accel = stack.control(sim.get_ego_state(), state.time + i * sim.dt)
        sim.apply_control(steer, accel)
        sim.step()
```

`Planner(lane_map, route, lane_ids).plan(state, reachability_result)` runs planning alone. Pass `memory=TrafficMemory()` to `DrivingStack.for_sim` to keep learned margins from one drive to the next, and `planner=PlannerConfig(...)` to change any planning setting.

## Demo

```powershell
python examples\planning_demo.py                                           # scripted scenarios
python examples\planning_demo.py --scenario straight_static --show
python examples\planning_demo.py --scenario intersection_ego_turn --view 32 --snapshot 5 --snapshot 9
python examples\planning_demo.py --traffic sample_grid --seed 101 --view 40
python examples\planning_demo.py --traffic gandhipuram --seed 1 --no-gif --snapshot 12
```

Every candidate path is drawn in the colour of its best speed profile: green when it stays clear, amber when only stopping stays clear, red when nothing on it is safe. The chosen trajectory is blue with a dot every second, and the sets are coloured by kind as in the reachability demo. Below, the ego's speed over the whole drive and the planned profile. Before the drive, prediction learns its margins on a few random scenarios of the same map (`--warmup`, or `--memory` to load saved ones).

## Running the evaluation

```powershell
python scripts\evaluate_planning.py                                        # 4 maps x 20 drives, planner and reference driver
python scripts\evaluate_planning.py --runs 3                               # quick check
python scripts\evaluate_planning.py --maps gandhipuram town_hall_ukkadam --seeds 100-109 --workers 4
python scripts\evaluate_planning.py --policy worst_case                    # plan on plain worst-case sets
```

Writes `results.md`, `results.json` and three figures (goal reached per map, decision tiers, compute per module) to `outputs\planning_eval\`; `--replot` redraws them. Learned margins from the warm-up drives are cached in `outputs\planning_memory\`.

## Design decisions

- **Path-velocity decomposition:** paths are generated first and speeds checked on them through one station-time clearance table per path, so hundreds of path and speed combinations cost one geometry pass per path instead of one per combination.
- **Fail-safe branches instead of a clear 4 s:** against worst-case sets, some vehicle can nearly always reach the ego's path within 4 s, so demanding a fully clear horizon would stop the ego whenever a car could turn in front of it. A candidate is taken when braking after the next planning period still stays clear; the plan is renewed every 0.2 s, so the ego never drives the rest of a profile it could not stop from.
- **Moving traffic and things that stay put are treated differently:** driving towards moving traffic on the strength of a comfortable stop is fine, since its sets may clear. Driving at a parked car or a stopped vehicle the same way is only a second choice, so the ego does not creep up to things that will not move.
- **Never stand in a junction:** a car stopped in a junction is in crossing traffic's way, and standing still there is not passively safe. The ego only enters a junction at a speed that lets it leave within 4 s, and otherwise waits at the stop line. If a queue still blocks the way out once it is inside, waiting there counts as a fail-safe stop, since there is nowhere else to stop, but only when no clear way out is left: ranking it with the others let the ego settle into waiting where it could have driven on.
- **Lanes that run out are hard stops:** after passing in a lane beside its route, an ego that found no gap back drove on to the end of the road in the wrong lane, crept past it and was hit by a bus that did not expect anyone there. The end of the route now has a speed limit of zero just before it, and a lane beside the route that runs out (at a junction, a narrowing or the route's end) slows the ego to a stop where the move back still fits. Slowing down lets the traffic beside it pass, which opens a gap; waiting there still costs what any stop costs, so the way back wins as soon as it is safe.
- **Right of way at junction mouths:** with worst-case sets, every car waiting at every arm could still pull out, so nobody could ever go. Vehicles that must give way have their sets held where they are, as drivers do, until they move off.
- **Responsibility rules only while keeping the lane:** counting vehicles alongside in the next lane, and the drifting room of traffic keeping to its own lane, froze the ego beside every queue. The rules apply only to paths that stay in the ego's lane, so a lane change or a swerve still sees every set in full.
- **Lanes measured where the sets are:** measuring lane lines from the ego path's own stations broke in bends: half way through a turn, oncoming traffic on the road ahead seemed to reach into the ego's lane, and the ego stopped and started at corners. Lanes are now measured across the route at each set's own place.

## Limitations

- Planning: the planner reaches the goal within 90 s less often than the simple reference driver (85.0% against 88.8%) and brakes hard more often (9.2 against 5.0 times per km), because it waits its turn at junctions and slows wherever the sets leave little room. Most of its timeouts are long waits in queues at busy junctions, where background vehicles waiting to turn can be starved by the traffic model's junction rules; the ego keeps to its route and does not re-route around a jam.
- Planning: while the ego keeps its lane, vehicles beside or behind it in the next lanes, and the drifting room of traffic keeping to its own lane, are left to keep clear of it, as in responsibility-sensitive safety. A driver who cuts in from there without looking is covered only once it starts to move across.
- Planning: background traffic gives way to the ego, checks its mirror for it and keeps its distance, so it is more considerate than real traffic; the reference driver, which never gives way, relies on that.
- Planning compute: the whole system averages 52 ms per planning step in the container, but on the busiest drive the slowest 1% of steps took 232 ms, longer than the 0.2 s planning period, with four drives sharing four cores. Prediction and planning are the largest shares in those moments (see the prediction timing above for the option of predicting low-risk vehicles less often).
- Timing figures were measured in a Linux container unless they say laptop; the laptop on battery was about half as fast as when plugged in.
