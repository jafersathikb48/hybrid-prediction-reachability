# Environment

The simulators, roads, traffic and sensor everything else is built and tested on. Part of the [driving system](../../README.md).

## Parts

| Part | What it does |
|---|---|
| **2D simulator** | Kinematic bicycle ego car with steering, steering-rate, acceleration and speed limits; 0.05 s steps, planner every 0.2 s. |
| **MetaDrive (3D physics)** | The same system drives in MetaDrive: roads from its random block generator (curves, junctions, T-junctions), Bullet physics at 0.02 s steps, and a new road for every seed. Its road network is read into the same lane map as every other road, so no other module changes. |
| **Obstacle mixes** | Four mixes in MetaDrive: only static, mostly static, mostly dynamic and only dynamic. Static obstacles are broken-down cars, barriers and rows of cones, half of them in the ego's lane; moving vehicles drive along, brake suddenly, cut in or enter junctions from another arm, and half of those crossing do not give way. A seed and a mix always give the same episode. |
| **Lane maps** | Four-way junction and a 3 + 1 lane road built in, plus any SUMO `.net.xml` road network. Every lane lists its destinations; turn labels come from the road shape, so left-hand (default, as in India) and right-hand traffic both work. Maps save and load as JSON. |
| **Real roads** | `scripts/osm_to_net.py` downloads an OpenStreetMap area (or reads a saved `.osm`) and converts it with SUMO `netconvert` into a lane network with junction connections. Works for any area; nine ready-made Coimbatore places cover city centres, arterial roads, an IT corridor, a highway stretch and quiet residential streets, each checked by its street names. |
| **Real roads with 3D physics** | `RealRoadScenarios` puts MetaDrive's car on any converted road network, among the traffic of the 2D simulator, with the same four obstacle mixes. |
| **Background traffic** | Reactive vehicles with an Indian traffic mix: car following (IDM), lane changes with safety checks, junction right-of-way, yielding to the ego, random hard braking, aggressive drivers, and respawning at map entries. Four traffic levels (light, moderate, heavy, peak) and vehicle mixes per kind of road. On large maps the traffic stays around the ego's route, so a whole district runs in real time. Each vehicle logs its true destination. |
| **Sensor model** | Position, heading, speed and acceleration noise, an 80 m range and missed detections; seeded, so runs repeat exactly. |
| **Random scenarios** | `random_scenario(map, seed)` builds a repeatable scenario: ego route, parked vehicles at the kerb, traffic and sensor noise. |
| **Scripted obstacles** | Parked cars and barriers, and vehicles with timed sudden braking, speed changes and lane changes. Each vehicle keeps its true destination for scoring later. |
| **Scenarios** | Parked car, sudden brake, cut-in, junction turns and an ego turn across oncoming traffic. |
| **Simulator interface** | Everything else uses only `get_state`, `get_map`, `apply_control` and `step`, so the 2D simulator and MetaDrive are interchangeable. |

## Simulator interface

| Call | Returns / does |
|---|---|
| `get_state()` | `WorldState`: time, ego `VehicleState`, list of `ObstacleState` (position, heading, speed, acceleration, size), goal |
| `get_map()` | `LaneMap`: lanes (centrelines, widths, neighbours, successors) and the possible destinations from each lane |
| `apply_control(steer, accel)` | front-wheel angle in rad (+ is left) and acceleration in m/s²; held until changed |
| `step()` | advances by `dt` (0.05 s) and returns a `StepResult` (collision, off road, goal reached, timed out) |

```python
from hpr.env import ego_route, make_scenario
from hpr.screening import ObstacleScreener

sim = make_scenario("straight_cut_in")      # or random_scenario("sample_area", seed=3)
lane_map = sim.get_map()
route = ego_route(sim)
screener = ObstacleScreener(ego_params=sim.model.params)
while not sim.done:
    state = sim.get_state()
    screened = screener.update(state, route)     # obstacle screening
    # screened.for_prediction: high-risk obstacles, each with .history
    # screened.for_reachability: static and low-risk obstacles
    steer, accel = my_planner(state, lane_map)   # prediction, reachability, planning
    sim.apply_control(steer, accel)
    for _ in range(sim.steps_per(0.2)):          # replan every 0.2 s
        sim.step()
```

`sim.ground_truth()` gives each scripted or background vehicle's true destination for evaluation; the planner does not see it. `MotionHistory.as_array()` gives the last 3 s as rows of `t, x, y, yaw, v, accel`.

## Driving in MetaDrive

```python
from hpr.env.metadrive_sim import MetaDriveConfig, MetaDriveSim
from hpr.planning import DrivingStack, drive

sim = MetaDriveSim(MetaDriveConfig(blocks=3))          # three random road blocks per seed
for mix in ("only_static", "mostly_static", "mostly_dynamic", "only_dynamic"):
    sim.load(seed=1, mix=mix)                          # the road and obstacles of this seed
    episode = drive(sim, DrivingStack.for_sim(sim))
    print(mix, episode.outcome, round(episode.time, 1), "s")
sim.close()
```

An episode ends at the end of the route, at the first collision, when the car leaves the road or touches a solid line, or when time runs out: after 100 s, or after the time the route takes at 4 m/s if that is longer. MetaDrive allows one simulator per process.

## Environment demo

Drives the ego through every scenario with a simple reference driver and writes a PNG and a GIF per scenario to `outputs\` (about a minute):

```powershell
python examples\environment_demo.py
python examples\environment_demo.py --scenario straight_cut_in --show   # live window
python examples\environment_demo.py --map-only                          # maps with destinations
python examples\environment_demo.py --traffic-side right                # right-hand traffic
python examples\environment_demo.py --no-gif                            # PNGs only, fast
```

Expected console output:

```
intersection_ego_turn    sim time  10.8 s | goal reached                 | min gap  6.06 m | ...
intersection_turns       sim time  15.4 s | goal reached                 | min gap  1.70 m | ...
straight_cut_in          sim time  21.4 s | goal reached                 | min gap  1.70 m | ...
straight_static          sim time  25.0 s | time limit reached           | min gap  2.50 m | ...
straight_sudden_brake    sim time  27.6 s | goal reached                 | min gap  4.62 m | ...
```

`straight_static` ends at the time limit on purpose: the reference driver cannot change lanes, so it stops behind the parked car (steering around it is the planner's job). A min gap of 1.70 m is a vehicle passing in the next lane. In the GIFs the ego is blue, other vehicles orange, static objects grey, and the ego turns red if it collides.

## Scenarios

| Name | Map | What happens |
|---|---|---|
| `straight_static` | 3 + 1 lane road | parked car in the ego lane, barrier in the next lane |
| `straight_sudden_brake` | 3 + 1 lane road | lead car brakes at 7 m/s² to a stop at 4 s, drives off at 9 s |
| `straight_cut_in` | 3 + 1 lane road | slower car cuts in from the next lane at 2.5 s |
| `intersection_turns` | 4-way junction | crossing, turning-across and turning-away traffic |
| `intersection_ego_turn` | 4-way junction | ego turns across oncoming traffic |

## Maps

- `four_way_intersection()`: arms N, E, S, W; each incoming lane has `straight`, `left` and `right` destinations, e.g. `S_in_0:right`.
- `straight_road()`: three lanes one way and one the other; each lane has `straight` plus `lane_change_left` / `lane_change_right` where a neighbour exists.
- `load_map(name_or_path)` in `hpr/env/map_loader.py` loads a built-in map by name, a saved `.json` map or a SUMO `.net.xml` network.
- `maps/sample_grid.net.xml` (3 x 3 grid of two-lane roads) and `maps/sample_area.net.xml` (a small hand-drawn area converted with `netconvert`) ship with the repository.

## Real roads from OpenStreetMap

```powershell
pip install eclipse-sumo
python scripts\osm_to_net.py --list                                # the ready-made places
python scripts\osm_to_net.py --preset avinashi_road_peelamedu      # download, convert and check one
python scripts\osm_to_net.py --all-presets                         # all of them (a few minutes)
python scripts\osm_to_net.py --bbox 11.018,76.995,11.032,77.015 --name my_area   # any other area
python scripts\osm_to_net.py --osm saved_area.osm --name my_area    # from a saved export
```

The network is written to `maps\<name>.net.xml` with left-hand traffic (add `--right-hand` for other countries) and loads with `load_map("maps/<name>.net.xml")`. Converted maps are not committed; each is 2 to 6 MB. For a preset the script also checks that the expected street names are in the network and warns if the box misses the place.

The same places can be read from [Overture Maps](https://overturemaps.org), which publishes OpenStreetMap's roads every month, together with building outlines for the 3D films:

```powershell
pip install -e ".[maps]"
python scripts\overture_to_net.py --preset avinashi_road_peelamedu
```

This version leaves out elevated roads longer than 300 m. The simulators are flat, and the elevated road above Avinashi Road would otherwise lie on top of the road below it. Wherever such a map is shown it needs the credit "© OpenStreetMap contributors, Overture Maps Foundation".

Ready-made places (`hpr/env/places.py`):

| Place | Roads | Traffic level | Mix |
|---|---|---|---|
| `avinashi_road_peelamedu` | busy arterial road with colleges and side streets | heavy | arterial |
| `avinashi_road_lakshmi_mills` | arterial road with a flyover and big junctions | heavy | arterial |
| `gandhipuram` | crowded city centre around the bus stands | peak | old city |
| `town_hall_ukkadam` | old city: narrow, crowded streets | peak | old city |
| `trichy_road` | arterial road with markets and signals | heavy | arterial |
| `saravanampatti` | IT corridor on Sathy Road | moderate | IT corridor |
| `airport_avinashi_road` | faster highway stretch with buses and trucks | moderate | highway |
| `race_course` | wide, calm roads around a park | light | city |
| `rs_puram` | residential streets with local shops | light | residential |

Traffic levels set the number of vehicles, their gaps and how many drive aggressively:

| Level | Vehicles per lane-km | At most | Faster than real time (container) |
|---|---|---|---|
| light | 10 | 30 | about 6x |
| moderate | 25 | 60 | about 4x |
| heavy | 45 | 80 | about 2.5x |
| peak | 60 | 100 | about 1.6x |

Any place can run at any level: `place_scenario("race_course", level="peak")`, or `--level` in the screening demo. The cap of 100 vehicles keeps peak traffic in real time on a mid-range laptop (Intel i5-12450H, 16 GB RAM; one run uses under 100 MB, and eight runs in parallel fit). A laptop on battery runs about half as fast as the figures above; plug it in and use the best-performance power mode for batch runs.

## Real roads with MetaDrive's car

```python
from hpr.env.metadrive_roads import RealRoadScenarios
from hpr.rl.env import DrivingEnv

env = DrivingEnv(RealRoadScenarios("maps/avinashi_road_peelamedu.net.xml"))
obs, info = env.reset(options={"seed": 100, "mix": "mostly_dynamic"})
```

The ego is MetaDrive's car with its Bullet physics; the lanes, the traffic and the sensor are those of the 2D simulator. A seed draws a place on a road with at least two lanes in the ego's direction, and the route follows that road for 350 m. The four mixes have the names they have on MetaDrive's own roads:

| Mix | Standing in the lanes | Moving vehicles near the route |
|---|---|---|
| `only_static` | one car or barrier per 40 m | none |
| `mostly_static` | one per 50 m | 8 |
| `mostly_dynamic` | one per 130 m | 24 |
| `only_dynamic` | none | 30 |

`--busy 2` doubles the moving vehicles of the last two mixes, at a slower pace. Vehicles come and go only outside the view of a camera behind the car: one that has stood still for 10 s is taken off the road when the camera cannot see it, and otherwise stays. Only where a road ends at the edge of the map does a vehicle leave in view.

So that traffic flows without this, the drivers on these roads follow a few more rules (`TrafficConfig.turn_taking`): at a junction whoever has waited longest goes next, nobody enters without room to leave, a driver who has waited its turn takes a safe gap, and a queue lets in a driver whose lane is blocked. `TrafficConfig.smoothing` rounds the corners of the converted lanes, so that vehicles do not turn in jerks. Both are off everywhere else, so the module measurements are not affected.

Converted networks do not say which lanes lie side by side inside a junction, so this is worked out from the lanes before and after it (`join_junction_lanes`); otherwise a two-lane road would seem to shrink to one lane at every side street.

## Random traffic scenarios

```python
from hpr.env.generator import ScenarioConfig, random_scenario, sample_map
from hpr.env.sensors import REALISTIC

sim = random_scenario(sample_map("sample_area"), seed=7, config=ScenarioConfig(sensor=REALISTIC))

from hpr.env.places import place_scenario
sim = random_scenario("maps/gandhipuram.net.xml", seed=7, config=place_scenario("gandhipuram", sensor=REALISTIC))
```

The same seed always gives the same ego route, parked vehicles, traffic and sensor noise. The ego starts on one of the bigger roads of the map and mostly stays on them; traffic is spawned within 250 m of its route, replaced when it drives away, and new vehicles appear at least 90 m from the ego, out of sight around a corner rather than next to it.

## Design decisions

- **One small simulator interface:** the planning modules never touch simulator internals, which keeps modules testable on their own and allowed MetaDrive to be added as a single class.
- **Drivable test routes:** 28 of the 60 sample_area evaluation routes contained U-turns only 3.2 m across, where the car needs 7.7 m (twice its 3.9 m turning radius), so no planner could follow them. Routes now leave out U-turns narrower than the car's turning circle, and the planner widens corners only where they are tighter than the car can steer.
- **Background traffic sees the ego as a driver would:** traffic measured its gap to the ego from the ego's centre, so an ego standing at an angle mid-turn could be hit on its corner; it checked its mirror for other traffic but not for the ego before changing lanes; and a turning bus or truck took no account of how far its ends swing out in a bend (about length² x curvature / 8), so one swept into an ego standing in a queue just past a junction. All three are fixed, with tests.

## Limitations

- Background vehicles occasionally overlap each other for a moment in dense traffic (long vehicles at junctions). It does not involve the ego and is rare.
- `maps/sample_area` is a hand-drawn test area, not a real place; real areas must be converted with `scripts/osm_to_net.py`, which needs internet access to the Overpass API.
- Road layouts come from OpenStreetMap, but the traffic on them is simulated: vehicle counts follow the chosen level, not measured counts for that road and hour, and traffic signals are treated as priority junctions.
- `RealRoadScenarios` is flat and has no traffic signals or pedestrians, and its routes go straight on along the main road. Its traffic is cars and lorries; only the test drives at the six places in Coimbatore (`scripts/drive_places.py`) add the two-wheelers, auto-rickshaws and buses of the place. Lane counts are `netconvert`'s defaults for the type of road where the map has none.
- The place boxes are approximate. The street-name check catches a box that misses its place, not one that is slightly off.
