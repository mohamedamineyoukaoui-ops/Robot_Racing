# Simulator and tracks

## v5: simulator

### 1.1 The goal

A model that drives the Donkey Car simulator **from the camera only**, as fast as possible. The judging rules the project
was built for:
1. **Qualification:** 3 laps with **no more than 2 wheels out** of the track (over the painted line).
2. Then a race between students.

![the wheels-out rule](img/v5_r_wheels.png)

How the project gets there: an algorithmic **expert**, which knows everything about the car and the track, drives and
records data; the network learns to copy it from the pictures.

![the idea](img/v5_readme_01.png)

### 1.2 What the simulator is

The Donkey Car simulator, Windows build **v25.10.06** from the `tawnkramer/gym-donkeycar` releases: a Unity program that
serves one TCP port (9091 by default). Every program that connects becomes **its own car** in the same world.

This repo talks to it directly (expert/simlink.py, JSON over TCP). The `gym-donkeycar` Python
package is not needed.

| Direction | What |
|---|---|
| simulator → client | telemetry ~20 times per second: the camera picture (PNG, base64), speed, position (`pos_x`, `pos_z` as the ground plane), yaw, `cte`, `hit` (what the car touched), lap events |
| client → simulator | `steering` (−1..1), `throttle`, `brake`; scene load / exit; car, camera and racer settings; `set_position` (teleport) |

The network outputs two numbers, **steering** and **one pedal** (throttle when positive, brake when negative). The
driving code turns the pedal into the simulator's throttle and brake.

![what the model outputs](img/v5_readme_02.png)

### 1.3 Facts measured in the simulator ([checks/](../code/checks))

| What | Value | Measured by |
|---|---|---|
| Braking | brake alone ≈ reverse throttle alone ≈ 3 m/s²; **both together ≈ 5.7 m/s²**, and the car never drives backwards | [checks/brake_check.py](../code/checks/brake_check.py) |
| Car | 0.28 m long, 0.22 m wide, wheelbase 0.18 m | [checks/car_width_check.py](../code/checks/car_width_check.py) |
| Track | painted lines at ±0.50 m from the centre (warehouse ±0.80); a third wheel goes out at ~0.59 m | same |
| Other cars | visible in the camera, and they collide | [checks/other_cars_check.py](../code/checks/other_cars_check.py) |
| Frames | 20 per second (one every 50 ms) | |
| Car movement between frames | up to 0.27 m at top speed (5.3 m/s); 2.5–5 cm at the start | |
| Best lap, roboracingleague_1 | optimum 13.76 s, the expert drives 13.75 s | |

So the driver sends **brake and reverse throttle together** to brake (`BRAKE_K` in the car model: 4.22 m/s² per unit of
pedal, fitted later on all tracks, 03_car_model.md).

![brake vs reverse throttle vs both](img/v5_check_brake.png)
![measuring the car's width from above](img/v5_check_car_width.png)
![other cars in the camera](img/v5_check_other_cars.png)

### 1.4 Quirks found by experiment (all handled in the code)

| Quirk | Consequence | Handled in |
|---|---|---|
| Telemetry numbers use **decimal commas** (`"speed":0,104`) | `json.loads` fails | `simlink.py`: digit,digit → digit.digit before parsing (on the text only, the picture is skipped: 5 ms saved per frame) |
| A message that **ends with a newline** is ignored (the simulator answers `{}`) | commands silently lost | messages sent without newline |
| Telemetry positions are **world units / 8**; node positions come in world units; `cte` is in world units | the track and the car disagree by 8× | `fetch_nodes.POS_SCALE = 8` |
| **20 pictures per second, fixed**: the FPS setting is the screen's, and synchronous `step_mode` (time steps 0.05 / 0.025 / 0.0167 / 0.01) changes nothing | the driver has 50 ms per decision, and the simulator does not wait for it | the network runs in 15–18 ms (12_testing.md) |
| **Every connection is a car**, visible and colliding | two recorders launched together once put a second car into a whole recording | recorders take a lock file per port (`recording/record_384.py`); check no other client is alive before starting one |
| The default instance listens on 9091 **and** 9092 | a second simulator must use 9093+; check its `-logFile` says "Server Listening on: 0.0.0.0:PORT" | `--port` everywhere |
| Loading a scene while one is open is **ignored** | the car stays on the old track | `exit_scene`, wait ~3 s, load, check where the car spawned |
| The car keeps its velocity through `set_position` | teleports at speed are possible (used for "too fast" sessions); a standing start must stop the car first, teleport, settle 0.4 s | `recording/record_v5.py`, `recorder/record.py` |
| A car teleported very far away stops being drawn in other cars' cameras after later teleports | park a second car close (2.5 m behind), not far | the car cut-out capture (09_augmentation.md) |
| Changing `car_config` respawns the car at its own start spot | | |
| Trees shimmer between frames (mini_monaco, generated_track) | pixel differences above the horizon aren't motion | the car cut-out capture |
| Heavy CPU or GPU work on the same PC stalls the simulator | blind seconds, crashes in "clean" laps; even a small analysis script froze all simulators for 4.5 s | nothing heavy runs while recording; latency checked per session |
| 3 simulators + 3 recorders that each run a model degrade over time (latency > 60 ms within ~8 sessions) | 2 in parallel stay clean, 1 is perfect | at most 2 simulators while recording |
| Two lanes of roboracingleague_1 pass ~1.1 m apart | the nearest centre-line point can be on the wrong lane | progress along the lap is tracked locally (02_tracks.md) |
| On Windows, `os.kill(pid, 0)` **terminates** the process | | liveness tested with OpenProcess / GetExitCodeProcess |

### 1.5 Camera

Set by every recorder and by the driving test: field of view **150°**, 1.0 up and 2.0 forward (simulator units),
tilted **30°** down, **384 × 384** PNG.
- v1 used 255 × 255 (`recorder/settings.py`); v3 raised it to 384 (`recording/record_384.py`), so far thin lines get
  more pixels.
- The setup was chosen by photographing the hardest spots (hairpin entry, S-bend, the straight before a hairpin) with
  each candidate setup ([checks/camera_check.py](../code/checks/camera_check.py)).
- The fitted camera model puts it 0.20 m up and 0.24 m forward in metres (07_line_masks.md).
- The network crops the top 90 rows (sky and ceiling), keeping **294 × 384** (10_model.md).

![camera setups compared at the hard spots](img/v5_check_camera.png)
![what is recorded and what the network sees, per track](img/v5_pipeline_tracks.png)

### 1.6 The tracks

Every scene was surveyed (expert/survey_scenes.py): centre-line nodes, one front
picture and three top-down pictures.

![every scene from above](img/v5_tops.png)

Training uses 5 tracks. A track is used only if it has **no obstacles on the road**; the simulator's optional obstacles
(trees, random cones, the pace car) are switched off.

| Track | Centre-line lap | Road half-width | Best expert lap | Character |
|---|---|---|---|---|
| roboracingleague_1 | 48.5 m | 0.50 m | 13.75 s | indoor hall, hairpins and an S-bend, two lanes pass close; the only track at full lock (11 % of its frames); slowest (2.9 m/s mean) and hardest |
| generated_track | 28.4 m | 0.50 m | 6.75 s | short, outdoor, yellow centre line, tree shade on the lines |
| warren | 51.0 m | 0.50 m | 10.5 s | fast sweepers (4.2 m/s mean), almost no braking, yellow centre line |
| warehouse | 46.5 m | 0.80 m | 9.75 s | cream lines on a beige floor, yellow dashes, wide; its track model is slightly distorted (lines cross in the middle) |
| mini_monaco | 68.7 m | 0.50 m | 16.6 s | hairpins with cones just outside the exits (line margin 0.20 m), yellow centre line |

![the tracks per frame: steering, speed, position](img/v5_lab_tracks.png)

Not used for training:

| Track | Why |
|---|---|
| circuit_launch | cones and a barrier on the road; removed for good (the car got stuck on the barrier) |
| mountain_track, sparkfun_avc, waveshare | kept for tests on never-seen tracks |
| generated_road | a random road, redrawn at every load; see 1.7 |

circuit_launch: white lines on grey asphalt like the training tracks, but cones and a barrier on the road:

![circuit_launch](img/v5_builder_circuit_launch.png)

### 1.7 A closed generated_road (test track)

In this build, `generated_road` is a random walk redrawn at every scene load, and the `regen_road` message has no effect.
To get a fixed, closed test track (finish line = start line), the simulator's game code was patched:
[tools/sim_loop_patch/loop_patch.py](../code/tools/sim_loop_patch/loop_patch.py) edits `Assembly-CSharp.dll` with
Mono.Cecil (the code was read with the ILSpy decompiler first) so that:
- `PathManager.MakeRandomPath` builds the road from a points file when that file exists (`generated_road_loop.txt`),
  and behaves as before when it doesn't;
- `MakePointPath` reads its points from that file on disk instead of the game's built-in resources; its own node
  loop already joins the last node to the first;
- a start / finish line (black and red squares, copied from the other tracks' style) is added.

The road itself:
- made by [tools/sim_loop_patch/make_loop_road.py](../code/tools/sim_loop_patch/make_loop_road.py): a smooth polar curve
  r(θ) > 0, so it never crosses itself;
- 250 m long, nodes every 0.25 m;
- curvature kept under the car's planning limit;
- clearance between road parts that aren't neighbours along it.

Its centre line, geometry entry and expert cache are written by `expert/loops.py`. To check a new road, look at it from
above: camera `offset_y` ~350, `rot_x` 90. Setup and undo: [tools/sim_loop_patch/README.md](../code/tools/sim_loop_patch/README.md).

It is used only to test the models on a track they never saw (12_testing.md).

## v5: tracks
The expert and every geometric target need the track as numbers: a centre line, where the painted lines are, and the
car's position along the lap. All of it is measured once per track and stored in simdata/.

### 2.1 Steps

| Step | Tool | Output |
|---|---|---|
| 1. The simulator's own path nodes (its waypoints), divided by 8 to match the telemetry | expert/fetch_nodes.py | `simdata/nodes_<track>.npz` |
| 2. A survey of every scene: centre line, loop length and closure, a front picture and three top-down pictures | expert/survey_scenes.py | survey pictures (01_simulator.md) |
| 3. The pixel scale of the top-down camera, calibrated on roboracingleague_1's lines (known to be ±0.50 m): 123 px = 1 m | expert/probe_width.py | |
| 4. The painted lines: the car is teleported every ~0.5 m along the nodes, pointing along the track; a top-down picture finds the line pixels across the car (offsets and colours) | expert/measure_edges.py | `simdata/edges_<track>.npy` |
| 5. Per-track settings, written from those measurements | — | `simdata/geometry.json` |

One measuring picture (warren): the car from above, the two white lines and the yellow centre dashes.

![a measuring picture, warren](img/v5_edges_warren_0001.png)

Front views of the 5 training tracks:

| | |
|---|---|
| ![roboracingleague_1](img/v5_roboracingleague_1_front.png) | ![generated_track](img/v5_generated_track_front.png) |
| ![warren](img/v5_warren_front.png) | ![warehouse](img/v5_warehouse_front.png) |
| ![mini_monaco](img/v5_mini_monaco_front.png) | |

![Waypoint maps of the five training tracks, each with a 5 m scale bar](img/v5_training_track_nodes.png)

These maps plot the simulator waypoints saved in `simdata/nodes_<track>.npz`, before the lane-to-centre offset in section 2.2.

### 2.2 geometry.json

One entry per track:

| Key | Meaning | Example |
|---|---|---|
| `offset` | the nodes follow one lane: shift them this much (m, + = left) to the road centre | warren 0.26 ("two lanes, nodes in the right lane: white +0.75 / −0.24") |
| `half_width` | distance from the centre to the painted line | 0.50; warehouse 0.80 |
| `margin` | how far inside the line the racing line must stay | default 0.12; mini_monaco 0.20 (cones at the hairpin exits) |
| `kappa_max` | a per-track planning curvature limit, below the car's lock | mini_monaco 0.92 1/m |
| `expert` | per-track expert settings, applied over the car model | warehouse and mini_monaco `brake_lat` 1.1 (finish braking before turning in); mini_monaco `mu_g` 6.3 |
| `ds` | grid spacing for long tracks | the 250 m generated loop: 0.30 m (else hours of solving) |
| `note` | what was measured | |

### 2.3 The track model

`sim_drive.load_track()` turns the nodes into a `driver.Track`:
- the nodes are moved by `offset` to the road centre;
- a closed, smoothed cubic spline, resampled every ~0.12–0.15 m (400 points on the 48 m track);
- per point: centre position, direction, left normal, **curvature** κ, distance along the lap `s`;
- a constant half-width.

Everything else is expressed in **Frenet coordinates** relative to this centre line:
- `s`: metres along the lap;
- `n`: sideways offset (+ = left);
- `xi`: heading relative to the track direction.

**warehouse's track model is slightly distorted:** its measured lines cross each other in the middle of one stretch,
and the line band of the camera model is misplaced in ~12 % of its frames. The line detector and the mask rely on the
picture there, not the geometry (07_line_masks.md).

### 2.4 Progress along the lap

A plain nearest-point lookup fails where two parts of the road run close together (roboracingleague_1's lanes,
1.1 m apart): a car running wide snaps to the other lane. So every driver (expert, recorder, driving test) tracks `s`
**locally**, searching near the previous `s`. Lap times are counted from that progress.

### 2.5 Curvature and corners

The track's curvature is a fact about the road, the same for every expert and speed. That's why the network's road
targets are built from it (06_labels_targets.md): curvature 0.5, 1, 2 and 4 m ahead, and the
distance to the next corner.

Why not "metres to the next turn" with a fixed radius (v3's target)? A radius that fits roboracingleague_1 means
something else on every other track. warren's long bend never counts as a turn, and one warehouse corner flickers on
and off around the threshold:

| Track | Turns found (radius < 2 m) | Share of the lap "in a turn" | Tightest radius |
|---|---|---|---|
| roboracingleague_1 | 9 | 56 % | 0.70 m |
| generated_track | 4 | 33 % | 1.15 m |
| warren | 4 | 9 % | 1.38 m |
| warehouse | 5 (one corner split into flickering pieces) | 12 % | 1.19 m |
| mini_monaco | 8 | 16 % | 0.78 m |

![curvature and turns per track](img/v5_v4_targets_turns.png)

### 2.6 Where the car is on the road, and "over the line"

`n` in metres doesn't mean the same on every track: 0.4 m left of centre is mid-road on warehouse (0.8 m half-width)
but almost on the line elsewhere. So the network's position targets are:
- **wheel margins**: the distance from the outermost wheel on each side to the painted line (+ = inside, − = a wheel
  over by that much), the same danger on every track;
- **position as a % of the half-width**: ±100 % = on the line.

![position in metres vs share of the road](img/v5_v4_targets_position.png)

The four wheel centres are computed from `n`, `xi` and the wheel offsets (±0.09 m along, ±0.11 m across the car;
`WHEEL_DX`, `WHEEL_DY` in `v5/settings.py`). Checked on 93,119 recorded frames: the margins agree with the recorder's
wheels-out count except on 3 frames, where a wheel is within 0.011 mm of the line (rounding).

- A wheel is **out** when its centre is past the painted line.
- **3 or more wheels out** = the car has left the road. This rule cleans the data, scores the driving tests and drives
  the safety loss.
- The racing line itself often runs **1–2 wheels over the paint** on straights that hug an edge, so 1–2 wheels out is
  normal racing, not an error (04_expert.md, the experts' map).
