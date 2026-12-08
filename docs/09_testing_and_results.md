# Testing and results

## v5: testing
Offline numbers (validation loss, steer error) rank models badly: v5 and v5.1 were close frame by frame, but very
different on the road. So every model is judged by **driving it live**.

### The test ([v5/drive.py](../code/v5/drive.py))

```bash
py -3.13 v5/drive.py --ckpt v5/checkpoints/v51.pt --scene warren --pct 3 --runs 1 --laps 3
```

- **Standing start** on the start line, 3 laps, camera only: the network's command is sent as it is. The car's position
  is read from the telemetry **only to score**.
- **Scores:**
  - laps completed;
  - lap times, compared on the best lap after the first (lap 1 includes the standing start);
  - **seconds with 3+ wheels over the painted line** and how many times;
  - metres driven;
  - metres before the first excursion;
  - reaction time.
- **The run ends:**
  - finished: 3 laps;
  - **stuck**: under 0.1 m/s for 2 s after the start;
  - **off the road**: more than 0.7 m beyond the paint for 1 s;
  - **time out**: 25 s per 50 m of track per lap, + 15 s.
- **"Clean"** = 0 s with 3+ wheels over the line.
- The checkpoint says which variant it is (split or not); `--pct` is the speed setting.
- Output: one JSON line per run and a `SUMMARY` line. [v5/drive_results.py](../code/v5/drive_results.py) collects every log
  into results/drive_results.csv.

#### With a start signal ([v5/drive_go.py](../code/v5/drive_go.py))

The same test for races where the cars are spawned and wait for the start (the Donkey Car Virtual Race League calls
"3, 2, 1, GO!" over video chat). `drive.py` is unchanged; `drive_go.py` adds one step: after the reset the car is held
on the brake, **the model is not running**, until GO. At GO the picture history is emptied, so the model's first input
is 8 identical pictures of a car standing still, the standing start it was trained on. Lap 1 and the clock start at GO.

```bash
py -3.13 v5/drive_go.py --ckpt v5/checkpoints/v51.pt --scene warren --pct 3 --runs 1   # GO = Enter (q + Enter stops)
py -3.13 v5/drive_go.py --ckpt v5/checkpoints/v51.pt --scene warren --pct 3 --go-after 3   # automatic 3-2-1 countdown
```

Two extra scores per run: `go_to_first_command_ms` (GO to the first command sent) and `go_to_moving_s` (to 0.3 m/s,
simulator time). First check (2026-11-25, v5.1, warren, 3 %, countdown): first command 118 ms after GO, rolling after
0.25 s, lap 1 in 12.2 s with 0 s over the line, like the standing starts of `drive.py` (12.10 to 12.15 s).

### How the test came to be

- **v1–v3:** "metres driven before 3 wheels are over the line", 2 runs. Misleading: one model drove 71 m in one run,
  then 0 laps in 5. The cars are almost deterministic, so 2 runs can still be lucky.
- **v3's final choice:** 5 runs × 3 laps per candidate: laps, excursions, where.
- **v4:** all 5 tracks, several runs each, a clean-lap score first and then lap time vs the expert.
  Its proposal also varied the starting spot along the lap (slightly off the line and angle), so every corner is tested
  from a different state:

  ![varied starts](img/v5_builder_drive_starts.png)
- **v5:** laps completed of 3, best lap, seconds over the line: few, plain measures. The car's position comes from the
  expert's own progress tracking, which never confuses two close parts of the road.

**Why driving decides, not validation:** in v3, validation kept improving to epoch 40 while driving peaked at epochs
10–15; in v5, v5 and v5.1 had close validation numbers and very different driving.

### The fast loop (why it matters)

The simulator sends 20 pictures per second and doesn't wait. The expert itself still laps with +20 ms of reaction
delay, but fails with +40 ms. So the time from picture to command matters.

| Step | Before (ms) | Now |
|---|---|---|
| parse the message (the decimal-comma fix ran over the whole picture) | 4.9 | skips the picture |
| decode the PNG, crop | 5.1 | same |
| build the 8-frame input on the GPU | 2.2 | same |
| **the network** | **14.7** (Python launching ~240 GPU steps one by one) | **1.6** (one CUDA graph, identical output) |
| **total** | ~27 | **15–18** |

The expert with extra delay (3 laps, `expert/view_expert.py --driver seq --delay`):

| Track | No delay | +20 ms | +40 ms |
|---|---|---|---|
| roboracingleague_1 | 3 laps, 13.75 s | 3 laps, 13.8 s | no lap (stuck) |
| warehouse | 3 laps, 10.0 s | 3 laps, 10.15–10.25 s | 1 lap, then off the road |

**Picture rate:** fixed at 20 per second in this build. Its "FPS limit" setting is the screen's, and the synchronous
`step_mode` message (time step 0.05 / 0.025 / 0.0167 / 0.01) changes nothing. The simulator doesn't wait for commands.

**Before v5, with the fast loop:** v4.6 at pace 0.8 finished 37 of 45 laps, but at pace 1.0 only 9: it didn't brake. At
the frames where the expert would brake hard, it braked in 0–10 % of them, its pedal averaging +0.65. In the second
before going over the line it was 0.45–0.75 m/s faster than the expert. Black = the expert (its lap 2), colours = 3 runs of v4.6 at pace 0.8, at the same spot along the lap (x = goes over the line):

![v4.6 at pace 0.8 vs the expert](img/v5_e045p08_vs_expert.png)

The same at pace 1.0 (it doesn't brake, and goes over the line where the expert brakes):

![v4.6 at pace 1.0 vs the expert](img/v5_e045_vs_expert.png)

### The sweep: every % on every track ([v5/pct_sweep.py](../code/v5/pct_sweep.py))

```bash
py -3.13 v5/pct_sweep.py --only v5.6 [--pcts 3,0,1,2,4,5,6] [--tracks warren,warehouse]
py -3.13 v5/pct_sweep.py --md          # rewrite the tables from the logs
py -3.13 v5/compare_table.py           # the summary table into docs/results/tests.md
```

1 run of 3 laps per (model, %, track): 35 runs per model. Combinations already driven with the same checkpoint are
reused. Full per-track cells: results/pct_sweep.md.

The five tested checkpoints are included in `v5/checkpoints/`:
- `v51.pt` = v5.1's `best_val_e033.pt`;
- `v52.pt` = v5.2's `best_val_e035.pt`;
- `v5.pt` = v5's `best_val_e035.pt`;
- `v53.pt` = v5.3's `best_val_e032.pt`;
- `v56.pt` = v5.6's last.

#### Summary: tracks finished / clean (of 5), mean gap of the best lap to the expert

| Model | 0 % | 1 % | 2 % | 3 % | 4 % | 5 % | 6 % |
|---|---|---|---|---|---|---|---|
| **v5.6** (v5.1 + DAgger) | **4 / 4**, +1.2 % | **4 / 4**, +2.2 % | **5 / 5**, +3.5 % | **5 / 5**, +4.5 % | **5 / 5**, +6.1 % | **5 / 5**, +8.6 % | **5 / 5**, +11.6 % |
| v5.1 (split) | 2 / 2, +0.5 % | 3 / 3, +0.6 % | 5 / 4, +2.2 % | 5 / 5, +2.6 % | 5 / 4, +3.9 % | 5 / 5, +5.2 % | 5 / 5, +6.6 % |
| v5.2 (no split, safety A) | 4 / 2, +2.4 % | 3 / 3, +2.8 % | 5 / 4, +2.2 % | 5 / 4, +3.1 % | 5 / 4, +4.1 % | 5 / 5, +5.3 % | 5 / 4, +7.4 % |
| v5.3 (split, safety A) | 3 / 2, +2.5 % | 2 / 2, +0.9 % | 2 / 2, +2.2 % | 5 / 4, +3.0 % | 5 / 4, +3.9 % | 5 / 5, +5.5 % | 5 / 5, +8.0 % |
| v5 (no split, safety B) | 1 / 1 | 2 / 1 | 3 / 2 | 2 / 2 | 3 / 2 | 2 / 2 | 2 / 2 |

Expert laps: roboracingleague_1 13.75 s, generated_track 6.75 s, warren 10.5 s, warehouse 9.75 s, mini_monaco 16.6 s.
The best model before v5 (v4.6, no % input, at a fixed 0.8 pace) finished 37 of 45 laps, 10–22 % off the expert.

#### Per track at 3 % (laps, best lap s, seconds over the line)

| Track | Expert | v5.6 | v5.1 | v5.2 | v5.3 | v5 |
|---|---|---|---|---|---|---|
| roboracingleague_1 | 13.75 | 3, 14.20, 0 | 3, 14.00, 0 | 3, 13.95, 0 | 3, 14.00, 1.55 | 1, stuck |
| generated_track | 6.75 | 3, 7.10, 0 | 3, 7.00, 0 | 3, 7.05, 0.8 | 3, 7.10, 0 | 1, off |
| warren | 10.5 | 3, 10.90, 0 | 3, 10.75, 0 | 3, 11.05, 0 | 3, 10.80, 0 | 0, off |
| warehouse | 9.75 | 3, 10.20, 0 | 3, 10.05, 0 | 3, 10.10, 0 | 3, 10.00, 0 | 3, 10.05, 0 |
| mini_monaco | 16.6 | 3, 17.55, 0 | 3, 16.95, 0 | 3, 16.75, 0 | 3, 17.05, 0 | 3, 17.10, 0 |

#### Per track at 0 % (the expert's own pace)

| Track | Expert | v5.6 | v5.1 | v5.2 | v5.3 | v5 |
|---|---|---|---|---|---|---|
| roboracingleague_1 | 13.75 | 3, 13.85, 0 | 1, stuck | 3, 13.70, 0 | 1, stuck | 1, stuck |
| generated_track | 6.75 | 3, 6.95, 0 | 1, off | 3, 7.05, 1.9 | 3, 7.20, 2.25 | 1, off |
| warren | 10.5 | 3, 10.60, 0 | 3, 10.60, 0 | 3, 10.95, 0.9 | 3, 10.60, 0 | 2, off |
| warehouse | 9.75 | 1, stuck | 1, stuck | 0, stuck | 1, stuck | 0, off |
| mini_monaco | 16.6 | 3, 16.60, 0 | 3, 16.60, 0 | 3, 16.80, 0 | 3, 16.60, 0 | 3, 16.70, 0 |

#### What the results say

- **The split is the change that matters.** The two non-split models (v5, v5.2) fail more at 3 %, and v5 fails on
  3 tracks at most settings.
- **Safety A did not help live.** v5.3 (split + A) is worse than v5.1 at 0–2 %; its weak track is roboracingleague_1.
- **DAgger (v5.6) made it reliable:** 33 of 35 runs finished, all clean, and 0–1 % went from 2–3 tracks to 4.
  The cost is speed: 1–5 % slower than v5.1 at the same %, more at high %.
- **Unsolved:**
  - warehouse at 0–1 % fails for every model (stuck or off after the first lap);
  - **the dial is not calibrated**: at a 6 % setting v5.6 is 11.6 % off the expert.

### Tracks never seen in training (v5.1, 2026-11-24)

| Track | Result |
|---|---|
| generated_road (the closed loop, 01_simulator.md) | 3/3 at 0 % (+2.2 % vs its expert) and at 3 % (+6.3 %), 0 s over the line |
| mountain_track | 3/3 at 3 %, but 11–14 s over the line |
| sparkfun_avc | stuck, 0 laps |
| circuit_launch (obstacles on the road) | stuck at 3 % and 6 % |

Every run with its date and checkpoint: results/tests.md, results/drive_results.csv.

## v5: tests

### Driving test

**Applied:** `v5/drive.py`: standing start on the start line, 3 laps, the camera only (the car's position is read
from the telemetry only to score), the network as one CUDA graph.
- **Scores:** laps completed of 3, best lap after the first (lap 1 includes the standing start), seconds with 3+ wheels
  over the painted line and how many times, metres driven, reaction time.
- **Ends:** finished; stuck (under 0.1 m/s for 2 s); off the road (0.7 m beyond the paint for 1 s); time out (25 s per
  50 m of track per lap, + 15 s).
- **Why these few plain measures:** "metres before the first excursion" (v1–v3) was misleading, and 2 runs were too few.
  Explained: ../12_testing.md.

### Tracks and paces tested

**Applied:** first live checks at 0, 3 and 6 % (2026-11-24); then, (2026-11-25), **every %
from 0 to 6 on all 5 tracks**, 1 run of 3 laps each (`v5/pct_sweep.py`: 35 runs per model, every fully trained model);
plus never-seen tracks: the closed generated_road, mountain_track, sparkfun_avc, circuit_launch. Results:
pct_sweep.md, ../12_testing.md.

### Driving loop speed

**Applied:** the network captured as **one CUDA graph** (1.6 ms instead of 14.7 ms) and the decimal-comma fix
skipping the picture: **15–18 ms** from picture to command.
- **Why it matters:** the simulator sends 20 pictures per second and doesn't wait; the expert itself still laps with +20 ms
  of delay but fails with +40 ms. Explained: ../12_testing.md.

### Choosing the checkpoint

**Applied:** the best-validation checkpoint of the full run: v5.1 epoch 33, v5 epoch 35, v5.2 epoch 35, v5.3 epoch
32; v5.6 its last (2 short epochs).
- **Why not a driving screen of every checkpoint (as in v3 / v4):** these validations kept improving to the end, and the
  sweep of 35 runs per model is the real comparison. Validation alone doesn't rank driving models (v3), so the sweep
  decides between models. Explained: ../12_testing.md.

### Offline checks

**Applied:** every epoch, on the validation sessions: the drive loss, the mean errors of steering, pedal and braking,
the **held-out-% steering error** (an expert whose labels were never trained on: does the dial interpolate?) and the
**safety-A off-road check** (share of frames whose commands would put a 3rd wheel over the line within 0.5 s), in
`log.csv` and `curves.png`.
- Result: v5.1 steer 0.033, held-out 0.032 (the dial interpolates). Explained: ../11_training.md (11.9).

**Decision (2026-11-23):** the trainings run to the end; the live test protocol is discussed before the first live test
(proposal on the table: fast loop, 5 tracks, 3 runs x 3 laps at 0 / 3 / 6%, standing starts, laps done / lap time /
seconds with 3+ wheels out, copy test, off-road check). Tests run on the PC after downloading the checkpoints.

### First live results (2026-11-24): v5.1, best_val_e033

| Track | 0% | 3% | 6% |
|---|---|---|---|
| roboracingleague_1 | 1/3 laps, 6.2 s over | 3/3, 14.0 s, 0 s over | |
| generated_track | 1/3, off | 3/3, 7.05 s, 1.2 s over | 3/3, 7.25-7.35 s, 0 s over (twice) |
| warren | 3/3, 10.6 s, 0 s over | 3/3, 10.75 s, 0 s over | |
| warehouse | 1/3, stuck | 3/3, 10.05 s, 0 s over | |
| mini_monaco | 3/3, 16.6 s, 0 s over | 3/3, 17.1 s, 0 s over | |

First model to finish all 5 tracks. The % dial works: ~2-4% slower than the expert at 3%. Test: v5/drive.py.

### v5 vs v5.1 live (2026-11-24)

v5 (no split, cures, safety B), best_val_e035: 3%: roboracingleague_1 1/3 stuck, generated_track 1/3 off, warren 0/3 off, warehouse 3/3 0 s over, mini_monaco 3/3 0 s over; 0%: roboracingleague_1 1/3, generated_track 1/3; closed loop 0%: 0/3 off. **v5.1 (split) is better by far** (user, 2026-11-24): the steering from the current picture only wins live, although the frame-by-frame numbers were close.

### v5.6 = v5.1 + DAgger (2026-11-25)

Fine-tune of v5.1 (2 short epochs on the PC) with DAgger sessions recorded at 2/3/4%, per % half on the worst tracks
(roboracingleague_1, generated_track, warehouse). Full 0-6% sweep: v5/pct_sweep.md. Cells: tracks finished / clean
(0 s over) of 5, mean best-lap gap to the expert over the finished tracks.

| model | 0% | 1% | 2% | 3% | 4% | 5% | 6% |
|---|---|---|---|---|---|---|---|
| **v5.6** | 4 / 4, +1.2% | 4 / 4, +2.2% | **5 / 5**, +3.5% | **5 / 5**, +4.5% | **5 / 5**, +6.1% | **5 / 5**, +8.6% | **5 / 5**, +11.6% |
| v5.1 | 2 / 2, +0.5% | 3 / 3, +0.6% | 5 / 4, +2.2% | 5 / 5, +2.6% | 5 / 4, +3.9% | 5 / 5, +5.2% | 5 / 5, +6.6% |
| v5.2 | 4 / 2, +2.4% | 3 / 3, +2.8% | 5 / 4, +2.2% | 5 / 4, +3.1% | 5 / 4, +4.1% | 5 / 5, +5.3% | 5 / 4, +7.4% |
| v5 | 1 / 1 | 2 / 1 | 3 / 2 | 2 / 2 | 3 / 2 | 2 / 2 | 2 / 2 |
| v4.6 (pace 0.8, no % input, one row) | 3 / 2, +17.7% (warehouse, mini_monaco not finished) | | | | | | |

v5.6: 33 of 35 runs finished, all 33 with 0 s over the line; the 2 failures are warehouse at 0% (stuck) and 1% (off).
Cost: it is slower at the same %, and the gap grows with % (+1% at 0%, +5% at 6% vs v5.1): the DAgger corrections made
it more careful. Expert laps: roboracingleague_1 13.75, generated_track 6.75, warren 10.5, warehouse 9.75, mini_monaco 16.6 s.

### All models at every % (auto, v5/compare_table.py)

Cells: tracks finished / clean (0 s over) of 5, mean best-lap gap to the expert over the finished tracks (best lap after the first). Full per-track cells: v5/pct_sweep.md.

| model | 0% | 1% | 2% | 3% | 4% | 5% | 6% |
|---|---|---|---|---|---|---|---|
| v5.1 | 2 / 2, +0.5% | 3 / 3, +0.6% | 5 / 4, +2.2% | 5 / 5, +2.6% | 5 / 4, +3.9% | 5 / 5, +5.2% | 5 / 5, +6.6% |
| v5.2 | 4 / 2, +2.4% | 3 / 3, +2.8% | 5 / 4, +2.2% | 5 / 4, +3.1% | 5 / 4, +4.1% | 5 / 5, +5.3% | 5 / 4, +7.4% |
| v5 | 1 / 1, +0.6% | 2 / 1, +0.4% | 3 / 2, +2.0% | 2 / 2, +3.0% | 3 / 2, +4.2% | 2 / 2, +5.7% | 2 / 2, +8.0% |
| v5.6 | 4 / 4, +1.2% | 4 / 4, +2.2% | 5 / 5, +3.5% | 5 / 5, +4.5% | 5 / 5, +6.1% | 5 / 5, +8.6% | 5 / 5, +11.6% |
| v5.3 | 3 / 2, +2.5% | 2 / 2, +0.9% | 2 / 2, +2.2% | 5 / 4, +3.0% | 5 / 4, +3.9% | 5 / 5, +5.5% | 5 / 5, +8.0% |
| v4.6 (pace 0.8, no % dial) | 3 / 2, +17.7% | | | | | | |

Expert laps: roboracingleague_1 13.75 s, generated_track 6.75 s, warren 10.5 s, warehouse 9.75 s, mini_monaco 16.6 s.

## v5: pct sweep

### Summary: tracks finished / clean / stuck / off the road, per model and %

| model | % | finished | clean (0 s over) | stuck | off the road |
|---|---|---|---|---|---|
| v5.1 | 0 | 2/5 | 2/5 | 2 | 1 |
| v5.1 | 1 | 3/5 | 3/5 | 1 | 1 |
| v5.1 | 2 | 5/5 | 4/5 | 0 | 0 |
| v5.1 | 3 | 5/5 | 5/5 | 0 | 0 |
| v5.1 | 4 | 5/5 | 4/5 | 0 | 0 |
| v5.1 | 5 | 5/5 | 5/5 | 0 | 0 |
| v5.1 | 6 | 5/5 | 5/5 | 0 | 0 |
| v5.2 | 0 | 4/5 | 2/5 | 1 | 0 |
| v5.2 | 1 | 3/5 | 3/5 | 1 | 1 |
| v5.2 | 2 | 5/5 | 4/5 | 0 | 0 |
| v5.2 | 3 | 5/5 | 4/5 | 0 | 0 |
| v5.2 | 4 | 5/5 | 4/5 | 0 | 0 |
| v5.2 | 5 | 5/5 | 5/5 | 0 | 0 |
| v5.2 | 6 | 5/5 | 4/5 | 0 | 0 |
| v5 | 0 | 1/5 | 1/5 | 1 | 3 |
| v5 | 1 | 2/5 | 1/5 | 1 | 2 |
| v5 | 2 | 3/5 | 2/5 | 1 | 1 |
| v5 | 3 | 2/5 | 2/5 | 1 | 2 |
| v5 | 4 | 3/5 | 2/5 | 0 | 2 |
| v5 | 5 | 2/5 | 2/5 | 1 | 2 |
| v5 | 6 | 2/5 | 2/5 | 1 | 2 |
| v5.6 | 0 | 4/5 | 4/5 | 1 | 0 |
| v5.6 | 1 | 4/5 | 4/5 | 0 | 1 |
| v5.6 | 2 | 5/5 | 5/5 | 0 | 0 |
| v5.6 | 3 | 5/5 | 5/5 | 0 | 0 |
| v5.6 | 4 | 5/5 | 5/5 | 0 | 0 |
| v5.6 | 5 | 5/5 | 5/5 | 0 | 0 |
| v5.6 | 6 | 5/5 | 5/5 | 0 | 0 |
| v5.3 | 0 | 3/5 | 2/5 | 2 | 0 |
| v5.3 | 1 | 2/5 | 2/5 | 3 | 0 |
| v5.3 | 2 | 2/5 | 2/5 | 1 | 2 |
| v5.3 | 3 | 5/5 | 4/5 | 0 | 0 |
| v5.3 | 4 | 5/5 | 4/5 | 0 | 0 |
| v5.3 | 5 | 5/5 | 5/5 | 0 | 0 |
| v5.3 | 6 | 5/5 | 5/5 | 0 | 0 |

## v6: v5 vs v6 unseen roads
Same roads (v6 validation set, never trained on by any model), same driver (`v6/drive_v6.py`, standing start, 3 laps),
4 simulators, timing clean (0 runs with bad timing, 0 errors). v5.6 = `v5/runs/v56/v56_final.pt` (the best model on the
5 original tracks: 33/35 runs finished in its 0-6 % sweep). v6 = best validation checkpoint of session 2 (step 81,152).
"Clean" = 3/3 laps and 0 s with 3+ wheels over the line. Results: `v6/roads/drive_logs/live_val_v56*.jsonl`,
`live_val_s2*.jsonl`, `safe3_s2*.jsonl`.

| model | mode | full runs (3/3 laps) | laps | clean full runs |
|---|---|---|---|---|
| v6.3 | safe + 3 % | **15/16** | **45/48** | **9** |
| v6.3 | safe | 12/16 | 38/48 | 8 |
| v6.1 | safe | 11/16 | 37/48 | 8 |
| v6.3 | 3 % | 11/16 | 35/48 | 7 |
| v6.1 | 3 % | 10/16 | 34/48 | 7 |
| v6.2 | safe + 3 % | 10/16 | 34/48 | 6 |
| v6.2 | 3 % | 9/16 | 31/48 | 3 |
| v5.6 | 3 % | 6/16 | 22/48 | 2 |
| v5.6 | 5 % | 6/16 | 22/48 | 2 |
| v5.6 | 2 % | 4/16 | 16/48 | 2 |

v5.6 finishes 7 of the 16 roads at any of its 3 speeds; ~47-51 s over the line per 16-road set even when it finishes.
Conclusion: v5.6 masters the tracks it was trained on, v6 generalises to new roads (2-2.5x more roads finished).

### v5.1 at every speed, same 16 roads (2026-12-06 23:17-23:32, 112 runs, 0 errors, timing clean)

| % | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| v5.1 full runs / 16 | 2 | 3 | 3 | 2 | 3 | 3 | 3 |
| laps / 48 | 9 | 11 | 11 | 9 | 12 | 11 | 11 |

v5.1 finishes 3 of the 16 roads at any speed (v5.6: 7, v6.3 safe + 3 %: 15 at one setting).

### v5.6 and v5.1 on the 20 track-look roads (solid fences, 3 %, 2026-12-06 23:10-23:16)

| look | v5.6 full / laps | v5.1 full / laps |
|---|---|---|
| warren | 3/4, 10/12 | 1/4, 6/12 |
| warehouse | 3/4, 10/12 | 2/4, 7/12 |
| generated_track | 2/4, 8/12 | 0/4, 0/12 |
| new shapes nw1-4 | 2/4, 7/12 | 1/4, 3/12 |
| mini_monaco (fences) | 0/4, 2/12 (4 stuck on the fences) | 0/4, 0/12 (4 stuck) |
| total | 10/20, 37/60 | 4/20, 16/60 |

These 20 roads are v6 training roads since session 3: no v6 comparison on them.

## v6: live val s3

### Overall

| model | mode | roads finished (3/3) | laps done (of 3 per road) | seconds over the line | off the road | mean delay ms | runs |
|---|---|---|---|---|---|---|---|
| v6.0 wide | 3 % | **13/16** | 40/48 | 22.1 | 3 | 9 | 16 |
| v6.1 v5.1-net | 3 % | **12/16** | 39/48 | 26.4 | 4 | 11 | 16 |
| v6.2 wide+side+anti-place | 3 % | **9/16** | 30/48 | 49.1 | 7 | 8 | 16 |
| v6.3 control | 3 % | **14/16** | 42/48 | 13.0 | 2 | 8 | 16 |
| v6.0 wide | safe | **14/16** | 42/48 | 15.0 | 2 | 9 | 16 |
| v6.1 v5.1-net | safe | **11/16** | 37/48 | 23.4 | 5 | 12 | 16 |
| v6.2 wide+side+anti-place | safe | **7/16** | 27/48 | 60.9 | 9 | 8 | 16 |
| v6.3 control | safe | **13/16** | 40/48 | 31.8 | 3 | 9 | 16 |

## v6: live val s3 ranking
- **clean laps** = completed laps never 3+ wheels over the line (out of 48 = 16 x 3 per setting)
- **laps with an exit** = completed, but the car went out and came back: counted for the timing only
- **pace** = lap time / the fastest of the 4 models on the same road, mode and lap number, averaged over all the model's laps (1.00 = always the fastest; 1.05 = 5 % slower)
- **rank** = clean laps, then pace

### 3 %

| rank | model | clean laps (of 48) | laps with an exit | all laps | pace | seconds over the line |
|---|---|---|---|---|---|---|
| 1 | v6.3 control | **25** | 17 | 42 | 1.010 | 12.9 |
| 2 | v6.0 wide | **24** | 16 | 40 | 1.011 | 22.1 |
| 3 | v6.1 v5.1-net | **20** | 19 | 39 | 1.015 | 26.4 |
| 4 | v6.2 wide+side+anti-place | **15** | 15 | 30 | 1.011 | 49.1 |

### safe

| rank | model | clean laps (of 48) | laps with an exit | all laps | pace | seconds over the line |
|---|---|---|---|---|---|---|
| 1 | v6.0 wide | **27** | 15 | 42 | 1.014 | 15.0 |
| 2 | v6.3 control | **23** | 17 | 40 | 1.016 | 31.9 |
| 3 | v6.1 v5.1-net | **21** | 16 | 37 | 1.038 | 23.3 |
| 4 | v6.2 wide+side+anti-place | **15** | 12 | 27 | 1.035 | 60.9 |

### Both modes together

| rank | model | clean laps (of 96) | laps with an exit | pace |
|---|---|---|---|---|
| 1 | v6.0 wide | **51** | 31 | 1.012 |
| 2 | v6.3 control | **48** | 34 | 1.013 |
| 3 | v6.1 v5.1-net | **41** | 35 | 1.026 |
| 4 | v6.2 wide+side+anti-place | **30** | 27 | 1.022 |

## v6: tracks s3

### Overall

| model | mode | roads finished (3/3) | laps done (of 3 per road) | seconds over the line | off the road | mean delay ms | runs |
|---|---|---|---|---|---|---|---|
| v6.0 wide | 0 % | **0/5** | 2/15 | 12.6 | 3 | 8 | 5 |
| v6.1 v5.1-net | 0 % | **0/5** | 1/15 | 12.2 | 2 | 12 | 5 |
| v6.2 wide+side+anti-place | 0 % | **0/5** | 1/15 | 16.2 | 3 | 8 | 5 |
| v6.3 control | 0 % | **0/5** | 1/15 | 12.8 | 2 | 9 | 5 |
| v6.0 wide | 1 % | **1/5** | 4/15 | 8.1 | 2 | 8 | 5 |
| v6.1 v5.1-net | 1 % | **0/5** | 1/15 | 17.0 | 2 | 10 | 5 |
| v6.2 wide+side+anti-place | 1 % | **0/5** | 1/15 | 11.7 | 2 | 8 | 5 |
| v6.3 control | 1 % | **1/5** | 3/15 | 10.6 | 3 | 8 | 5 |
| v6.0 wide | 2 % | **2/5** | 6/15 | 7.4 | 1 | 9 | 5 |
| v6.1 v5.1-net | 2 % | **0/5** | 4/15 | 16.3 | 2 | 10 | 5 |
| v6.2 wide+side+anti-place | 2 % | **0/5** | 1/15 | 12.2 | 2 | 8 | 5 |
| v6.3 control | 2 % | **1/5** | 3/15 | 9.8 | 2 | 9 | 5 |
| v6.0 wide | 3 % | **1/5** | 5/15 | 12.8 | 1 | 8 | 5 |
| v6.1 v5.1-net | 3 % | **0/5** | 2/15 | 14.1 | 1 | 11 | 5 |
| v6.2 wide+side+anti-place | 3 % | **0/5** | 1/15 | 15.8 | 1 | 7 | 5 |
| v6.3 control | 3 % | **0/5** | 1/15 | 15.8 | 4 | 10 | 5 |
| v6.0 wide | 4 % | **1/5** | 4/15 | 15.5 | 2 | 8 | 5 |
| v6.1 v5.1-net | 4 % | **0/5** | 2/15 | 19.6 | 1 | 11 | 5 |
| v6.2 wide+side+anti-place | 4 % | **0/5** | 2/15 | 15.5 | 1 | 7 | 5 |
| v6.3 control | 4 % | **0/5** | 3/15 | 12.3 | 1 | 8 | 5 |
| v6.0 wide | 5 % | **1/5** | 5/15 | 10.5 | 1 | 8 | 5 |
| v6.1 v5.1-net | 5 % | **1/5** | 4/15 | 9.3 | 0 | 10 | 5 |
| v6.2 wide+side+anti-place | 5 % | **1/5** | 4/15 | 24.6 | 0 | 7 | 5 |
| v6.3 control | 5 % | **1/5** | 3/15 | 14.2 | 3 | 9 | 5 |
| v6.0 wide | 6 % | **2/5** | 8/15 | 8.3 | 1 | 9 | 5 |
| v6.1 v5.1-net | 6 % | **1/5** | 4/15 | 8.7 | 1 | 11 | 5 |
| v6.2 wide+side+anti-place | 6 % | **1/5** | 3/15 | 10.1 | 1 | 7 | 5 |
| v6.3 control | 6 % | **1/5** | 6/15 | 12.2 | 1 | 10 | 5 |
| v6.0 wide | 7 % | **3/5** | 9/15 | 5.0 | 0 | 8 | 5 |
| v6.1 v5.1-net | 7 % | **1/5** | 3/15 | 8.6 | 1 | 11 | 5 |
| v6.2 wide+side+anti-place | 7 % | **1/5** | 4/15 | 17.8 | 1 | 7 | 5 |
| v6.3 control | 7 % | **1/5** | 5/15 | 10.3 | 2 | 10 | 5 |
| v6.0 wide | 8 % | **3/5** | 10/15 | 3.8 | 0 | 9 | 5 |
| v6.1 v5.1-net | 8 % | **1/5** | 3/15 | 6.2 | 1 | 10 | 5 |
| v6.2 wide+side+anti-place | 8 % | **2/5** | 6/15 | 6.4 | 0 | 7 | 5 |
| v6.3 control | 8 % | **1/5** | 5/15 | 19.1 | 1 | 11 | 5 |
| v6.0 wide | safe | **3/5** | 10/15 | 15.2 | 0 | 9 | 5 |
| v6.1 v5.1-net | safe | **1/5** | 4/15 | 13.3 | 0 | 11 | 5 |
| v6.2 wide+side+anti-place | safe | **1/5** | 4/15 | 22.6 | 1 | 9 | 5 |
| v6.3 control | safe | **1/5** | 4/15 | 11.1 | 2 | 11 | 5 |

## v6: tracks s3 ranking

### safe

| rank | model | clean laps (of 15) | laps with an exit | all laps | pace | seconds over the line |
|---|---|---|---|---|---|---|
| 1 | v6.0 wide | **4** | 6 | 10 | 1.002 | 15.2 |
| 2 | v6.3 control | **3** | 1 | 4 | 1.019 | 11.1 |
| 3 | v6.1 v5.1-net | **1** | 3 | 4 | 1.028 | 13.3 |
| 4 | v6.2 wide+side+anti-place | **0** | 4 | 4 | 1.031 | 22.6 |

### Both modes together

| rank | model | clean laps (of 150) | laps with an exit | pace |
|---|---|---|---|---|
| 1 | v6.0 wide | **31** | 32 | 1.005 |
| 2 | v6.2 wide+side+anti-place | **15** | 12 | 1.015 |
| 3 | v6.3 control | **11** | 23 | 1.023 |
| 4 | v6.1 v5.1-net | **9** | 19 | 1.068 |
