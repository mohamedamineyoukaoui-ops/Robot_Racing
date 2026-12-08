# v5: tests and model choice

## Driving test

**Applied:** `v5/drive.py`: standing start on the start line, 3 laps, the camera only (the car's position is read
from the telemetry only to score), the network as one CUDA graph.
- **Scores:** laps completed of 3, best lap after the first (lap 1 includes the standing start), seconds with 3+ wheels
  over the painted line and how many times, metres driven, reaction time.
- **Ends:** finished; stuck (under 0.1 m/s for 2 s); off the road (0.7 m beyond the paint for 1 s); time out (25 s per
  50 m of track per lap, + 15 s).
- **Why these few plain measures:** "metres before the first excursion" (v1–v3) was misleading, and 2 runs were too few.
  Explained: ../12_testing.md.

## Tracks and paces tested

**Applied:** first live checks at 0, 3 and 6 % (2026-11-24); then, (2026-11-25), **every %
from 0 to 6 on all 5 tracks**, 1 run of 3 laps each (`v5/pct_sweep.py`: 35 runs per model, every fully trained model);
plus never-seen tracks: the closed generated_road, mountain_track, sparkfun_avc, circuit_launch. Results:
pct_sweep.md, ../12_testing.md.

## Driving loop speed

**Applied:** the network captured as **one CUDA graph** (1.6 ms instead of 14.7 ms) and the decimal-comma fix
skipping the picture: **15–18 ms** from picture to command.
- **Why it matters:** the simulator sends 20 pictures per second and doesn't wait; the expert itself still laps with +20 ms
  of delay but fails with +40 ms. Explained: ../12_testing.md.

## Choosing the checkpoint

**Applied:** the best-validation checkpoint of the full run: v5.1 epoch 33, v5 epoch 35, v5.2 epoch 35, v5.3 epoch
32; v5.6 its last (2 short epochs).
- **Why not a driving screen of every checkpoint (as in v3 / v4):** these validations kept improving to the end, and the
  sweep of 35 runs per model is the real comparison. Validation alone doesn't rank driving models (v3), so the sweep
  decides between models. Explained: ../12_testing.md.

## Offline checks

**Applied:** every epoch, on the validation sessions: the drive loss, the mean errors of steering, pedal and braking,
the **held-out-% steering error** (an expert whose labels were never trained on: does the dial interpolate?) and the
**safety-A off-road check** (share of frames whose commands would put a 3rd wheel over the line within 0.5 s), in
`log.csv` and `curves.png`.
- Result: v5.1 steer 0.033, held-out 0.032 (the dial interpolates). Explained: ../11_training.md (11.9).

**Decision (2026-11-23):** the trainings run to the end; the live test protocol is discussed before the first live test
(proposal on the table: fast loop, 5 tracks, 3 runs x 3 laps at 0 / 3 / 6%, standing starts, laps done / lap time /
seconds with 3+ wheels out, copy test, off-road check). Tests run on the PC after downloading the checkpoints.

## First live results (2026-11-24): v5.1, best_val_e033

| Track | 0% | 3% | 6% |
|---|---|---|---|
| roboracingleague_1 | 1/3 laps, 6.2 s over | 3/3, 14.0 s, 0 s over | |
| generated_track | 1/3, off | 3/3, 7.05 s, 1.2 s over | 3/3, 7.25-7.35 s, 0 s over (twice) |
| warren | 3/3, 10.6 s, 0 s over | 3/3, 10.75 s, 0 s over | |
| warehouse | 1/3, stuck | 3/3, 10.05 s, 0 s over | |
| mini_monaco | 3/3, 16.6 s, 0 s over | 3/3, 17.1 s, 0 s over | |

First model to finish all 5 tracks. The % dial works: ~2-4% slower than the expert at 3%. Test: v5/drive.py.

## v5 vs v5.1 live (2026-11-24)

v5 (no split, cures, safety B), best_val_e035: 3%: roboracingleague_1 1/3 stuck, generated_track 1/3 off, warren 0/3 off, warehouse 3/3 0 s over, mini_monaco 3/3 0 s over; 0%: roboracingleague_1 1/3, generated_track 1/3; closed loop 0%: 0/3 off. **v5.1 (split) is better by far** (user, 2026-11-24): the steering from the current picture only wins live, although the frame-by-frame numbers were close.

## v5.6 = v5.1 + DAgger (2026-11-25)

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

## All models at every % (auto, v5/compare_table.py)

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

## All driving runs

Every live test of a v5 model (v5/drive.py, 3 laps unless stopped). Generated by v5/drive_results.py from the drive logs; full columns in drive_results.csv. vs expert: best lap after the first against the best expert's live lap. unseen = a track the model never trained on.

| when | model | track | % | laps | lap times (s) | vs expert | s over the line | result |
|---|---|---|---|---|---|---|---|---|
| 2026-11-24 12:37 | v5.1 | roboracingleague_1 | 0 | 1/3 | 14.90 | +8.4% | 6.15 | stuck |
| 2026-11-24 12:38 | v5.1 | generated_track | 0 | 1/3 | 8.05 | +19.3% | 2.7 | off the road |
| 2026-11-24 12:38 | v5.1 | warren | 0 | 3/3 | 12.00 10.60 10.60 | +1.0% | 0 | finished |
| 2026-11-24 12:39 | v5.1 | warehouse | 0 | 1/3 | 11.55 | +18.5% | 2.2 | stuck |
| 2026-11-24 12:40 | v5.1 | mini_monaco | 0 | 3/3 | 18.00 16.60 16.70 | +0.0% | 0 | finished |
| 2026-11-24 12:42 | v5.1 | roboracingleague_1 | 3 | 3/3 | 15.00 14.00 14.00 | +1.8% | 0 | finished |
| 2026-11-24 12:43 | v5.1 | generated_track | 3 | 3/3 | 8.05 7.10 7.05 | +4.4% | 1.2 | finished |
| 2026-11-24 12:44 | v5.1 | warren | 3 | 3/3 | 12.10 10.75 10.80 | +2.4% | 0 | finished |
| 2026-11-24 12:45 | v5.1 | warehouse | 3 | 3/3 | 11.50 10.05 10.05 | +3.1% | 0 | finished |
| 2026-11-24 12:46 | v5.1 | mini_monaco | 3 | 3/3 | 18.25 17.20 17.10 | +3.0% | 0 | finished |
| 2026-11-24 12:47 | v5.1 | generated_track | 6 | 3/3 | 8.25 7.25 7.25 | +7.4% | 0 | finished |
| 2026-11-24 12:48 | v5.1 | generated_track | 6 | 3/3 | 8.25 7.30 7.35 | +8.1% | 0 | finished |
| 2026-11-24 12:50 | v5.1 | generated_track | 6 | 3/3 | 8.20 7.20 7.25 | +6.7% | 0 | finished |
| 2026-11-24 12:55 | v5.1 | generated_road (unseen) | 3 | 3/3 | 49.55 47.55 48.05 | +6.3% | 0 | finished |
| 2026-11-24 12:58 | v5.1 | generated_road (unseen) | 0 | 3/3 | 48.05 45.75 45.90 | +2.2% | 0 | finished |
| 2026-11-24 13:07 | v5.1 | mountain_track (unseen) | 3 | 3/3 | 14.85 14.15 13.75 |  | 11.05 | finished |
| 2026-11-24 13:07 | v5.1 | waveshare (unseen) | 3 | 1/3 | 3.30 |  | 3.3 | stuck |
| 2026-11-24 13:08 | v5.1 | sparkfun_avc (unseen) | 3 | 0/3 |  |  | 4.15 | stuck |
| 2026-11-24 13:11 | v5 | roboracingleague_1 | 3 | 1/3 | 14.95 | +8.7% | 4 | stuck |
| 2026-11-24 13:12 | v5 | generated_track | 3 | 1/3 | 8.00 | +18.5% | 1.7 | off the road |
| 2026-11-24 13:12 | v5 | warren | 3 | 0/3 |  |  | 1.35 | off the road |
| 2026-11-24 13:13 | v5 | warehouse | 3 | 3/3 | 11.60 10.05 10.15 | +3.1% | 0 | finished |
| 2026-11-24 13:14 | v5 | mini_monaco | 3 | 3/3 | 18.25 17.10 17.15 | +3.0% | 0 | finished |
| 2026-11-24 13:14 | v5 | roboracingleague_1 | 0 | 1/3 | 14.85 | +8.0% | 5.95 | stuck |
| 2026-11-24 13:15 | v5 | generated_track | 0 | 1/3 | 7.90 | +17.0% | 1.75 | off the road |
| 2026-11-24 13:15 | v5 | warren | 0 | 2/3 | 12.75 11.05 | +5.2% | 8.75 | off the road |
| 2026-11-24 13:17 | v5 | generated_road (unseen) | 0 | 0/3 |  |  | 3.3 | off the road |
| 2026-11-24 13:23 | v5.2 | roboracingleague_1 | 3 | 3/3 | 14.90 13.85 13.90 | +0.7% | 0 | finished |
| 2026-11-24 13:24 | v5.2 | generated_track | 3 | 2/3 | 8.10 7.05 | +4.4% | 1.6 | off the road |
| 2026-11-24 13:25 | v5.2 | warren | 3 | 2/3 | 12.75 11.15 | +6.2% | 8.1 | stuck |
| 2026-11-24 13:25 | v5.2 | warehouse | 3 | 0/3 |  |  | 1.5 | off the road |
| 2026-11-24 13:26 | v5.2 | mini_monaco | 3 | 3/3 | 18.35 17.10 16.90 | +1.8% | 0 | finished |
| 2026-11-24 13:33 | v5.1 | roboracingleague_1 | 3 | 3/3 | 15.00 14.00 14.00 | +1.8% | 0 | finished |
| 2026-11-24 13:34 | v5.1 | generated_track | 3 | 3/3 | 8.05 7.05 7.00 | +3.7% | 0 | finished |
| 2026-11-24 13:35 | v5.1 | warren | 3 | 3/3 | 12.15 10.75 10.75 | +2.4% | 0 | finished |
| 2026-11-24 13:36 | v5.1 | warehouse | 3 | 3/3 | 11.50 10.05 10.05 | +3.1% | 0 | finished |
| 2026-11-24 13:37 | v5.1 | mini_monaco | 3 | 3/3 | 18.15 16.95 16.95 | +2.1% | 0 | finished |
| 2026-11-24 13:41 | v5.1 | mountain_track (unseen) | 3 | 3/3 | 14.90 13.90 13.85 |  | 13.75 | finished |
| 2026-11-24 13:42 | v5.1 | circuit_launch | 3 | 0/3 |  |  | 7.6 | stuck |
| 2026-11-24 13:43 | v5.1 | circuit_launch | 6 | 0/3 |  |  | 6.8 | stuck |
| 2026-11-24 13:44 | v5.2 | circuit_launch | 3 | 0/3 |  |  | 3.95 | stuck |
| 2026-11-24 14:03 | v5.3 | generated_track | 3 | 3/3 | 8.10 7.05 7.05 | +4.4% | 0 | finished |
| 2026-11-24 14:04 | v5.3 | warren | 3 | 3/3 | 12.20 10.85 10.90 | +3.3% | 0 | finished |
| 2026-11-24 14:05 | v5.3 | warehouse | 3 | 3/3 | 11.50 10.10 10.05 | +3.1% | 0 | finished |
| 2026-11-24 14:06 | v5.3 | mini_monaco | 3 | 3/3 | 18.45 17.30 17.35 | +4.2% | 0 | finished |
| 2026-11-24 14:09 | v5.3 | generated_track | 0 | 0/3 |  |  | 1.55 | off the road |
| 2026-11-24 14:09 | v5.3 | warren | 0 | 3/3 | 12.05 10.65 10.65 | +1.4% | 0 | finished |
| 2026-11-24 14:10 | v5.3 | warehouse | 0 | 1/3 | 11.70 | +20.0% | 4.9 | off the road |
| 2026-11-24 14:11 | v5.3 | mini_monaco | 0 | 3/3 | 18.00 16.75 16.75 | +0.9% | 0 | finished |
| 2026-11-24 19:46 | v5.2 | roboracingleague_1 | 3 | 3/3 | 14.95 13.95 13.95 | +1.5% | 0 | finished |
| 2026-11-24 19:47 | v5.2 | generated_track | 3 | 3/3 | 8.10 7.20 7.05 | +4.4% | 0.8 | finished |
| 2026-11-24 19:47 | v5.2 | warren | 3 | 3/3 | 12.45 11.05 11.10 | +5.2% | 0 | finished |
| 2026-11-24 19:48 | v5.2 | warehouse | 3 | 3/3 | 11.40 10.20 10.10 | +3.6% | 0 | finished |
| 2026-11-24 19:49 | v5.2 | mini_monaco | 3 | 3/3 | 18.10 16.80 16.75 | +0.9% | 0 | finished |
| 2026-11-24 20:08 | v5.2 | roboracingleague_1 | 0 | 3/3 | 14.80 13.70 13.75 | -0.4% | 0 | finished |
| 2026-11-24 20:09 | v5.2 | generated_track | 0 | 3/3 | 8.00 7.15 7.05 | +4.4% | 1.9 | finished |
| 2026-11-24 20:10 | v5.2 | warren | 0 | 3/3 | 12.25 10.95 11.10 | +4.3% | 0.9 | finished |
| 2026-11-24 20:10 | v5.2 | warehouse | 0 | 0/3 |  |  | 1.1 | stuck |
| 2026-11-24 20:11 | v5.2 | mini_monaco | 0 | 3/3 | 18.15 17.00 16.80 | +1.2% | 0 | finished |
| 2026-11-24 20:12 | v5.2 | roboracingleague_1 | 2 | 3/3 | 14.80 13.90 13.90 | +1.1% | 0 | finished |
| 2026-11-24 20:13 | v5.2 | generated_track | 2 | 3/3 | 8.05 7.00 7.00 | +3.7% | 0.5 | finished |
| 2026-11-24 20:14 | v5.2 | warren | 2 | 3/3 | 12.30 11.00 10.85 | +3.3% | 0 | finished |
| 2026-11-24 20:14 | v5.2 | warehouse | 2 | 3/3 | 11.35 10.00 9.95 | +2.1% | 0 | finished |
| 2026-11-24 20:15 | v5.2 | mini_monaco | 2 | 3/3 | 18.00 16.70 16.85 | +0.6% | 0 | finished |
| 2026-11-24 20:18 | v5.1 | roboracingleague_1 | 1 | 3/3 | 14.90 13.85 13.90 | +0.7% | 0 | finished |
| 2026-11-24 20:18 | v5.1 | generated_track | 1 | 0/3 |  |  | 1.6 | off the road |
| 2026-11-24 20:19 | v5.1 | warren | 1 | 3/3 | 12.05 10.60 10.65 | +1.0% | 0 | finished |
| 2026-11-24 20:20 | v5.1 | warehouse | 1 | 1/3 | 11.55 | +18.5% | 2.2 | stuck |
| 2026-11-24 20:21 | v5.1 | mini_monaco | 1 | 3/3 | 17.90 16.65 16.60 | +0.0% | 0 | finished |
| 2026-11-24 20:22 | v5.1 | roboracingleague_1 | 2 | 3/3 | 14.95 14.00 13.90 | +1.1% | 0 | finished |
| 2026-11-24 20:22 | v5.1 | generated_track | 2 | 3/3 | 8.05 7.05 7.00 | +3.7% | 1.2 | finished |
| 2026-11-24 20:23 | v5.1 | warren | 2 | 3/3 | 12.05 10.70 10.70 | +1.9% | 0 | finished |
| 2026-11-24 20:24 | v5.1 | warehouse | 2 | 3/3 | 11.50 10.00 10.00 | +2.6% | 0 | finished |
| 2026-11-24 20:25 | v5.1 | mini_monaco | 2 | 3/3 | 18.10 16.85 16.95 | +1.5% | 0 | finished |
| 2026-11-24 20:26 | v5.1 | roboracingleague_1 | 4 | 3/3 | 15.10 14.10 14.05 | +2.2% | 0 | finished |
| 2026-11-24 20:26 | v5.1 | generated_track | 4 | 3/3 | 8.05 7.10 7.10 | +5.2% | 0.25 | finished |
| 2026-11-24 20:27 | v5.1 | warren | 4 | 3/3 | 12.20 10.90 10.85 | +3.3% | 0 | finished |
| 2026-11-24 20:28 | v5.1 | warehouse | 4 | 3/3 | 11.50 10.15 10.15 | +4.1% | 0 | finished |
| 2026-11-24 20:29 | v5.1 | mini_monaco | 4 | 3/3 | 18.50 17.40 17.40 | +4.8% | 0 | finished |
| 2026-11-24 20:30 | v5.1 | roboracingleague_1 | 5 | 3/3 | 15.25 14.20 14.20 | +3.3% | 0 | finished |
| 2026-11-24 20:31 | v5.1 | generated_track | 5 | 3/3 | 8.15 7.15 7.20 | +5.9% | 0 | finished |
| 2026-11-24 20:32 | v5.1 | warren | 5 | 3/3 | 12.30 11.00 11.00 | +4.8% | 0 | finished |
| 2026-11-24 20:32 | v5.1 | warehouse | 5 | 3/3 | 11.55 10.30 10.20 | +4.6% | 0 | finished |
| 2026-11-24 20:34 | v5.1 | mini_monaco | 5 | 3/3 | 18.90 17.80 17.80 | +7.2% | 0 | finished |
| 2026-11-24 20:35 | v5.1 | roboracingleague_1 | 6 | 3/3 | 15.35 14.40 14.40 | +4.7% | 0 | finished |
| 2026-11-24 20:35 | v5.1 | warren | 6 | 3/3 | 12.40 11.15 11.15 | +6.2% | 0 | finished |
| 2026-11-24 20:36 | v5.1 | warehouse | 6 | 3/3 | 11.65 10.40 10.35 | +6.2% | 0 | finished |
| 2026-11-24 20:37 | v5.1 | mini_monaco | 6 | 3/3 | 19.20 18.20 18.15 | +9.3% | 0 | finished |
| 2026-11-24 20:38 | v5.2 | roboracingleague_1 | 1 | 3/3 | 14.90 13.95 13.95 | +1.5% | 0 | finished |
| 2026-11-24 20:39 | v5.2 | generated_track | 1 | 1/3 | 8.05 | +19.3% | 5.75 | stuck |
| 2026-11-24 20:40 | v5.2 | warren | 1 | 3/3 | 12.35 10.95 11.10 | +4.3% | 0 | finished |
| 2026-11-24 20:40 | v5.2 | warehouse | 1 | 2/3 | 11.45 10.15 | +4.1% | 1.25 | off the road |
| 2026-11-24 20:42 | v5.2 | mini_monaco | 1 | 3/3 | 18.20 17.05 17.10 | +2.7% | 0 | finished |
| 2026-11-24 20:43 | v5.2 | roboracingleague_1 | 4 | 3/3 | 15.05 14.05 14.05 | +2.2% | 0 | finished |
| 2026-11-24 20:43 | v5.2 | generated_track | 4 | 3/3 | 8.15 7.10 7.10 | +5.2% | 0 | finished |
| 2026-11-24 20:44 | v5.2 | warren | 4 | 3/3 | 12.65 11.30 11.20 | +6.7% | 0.25 | finished |
| 2026-11-24 20:45 | v5.2 | warehouse | 4 | 3/3 | 11.45 10.10 10.15 | +3.6% | 0 | finished |
| 2026-11-24 20:46 | v5.2 | mini_monaco | 4 | 3/3 | 18.35 17.10 17.20 | +3.0% | 0 | finished |
| 2026-11-24 20:47 | v5.2 | roboracingleague_1 | 5 | 3/3 | 15.05 14.10 14.05 | +2.2% | 0 | finished |
| 2026-11-24 20:48 | v5.2 | generated_track | 5 | 3/3 | 8.25 7.25 7.20 | +6.7% | 0 | finished |
| 2026-11-24 20:48 | v5.2 | warren | 5 | 3/3 | 12.75 11.25 11.30 | +7.1% | 0 | finished |
| 2026-11-24 20:49 | v5.2 | warehouse | 5 | 3/3 | 11.60 10.30 10.20 | +4.6% | 0 | finished |
| 2026-11-24 20:50 | v5.2 | mini_monaco | 5 | 3/3 | 18.65 17.60 17.65 | +6.0% | 0 | finished |
| 2026-11-24 21:09 | v5.2 | roboracingleague_1 | 6 | 3/3 | 15.20 14.10 14.05 | +2.2% | 0 | finished |
| 2026-11-24 21:10 | v5.2 | generated_track | 6 | 3/3 | 8.40 7.45 7.50 | +10.4% | 0.2 | finished |
| 2026-11-24 21:10 | v5.2 | warren | 6 | 3/3 | 12.75 11.65 11.55 | +10.0% | 0 | finished |
| 2026-11-24 21:11 | v5.2 | warehouse | 6 | 3/3 | 11.70 10.40 10.30 | +5.6% | 0 | finished |
| 2026-11-24 21:12 | v5.2 | mini_monaco | 6 | 3/3 | 18.95 18.05 18.10 | +8.7% | 0 | finished |
| 2026-11-24 21:13 | v5 | warehouse | 0 | 0/3 |  |  | 1.6 | off the road |
| 2026-11-24 21:14 | v5 | mini_monaco | 0 | 3/3 | 18.25 16.70 16.70 | +0.6% | 0 | finished |
| 2026-11-24 21:15 | v5 | roboracingleague_1 | 1 | 3/3 | 14.90 13.70 13.85 | -0.4% | 0.8 | finished |
| 2026-11-24 21:15 | v5 | generated_track | 1 | 1/3 | 7.95 | +17.8% | 1.7 | off the road |
| 2026-11-24 21:16 | v5 | warren | 1 | 0/3 |  |  | 1.35 | off the road |
| 2026-11-24 21:16 | v5 | warehouse | 1 | 1/3 | 11.75 | +20.5% | 1 | stuck |
| 2026-11-24 21:18 | v5 | mini_monaco | 1 | 3/3 | 18.35 16.80 16.90 | +1.2% | 0 | finished |
| 2026-11-24 21:19 | v5 | roboracingleague_1 | 2 | 3/3 | 15.10 13.95 13.90 | +1.1% | 0.7 | finished |
| 2026-11-24 21:19 | v5 | generated_track | 2 | 1/3 | 8.75 | +29.6% | 5.9 | stuck |
| 2026-11-24 21:20 | v5 | warren | 2 | 1/3 | 12.70 | +21.0% | 4.95 | off the road |
| 2026-11-24 21:20 | v5 | warehouse | 2 | 3/3 | 11.65 10.10 10.00 | +2.6% | 0 | finished |
| 2026-11-24 21:22 | v5 | mini_monaco | 2 | 3/3 | 18.35 17.10 17.00 | +2.4% | 0 | finished |
| 2026-11-24 21:23 | v5 | roboracingleague_1 | 4 | 3/3 | 15.25 14.25 14.45 | +3.6% | 1.15 | finished |
| 2026-11-24 21:23 | v5 | generated_track | 4 | 1/3 | 8.10 | +20.0% | 1.75 | off the road |
| 2026-11-24 21:24 | v5 | warren | 4 | 0/3 |  |  | 1.4 | off the road |
| 2026-11-24 21:24 | v5 | warehouse | 4 | 3/3 | 11.60 10.20 10.15 | +4.1% | 0 | finished |
| 2026-11-24 21:25 | v5 | mini_monaco | 4 | 3/3 | 18.50 17.40 17.45 | +4.8% | 0 | finished |
| 2026-11-24 21:26 | v5 | roboracingleague_1 | 5 | 2/3 | 12.45 16.25 | +18.2% | 12.35 | stuck |
| 2026-11-24 21:27 | v5 | generated_track | 5 | 1/3 | 8.20 | +21.5% | 1.8 | off the road |
| 2026-11-24 21:27 | v5 | warren | 5 | 0/3 |  |  | 1.8 | off the road |
| 2026-11-24 21:28 | v5 | warehouse | 5 | 3/3 | 11.55 10.10 10.25 | +3.6% | 0 | finished |
| 2026-11-24 21:29 | v5 | mini_monaco | 5 | 3/3 | 18.90 17.90 17.95 | +7.8% | 0 | finished |
| 2026-11-24 21:30 | v5 | roboracingleague_1 | 6 | 1/3 | 12.50 | -9.1% | 6.05 | stuck |
| 2026-11-24 21:30 | v5 | generated_track | 6 | 0/3 |  |  | 1.9 | off the road |
| 2026-11-24 21:31 | v5 | warren | 6 | 0/3 |  |  | 1.55 | off the road |
| 2026-11-24 21:32 | v5 | warehouse | 6 | 3/3 | 11.60 10.25 10.30 | +5.1% | 0 | finished |
| 2026-11-24 21:33 | v5 | mini_monaco | 6 | 3/3 | 19.20 18.45 18.40 | +10.8% | 0 | finished |
| 2026-11-25 00:31 | v56 | roboracingleague_1 | 0 | 3/3 | 14.90 13.90 13.85 | +0.7% | 0 | finished |
| 2026-11-25 00:32 | v56 | generated_track | 0 | 3/3 | 8.00 6.95 6.95 | +3.0% | 0 | finished |
| 2026-11-25 00:33 | v56 | warren | 0 | 3/3 | 12.05 10.65 10.60 | +1.0% | 0 | finished |
| 2026-11-25 00:33 | v56 | warehouse | 0 | 1/3 | 11.55 | +18.5% | 2.35 | stuck |
| 2026-11-25 00:34 | v56 | mini_monaco | 0 | 3/3 | 17.90 16.60 16.65 | +0.0% | 0 | finished |
| 2026-11-25 00:35 | v56 | roboracingleague_1 | 1 | 3/3 | 14.95 14.00 14.00 | +1.8% | 0 | finished |
| 2026-11-25 00:36 | v56 | generated_track | 1 | 3/3 | 8.05 7.00 7.00 | +3.7% | 0 | finished |
| 2026-11-25 00:36 | v56 | warren | 1 | 3/3 | 12.10 10.70 10.75 | +1.9% | 0 | finished |
| 2026-11-25 00:37 | v56 | warehouse | 1 | 1/3 | 11.55 | +18.5% | 6.35 | off the road |
| 2026-11-25 00:38 | v56 | mini_monaco | 1 | 3/3 | 18.10 16.80 16.80 | +1.2% | 0 | finished |
| 2026-11-25 00:39 | v56 | roboracingleague_1 | 2 | 3/3 | 15.05 14.05 14.05 | +2.2% | 0 | finished |
| 2026-11-25 00:39 | v56 | generated_track | 2 | 3/3 | 8.05 7.00 7.00 | +3.7% | 0 | finished |
| 2026-11-25 00:40 | v56 | warren | 2 | 3/3 | 12.15 10.80 10.80 | +2.9% | 0 | finished |
| 2026-11-25 00:41 | v56 | warehouse | 2 | 3/3 | 11.55 10.20 10.25 | +4.6% | 0 | finished |
| 2026-11-25 00:42 | v56 | mini_monaco | 2 | 3/3 | 18.45 17.30 17.30 | +4.2% | 0 | finished |
| 2026-11-25 00:43 | v56 | roboracingleague_1 | 3 | 3/3 | 15.10 14.20 14.20 | +3.3% | 0 | finished |
| 2026-11-25 00:43 | v56 | generated_track | 3 | 3/3 | 8.10 7.10 7.15 | +5.2% | 0 | finished |
| 2026-11-25 00:44 | v56 | warren | 3 | 3/3 | 12.25 10.90 10.95 | +3.8% | 0 | finished |
| 2026-11-25 00:45 | v56 | warehouse | 3 | 3/3 | 11.65 10.20 10.20 | +4.6% | 0 | finished |
| 2026-11-25 00:46 | v56 | mini_monaco | 3 | 3/3 | 18.65 17.55 17.55 | +5.7% | 0 | finished |
| 2026-11-25 00:47 | v56 | roboracingleague_1 | 4 | 3/3 | 15.25 14.35 14.40 | +4.4% | 0 | finished |
| 2026-11-25 00:47 | v56 | generated_track | 4 | 3/3 | 8.15 7.25 7.20 | +6.7% | 0 | finished |
| 2026-11-25 00:48 | v56 | warren | 4 | 3/3 | 12.35 11.05 11.05 | +5.2% | 0 | finished |
| 2026-11-25 00:49 | v56 | warehouse | 4 | 3/3 | 11.60 10.30 10.35 | +5.6% | 0 | finished |
| 2026-11-25 00:50 | v56 | mini_monaco | 4 | 3/3 | 19.05 18.00 18.10 | +8.4% | 0 | finished |
| 2026-11-25 00:51 | v56 | roboracingleague_1 | 5 | 3/3 | 15.35 14.60 14.50 | +5.5% | 0 | finished |
| 2026-11-25 00:51 | v56 | generated_track | 5 | 3/3 | 8.35 7.70 7.75 | +14.1% | 0 | finished |
| 2026-11-25 00:52 | v56 | warren | 5 | 3/3 | 12.45 11.20 11.20 | +6.7% | 0 | finished |
| 2026-11-25 00:54 | v56 | warehouse | 5 | 3/3 | 11.70 10.40 10.40 | +6.7% | 0 | finished |
| 2026-11-25 00:55 | v56 | mini_monaco | 5 | 3/3 | 19.30 18.30 18.25 | +9.9% | 0 | finished |
| 2026-11-25 00:56 | v56 | roboracingleague_1 | 6 | 3/3 | 15.55 14.70 14.80 | +6.9% | 0 | finished |
| 2026-11-25 00:57 | v56 | generated_track | 6 | 3/3 | 8.60 8.25 8.15 | +20.7% | 0 | finished |
| 2026-11-25 00:57 | v56 | warren | 6 | 3/3 | 12.55 11.40 11.35 | +8.1% | 0 | finished |
| 2026-11-25 00:58 | v56 | warehouse | 6 | 3/3 | 11.80 10.65 10.65 | +9.2% | 0 | finished |
| 2026-11-25 00:59 | v56 | mini_monaco | 6 | 3/3 | 19.80 18.80 18.75 | +13.0% | 0 | finished |
| 2026-11-25 01:19 | v5.3 | generated_track | 3 | 3/3 | 8.00 7.10 7.10 | +5.2% | 0 | finished |
| 2026-11-25 01:20 | v5.3 | warren | 3 | 3/3 | 12.20 10.80 10.85 | +2.9% | 0 | finished |
| 2026-11-25 01:21 | v5.3 | warehouse | 3 | 3/3 | 11.45 10.00 10.00 | +2.6% | 0 | finished |
| 2026-11-25 01:22 | v5.3 | mini_monaco | 3 | 3/3 | 18.20 17.05 17.05 | +2.7% | 0 | finished |
| 2026-11-25 01:23 | v5.3 | generated_track | 0 | 3/3 | 8.00 7.20 7.20 | +6.7% | 2.25 | finished |
| 2026-11-25 01:23 | v5.3 | warren | 0 | 3/3 | 12.05 10.60 10.65 | +1.0% | 0 | finished |
| 2026-11-25 01:24 | v5.3 | warehouse | 0 | 1/3 | 11.60 | +19.0% | 2.25 | stuck |
| 2026-11-25 01:25 | v5.3 | mini_monaco | 0 | 3/3 | 17.85 16.60 16.60 | +0.0% | 0 | finished |
| 2026-11-25 01:26 | v5.3 | roboracingleague_1 | 3 | 3/3 | 15.00 14.00 28.40 | +1.8% | 1.55 | finished |
| 2026-11-25 01:27 | v5.3 | roboracingleague_1 | 0 | 1/3 | 14.95 | +8.7% | 4.65 | stuck |
| 2026-11-25 01:28 | v5.3 | roboracingleague_1 | 1 | 2/3 | 14.90 13.95 | +1.5% | 5.75 | stuck |
| 2026-11-25 01:29 | v5.3 | generated_track | 1 | 2/3 | 8.00 7.15 | +5.9% | 3.5 | stuck |
| 2026-11-25 01:30 | v5.3 | warren | 1 | 3/3 | 12.10 10.65 10.70 | +1.4% | 0 | finished |
| 2026-11-25 01:31 | v5.3 | warehouse | 1 | 1/3 | 11.45 | +17.4% | 0 | stuck |
| 2026-11-25 01:33 | v5.3 | mini_monaco | 1 | 3/3 | 18.00 16.65 16.65 | +0.3% | 0 | finished |
| 2026-11-25 01:35 | v5.3 | roboracingleague_1 | 2 | 2/3 | 15.00 13.95 | +1.5% | 5.75 | stuck |
| 2026-11-25 01:35 | v5.3 | generated_track | 2 | 1/3 | 8.10 | +20.0% | 2.1 | off the road |
| 2026-11-25 01:36 | v5.3 | warren | 2 | 3/3 | 12.15 10.75 10.75 | +2.4% | 0 | finished |
| 2026-11-25 01:37 | v5.3 | warehouse | 2 | 1/3 | 11.50 | +17.9% | 1.4 | off the road |
| 2026-11-25 01:39 | v5.3 | mini_monaco | 2 | 3/3 | 18.05 16.95 16.95 | +2.1% | 0 | finished |
| 2026-11-25 01:41 | v5.3 | roboracingleague_1 | 4 | 3/3 | 15.10 57.50 14.05 | +2.2% | 4.3 | finished |
| 2026-11-25 01:42 | v5.3 | generated_track | 4 | 3/3 | 8.15 7.10 7.10 | +5.2% | 0 | finished |
| 2026-11-25 01:43 | v5.3 | warren | 4 | 3/3 | 12.30 10.90 10.95 | +3.8% | 0 | finished |
| 2026-11-25 01:44 | v5.3 | warehouse | 4 | 3/3 | 11.50 10.10 10.05 | +3.1% | 0 | finished |
| 2026-11-25 01:46 | v5.3 | mini_monaco | 4 | 3/3 | 18.55 17.50 17.50 | +5.4% | 0 | finished |
| 2026-11-25 01:48 | v5.3 | roboracingleague_1 | 5 | 3/3 | 15.20 14.20 14.20 | +3.3% | 0 | finished |
| 2026-11-25 01:48 | v5.3 | generated_track | 5 | 3/3 | 8.20 7.30 7.30 | +8.1% | 0 | finished |
| 2026-11-25 01:50 | v5.3 | warren | 5 | 3/3 | 12.35 11.10 11.10 | +5.7% | 0 | finished |
| 2026-11-25 01:51 | v5.3 | warehouse | 5 | 3/3 | 11.55 10.25 10.20 | +4.6% | 0 | finished |
| 2026-11-25 01:52 | v5.3 | mini_monaco | 5 | 3/3 | 18.75 17.55 17.60 | +5.7% | 0 | finished |
| 2026-11-25 01:54 | v5.3 | roboracingleague_1 | 6 | 3/3 | 15.35 14.35 14.40 | +4.4% | 0 | finished |
| 2026-11-25 01:55 | v5.3 | generated_track | 6 | 3/3 | 8.35 7.60 7.60 | +12.6% | 0 | finished |
| 2026-11-25 01:56 | v5.3 | warren | 6 | 3/3 | 12.45 11.25 11.20 | +6.7% | 0 | finished |
| 2026-11-25 01:57 | v5.3 | warehouse | 6 | 3/3 | 11.55 10.40 10.45 | +6.7% | 0 | finished |
| 2026-11-25 01:59 | v5.3 | mini_monaco | 6 | 3/3 | 19.20 18.25 18.20 | +9.6% | 0 | finished |
