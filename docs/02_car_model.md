# Car model

## v5: car model
The expert plans with a model of the car, the follower corrects with it, and the safety loss of v5.2 / v5.3 simulates
with it. "Optimal" is only as good as this model, so it is **measured in the simulator**, not assumed.

### 3.1 Current model (2026-11-22, all 5 tracks)

All numbers live in expert/sim_drive.py (old values in its comments); the network's copy is
in `v5/settings.py`.

| Part | Value | Meaning |
|---|---|---|
| Steering map | 1.342 1/m per unit; above 0.75 the gain drops to ×0.783; lock 1.25 1/m | curvature the car turns at for a steering command (+ = clockwise) |
| Planning curvature limit | 1.0 1/m (~80 % of the lock) | leaves steering in reserve for corrections in hairpins |
| Steering delay + lag | **0.125 s** pure delay + 0.02 s first-order lag | from command to the car reacting |
| Pedal delay | **0.10 s** | |
| Throttle | a = thr × (2.484 + 0.257 v − 0.111 v²) − drag | fades fast above 4 m/s: +0.4 m/s² at full throttle at 4.5–5 m/s |
| Drag | 0.304 + 0.085 v, + 0.122 × lateral acceleration | rolling + tyre scrub in corners |
| Brake | 4.22 m/s² per unit (brake and reverse throttle together) | |
| Slide | direction of travel = nose − 0.75° per m/s² of lateral acceleration | ~5° at 7 m/s²: the car points inward of where it goes |
| Grip | measured limit 7.1 m/s²; **planning 6.3** | reserve for corrections |
| Top speed (planning) | **5.3 m/s** | with this throttle curve the car can't pass ~5.25 |
| Braking in corners | the brake limit shrinks with cornering (0.76 per m/s²; warehouse and mini_monaco 1.1) | braking while turning makes the car slide in |

### 3.2 Why it was re-measured

The first model was identified on roboracingleague_1 only (`sysid/sysid.py`, `sysid/sysid_track.py`), where the car
never goes faster than 4.5 m/s. On every other track the best expert drove **6–7 % slower than its own plan**, strayed
up to 0.46 m from its line, and steered twice as jerkily as the plan.

**What the recorded driving showed** (all 5 tracks, ~190,000 frames, no new driving). `sysid/model_check.py` compares,
frame by frame, what the old model predicts from the commands sent with what the car did:

| Finding | Measured | The old model said |
|---|---|---|
| **Acceleration at high speed** | full throttle at 4.5–5 m/s: **+0.39 m/s²** | +0.53 to +0.89 |
| **Delay** from a command to the car reacting | steering **0.125 s**, pedal **0.10 s** | 0.05 s + 0.05 s lag |
| **The car slides** in corners: it travels outward of where its nose points | **−0.75° per m/s²** of cornering (≈5° at 7 m/s²) | no slide |
| Turning per unit of steering | 1.34 (1/m), lock 1.26 | 1.27, lock 1.10 |
| One model for all tracks? | yes: fitting a track on its own improves it by < 0.4 cm in 0.5 s | — |

![full-throttle acceleration](img/v5_car_model_accel.png)
![the slide](img/v5_car_model_slide.png)

**Why this made the experts wiggle and drift:**
- the **planner** asked for acceleration the car doesn't have above 4 m/s, so the car fell behind the plan's speed
  (warren: 0.3 m/s short) and the lap was slower than planned;
- the **follower** steered by comparing the nose direction with the line; in a corner the nose points ~5° inward of
  where the car is going, so every corner got a wrong correction;
- the follower's corrections were timed for 0.1 s of delay; the real 0.145 s made them late, so they overshot:
  warren's steering weaved at **1.6 Hz** (64 % of its correction power).

### 3.3 The new model and how it was fitted

| | Old | New | How it was fitted |
|---|---|---|---|
| steering: curvature per unit, lock | 1.27, 1.10 1/m | **1.342, 1.26** | `fit_model.py`: replay recorded commands, predict the car 0.25 / 0.5 s ahead |
| steering delay + lag | 0.05 + 0.05 s | **0.125 s + 0.02 s** | same, delay on a grid (0–0.15 s) |
| pedal delay | 0.05 s | **0.10 s** | grid; `fit_longitudinal.py` agrees (2 frames) |
| full-throttle push | 2.765 (1 − v/12.63) | **2.484 + 0.257 v − 0.111 v²** (fades fast above 4 m/s) | `fit_longitudinal.py`, frame by frame |
| drag | 0.064 + 0.143 v | **0.304 + 0.085 v** (+ 0.122 × lateral accel) | same |
| brake | 5.2 | **4.22** | same |
| slide | none | **travel = nose − 0.75° × lateral accel** | heading vs direction of travel from positions |
| top speed for planning | 6.0 m/s | **5.3 m/s** (the car can't pass ~5.25) | from the throttle curve |

Prediction error 0.5 s ahead, median over 2,500 recorded moments per track:

| Track | Old model: position / speed | New model: position / speed |
|---|---|---|
| roboracingleague_1 | 5.3 cm / 0.10 m/s | 4.0 cm / 0.04 m/s |
| generated_track | 5.1 cm / 0.09 m/s | 2.7 cm / 0.02 m/s |
| warren | 5.3 cm / 0.07 m/s | 2.9 cm / 0.02 m/s |
| warehouse | 5.6 cm / 0.07 m/s | 2.9 cm / 0.03 m/s |
| mini_monaco | 5.4 cm / 0.08 m/s | 3.1 cm / 0.03 m/s |

**The tools** (sysid/):

| Tool | What it does |
|---|---|
| model_check.py | replays recorded commands through the model, compares with what the car did → `simdata/model_check.npz` |
| fit_model.py | fits steering map, delay and lag → `simdata/car_model_fit.json` |
| fit_longitudinal.py | throttle, drag, brake and cornering drag, frame by frame (pedal 2 frames late) |
| closed_loop_sim.py | the follower driving the fitted model offline, to tune its gains before going live |
| expert_live_check.py | the expert live on each track: lap, distance from its line, smoothness |
| `sysid.py`, `sysid_track.py`, `record_track.py`, `refit.py` | the first identification (October 2026, roboracingleague_1) |

### 3.4 Fixing the expert with it: five live rounds

The new model alone is not enough: the follower also had to change (04_expert.md). The follower now:
- uses the **direction of travel** (nose + the slide, estimated from the line's curvature and the speed);
- looks ahead by the delay, for steering and pedal;
- judges its distance from the line **where the car will be when the command takes effect**.

**Round 1** (first version of the new model; 3 laps per track):

| Track | Old expert lap | New expert lap | New plan | Furthest from its line: old → new |
|---|---|---|---|---|
| roboracingleague_1 | 13.75 s | **13.55 s** | 13.71 s | 0.14 → 0.14 m |
| generated_track | 6.90 s | **6.75–6.8 s** | 6.73 s | 0.32 → **0.066 m** |
| warren | 10.65 s | **10.45–10.5 s** | 10.21 s | 0.17 → **0.064 m** |
| warehouse | 10.00 s | **9.75–9.8 s** | 9.67 s | 0.30 → **0.064 m** |

Faster and 3–5 times closer to its line. Left: warren 2.6 % slower than its plan (the throttle was still too
optimistic above 4 m/s, fixed above), and steering still 1.5–2.5 times jerkier than the plan (the 1.6 Hz weave).

**Round 2: correction strength, tuned in simulation** on the fitted model (`closed_loop_sim.py`). Furthest from the line
/ steering change per frame:

| Gains (line error / heading error) | generated_track | roboracingleague_1 | mini_monaco | warren |
|---|---|---|---|---|
| 1.5 / 1.5 (old) | 0.095 m / 0.034 | 0.086 m / 0.073 | 0.053 m / 0.049 | 0.144 m / 0.0375 |
| **1.0 / 1.0 (chosen)** | 0.099 m / **0.026** | 0.091 m / **0.057** | 0.051 m / **0.035** | **0.049 m / 0.019** |
| 0.5 / 0.5 | 0.140 m / 0.023 | 0.143 m / 0.047 | 0.110 m / 0.026 | 0.062 m / 0.012 |

1.0 / 1.0 is as close to the line as before, with 20–50 % calmer steering and no weave on warren. The old gains were too
strong for the real delay.

Line solving with the new model: generated_track and warehouse failed as "infeasible", because the planner still
allowed 6 m/s, above what the corrected throttle can reach. Fixes:
- planning cap 5.3 m/s;
- the solver retries from slower starting speeds (`driver.MinTimeLine`).

Round 2 live found two more model errors:
1. **roboracingleague_1's hairpins were planned at the steering limit** (1.12), and the steering saturated
   (0.96–1.0), leaving nothing for corrections. At 2.5–3.5 m/s, full lock only gives 1.02–1.07 (grip runs out).
   → **planning limit 1.12 → 1.00**, so there is always steering left.
2. **Braking while cornering.** The car **can** brake almost fully in a corner, but it doesn't stay stable doing it.
   Extra slide beyond the normal one (nose turning into the corner = the start of a spin):

   | Cornering (m/s²) | no brake: mean / worst 5 % | brake 0.2–0.5 | brake > 0.5 |
   |---|---|---|---|
   | 2–4 | −0.2° / 2.0° | −1.1° / 3.3° | −0.4° / 2.4° |
   | 4–6 | −0.2° / 2.7° | −1.4° / **13.6°** | −3.3° / **11.7°** |
   | 6–8 | −0.2° / 3.1° | −2.5° / 6.5° | −2.1° / 7.1° |

**Round 3** tried a looser braking rule (full brake up to 2.5 m/s² of cornering, fading to zero at 4.5). It was worse:
- the follower judged the cornering from its own speed: a car a little late is a little fast, so braking was forbidden,
  so it got faster still, reaching corners 0.9–1.4 m/s too fast. → fixed: the follower may brake as much as **the plan
  allows at that spot**.
- even then, warehouse crashed in lap 2 (braking 0.97 while turning in).
- **tried and rejected:** the slide measured from the car's motion instead of the formula. Live it was much worse
  (warehouse 0 laps): the step-to-step motion in this simulator's telemetry is too noisy. Kept as an option
  (`MEASURED_SLIDE = False`).
- → **the old cautious braking rule came back** (0.76; mini_monaco 1.1). Everything else that helped stayed.

**Round 4** (cautious braking rule back, fresh simulator, all 5 tracks):

| Track | Old expert lap | **Round 4 lap** | Plan | vs plan | Furthest from line: old → **round 4** | Steering change sent: old → **round 4** (plan) |
|---|---|---|---|---|---|---|
| roboracingleague_1 | 13.75 s | 13.55–13.6 s | 13.88 s | −2.2 % | 0.14 → 0.19 m (centre 2.8 cm over the line) | 0.056 → 0.052 (0.036) |
| generated_track | 6.90 s | 6.75–6.8 s | 6.75 s | +0.4 % | 0.32 → **0.11 m** | 0.030 → 0.025 (0.019) |
| warren | 10.65 s | 10.5 s | 10.37 s | +1.2 % | 0.17 → **0.086 m** | 0.018 → 0.015 (0.009) |
| warehouse | 10.00 s | 9.75–9.8 s | 9.77 s | **+0.0 %** | 0.30 → **0.067 m** | 0.026 → 0.022 (0.017) |
| mini_monaco | 16.60 s | 16.6 s | 16.97 s | −2.2 % | 0.26 → **0.155 m** | 0.034 → 0.036 (0.023) |

**Round 5: the roboracingleague_1 hairpins.** The errors sat in every hairpin and S-bend with the speed matching the
plan, yet the lap was 2–3 % faster than planned: the car turned in early. More grip in reserve changed nothing. **The
follower looked too far ahead:**

| Look-ahead | Lap | vs plan | Furthest from line (mean) | Closest to the painted line |
|---|---|---|---|---|
| 0.19 s | 13.6 s | −1.8 % | 0.296 m (0.089) | −0.111 m (over) |
| 0.145 s (round 4) | 13.55 s | −2.2 % | 0.191 m (0.055) | −0.028 m (over) |
| 0.10 s | 13.65–13.7 s | −1.5 % | 0.071 m (0.027) | +0.052 m |
| **0.075 s** | **13.8 s** | **−0.6 %** | **0.069 m (0.021)** | **+0.077 m** |
| 0.05 s | 13.95 s | +0.5 % | 0.116 m (0.035) | +0.102 m |

On the other tracks the short look-ahead was **worse**:

| Track (typical speed) | 0.075 s | 0.10 s | 0.145 s |
|---|---|---|---|
| roboracingleague_1 (2.5–4.4 m/s) | **0.069 m** | 0.071 m | 0.191 m |
| mini_monaco (3–5 m/s, hairpins) | **0.098 m** | 0.106 m | 0.155 m |
| warehouse (3–5 m/s) | 0.163 m | 0.120 m | **0.067 m** |
| warren (4.4–5.2 m/s) | 0.151 m | 0.129 m | **0.086 m** |
| generated_track (3.3–4.8 m/s) | 0.343 m | 0.252 m | **0.112 m** |

→ **the look-ahead grows with speed**: 0.075 s up to 2.8 m/s, 0.145 s from 4.3 m/s, linear in between (`lag_at()` in
`drive_sequence.py`). In slow, tight hairpins the curve changes much faster per second than on a fast sweeper.

**Round 5 result, all 5 tracks:**

| Track | Lap | Plan | vs plan | Furthest from line: old → **now** (mean) | Closest to the painted line | Steering change sent / plan |
|---|---|---|---|---|---|---|
| roboracingleague_1 | 13.75 s | 13.88 s | −0.9 % | 0.14 → **0.061 m** (0.020) | 7.3 cm | 0.050 / 0.036 |
| generated_track | 6.75 s | 6.75 s | +0.0 % | 0.32 → **0.116 m** (0.037) | 5.8 cm | 0.025 / 0.019 |
| warren | 10.5 s | 10.37 s | +1.2 % | 0.17 → **0.101 m** (0.039) | 3.7 cm | 0.016 / 0.009 |
| warehouse | 9.75–9.8 s | 9.77 s | +0.0 % | 0.30 → **0.065 m** (0.026) | 8.4 cm | 0.022 / 0.017 |
| mini_monaco | 16.6 s | 16.97 s | −2.0 % | 0.26 → **0.096 m** (0.035) | 13.6 cm | 0.034 / 0.021 |

The best expert now drives its own plan within −2…+1.2 %, 2–5× closer to its line, with the car's centre always inside
the painted line. **This is the expert the v5 family was solved with and the v5 data was recorded with.**

### 3.5 Under recording load

Recording streams 384 px PNG pictures, sometimes from two simulators at once, and the follower was tuned without the
camera. With the camera on, warehouse's best expert went over the line, and inside the recorder it crashed in lap 2 in
4 of 4 tries:
- the first hard corner was reached at 5.1 m/s, braking (pedal −0.53) while the line was already turning
  (~4.4 m/s² of cornering);
- the nose rotated 52° from the track direction with small steering (a slide), the follower countersteered, and the
  car slid into the outside edge.

→ **warehouse plans with the stricter braking rule `brake_lat` 1.1** (braking done before turn-in, as mini_monaco), and
its best line and family were re-solved. Since then the recorder itself checks every track under recording
conditions: best's clean laps must pass, or the track is skipped and logged.

### 3.6 Where the model is used

| Use | Where |
|---|---|
| Planning the minimum-time line and the slower lines | `expert/driver.py` `MinTimeLine`, `expert/expert_family.py` |
| The follower's look-ahead, slide correction and brake limit | `expert/drive_sequence.py` |
| Safety loss A: rolling the network's own commands forward 0.5 s | `v5/loss.py` (constants in `v5/settings.py`) |
| The validation "off-road" check | same rollout |

## v6: car model
**The question.** The fitted car model (`sysid/`, `expert/sim_drive.py`) is the simulator's car rebuilt in code. It is
used for every offline check, such as the recovery limits (`code/v6/research/recovery_limits_gpu.py`).
It says the car's path answers a steering command **0.125 s** later, at every speed.

In that model the experts leave the road on 7 slow v6 roads with quick S-bends: chain1, chain2, mix7, mix30, mix39,
tight2 and tight4. But in the real simulator the 6 % expert drove a lap of chain1 without leaving the road (study 1,
`v5/explain_out/swap_runs.csv`). So either the model is wrong at low speed, or the live lap was luck.

### 1. Replaying live moments (`v6/research/slow_speed_model.py`)

The same test the car model was fitted with (`sysid/fit_model.py`):
- take a moment from a live recording, feed the model the commands that were really sent, and see where it puts the car
  0.5 s later compared with where the car really was;
- use 73,000 moments from the v5 recordings (5 tracks), split by speed;
- in each speed band, find the steering delay that fits best.

![delay vs speed](img/v6_v6_slow_delay.png)

| Speed (m/s) | Best delay | Error today | Error with the best delay | Same in S-bend flips: today → best |
|---|---|---|---|---|
| below 2 | 0 s | 4.1 cm | 2.3 cm | 8.1 → 2.4 cm |
| 2–2.5 | 0.025 s | 5.9 cm | 2.0 cm | 8.5 → 2.4 cm |
| 2.5–3 | 0.05 s | 5.5 cm | 3.0 cm | 12.2 → 3.8 cm |
| 3–3.5 | 0.075 s | 4.3 cm | 3.4 cm | 12.0 → 5.2 cm |
| 3.5–4 | 0.10 s | 4.2 cm | 3.8 cm | 7.5 → 5.6 cm |
| 4 and above | 0.125 s (today's) | 3.6 cm | 3.6 cm | 7.1 → 4.8 cm |

- **The same pattern on each of the 5 tracks separately,** so it is not one track's hairpins.
- **The simple rule** delay = 0.05 × (speed − 1.75), kept between 0 and 0.125 s, follows the table.
- **The steering itself is not slower:** the simulator's reported wheel angle follows the command one frame later at
  every speed. What changes with speed is how soon the car's **path** follows.
- **Why the old fit missed it:** most moments in the data are at 3.5 m/s and above, where 0.125 s is right.

### 2. Does it reproduce what we measured live? (`v6/research/slow_speed_closed_loop.py`)

This is a check the model was never fitted on. In round 4 it was measured live how far the best
expert drifts from its line with 3 follower look-aheads (0.075 / 0.10 / 0.145 s) on the 5 tracks. Here the same follower
drives 3 laps of each track in the car model, once with today's delay and once with the speed-dependent one.

![closed loop vs live](img/v6_v6_slow_closed_loop.png)

| Track | Live (round 4) | Today's model | Speed-dependent model |
|---|---|---|---|
| roboracingleague_1 | 0.07 / 0.07 / 0.19 m | 0.52 / 0.32 / 0.11 m | **0.11 / 0.08 / 0.14 m** |
| warehouse | 0.16 / 0.12 / 0.07 m | 0.22 / 0.21 / 0.21 m | **0.16 / 0.11 / 0.06 m** |
| mini_monaco | 0.10 / 0.11 / 0.16 m | 0.49 / 0.32 / 0.17 m | 0.18 / 0.13 / 0.05 m |
| warren | 0.15 / 0.13 / 0.09 m | 0.31 / 0.21 / 0.05 m | 0.31 / 0.21 / 0.05 m |
| generated_track | 0.34 / 0.25 / 0.11 m | 0.53 / 0.41 / 0.14 m | 0.54 / 0.43 / 0.13 m |

- **Today's model is badly wrong with the short look-ahead on the slow tracks.** For example, on roboracingleague_1 it
  predicts 0.52 m where live was 0.07 m. That is why it says the live-tuned follower can't drive slow S-bends.
- **The speed-dependent model is much closer** on roboracingleague_1 and warehouse.
- **Warren and generated_track are fast,** so both models give the same result there.
- **It is not perfect:** on mini_monaco it still says the long look-ahead is best, while live the short one won.
  - Possible reason: round 4 used older lines and an older follower, and mini_monaco has its own settings (less grip,
    curvature limit).

### 3. The slow v6 roads with the speed-dependent model

Live-tuned follower, every expert, 3 laps from 3 different starts:

| Road | Exits, today's model | Exits, speed-dependent model |
|---|---|---|
| chain1 | 30 of 30 | 0 of 30 |
| chain2 | 30 of 30 | 0 of 30 |
| mix7 | 12 of 30 | 1 of 30 |
| mix30 | 19 of 30 | 0 of 30 |
| mix39 | 14 of 30 | 0 of 30 |
| tight2 | 3 of 30 | 0 of 30 |
| tight4 | 27 of 30 | 0 of 30 |

The live chain1 lap fits this: with the speed-dependent delay, chain1 is drivable.

### 4. What would change

Only the **offline car model**, mainly the recovery limits and other offline checks. These do **not** change:
- the live follower;
- the planned lines (the solver plans with the steering lag only, no delay);
- the recorder, which simply drives the simulator.

### 5. The live check (option C, 2026-11-30)

The 4 % expert (smooth4) drove one lap of tight4 in the simulator, with a safety stop at 3 wheels over the line (never
needed). Command: `v6/drive_v6.py --scene loop_v6_tight4 --pct 4 --swap both --stop-wheels 3`. Saved drive:
`v6/roads/explain_runs/live_check/tight4_smooth4.npz`. Comparison: `v6/research/slow_speed_live_check.py`.

| | Furthest from its line | Most wheels over |
|---|---|---|
| **Live** | **0.14 m** (mean 0.06) | **2: clean lap, 13.25 s** |
| Today's model | 0.43 m | 4: leaves the road from all 3 starts |
| Speed-dependent model | 0.05 m | 2 |

The speed-dependent model gets the result right. It is a little optimistic (0.05 m against 0.14 m live); the
recorder uses only 90 % of each limit.

**Decision (2026-11-30): C, then A.** The live check confirmed the speed-dependent delay. It is now the offline car
model: `sim_drive.d_steer_at(v)`, used by `sysid/closed_loop_sim.py`, `recovery_edge_favor.py` and
`recovery_limits_gpu.py`. The recovery limits were rerun with it. The live follower is unchanged.

### 6. Safety margin: never optimistic, as close to neutral as possible

Principle: a slightly pessimistic model is preferred to an equally optimistic one, iterating towards the pessimistic model closest to neutral.

**Measured** (`v6/research/model_margin_calibration.py`): 128 real recoveries from the v5 recordings, driven live by the
best expert (97 edge, 31 fast), replayed in the car model from the same start. "Error" means how much wider the real car
went than the model said:

| | typical error | worst error |
|---|---|---|
| edge | +0.01 m | **0.110 m** |
| fast | +0.05 m | **0.182 m** |

**Iterations:**
1. **A better car model?** 27 settings were tried: the slope and start of the delay rule, and grip 6.5 / 7.11 / 7.7. The best
   one only saves 1–2 cm of caution. It contradicts the large fit (grip 6.5 instead of 7.11), and one single recovery
   decides it. That is noise, so the model is kept.
2. **A margin that shrinks for wide predictions** (real ≤ a × model + b)? On recoveries it was not fitted on, it was
   too optimistic in 2 cases, by up to 4 cm. Rejected.
3. **A margin fitted to the cases that decide a limit** (the model predicting the car right at the moved-in line)? I
   scanned it from 0 upwards. The lowest value that is never optimistic for those cases is the worst error itself.

4. **Plain line-following doesn't need the recovery margin.** With 0.12 m applied everywhere, the experts "left the
   road" from 289 unpushed starts, because their lines already run 0.12 m inside the paint. On 72 real clean stretches
   (the expert following its line, `model_margin_clean.py`), the real car was wider than the model by 0.009 m
   typically and **0.066 m** at worst, and never had more than 2 wheels over.
5. **Does the start of a push need the margin?** (`model_margin_start.py`) Yes. Even when the model says the car goes
   straight back from its start, the real car went up to 0.11 m (edge) / 0.18 m (fast) further out first.
6. **Comparing at each moment, or at each place, instead of at the widest point?** (`model_margin_time.py`) That gave
   0.24 m / 0.35 m, because it also counts *where along a bend* the car swings. Staying on the road depends only on
   the widest point, so this was rejected as over-pessimistic.

**Result (superseded on 2026-12-01 by section 7):** every limit was computed against the painted line moved **in**
by the measured worst error (0.07 m following its line, 0.12 m edge, 0.19 m fast), one limit per road × expert.
Section 7 changes the delay rule, so the margins become 0.07 / 0.14 / 0.18 m, and the limits become per point.

**Caveat:** fast rests on 31 recoveries from 2 tracks only (edge: 97 recoveries, all 5 tracks).

### 7. Re-verification of every assumption (2026-12-01)

Principle: every assumption is re-verified concretely. Each item was checked against real drives or the
code itself. ✅ = it held, ❌ = it failed and was fixed.

| # | Assumption | How it was checked | Result |
|---|---|---|---|
| 1 | The limits test makes the same starts as the recorder | Code read, then `recovery_verify.py`: the recorder's largest setups at **every** point, from its real start conditions | ❌ **16,174 of 643,146 starts unsafe.** Only 51 % of road × expert × setup were safe everywhere. Causes: 24 tested points instead of all; start speed (real driving: up to +0.27 m/s over the plan, p99); fast teleports keep a heading up to 4° off; fast hand-overs start on the **best** expert's line. → fixed below |
| 2 | The fixed position search never picks a wrong road point | `locate_check.py`: every line of every road and track, on it and pushed 0.3 m either side | ✅ always within 0.10 m of the true nearest point (half a grid step) |
| 3 | The low-speed delay rule also holds on the v6 roads | `slow_speed_model_v6.py`: replay of 18,000 live moments on v6 roads | ❌ between 2 and 3.5 m/s it was 0.025 s too short (optimistic). → the rule became **0.05 × (speed − 1.25)**, kept between 0 and 0.125 s, never shorter than the best fit on either data set. Live tight4 lap: real 0.137 m off its line, model 0.133 m (the first rule said 0.05 m) |
| 4 | The 0.07 m following margin also holds on the v6 roads | `model_margin_clean_v6.py`: 15 live laps of experts alone on v6 roads, widest point | ✅ worst 0.061 m wider than the model |
| 5 | Painted lines and planned lines agree | every training road | ✅ paint exactly at the planned width; no line closer than 0.12 m to it |
| 6 | The batched simulator copy equals the real follower | the copies' own check | ✅ only wheels grazing the line, within ~1 cm, in both directions |
| 7 | Every expert drives plain laps safely | `expert_laps_audit.py` | ❌ 25 of 980 pairs go 3+ wheels over → refused, then fixed by a planning grip per road (section 9): **0 refused** |
| – | Noise during recoveries is covered | the v5 and v6 noise code compared | ✅ identical code, so the measured margins include it |
| – | The telemetry velocity's meaning | v5 recordings | ❌ it is in the **car's** frame (forward, sideways), not the world frame. Found while writing the braking test; the slide = atan2(sideways, forward) |

**Margins with the new delay rule** (`model_margin_calibration.py` with `MM_CURRENT=1`, `model_margin_clean.py`):

| Car's state | Worst measured | Margin |
|---|---|---|
| following its line | 0.066 m | **0.07 m** |
| pushed off it, edge | 0.135 m | **0.14 m** |
| pushed off it, fast | 0.171 m | **0.18 m** |

**The limits are now computed exactly as the recorder works** (`recovery_limits_gpu.py`):
- every eligible point, both sides;
- edge starts at the plan **+0.27 m/s**;
- fast: teleports at −4 / 0 / +4°, and hand-overs from the best expert's line.

Required "safe at every point" for a whole road × expert, almost nothing was left: one bad spot anywhere forbade the
whole lap. So the limits are now **per point** (`roads/recovery_limits/<road>.npz`). The recorder looks up the size
for the exact point where it is about to push, taking the smallest of that point and its two neighbours:

Final limits (after all the fixes below and the per-road grip of section 9; no expert refused, all 830 training pairs):

| Setup | Pairs with usable points | Usable points per pair (average) |
|---|---|---|
| edge, straight nose | 830 / 830 | 257 |
| edge, 4° | 830 / 830 | 184 |
| edge, 8° | 826 / 830 | 113 |
| fast | 671 / 671 (the pairs that have fast setups) | 82 |

**Recorder guards added** (`recording/record_v6.py`):
- **edge:** pushes only when the car is at most **0.27 m/s** over its plan (`EDGE_DV_MAX`), and never at a point whose
  limit is too small;
- **fast:** the allowed excess is checked at the exact teleport or hand-over point.

**More real start conditions** found while re-checking, now built into the limits:
- **travel direction:** before a push the car travels up to **4.5°** off its line (p99 of real driving at gentle
  points). The teleport keeps that direction, so edge starts add 4.5° outwards, and the recorder only pushes when the
  car is within it (`EDGE_TRAVEL_MAX`);
- **teleport landing** (live, `checks/teleport_check.py`, 30 teleports on mix3): the car lands up to **0.042 m**
  further out than asked, once one frame of driving is removed (it also keeps its speed: +0.01 m/s median). The limits
  start every push **0.045 m** further out; fast teleports at −0.045 / 0 / +0.045 m.

**Experts refused** (`expert_laps_audit.py`: 980 road × expert pairs, 3 laps from 3 starts each): 25 pairs on 10 roads
go 3+ wheels over in plain laps once the line is moved in by the following margin. They are listed in
`v6/roads/unsafe_experts.json`; the recorder drops them and logs it (it refuses to start without the file). On 5 roads
(mix7, mix10, mix27, mix39, mix40) this includes **best** itself, so fast hand-overs (C) were off there. **Fixed in section 9**: the list is now empty.

**Acceptance test** (`recovery_verify.py`): independent of how the limits were made. It draws setups exactly as the
recorder does (sizes, angles, excess speed, at every point it may push) from the worst real starts, and every one must
keep ≤ 2 wheels over and get back to its line. Rounds:

| Round | Unsafe | Cause | Fix |
|---|---|---|---|
| 1 (pair-level limits) | 16,174 of 643,146 | see item 1 | real start conditions, per-point limits |
| 2 | 144 of 1,298,268 | edge sizes below 0.10 m never tested; safety is **not** monotone in size (a bigger push can be safe where a smaller one is not); verdicts flipping within ±5 mm | sizes tested from 0.05 m on a finer grid, and the recorder pushes **only** those sizes (`EDGE_SIZES`); the limits move the line in 1 cm more (`NUM_TOL`) |
| 3 | 3 of 1,286,545 | fast only, ≤ 2 wheels, ended 2–3 mm past the 0.15 m "back" mark. The fast excess is not a chosen size (car speed − plan), and how far off the car ends rises and falls with it between the 0.1 m/s test steps | fast tested every 0.05 m/s; the limits require "back" 1 cm / 0.01 m/s tighter (`BACK_TOL`); teleport landing 0.045 m |
| 4 | 0 of 1,236,584 | — | — |
| **5 (after the per-road grip, section 9)** | **0 of 1,285,197** | — | — |

### 8. Which braking makes the car slide? (live, 2026-12-01, `checks/braking_slide.py`)

The best expert drives a wide v6 road. At a chosen moment one braking strategy replaces
its pedal for 0.6–0.8 s; the expert keeps steering, then drives alone again until it is back on its line.

**Strategies:**
- brake alone, reverse throttle alone, or both together (the expert's own way);
- strength 0.3 / 0.6 / 1.0;
- applied at once or ramped up over 0.3 s;
- plus coast and the expert's own pedal, as controls.

**Situations:** straight; steady corner at 2–4, 4–6 and 5–6 m/s² of cornering; **turn-in** (the bend tightening
ahead). Roads: mix3, mix54, mix55 (wide, best expert safe). Measured: the slide = nose against direction of travel,
minus the normal −0.75° per m/s².

![braking slide](img/v6_v6_braking_slide.png)

| Condition | Braking trials | Slides over 6° |
|---|---|---|
| default camera, corners and turn-in up to 6 m/s² (+51 straight-line trials) | 179 (+51) | **0** (worst 4.2°) |
| **recording camera on** (384 px pictures streamed), mix55 corners and turn-in | 23 | **3**: a **47.6° spin off the road** (brake + reverse throttle 0.6, in a 5 m/s² corner), and 6.5° / 6.8° (brake alone 0.3 / 0.6, 4.5–5 m/s²) |

- **Same road, same corner, same cornering, camera off** (the careful ladder, mildest strategy first, 5.2–6.0 m/s²):
  nothing slides. Full brake + reverse throttle reached 4.1 m/s² of braking with only 2.1° of extra slide.
- **The camera does not change plain driving:** without test braking, the slide is the same with and without it at
  every cornering level (95th percentile within 0.3°).
- **Braking power on these roads** (when held 0.6–0.8 s): both together 4.7–4.9 m/s² at full; brake alone 3.2–3.3;
  reverse throttle alone 2.6–2.7; coast 1.0. The same order as the straight test (`checks/brake_check.py`).

**So:** what makes the car slide is **braking hard in a fast corner while the recording camera is streaming**. That is
both how the data is recorded and how a model drives (from the pictures), and it matches every slide seen before (the
warehouse spin during recording, run1's corner slide). Without that load, no braking strategy slid. Brake alone or
reverse alone is not safer than both together: the brake-alone trials slid too with the camera on.

**What this means for v6:**
- **The experts' plans already respect it:** braking fades from full at 2.5 m/s² of cornering to none at 4.5 m/s²
  (`BRAKE_FADE`), and the follower obeys the same limit.
- **The recorder's noise never adds braking in braking zones** (only pushes that brake less).
- **The learned model must not brake hard in fast corners.** Something to check in the v6 driving tests: braking per
  cornering level, model against expert.
- **Open:** why the camera matters (physics under rendering load?). Only 23 camera-on trials (a spin ends a test); the
  stops were kept strict on purpose.

### 9. The refused experts, fixed: a planning grip per road (2026-12-01, `v6/grip_fit.py`)

**The problem.** Section 7 refused 25 experts on 10 roads: in plain laps (no push) they go 3–4 wheels over in the car
model. On 5 of those roads that included **best**.

**Where and why** (`v6/research/expert_offline_where.py`, a frame-by-frame lap trace). Every refused expert fails in
the **same kind of place**: a quick S-bend (radius ~2 m, curvature flipping sign within ~1.5 m) taken at 3.2–4.2 m/s.
Only the fastest lines of a road fail there; the slower experts of the same road pass.

![mix27 S-bend](img/v6_v6_grip_sbend.png)

- The line solver models the steering **lag** but not the steering **dead time** (up to 0.125 s, ~0.5 m of travel
  at 4 m/s). So the car's curvature (orange) flips ~0.7 m **after** the line's (blue).
- These lines plan the bend at the planning grip (6.3 m/s²). The car's real limit is 7.11 m/s², and through the second
  bend the car sits **on** it (dashed): steering harder does nothing, so the 0.45 m it lost is never made up and it
  runs wide (red: 3–4 wheels over).
- The slower smooth3 enters slower, loses less, and stays under the line.
- mix7 is a **slalom** (curvature +0.35 / −0.31 every ~2.5 m): the same lag adds up switch after switch.

**The fix: one rule per road.** Plan the road's whole family (best and every expert) with the **largest grip at which
every expert drives clean plain laps** (≤ 2 wheels over the paint moved in by 0.07 m, 3 laps from 3 starts). The grip
goes down from 6.3 in steps of 0.15; per step: best alone first (it is the hardest), then the whole family re-solved
exactly as it was first built (1–8 % within 0.3 points, the safe expert), then every expert checked. The grip is a
per-road setting in `simdata/geometry.json` (`"expert": {"mu_g": ...}`), the same one mini_monaco already used, so
the recorder and every tool pick it up. Old lines are kept in `simdata/grip_fit_backup/`.

| Road | Planning grip (m/s²) | Best lap before → after |
|---|---|---|
| mix38 (held out) | 6.15 | 9.73 → 9.80 s (+0.7 %) |
| mix71 (held out) | 6.15 | 10.08 → 10.15 s (+0.6 %) |
| mix27 | 6.0 | 15.61 → 15.81 s (+1.3 %) |
| mix40 | 6.0 | 11.24 → 11.37 s (+1.1 %) |
| mix69 | 6.0 | 9.22 → 9.31 s (+1.0 %) |
| mix8 (held out) | 6.0 | 12.02 → 12.21 s (+1.6 %) |
| mix10 | 5.85 | 8.52 → 8.72 s (+2.4 %) |
| mix30 | 5.85 | 16.69 → 17.03 s (+2.0 %) |
| mix39 | 5.7 | 10.85 → 11.16 s (+2.8 %) |
| mix7 (slalom) | 5.1 | 11.00 → 11.68 s (+6.1 %) |

All other roads keep 6.3. The refusal list (`v6/roads/unsafe_experts.json`) is now written by
`expert_laps_audit.py` itself (it was hand-made before).

**Result after the grip fit** (all three re-run on the new lines):
- `expert_laps_audit.py` on all 98 roads (980 pairs): **0 refused**; `unsafe_experts.json` is empty.
- Safety limits (`recovery_limits_gpu.py`): every one of the 830 training pairs gets limits (before: 809).
- Acceptance test (`recovery_verify.py`): **0 unsafe of 1,285,197** setups drawn as the recorder draws them.

### 10. mix11 best goes out live (2026-12-01, `checks/live_expert_laps.py`)

The only one of 830 lines that went out in the live check (v6_experts.md, "Live check of every expert"). The car model
says this line is clean (`expert_laps_audit.py`); live it went 3 wheels over at s 45.6 m on lap 1. No simulator freeze
happened in that lap, so this is a real difference between the car model and the simulator.

![mix11 bend](img/v6_v6_live_mix11.png)

- **Where.** A long left bend, s 40–44.7 m, about 5 m of steady cornering at 4.8 m/s. The line plans it at up to
  **6.4 m/s²** of cornering, the planning grip (6.3).
- **What the car does.** It steers more than the geometry needs (−0.29 to −0.34), yet drifts outward to **0.41 m**
  from its line, while its speed falls below the plan (4.86 → 4.16 m/s). That is the tyres saturating (understeer),
  not a steering mistake or a late reaction.
- **The other lines.** The faster the line, the further it drifts there: smooth1 0.27 m, smooth4 0.15 m, the slower ones
  less. All 9 stayed at ≤ 2 wheels.
- **Different from section 9.** Those failures were quick S-bends (the steering dead time adding up). This is one long
  steady bend: the car could not hold 6.3–6.4 m/s² for 5 m, although the car model's limit is 7.11 m/s².
- **Other lines that drifted far** (furthest from their line on laps 2–3, all 829 clean lines: median 0.09 m, 90 %
  0.14 m, 99 % 0.25 m): mix16 smooth3 0.39 m (also the one rule-A drop with no freeze), mix44 best 0.34, mix48 best
  0.31, mix11 smooth1 0.31, mix48 smooth8 0.30, mix35 smooth1 0.27 m. Not yet checked whether these are the same kind
  of long bend.
- **Open:** is it only this bend, or every long bend planned near 6.3 m/s² (here with the recording camera on, as in
  section 8)?

**Answered (2026-12-02): only this road.**
- The 6 high-drift lines re-driven without freezes: mix16 smooth3 0.09, mix48 smooth8 0.06, mix35 smooth1 0.15 m (the
  freezes caused it); mix48 best 0.22, mix44 best 0.29, mix11 smooth1 0.30 m remain.
- Over all 347,713 freeze-free frames of the timed laps (drift measured from each line's own path): 99 % within
  0.10 m. Long bends are no worse than short ones (bends held > 1.5 s at > 5.5 m/s²: p99 0.07 m). Drift grows only a
  little with speed (p95 0.10 m at 2.5 m/s, 0.13 m at 4.3-5 m/s). Only 10 of 5,342 bend passes above 6 m/s² went
  beyond 0.24 m. No general car-model change is needed.
- **Fix for mix11** (`grip_fit.py --live loop_v6_mix11 6.0`): the whole family planned at grip 6.0 (was 6.3),
  re-solved (48 min) and audited: 10 experts, 0 failing; best 19.71 s (was 19.44 s). Old family kept in
  `simdata/grip_fit_backup/loop_v6_mix11_mu6.3_live/`. **Live: all 10 lines clean**, best drifts at most 0.18 m
  (was 0.41 m, out), laps 19.75 s.
