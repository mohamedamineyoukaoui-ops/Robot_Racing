# Experts

## v5: expert
Every label the network learns from comes from the expert. It has two parts:
- a **plan**, solved once per track: the minimum-time line;
- a **follower**, run 20 times per second, that turns the car's current state into a command.

On top of it, a **family** of slower experts gives the speed dial.

"Optimal" here means **minimum time for the measured car model** (03_car_model.md), within the
solver's numerical accuracy (about 0.5 %). The online part is locally optimal around that plan.

### 4.1 The minimum-time line (expert/driver.py `MinTimeLine`)

One optimisation for the whole closed lap, solved with CasADi + IPOPT (`expand=True`).

**Coordinates: a spatial (Frenet) model** along the track's centre line (02_tracks.md).
- States per point: sideways offset `n`, heading relative to the centre line `ξ`, speed `v`, actual steering `d`.
- Commands: commanded steering `dc` and acceleration `a`.
- With h = 1 − n·κ_c (κ_c = the centre line's curvature):
  - dn/ds = h·tan ξ
  - dξ/ds = κ·h / cos ξ − κ_c
  - d(v²)/ds = 2a·h / cos ξ
  - dt/ds = h / (v cos ξ)
- Steering lag: d_{i+1} = dc_i + (d_i − dc_i)·exp(−dt_i/τ); curvature κ = the measured steering map of `d`.

**Integration:** trapezoidal (second order) between points, so the solver's lap time matches the real geometry. The
first, Euler version was 2.5 % optimistic: on 0.28 m steps it miscounted curvature and distance.

**Objective:** lap time Σdt, plus small smoothing terms on command changes (Δdc, Δa).

**Constraints:**
- stay `margin` inside the painted line (0.12 m by default, mini_monaco 0.20);
- 0.5 ≤ v ≤ 5.3 m/s;
- curvature ≤ the planning limit (1.0 1/m; mini_monaco 0.92);
- acceleration within the measured throttle and brake curves;
- |ξ| ≤ 1.2;
- **friction circle** (v²κ)² + a² ≤ μg², with the braking limit shrinking while cornering;
- periodic: the end of the lap joins its start.

**Starting point:** the minimum-curvature line (the least-bending path, a bounded least-squares problem) with its speed
profile (forward/backward passes under the friction circle), or a previously solved line of the same track.

**Cache:** solved once per track and car model, then saved as `simdata/line_<track>_<hash>.npz`, where the hash covers
the car model, margin and grid. mini_monaco takes hours, so keep the cache. Lines are solved several at a time on the
CPU (IPOPT has no GPU mode; parallel processes are the speed-up).

The output, at every point of the lap: offset, heading, speed, steering, acceleration, and the lap time.

On the first 2D test track: minimum time 13.64 s (13.71 s with exact geometry) against 14.00 s for the minimum-curvature
line, with peak lateral acceleration exactly at the grip limit.

### 4.2 The follower (expert/drive_sequence.py `Sequence`)

The plan is a "drive sequence": the line's own steering and pedal, listed point by point along the lap. Each tick:

1. **Where am I on the lap?** The car's `s` (tracked locally), `n`, `ξ`, speed.
2. **Look ahead by the car's delay.** The command acts 0.1–0.145 s later, so the follower reads the plan where the car
   *will be*. The look-ahead **grows with speed**: 0.075 s up to 2.8 m/s, 0.145 s from 4.3 m/s, linear in between
   (`lag_at()`; measured live, 03_car_model.md round 5).
3. **The plan's command at that point, plus a correction back to the line:**
   - curvature += 1.0 × line error + 1.0 × heading error;
   - acceleration += 2.0 × speed error, or 6.0 when faster than planned (running wide comes next: brake firmly).
4. **Direction of travel, not nose:** the heading error uses the nose plus the modelled slide.
5. **Never brake harder than the plan may at that spot** (judged at the plan's speed and curve).

Why a follower rather than replaying the plan by time: replayed by the clock ("open loop"), small errors pile up and the
car drifts off within a lap. Looked up by position, with a correction, it stays on the line.

This expert is called **best**. Live, with the camera on (as when recording):

| Track | Lap | Plan | Furthest from its line (mean) | Closest the car's centre came to the paint |
|---|---|---|---|---|
| roboracingleague_1 | 13.75 s | 13.88 s | 0.061 m (0.020) | 7.3 cm |
| generated_track | 6.75 s | 6.75 s | 0.116 m (0.037) | 5.8 cm |
| warren | 10.5 s | 10.37 s | 0.101 m (0.039) | 3.7 cm |
| warehouse | 9.75–9.8 s | 9.77 s | 0.065 m (0.026) | 8.4 cm |
| mini_monaco | 16.6 s | 16.97 s | 0.096 m (0.035) | 13.6 cm |

**How smooth is it?** (the first, pre-rebuild expert, on its recorded data; the current one steers 20–50 % calmer)

| | rrl | generated | warren | warehouse | mini_monaco | all |
|---|---|---|---|---|---|---|
| steering change per frame (0.05 s) | 0.056 | 0.031 | 0.018 | 0.027 | 0.035 | 0.034 |
| steering jumps > 0.3 in one frame | 2.7 % | 0.5 % | 0 % | 0 % | 0.4 % | 0.7 % |
| pedal change per frame | 0.075 | 0.055 | 0.028 | 0.039 | 0.054 | 0.051 |
| pedal full throttle / hard brake / between | 42 / 0.2 / 58 % | 60 / 0 / 41 % | 83 / 0.1 / 17 % | 75 / 0 / 26 % | 68 / 1.7 / 30 % | 66 / 0.6 / 34 % |
| jerk, median / 95th percentile (m/s³) | 2.0 / 12.9 | 1.3 / 12.6 | 0.8 / 5.8 | 0.9 / 12.5 | 0.9 / 18.9 | 1.0 / 12.8 |
| similar situations in other sessions: steering / pedal difference | 0.035 / 0.035 | 0.033 / 0.035 | 0.030 / 0.022 | 0.038 / 0.030 | 0.035 / 0.042 | 0.035 / 0.036 |

![expert smoothness](img/v5_expert_smoothness.png)

The last row matters for learning: the expert is **consistent**. In similar situations its commands differ by only
~0.035, so the labels are learnable.

**The expert has no hidden memory** that matters for its labels: its command depends on the car's state. That's
checked offline: recomputing best's labels from the recorded states matches the recorded labels exactly on all 72,509
frames of the v4 data (`v3/replay_test.py`), and on v5's data (`recording/v5_labels.py`). This is what allows every
expert to label every frame offline (06_labels_targets.md).

### 4.3 The online MPC (expert phase, not used for v5 data)

The expert phase (October 2026) also built a full **MPC** that can start from any state (`driver.MPCDriver`): every
50 ms, the fastest way through the next ~16 m (40 steps of 0.4 m) that ends on the minimum-time line.
- Same spatial model with the steering lag as a state; soft track edges and soft friction circle (slacks); terminal cost
  pulling `n`, `ξ`, `v` to the optimal line.
- Warm start: the previous plan shifted by one step, **with the solver's duals reused**: ~11 IPOPT iterations,
  ~33 ms mean (from 81 ms).
- **Fallback: sampling MPC (MPPI)** for states the spatial model can't handle (heading > 1.1 rad off, e.g. backwards;
  > 0.5 m outside the track). 768 sampled command sequences over 3 s, steering noise scaled by 1/v, plus deterministic
  "brake for m steps, then full lock" candidates: the manoeuvre a U-turn needs. A wrong-way penalty and speed measured
  along the track stop it from "driving a lap backwards at the right speed".

From four bad starts (stopped, at the wall at 6 m/s, backwards, sideways at 9 m/s) it got back on the optimal line in
3–8 s on the 2D test track. It is kept in `driver.py` and runs in `sim_drive.py`, but **no v5 data uses it**: every
recorded label comes from the follower.

### 4.4 The family: slower experts for the speed dial (expert/expert_family.py)

The network gets a % input: "drive this much slower than best". To teach it, the same track is driven by experts that are
1 to 7 % slower.

**Before the family: three fixed paces (v4).** v4 used 3 paces (1.0 / 0.9 / 0.8). A slower pace scaled the planning
grip (×0.9 / ×0.8) and the maximum braking, used the safer braking rule, and added 5 / 10 cm of line margin. A first
definition scaled only the grip; those experts still braked as hard and late, and spun on corner entry. Each pace was
tested alone before use (3 laps, no 3+ wheels out, no hit).

| Track | Pace 1.0 | Pace 0.9 | Pace 0.8 |
|---|---|---|---|
| roboracingleague_1 | 13.76 s | 14.92 s, +8 % | 15.96 s, +16 % |
| generated_track | 6.71 s | 7.11 s, +6 % | 7.49 s, +12 % |
| warren | 9.90 s | 10.43 s, +5 % | 11.06 s, +12 % |
| warehouse | 9.45 s | 9.87 s, +4 % | 10.22 s, +8 % |
| mini_monaco | 16.11 s | 16.82 s, +4 % | 17.53 s, +9 % |

![the three paces on roboracingleague_1](img/v5_builder_pace_roboracingleague_1.png)
![the first, grip-only pace definition on roboracingleague_1](img/v5_builder_pace_lines.png)
![generated_track](img/v5_builder_pace_generated_track.png)
![warren](img/v5_builder_pace_warren.png)
![warehouse](img/v5_builder_pace_warehouse.png)
![mini_monaco](img/v5_builder_pace_mini_monaco.png)

The straights stay the same; only the corners and the braking before them change. On the same frames, the slower
experts brake more often: 5.4 % of frames at pace 1.0, 12.8 % at 0.9, 26.2 % at 0.8.

![pace labels on the same frames](img/v5_audit_pace.png)

What the paces change (measured on the same frames): steering barely (0.94 correlation between 1.0 and 0.8), the
**pedal and braking** a lot (pedal 0.63, braking distance 2.5 m earlier). v4.6 at pace 1.0 didn't brake. v5 replaced
the 3 paces with a **continuous family**, all close to best's own driving.

**Smooth racers.** The same minimum-time solve, with its penalty on changing commands multiplied by a weight W. A
bigger W gives a smoother, slower line. For each track, W is searched until the planned lap is 1, 2 … 6 % slower than
best; smooth7–12 plan more, to fill the live 5–7 % range.
- The smoothing mostly calms the **pedal** (acceleration change per metre on roboracingleague_1: 0.99 for best →
  0.29–0.52); the curvature change stays about the same.
- They slow down by **lifting earlier and gentler**, and rarely brake hard. Their path is best's, a little wider and
  later in corners.

![speed and steering of every expert, roboracingleague_1](img/v5_experts_roboracingleague_1.png)
![generated_track](img/v5_experts_generated_track.png)
![warren](img/v5_experts_warren.png)
![warehouse](img/v5_experts_warehouse.png)
![mini_monaco](img/v5_experts_mini_monaco.png)

(Figures of the first family, solved before the car model was re-measured: same shapes. Black = best, blues = smooth1
light → smooth6 dark, red = hybrid.)

**What counts is the measured %, not the planned one.** Every expert drives clean laps live, under recording
conditions, and its gap to best's live lap is measured.
- Live gaps are usually **smaller than planned** (warren: +0.2 to +2.8 % for +1 to +6 % planned): the follower can't
  drive the last hundredths of best's line, so the slower lines lose less.
- On warehouse the order even flips: smooth1 was the slowest (+4.5 %), smooth4 the fastest (+1.5 %).
- An expert is **kept only if it is ≤ 7.1 % slower live**. Its **measured** % is what the network gets as input.

Kept experts (each track's `recordings_v5/<track>/experts.json`):

| Track | Experts kept (live gap vs best) |
|---|---|
| roboracingleague_1 | best, smooth1 +2.9, smooth2 +2.9, smooth3 +3.3, smooth4 +5.1, smooth5 +5.6 % |
| mini_monaco | best, smooth1 +1.0, smooth2 +2.7, smooth3 +3.1, smooth4 +4.1, smooth5 +5.0, smooth6 +5.6 % |
| warren | best, smooth1 +0.2, smooth2 +1.2, smooth3 +2.6, smooth4 +3.6, smooth5 +4.5, smooth6 +5.2, smooth7 +5.5, smooth8 +6.9 % |
| warehouse | best, smooth1 +2.3, smooth2 +3.8, smooth3 +5.1, smooth4 +5.8, smooth5 +6.6 % |
| generated_track | best, smooth1 +1.5, smooth2 +2.6, smooth3 +3.3, smooth4 +4.4, smooth5 +5.2, smooth6 +5.9, smooth7 +7.0 % |

36 experts in all.

**Is any line risky?** The planned lines (left) and what each expert really drove (right). Orange = one wheel over the
painted line, red = two (the recording refuses three):

![roboracingleague_1](img/v5_experts_map_roboracingleague_1.png)
![generated_track](img/v5_experts_map_generated_track.png)
![warren](img/v5_experts_map_warren.png)
![warehouse](img/v5_experts_map_warehouse.png)
![mini_monaco](img/v5_experts_map_mini_monaco.png)

- No slower line has a risky part of its own: each follows the same corners, with as much or more room, and no more
  wheels over than best.
- **Every expert, best included, puts two wheels over the line in the same places**: the long straights where the line
  hugs the edge (roboracingleague_1 top and bottom, warren bottom), warren's right-hand hairpin, generated_track's top
  and bottom corners, warehouse's right side. Planned, the centre stays 0.12 m from the line (0.20 on mini_monaco);
  live it drifts 0.1–0.15 m further out.
- The lines that cut across the inside are the standing starts (the spawn point), not part of the lap.

### 4.5 Experts tried and dropped

| Expert | Idea | Why it was dropped |
|---|---|---|
| Minimum curvature | the least-bending path, best speeds on it | +7.6 to +9.7 % on its own: over the limit |
| Pure limited view (expert/view_expert.py) | no lap plan: every 0.05 s an MPC over the road the camera sees (3 m, then 4.5 m) | +8 to +14 % on every track |
| Hybrid (expert/hybrid_expert.py) | the limited-view planner (5 m), told one thing: where best's line is at the end of its view | 2–4× jerkier; rebuilt on the new car model it failed the time rule or went over the line on every track |

The limited-view experts were tried because they plan like the network must, from what is just ahead. Why the pure one
failed, found by elimination (live, roboracingleague_1):

| Test | Result | So |
|---|---|---|
| best expert with 17 ms extra delay | 13.75 s, unchanged | its computing time isn't the cause |
| limited view with a 10 m view | 16.05 s | the view length isn't the cause |
| path driven per lap: best / limited view | 41.0 m / 46.6 m | it doesn't cut corners: stays in the middle or outside |
| **the same planner, told where best's line is at the end of its 5 m view** | **14.40 s (+5 %)** | without a target at the end of its view it can't set up a corner |

![limited view vs best](img/v5_view_expert_roboracingleague_1.png)

So **the lap plan is worth 5–14 %**. A network that sees 3–5 m ahead must learn part of that plan from the pictures
(which corner comes next): one reason for the corner and plan targets.

### 4.6 Related experiment: a smoother "teacher" (analysis/smooth_teacher)

Before the family, a separate analysis asked: can the racing line and speed profile be smoothed without giving away
the lap? On roboracingleague_1:
- a **0.5 % lap-time budget** cut peak curvature change by 54 % and peak jerk by 51 % (13.851 s vs 13.782 s planned);
- in a 2D drive, time with 3+ wheels out fell from 2.25 s to 1.05 s;
- a separate, much slower "qualification teacher" (Fourier-series path, 0.90 speed scale) drove 12 laps in the
  simulator with 0 wheels out, but at ~19 s per lap.

| Planned profile | Lap | RMS curvature change per metre | Peak curvature change | RMS jerk | Peak jerk |
|---|---|---|---|---|---|
| original | 13.782 s | 0.839 | 6.73 | 5.86 | 20.85 |
| 0.5 % budget | 13.851 s | 0.596 | 3.13 | 3.58 | 10.18 |
| 1 % budget | 13.920 s | 0.543 | 2.45 | 2.76 | 7.29 |

![original vs smoothed profiles](img/v5_profiles.png)

It confirmed that smoothness is cheap in lap time. That is the idea behind the smooth racers, which are solved by the
expert's own optimiser and measured live.

## v6: experts
Each v6 road's experts, solved offline (`expert/expert_family.py`, FAMILY_MODE=v6): **best** (the minimum-time line) and 4 **smooth racers** planned 2, 4, 6 and 8 % slower (best's solve with a bigger smoothness weight W, searched until the planned lap is within 0.3 points of its target; on gentle roads, where smoothing can't slow the lap enough, less grip instead). Only the roads used for training (`code/v6/roads/training_roads.json`). Recording (`code/recording/record_v6.py`) drives each one live first and keeps it only if its live gap to best is at most its planned gap + 1.1 points (decided 2026-12-01, section below) (`recordings_v6/<road>/experts.json`).

| Road | Best planned lap (s) | Smooth racers solved (planned gap %) | Not solved |
|---|---|---|---|
| chain1 | 9.30 | 2: +2.0, 4: +3.8, 6: +6.0, 8: +7.9 | - |
| chain2 | 10.56 | 2: +1.9, 4: +4.0, 6: +6.1, 8: +8.2 | - |
| gtrack | 6.19 | 2: +2.0, 4: +3.9, 6: +6.0, 8: +7.8 | - |
| gtrack2 | 6.12 | 2: +1.8, 4: +4.0, 6: +5.9, 8: +7.9 | - |
| gtrack3 | 5.38 | 2: +2.1, 4: +4.2, 6: +6.0, 8: +8.1 | - |
| gtrack4 | 5.84 | 2: +2.1, 4: +3.7, 6: +5.8, 8: +8.2 | - |
| mix1 | 7.71 | 2: +1.9, 4: +4.1, 6: +6.3, 8: +8.1 | - |
| mix10 | 8.52 | 2: +1.8, 4: +3.8, 6: +5.9, 8: +8.0 | - |
| mix11 | 19.44 | 2: +2.3, 4: +3.7, 6: +5.9, 8: +7.8 | - |
| mix12 | 13.21 | 2: +1.9, 4: +3.9, 6: +5.9, 8: +8.2 | - |
| mix13 | 7.00 | 2: +1.9, 4: +4.1, 6: +6.0, 8: +8.2 | - |
| mix14 | 14.42 | 2: +2.2, 4: +4.2, 6: +5.9, 8: +7.9 | - |
| mix15 | 5.50 | 2: +2.0, 4: +4.0, 6: +6.2, 8: +7.9 | - |
| mix16 | 6.68 | 2: +2.1, 4: +3.7, 6: +6.0, 8: +8.2 | - |
| mix17 | 11.25 | 2: +1.9, 4: +3.8, 6: +6.1, 8: +8.0 | - |
| mix18 | 10.73 | 2: +2.0, 4: +4.2, 6: +6.0, 8: +7.9 | - |
| mix19 | 6.14 | 2: +1.7, 4: +4.1, 6: +5.9, 8: +8.0 | - |
| mix2 | 13.60 | 2: +2.1, 4: +4.2, 6: +6.2, 8: +8.1 | - |
| mix20 | 9.29 | 2: +1.9, 4: +4.0, 6: +6.2, 8: +7.9 | - |
| mix21 | 15.66 | 2: +2.1, 4: +4.0, 6: +5.9, 8: +8.1 | - |
| mix22 | 7.65 | 2: +2.0, 4: +3.8, 6: +6.1, 8: +8.0 | - |
| mix23 | 16.76 | 2: +2.0, 4: +4.2, 6: +5.8, 8: +8.0 | - |
| mix24 | 19.52 | 2: +1.8, 4: +4.2, 6: +6.0, 8: +8.1 | - |
| mix26 | 9.58 | 2: +2.0, 4: +4.3, 6: +6.0, 8: +8.1 | - |
| mix27 | 15.61 | 2: +2.3, 4: +3.7, 6: +6.2, 8: +8.1 | - |
| mix28 | 5.59 | 2: +1.8, 4: +3.7, 6: +6.1, 8: +8.1 | - |
| mix29 | 14.27 | 2: +2.2, 4: +3.9, 6: +5.9, 8: +8.3 | - |
| mix3 | 11.03 | 2: +1.9, 4: +3.9, 6: +6.1, 8: +8.1 | - |
| mix30 | 16.69 | 2: +1.9, 4: +4.3, 6: +6.0, 8: +8.0 | - |
| mix31 | 9.64 | 2: +1.9, 4: +4.3, 6: +6.0, 8: +8.0 | - |
| mix32 | 12.35 | 2: +2.1, 4: +4.1, 6: +6.0, 8: +8.0 | - |
| mix33 | 10.73 | 2: +2.1, 4: +4.1, 6: +6.2, 8: +7.7 | - |
| mix34 | 5.41 | 2: +1.7, 4: +3.8, 6: +5.9, 8: +8.0 | - |
| mix35 | 7.16 | 2: +2.2, 4: +4.2, 6: +5.9, 8: +8.1 | - |
| mix36 | 13.64 | 2: +2.1, 4: +3.8, 6: +6.0, 8: +7.9 | - |
| mix37 | 6.31 | 2: +1.9, 4: +4.0, 6: +6.3, 8: +8.0 | - |
| mix38 | 9.73 | 2: +2.0, 4: +3.8, 6: +5.8, 8: +7.9 | - |
| mix39 | 10.85 | 2: +1.9, 4: +3.8, 6: +6.3, 8: +8.2 | - |
| mix4 | 13.38 | 2: +2.3, 4: +4.2, 6: +6.0, 8: +8.0 | - |
| mix40 | 11.24 | 2: +1.8, 4: +3.8, 6: +5.8, 8: +8.2 | - |
| mix41 | 8.77 | 2: +1.7, 4: +4.1, 6: +5.8, 8: +8.0 | - |
| mix42 | 10.43 | 2: +2.2, 4: +4.1, 6: +6.0, 8: +7.8 | - |
| mix43 | 5.71 | 2: +1.9, 4: +4.1, 6: +5.8, 8: +8.2 | - |
| mix44 | 10.19 | 2: +2.1, 4: +3.9, 6: +5.8, 8: +8.3 | - |
| mix45 | 16.77 | 2: +1.8, 4: +3.8, 6: +6.0, 8: +8.1 | - |
| mix46 | 14.91 | 2: +1.9, 4: +3.8, 6: +6.2, 8: +8.2 | - |
| mix47 | 11.43 | 2: +2.1, 4: +4.1, 6: +5.8, 8: +7.9 | - |
| mix48 | 7.21 | 2: +1.9, 4: +4.3, 6: +6.0, 8: +7.8 | - |
| mix49 | 11.45 | 2: +1.9, 4: +3.9, 6: +6.2, 8: +7.9 | - |
| mix5 | 7.77 | 2: +2.1, 4: +4.2, 6: +5.8, 8: +7.9 | - |
| mix50 | 8.64 | 2: +1.9, 4: +4.0, 6: +6.0, 8: +8.2 | - |
| mix51 | 18.66 | 2: +1.8, 4: +3.9, 6: +5.9, 8: +8.2 | - |
| mix52 | 12.03 | 2: +2.2, 4: +4.0, 6: +5.8, 8: +8.1 | - |
| mix53 | 6.84 | 2: +1.9, 4: +4.2, 6: +6.0, 8: +8.2 | - |
| mix54 | 8.82 | 2: +2.2, 4: +4.1, 6: +6.1, 8: +8.1 | - |
| mix55 | 9.76 | 2: +1.9, 4: +3.9, 6: +6.0, 8: +8.0 | - |
| mix56 | 9.21 | 2: +2.0, 4: +4.1, 6: +5.9, 8: +7.8 | - |
| mix57 | 6.20 | 2: +1.9, 4: +3.8, 6: +6.1, 8: +7.9 | - |
| mix58 | 5.70 | 2: +1.8, 4: +3.8, 6: +6.0, 8: +8.1 | - |
| mix59 | 7.68 | 2: +2.2, 4: +4.0, 6: +5.9, 8: +7.8 | - |
| mix6 | 13.41 | 2: +1.9, 4: +4.0, 6: +5.9, 8: +7.7 | - |
| mix60 | 16.92 | 2: +2.0, 4: +3.9, 6: +6.0, 8: +7.8 | - |
| mix61 | 13.69 | 2: +2.2, 4: +3.9, 6: +6.2, 8: +8.1 | - |
| mix62 | 13.84 | 2: +1.9, 4: +3.9, 6: +6.0, 8: +8.0 | - |
| mix63 | 17.25 | 2: +1.9, 4: +4.1, 6: +6.0, 8: +8.0 | - |
| mix64 | 8.86 | 2: +2.2, 4: +4.0, 6: +6.1, 8: +8.1 | - |
| mix65 | 12.08 | 2: +1.9, 4: +4.1, 6: +5.9, 8: +7.9 | - |
| mix66 | 15.70 | 2: +2.3, 4: +4.1, 6: +5.9, 8: +8.0 | - |
| mix67 | 9.86 | 2: +2.0, 4: +3.9, 6: +5.8, 8: +8.2 | - |
| mix68 | 9.74 | 2: +2.0, 4: +4.2, 6: +6.0, 8: +8.1 | - |
| mix69 | 9.22 | 2: +1.7, 4: +4.1, 6: +6.0, 8: +7.9 | - |
| mix7 | 11.00 | 2: +2.0, 4: +4.2, 6: +6.0, 8: +8.0 | - |
| mix70 | 16.50 | 2: +2.2, 4: +4.1, 6: +5.8, 8: +8.1 | - |
| mix71 | 10.08 | 2: +2.1, 4: +4.2, 6: +6.1, 8: +7.8 | - |
| mix72 | 12.10 | 2: +2.1, 4: +3.7, 6: +6.1, 8: +7.9 | - |
| mix8 | 12.02 | 2: +2.2, 4: +4.1, 6: +6.1, 8: +7.8 | - |
| mix9 | 7.86 | 2: +1.8, 4: +3.9, 6: +6.2, 8: +7.8 | - |
| monaco | 16.40 | 2: +2.0, 4: +4.0, 6: +6.1, 8: +7.8 | - |
| monaco2 | 14.63 | 2: +2.0, 4: +3.8, 6: +5.8, 8: +8.1 | - |
| monaco3 | 14.49 | 2: +2.0, 4: +4.1, 6: +6.2, 8: +8.1 | - |
| monaco4 | 14.41 | 2: +2.0, 4: +4.1, 6: +5.7, 8: +7.8 | - |
| rrl | 12.34 | 2: +1.7, 4: +4.1, 6: +6.1, 8: +8.0 | - |
| rrl2 | 12.89 | 2: +1.8, 4: +4.0, 6: +6.2, 8: +7.8 | - |
| rrl3 | 13.63 | 2: +2.1, 4: +4.2, 6: +5.9, 8: +7.9 | - |
| rrl4 | 11.94 | 2: +2.2, 4: +3.9, 6: +6.2, 8: +7.9 | - |
| tight1 | 11.24 | 2: +2.1, 4: +4.3, 6: +5.7, 8: +7.9 | - |
| tight2 | 12.41 | 2: +1.8, 4: +4.2, 6: +6.1, 8: +8.2 | - |
| tight3 | 8.80 | 2: +1.8, 4: +3.8, 6: +6.2, 8: +8.0 | - |
| tight4 | 11.63 | 2: +1.9, 4: +4.1, 6: +6.0, 8: +8.0 | - |
| tight5 | 10.78 | 2: +1.7, 4: +3.7, 6: +6.2, 8: +8.2 | - |
| warehouse | 9.63 | 2: +2.1, 4: +4.0, 6: +6.1, 8: +8.1 | - |
| warehouse2 | 9.09 | 2: +1.9, 4: +3.8, 6: +6.0, 8: +7.8 | - |
| warehouse3 | 9.03 | 2: +2.1, 4: +4.2, 6: +6.3, 8: +7.7 | - |
| warehouse4 | 10.19 | 2: +1.8, 4: +4.1, 6: +5.9, 8: +7.7 | - |
| warren | 10.34 | 2: +2.0, 4: +4.2, 6: +6.0, 8: +8.1 | - |
| warren2 | 10.10 | 2: +2.0, 4: +4.3, 6: +5.9, 8: +8.0 | - |
| warren3 | 9.43 | 2: +1.7, 4: +3.9, 6: +6.2, 8: +8.0 | - |
| warren4 | 9.80 | 2: +2.0, 4: +3.8, 6: +5.9, 8: +8.2 | - |

98 of 98 roads have their family.

### Which experts the recorder keeps (decided 2026-12-01)

**What it is.** Before recording an expert on a road, the recorder drives it for 3 clean laps in the simulator and
measures how much slower it is than best, **live**. Today (the v5 rule, `record_v6.py` `MAX_LIVE`) it keeps the expert
only if it is **at most 7.1 % slower**; otherwise it is dropped for that road. It also stops trying slower lines after
2 drops in a row.

**Why it matters for v6.** In v5 the slowest expert was planned 6 % slower, so 7.1 % only caught an expert that drove
clearly slower than its plan. In v6 the 8 % expert (planned 7.7–8.2 %) and the safe expert (planned ~10 %) are slower
**by design**: with the v5 rule they would be dropped on every road, and the training data would never contain them.

What the live check is good for: it catches an expert that, live, drives much slower than its plan (it is not
following its line as planned). It is also the % the model is trained with (each frame's input = the expert's measured
live %).

**Options.**

| | Rule | Effect |
|---|---|---|
| A | Each expert judged **against its own plan**: kept if its live gap is at most its planned gap + 1.1 points (the same 1.1-point slack v5 had: plan 6 %, limit 7.1 %) | 1–8 % and safe are all kept when they drive as planned; any expert that loses its line live is dropped |
| B | One fixed limit, raised to cover the new experts (for example 11.1 %: safe ~10 % + 1.1) | simple, but a 2 % expert driving 9 % live would still be kept |
| C | No speed check: keep every expert that completes its clean laps (the safety checks already reject laps that leave the line) | keeps the most data, but nothing catches an expert that is slow live for another reason |

For the safe expert, its % is not the model's input (it has the separate 0/1 mode input), so the rule only decides
whether it is recorded.

**Decision (2026-12-01): A.** Each expert is kept if its live gap is at most **its planned gap + 1.1 points** (`record_v6.py` `LIVE_SLACK`). The v5 shortcut "stop after 2 dropped lines in a row" is removed: it assumed one fixed limit (slower lines only get slower), which no longer holds when each line is judged against its own plan.

**Recorder (2026-12-01, coded):** `record_v6.py` now drives the **safe** expert too (from `family_<road>_safe.npz`), after
best and 1–8 %, with the same live check (kept if live gap ≤ its planned gap + 1.1 points), the same kinds and the same
per-point safety limits. Offline check on the 83 training roads: the safe line loads on all of them, its lap matches the
plan within 0.17 %, its planned gap is 9.7–10.3 %, and it has edge-push points on every road (on average 310 / 265 / 220
for 0° / 4° / 8°). Fast pushes exist for it on 56 roads; on the others it never brakes hard enough to have a braking
zone, so its fast share is made up by the top-up (`v6_shares.py --plan-topup`), as for any expert without fast spots.

### Live check of every expert (2026-12-01/02, `checks/live_expert_laps.py`)

**What it is.** Every expert of every training road drove 3 clean laps in the simulator,
exactly like the recorder's live check (recording camera on, start line, no noise). Nothing was recorded (`V6_DRY=1`).
A line was stopped the moment it had 3 wheels out, hit something or got stuck. Results:
`checks/output/live_expert_laps.json`, log `checks/output/live_expert_laps.log`.

**Result: 83 roads, 830 lines, 1 failure.**

| | Lines |
|---|---|
| Drove 3 laps, at most 2 wheels over the paint | 829 |
| Went out (3 wheels): **mix11 best**, s 45.6 m, lap 1 | 1 |
| Most wheels over the paint: 0 / 1 / 2 / 3 | 35 / 10 / 784 / 1 |
| Kept by rule A (live gap ≤ planned gap + 1.1 points) | 701 of 738 (37 dropped) |

- mix11 ran first with an older script that stopped the whole road when best failed. Its other 9 lines were driven on
  2026-12-02 with `--skip best`: best was **not** driven again (never-out rule). All 9 clean, each within 0.4–1.3 % of
  its own planned lap. Because best has no live lap there, mix11's lines have no live gap.
- Why mix11 best went out: v6_car_model.md section 10.

#### Why 37 lines lost rule A: the simulator freezes

![freezes](img/v6_v6_live_freezes.png)

- **What happens.** Now and then the simulator stops sending pictures for about **0.55 s** (normal: 0.05 s), then goes
  on. Its own frame clock does not jump, so the old "dropped frames" counter never saw it. Right after each freeze the
  car **loses 0.2–0.35 m/s within 2 frames**, even at full throttle on a straight (left: mix41 best, lap 2 has 8
  freezes and is 0.6 s slower than lap 3 with 1).
- **Over every line** (`checks/output/live_expert_laps_freezes.csv`): 362 of 1,658 timed laps had at least one freeze
  (up to 17). The lap with more freezes is the slower one (right: r = 0.84, about **0.06 s per freeze**). Mean speed
  change 2 frames after a freeze: −0.35 m/s.
- **It explains the drops.** The 37 dropped lines had a median of **13** freezes in their two timed laps; kept lines
  0.9 (73 % had none). Only 1 drop had no freeze: mix16 smooth3 (+2.4 points over plan).
- **It also blurs rule A the other way.** Best has freezes too: on 7 roads best lapped 3–9 % over its own plan (for
  example mix34 +8.6 %, mix41 9.65 s then 9.05 s). A slow best makes every other line on that road look faster than it
  is.
- **When.** In bursts of several minutes: heavy 19:00–21:50 (up to 856 freezes in an hour), **none from 23:00 to
  23:59**, then again after midnight. The intervals are irregular (not a fixed polling period). **The cause is
  unknown**; something else using the PC is the main suspect, the simulator itself is not excluded. (Cause found
  the next day: see "Cause and fix" below.)
- **v5's data had them too:** 2,468 freezes in 238,680 frames of `recordings_v5` (223 of 507 sessions), followed by
  −0.21 m/s on average. In those moments the pictures show a speed drop that no command explains.

**Earlier explanation withdrawn.** The handoff (2026-12-01) said the single slow laps were "not from dropped frames,
cause unknown, maybe random physics". They are the freezes.

#### Cause and fix (2026-12-02: find the cause, then add a guard)

**Cause: the simulator ran throttled.** It had no GPU choice in Windows (so likely on the Intel graphics), ran at
normal priority, on the "balanced" power plan. Changed:
- `donkey_sim.exe` and Python 3.13 set to the **NVIDIA GPU** (Windows graphics setting,
  `HKCU\Software\Microsoft\DirectX\UserGpuPreferences`, `GpuPreference=2`);
- power plan **"Performances optimales"** (ultimate performance) active, best-performance mode;
- the simulator is put at **High priority** after starting it (`(Get-Process donkey_sim).PriorityClass='High'`).

**Result, same lines as the night before** (nothing recorded, `V6_DRY=1`):

| road | lines | driving | freezes before | freezes after |
|---|---|---|---|---|
| mix41 | best, smooth1–3 | 2.2 min | 54 | **0** |
| mix4 | all 10 | 8.2 min | 266 | **0** |
| mix21 | all 10 | 9.9 min | 178 | **0** |
| mix39 | all 10 | 6.5 min | 175 | **0** |

No line went out.

**Guard in the recorder (safety net),** `record_v6.py`, `FREEZE_GAP = 0.25` s between two received pictures inside
one stretch:
- lap sessions (`accept`): any freeze rejects the session, which is re-driven (up to 3 tries);
- event windows (`recovered`): a freeze inside a recovery window throws that window away.
Checked offline: it refuses 308 of the 830 sessions of the night with freezes, and passes every session driven after
the fix.

**The real trigger, found the same evening: the screen turning off.** In a dry run the freezes came back from 19:21
to 19:51: the last input was at 19:07 and the screen turns off after 15 min on mains power; they stopped the second
the PC was used (Windows "user present", 19:51:34). Fixed: `powercfg /change monitor-timeout-ac 0` (screen
never off on AC). **Keep the lid open during recording** (dimming is fine). `record_all_v6.py` refuses to start
otherwise. The recorder also tracks freezes on every frame driven (saved or not): no saved stretch starts, and no
recovery window counts, within 1 s after one (`FREEZE_CLEAR`); each session.json has `freezes_driven`.

**Rule A:** the 37 rule-A drops and the 7 roads with a slow best were measured with freezes, so rule A's
verdicts from that night are not valid; the real verdicts come from the recorder's own live check when it records.

Figures: `docs/figures/v6_live_check_figures.py`.
