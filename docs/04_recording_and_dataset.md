# Recording, labels and dataset

## v5: recording
[recording/record_v5.py](../code/recording/record_v5.py) drives every kept expert of a track through every kind of session
and saves every frame. It builds on:
- the base recorder [recorder/record.py](../code/recorder/record.py): session folders, the live window, noise and its
  safety guard, lossless frame handling;
- [recording/record_v2.py](../code/recording/record_v2.py) and [recording/record_384.py](../code/recording/record_384.py): the
  v2 session kinds, the 384 px camera, and the lock file per simulator port;
- [recording/record_family.py](../code/recording/record_family.py): `FamilySeq`, a solved family line driven by the follower.

```bash
py -3.13 recording/record_v5.py --scene warren --port 9091 [--only best,smooth1] [--hybrid]
bash recording/v5_record_queue.sh 9093 warehouse mini_monaco      # several tracks, one simulator after the other
```

### 5.1 What is saved

![what is recorded for every frame](img/v5_readme_03.png)

```
recordings_v5/<track>/<expert>/<kind>_NNN/
    images/000123.png    the picture exactly as the simulator sent it (384 × 384)
    frames.csv           one row per frame: time, telemetry, the clean label, the command sent, noise, position on
                         the track (s, n, xi), wheels out, hit, segment, late / acted flags
    session.json         the session's settings (camera, expert, kind, noise duty, versions)
recordings_v5/<track>/log.txt        every attempt and every change of rule
recordings_v5/<track>/experts.json   each expert's live lap and gap, kept / dropped
```

**Everything, every frame, timestamped.** The raw data is kept as it came, so new targets can be computed later without
driving again (that's how every expert's labels, the corner target and the masks were added afterwards).

**The live window** shows, while recording: the camera picture, the session, frames recorded, speed, offset, wheels
out, whether noise is on and whether the guard has cut it, and the expert's command next to the command sent. Press
Esc (or Ctrl+C) to stop; finished sessions are kept and skipped next time.

### 5.2 The key idea: drive disturbed, label clean (DART)

![noise on the car, clean labels](img/v5_r_noise.png)

If the network only ever sees perfect laps, it never learns what to do once it is off the line, and its own small
errors take it there. So the car is often **disturbed on purpose**: pushes on the steering and pedal, teleports towards
the edge, too-fast corner entries.

The **label is always the expert's clean command from that exact state**: what it would do to recover. It is never the
disturbed command that was sent. The network learns the recovery, not the noise.

![how the expert drives while recording](img/v5_readme_04.png)

**Why this works (research):**
- **NVIDIA PilotNet** (Bojarski et al. 2016): "the network must learn how to recover from mistakes, otherwise the car
  will slowly drift off the road". They generated off-centre views labelled with the steering that brings the car back.
- **DART** (Laskey et al. 2017) injects noise while the expert drives, so the data shows corrections from the states
  the learner will drift into: +62 % over plain behaviour cloning on a real robot task.
- **Conditional imitation learning** (Codevilla et al. 2018): only ~10 % of their data had noise, yet without it the
  success rate fell from 88 % to 56 %.
- **ChauffeurNet** (Bansal et al. 2018): synthesised perturbations leading to collisions and off-road situations made
  the model more robust.
- The one condition everywhere: **the label must be the expert's correction**, never the disturbed command.

**Ruled out:** labels from a noisy expert (the network would learn the noise).

### 5.3 Session kinds

| Kind | Share of frames | What happens | Saved |
|---|---|---|---|
| clean | 30 % | 3 laps from the start line, no noise | everything; strict: no dropped frame, never 3+ wheels out, no hit |
| noise | 30 % | 1 lap with pushes on ~90 % of the allowed time (bursts, steering and pedal) | everything |
| edge | 15 % | the moving car is moved sideways towards the edge (0.2–0.4 m from its line, nose turned up to 8°) | the 3 s recovery, only if it succeeds |
| start | 10 % | standing starts, half on the start line, half anywhere, with small offsets; the car is stopped first, teleported, settled 0.4 s | 3 s |
| fast | 15 % (capped) | too fast into a corner (5.4) | the 2.5 s recovery only, only if it succeeds |

Every kind is driven by every kept expert, so every % sees every situation.

A recovery **succeeds** if the car never has 3+ wheels out, hits nothing, isn't stuck, and ends within 0.15 m of its line
and at most 0.25 m/s over its planned speed. A failed one is rolled back (its frames and pictures deleted); its frames
never reach the data. Each saved window starts its own **segment**, so its frame history never joins another moment.

What each kind fixes (history, 14_history.md):

| Kind | Added in | Gap it closes |
|---|---|---|
| clean, multi-lap | v1, v3 | flying laps: v1 only had 1-lap sessions, so the first hairpin was never seen at full speed |
| noise | v1 | recoveries from small drifts |
| start | v1 | standing starts at odd angles |
| too fast | v3 | the car was never faster than the plan, so the network could not express "too fast" |
| edge | v3 | few recoveries from near the edge at speed |
| DAgger | v3, v5.6 | the states the network's own driving creates (13_dagger.md) |

![how the data grew from v1 to v3](img/v5_changes_data.png)

### 5.4 "Too fast into a corner"

v4.6 failed at full pace by not braking, so the network must see states where it arrives too fast. Three methods:
- **(A)** the expert's throttle held open past a braking point (pedal only);
- **(B)** the car teleported at speed onto the straight before a corner whose plan is slower;
- **(C)** best drives the approach and a slower expert takes over at its own braking point; the excess is measured
  against that expert's own plan.

Only the recovery is saved, from the moment the expert takes over; the push / teleport frames are never saved.
- A recovery counts only if it starts **≥ 0.15 m/s over** the expert's plan; the first ones were ordinary driving and
  were deleted.
- Excesses of 0.2–0.6 m/s were usable; 0.3–1.0 failed ~90 % of the time.
- Braking points come from each expert's own speed plan.
- **None on mini_monaco:** every braking point leads into a hairpin with cones at its exit; even 0.04–0.25 m/s too fast
  ended in the cones.
- **None on warren:** it hardly brakes (8 % of a lap, small speed drops) and the car drives below its plans there, so no
  method made any expert ≥ 0.15 m/s too fast.
- Method C gives 1–2 real recoveries per 2-minute session, so this kind is capped at 4 sessions per expert; its 15 %
  share isn't reached.

### 5.5 Noise and its safety rules

Pushes are triangular, 0.5–2 s long, half on steering and half on the pedal, plus slow drifts (`record_v5.Noise`, built
on `recorder/record.py`). **Duty** = the share of the allowed time a push runs: noisy laps 90 %, edge and too-fast 70 %,
starts 35 %. Size matched to the trained network's real mistakes (DART).

Without rules, noise sends the car off the road, and those frames would teach crashes. So:

| Rule | Why |
|---|---|
| No noise inside braking zones, nor 0.3 s before one | a disturbed car slides there (braking into a corner is at the grip limit) |
| **The guard:** no noise when the car is predicted, 0.5 s ahead, to be > 0.2 m from its line, or points > 0.35 rad off it; after such a stop, none until the car is back within 0.1 m | noise is cut before the car nears the paint |
| The guard judges the distance to the **line**, not the centre | the racing line itself crosses the track steeply; a centre-based guard blocked the noise wherever it did |
| Near an edge, only pushes that steer towards the centre | still disturbed, never pushed out |
| Before / in braking zones, only pushes that brake **less** (0.2–0.5), never more, never steering | |
| Steering pushes in bends at most 0.1 | a push that unwinds the steering at 4.5 m/s sends the car straight to the outside |
| No noise in mini_monaco's cone zones (hairpin exits, s 9–15, 19–24, 46–53 m) | noisy laps hit the cones 3–4 times in 5 |

Measured on roboracingleague_1 with these rules: noisy laps 48 % of frames pushed, edge / too-fast 42 %, starts 20 %:
**~29 % of all frames**, close to the 1 frame in 3 aimed for. Without the extra safe kinds of push, only 12–16 % of
noisy-lap frames got one.

### 5.6 Clean recordings: the lossless recorder and the strict acceptance rule

**Dropped frames were a recorder bug, found and fixed** (v4). Every rejected attempt had exactly as many skipped messages
as dropped frames: the simulator sent every image, but the recorder kept only the newest one, so whenever a step ran
late (disk write, live window, Python's memory clean-up), the image in between was overwritten. The recorder is now
**lossless**:
- every message received is kept in order and recorded;
- only the newest one sends the command, and late ones record the command the car was really still running (`late`,
  `acted` columns);
- images are written by a background thread, so the 50 ms loop never waits on the disk;
- a teleport drops the messages still waiting from before it.

Stress test with the loop frozen 150 ms every 100 frames: 1,047 frames, **0 dropped, 0 lost**.

**Strict acceptance** ("no bricolage": a frame that isn't right is refused, never patched; whatever produces bad frames is
fixed at the root):
- a session is kept only with **0 real dropped frames**; clean sessions also never 3+ wheels out and no hit;
- otherwise it is deleted and recorded again (up to `MAX_TRIES`), with the reason logged;
- session time limits scale with the lap length.

**What went wrong before, and is now prevented** (every reason was logged):

| Incident | Cause | Rule now |
|---|---|---|
| A frame-loop stall made the expert drive a corner blind: 4 wheels out in a "clean" session | an analysis script ran during recording | nothing heavy runs while recording |
| The slow expert slid across warren's S-bend into a cone | correcting with more steering than the grip allows | the safer braking rule; slower experts tested alone first |
| 71 sessions with real dropped frames; a simulator run for 1.5 h through dozens of scene loads slowed down | load, and the old recorder | lossless recorder, fresh simulator, strict rule |
| Two cars in one recording | two recorders on one simulator | lock file per port |
| The expert crashed into the yellow barriers after a mid-hairpin handover (DAgger) | taking over mid-turn | takeovers before / after turns (13_dagger.md) |
| The C: drive filled up (0 GB free) | set-aside sessions kept on disk | rejected attempts deleted at once, reason logged; ≥ 10 GB kept free (`MIN_FREE_GB`) |

### 5.7 Budgets and checks

- **Same number of laps on every track** (200 lap-equivalents); long tracks get more frames. The total was sized to the
  free disk: ~250,000 frames at 0.214 MB each, with 10 GB kept free.
- **Under recording conditions first:** before recording a track, best's clean laps must pass with the camera streaming,
  or the track is skipped and logged. Every expert is measured live there (its gap, kept if ≤ 7.1 %).
- One simulator per port, a lock file each, at most 2 at once, nothing heavy on the PC.
- The pictures are uploaded to Kaggle while the recording goes on, as private ~2 GB parts of finished sessions
  ([v5/kaggle_upload_data.py](../code/v5/kaggle_upload_data.py), low priority so the recorders come first).

### 5.8 The v5 dataset

| Track | Frames |
|---|---|
| roboracingleague_1 | 62,487 |
| mini_monaco | 60,801 |
| warren | 37,589 |
| warehouse | 32,673 |
| generated_track | 31,373 |
| **total** | **224,923**, 36 experts |

Two faults were fixed when building the training set (08_dataset.md):
- roboracingleague_1/smooth5 got 20 clean sessions instead of 2: its separate run on the second simulator counted the
  quota as if it were the only expert;
- roboracingleague_1 and mini_monaco were recorded at 218 lap-equivalents and trimmed to 200.

Plus, for v5.6, **18 DAgger sessions** (~13.7 k frames, 13_dagger.md).

The first v5 recording (119,535 frames, the night before) was deleted: it was recorded with the old car model's expert.
The v4 dataset (72,509 frames) was deleted for the same reason.

## v5: labels targets

### 6.1 Every expert labels every frame ([recording/v5_labels.py](../code/recording/v5_labels.py))

A frame is recorded while **one** expert drives, but its car state (position, heading, speed) is known exactly. The
expert has no hidden memory that matters: its command depends on the car's state, so a recorded frame can be relabelled
offline exactly. Checked on the v4 data (all 72,509 frames, then 93,119) and on v5's.

So afterwards, offline, **every kept expert of that track** is asked: "from this state, what would you do?"
- Each expert's answer is computed by its own follower on its own solved line (`pace_labels.Expert.labels`: steering,
  pedal, plan), frame by frame, in time order.
- The follower's memory is reset at every break in the recording (new segment, after a stuck recovery).
- Check, exact: best's recomputed labels equal the labels recorded live, and the driving expert's equal the commands
  it computed live.
- Output: `<session>/v5_labels.csv`: the corner target and, per expert, `<name>_steer`, `<name>_pedal`,
  `<name>_plan_speed`, `<name>_plan_<h>_{v, steer, pedal}`.

```bash
py -3.13 recording/v5_labels.py warren [--missing]
```

This is what makes the speed dial cheap: no expert has to drive every situation. A frame driven by smooth3 is also a
lesson for best, smooth1 … smooth8, each with its own label.

**Why condition on the % instead of mixing the experts' labels:** a network trained on mixed labels averages them and
drives at a pace nobody chose. With the % as an input, each label belongs to a known pace.

### 6.2 The targets

![what the network outputs](img/v5_readme_02.png)

**Driving targets**, one set **per expert** (21 numbers, `DRIVE_COLS` in `v5/settings.py`):

| Target | What |
|---|---|
| `steer` | the steering command (−1..1) |
| `pedal` | one number: the throttle when positive, −brake when negative (`pedal_of`) |
| `plan_speed` | the expert's planned speed at the car's spot |
| `plan_{0.25, 0.5, 0.75, 1.0, 1.25, 1.5}_{v, steer, pedal}` | where the plan will be 0.25 … 1.5 s ahead along the lap: speed, steering, pedal (18 numbers) |

Only `steer` and `pedal` drive the car. The rest teach the network to anticipate. The 1.5 s plan is also what safety
loss A rolls forward (11_training.md).

**Shared targets**, the same for every expert (11 numbers, `SHARED_COLS`): facts about the moment, not decisions.

| Target | What |
|---|---|
| `speed` | the car's measured speed: a camera-only network must estimate it from the motion between frames |
| `margin_left`, `margin_right` | metres from the outermost wheel on each side to the painted line (+ = inside, − = a wheel over) |
| `position_pct` | the car's offset as a share of the half-width (100 × n / half-width; ±100 = on the line) |
| `xi` | heading relative to the track |
| `kappa_{0.5, 1, 2, 4}` | the road's curvature 0.5 … 4 m ahead |
| `corner_dist`, `corner_sharp` | distance along the track to the next corner (where the centre line's curvature passes 0.3 1/m) and that corner's maximum curvature (`CORNER_K` 0.3, capped at 10 m) |

**Picture mask**, per image patch (800 patches × 5 classes): outside / road / left line / right line / yellow line.
How it is made: 07_line_masks.md.

What changes with the expert and what doesn't:

| Changes with the expert (a decision) | The same for every expert (a fact about the moment) |
|---|---|
| steering, pedal | speed, margins, position, heading |
| planned speed | curvature ahead, next corner |
| the 1.5 s plan | the mask |

The same frames with three experts' labels (v4's three paces): the slower one brakes earlier and harder and plans slower
corners; its steering hardly changes.

![the same frames, three experts](img/v5_v4_targets_paces.png)

One frame, several labels: the picture is the same, the label depends on the % asked (v4 drew one pace per sample;
v5 trains every nearby % at once):

![one frame, three paces](img/v5_builder_pace_sampling.png)

### 6.3 How each target came to be

| Target | v1 / v3 | v4 | v5 | Why it changed |
|---|---|---|---|---|
| steering, pedal | the expert's command | the chosen pace's | every nearby expert's | the speed dial |
| speed, planned speed | in the extra branch | moved to the driving branch | the same | a camera-only network must estimate speed; it decides the pedal |
| position | `n` in metres | wheel margins + % of the half-width | the same | metres don't mean the same on every track (02_tracks.md) |
| curvature ahead | 0.5, 1, 2 m | + 4 m | the same | a longer look, the same meaning on every track, no threshold |
| next turn / since the last turn | metres, from roboracingleague_1's radius | **dropped** | — | the threshold means something else on every track; and "the next turn" 15–20 m away is often invisible, so it would teach the network to memorise where it is on each track |
| braking distance | to the expert's next braking point | the chosen pace's | **replaced by the next corner (geometry)** | a braking point depends on the expert and its speed; a corner doesn't |
| the plan | 1.5 s ahead | the chosen pace's | every nearby expert's | |
| line mask | a colour rule (bright and grey) | the guided line detector, 1 class | **5 classes** | v4's network looked at landmarks; the layout of the road (road, which line is which) is what matters |

**"s in disguise":** in v1, several side targets were really the **position on the lap** in disguise (they could be read
off a lap map, not off the picture). That helps memorising the track rather than seeing it. Every target since then must
be **visible in the picture** or measurable from its motion.

### 6.4 What the targets say about each other (measured on the v4 data)

![how every target moves with every other](img/v5_lab_correlations.png)

- **Margins and position are one number:** ±0.96 with each other.
- **The curvatures form a chain:** 0.5 m ↔ 1 m 0.89; 1 m ↔ 2 m 0.75; 4 m is nearly independent of 0.5 m.
- **The planned steering is the curve further ahead:** plan steer 0.5 s goes with curvature 2 m (−0.82); plan steer
  1 s with curvature 4 m (−0.75).
- **Speed and planned speed: 0.69.** The car is usually near the speed it should have.
- **The pedal stands almost alone:** its strongest partner is plan speed 0.5 s (0.53).
- So the ~19 targets carry about **5 independent pieces of information**: where I am, the curve near (0.5–1 m), the
  curve far (2–4 m), how fast I should go, how fast I go.

**What steering follows:**

| Steering vs | r |
|---|---|
| curvature 0.5 m ahead | **−0.80** |
| curvature 1 m ahead | −0.74 |
| curvature 2 m ahead | −0.56 |
| position % | −0.31 |
| heading | −0.18 |
| speed | −0.16 |

![steering vs curvature and heading](img/v5_lab_steer_vs.png)

The road **0.5–1 m ahead** decides steering. Each track forms its own band, but all bands follow the same slope.

More findings that shaped v5 (speed belongs to the pedal, the copycat shortcut, the pedal as an on/off switch):
15_lab_findings.md.

### 6.5 How the targets enter the loss (weights)

| Group | Weight |
|---|---|
| steer | 1.0 |
| pedal | 1.0 |
| speed, planned speed | 0.5 |
| position (margins, %, heading), curvatures, next corner, plan | 0.25 each |
| 5-class mask | 0.2 |

Targets are normalised with the training mean and std. Details, frame weights and the safety terms:
11_training.md.

### 6.6 Mirroring

Half the samples are mirrored left ↔ right (09_augmentation.md). All 8 frames are flipped, and the
targets flip with the picture:
- steering and every planned steering change sign;
- position % and heading change sign;
- the curvatures change sign;
- the left and right margins swap;
- the mask's left and right line classes swap.

The pedal, speeds, planned speeds and corner targets don't change.

![mirroring a real frame](img/v5_v4_targets_mirror.png)

### 6.7 Why so many side targets

They are **auxiliary tasks**: never used to drive, but they make the network represent what a driver needs
(multi-task learning: the side heads teach the shared backbone).
- The **speed** target forced it to measure motion between frames: v1, with too short a history, could not tell its
  speed and braked late.
- The **mask** shows it where the lines are: without it, v4 looked at landmarks.
- The **corner** and **curvature** targets say what is coming.
- The **plan** links the near road to the next 1.5 s.

![extra heads teach the backbone](img/v5_o_multitask.png)

## v5: dataset
```bash
py -3.13 v5/build.py          # recordings_v5 (+ v5_labels.csv, masks5.npz per session) -> v5/cache/
```

| Output (in `v5/cache/`) | What |
|---|---|
| `frames.pkl` | one row per kept frame: session, track, expert, kind, split, picture, car state, shared targets |
| `labels.npy` | (frames × 10 expert slots × 21) every kept expert's driving labels; NaN = no such expert |
| `samples.npz` | per sample: its 8 history frame rows, split, track, sampling probability, which expert drove |
| `kprof.npy` | the road's curvature 0–10 m ahead of every frame, every 0.25 m (for safety loss A) |
| `experts.json` | per track: slot → expert name and measured %, the held-out slot |
| `report.txt` | counts and checks |

![the builder (v4)](img/v5_builder_overview.png)

v5's build: **208,318 frames → 199,847 samples** (train 160,454 / validation 39,393).
- Samples per kind: clean 61,134, noise 76,035, edge 30,493, start 24,828, too-fast 7,357.
- Checks: the curvature lookup matches the recorded curvature within 0.00018; the computed wheels-out disagrees with
  the recorded one on 9 frames of 208,318.

One sample through the whole pipeline (v3's figure; v5 adds the 5-class mask and every expert's labels):

![one sample through the pipeline](img/v5_pipeline_overview.png)

### 8.1 A sample = 8 pictures

A sample is a frame **and its past**: the pictures 0, 1, 2, 3, 4, 6, 8 and 10 frames earlier (0.05 s each, the last
0.5 s), all from the same uninterrupted **segment** of driving.
- Past frames are picked **by timestamp** (within 0.025 s of their ideal time), so a dropped frame can't silently change
  the time gap.
- **Never mix** frames from before and after a teleport.
- **"No real past" is refused** (8,279 frames): a frame whose 8-picture past crosses a teleport, a dropped frame or the
  start of a saved window. Repeating the first picture there would show a still picture while the car moves, since the
  simulator keeps the car's speed through a teleport: a false motion cue.
- Exception: a standing start may repeat its first picture, since the car really is standing still.

![the 8-frame history](img/v5_pipeline_history.png)

### 8.2 Cleaning: which frames are refused, and why

**The principle:** every frame's label is the expert's command for that exact moment, whoever drove. So a frame from a
bad moment (near the edge, after a mistake) still teaches the **right** action, and those are the most valuable frames:
they teach recovery. A frame is refused only when **its label can't be trusted**, or when it would teach a
contradiction:
- the car touches an obstacle (`tel_hit`);
- it is settling after a teleport, or stuck;
- **the lead-up to an excursion** (below);
- its 8-frame history is broken or fake (8.1).

**Excursions are kept, their lead-up is not** (decided for v5).
- An excursion is a run of frames with 3+ wheels out. Its labels are the expert's recovery, worth learning.
- The frames that **led** there show the car drifting out while the label says "stay in": the network would learn
  that this picture goes with that command, while the car went out anyway. So:
  - the lead-up is removed, from the last frame where the car was on its line (within 0.10 m, at most 1 wheel out), at
    most 3 s back;
  - the excursion and its recovery are kept, as a new segment (no history across the gap);
  - when they can't be separated (no on-line frame within 3 s before), the whole episode is removed, until the car is
    back on its line.
- In v5: 15 excursions kept, 192 lead-up frames removed.

**How this rule evolved:**
- **v3** removed the whole incident: from the last good moment until the car had been fine for 1 s.
- **v4** kept the lead-up and the recovery (only ±0.5 s around 3+ wheels out removed), following the research below:
  529 frames put back, concentrated in the hardest situations.
- **v5** keeps the excursion and the recovery but drops the lead-up.

One real crash (warren), frame by frame. The blue part (4.5–6.3 s) is the recovery, refused by v3, kept since:

![a crash incident](img/v5_pipeline_incident.png)

What v3's whole-incident rule refused, by kind: lead-up frames (the car drifting toward a crash, labelled with how to
avoid it) and recovery frames (coming back, labelled with how to get back):

![refused frames by kind](img/v5_builder_refused_kinds.png)
![refused frames per track (v3 rules)](img/v5_pipeline_removed.png)

**The research behind keeping recoveries:** PilotNet, DART, conditional imitation learning, ChauffeurNet
(05_recording.md). The one condition is that the label is the expert's correction.

**Checks run on the v4 data** (each a separate tag, so every rule could be switched; the same recorder and rules make the
v5 data):

| Check | Found | Action |
|---|---|---|
| Broken history (a missing past frame) | 1,050 frames | **refused**, never patched; the cause, dropped frames, fixed in the recorder (05_recording.md) |
| Fake history (first frame repeated while moving) | 2,037 frames | refused ("no real past") |
| Collision window | the car is free 1.15 s after impact | covered by the other rules |
| Car facing 60–90° off the track | 133 frames | kept: bad starts at odd angles, valid "steer back" labels |
| Frozen images, tilted car, speed jumps, a car facing backwards | 0 | none needed |

![what the v4 cleaning refused, per track](img/v5_audit_refused.png)

**Trim:** every track to 200 lap-equivalents, cutting the same share of every expert × kind. Also fixed at build:
roboracingleague_1/smooth5's 18 extra clean sessions are dropped.

### 8.3 Validation: what is kept aside, and what it measures

**The lesson from v3:** validation error kept improving until epoch 40, but **driving peaked around epochs 10–15**.
Offline numbers don't rank driving models. Validation is used to spot problems (overfitting, a broken target); the
judge is the live test (12_testing.md). (Codevilla et al. 2018 found the same: offline error doesn't
reliably predict driving.)

![validation error vs driving, v3](img/v5_research_val_vs_driving.png)

The options considered:

| Option | Kept aside | Measures |
|---|---|---|
| **A. By session** | whole sessions of every track | new laps of tracks it knows |
| B. One whole track | e.g. all of warren | an unseen track, but that track is missing from training |
| C. A stretch of every track | e.g. 15 % of each lap | unseen corners on known tracks |
| D. Driving tests | laps in the simulator | what we really care about |

**Chosen: A + D**, plus tests on tracks never trained on.

![validation options](img/v5_builder_validation.png)

- **Whole sessions only.** Neighbouring frames are near-copies, so a random frame split would make validation look too
  good. A session is all training or all validation, with its mirrored copies, every 8-frame history and every
  expert's labels.
- **v5: every 5th session of each kind, in expert order, from a seeded start** (`VAL_SHARE` 0.20, `VAL_SEED` 5):
  ~20 %, balanced over tracks, kinds and experts, the same every rebuild.
- **Plus a held-out %:** on every track, one middle expert's **labels** are never trained on. Its pictures are used with
  the other experts' labels. Validation then measures the dial at a % the network never learned ("held-out % steer
  error"). In v5.1 it equals the normal error (0.032 vs 0.033): the dial interpolates.

![the dataset and its split](img/v5_r_dataset.png)
![split by whole sessions](img/v5_readme_06.png)

### 8.4 Sampling: what a batch contains

**Tracks equal:** each track gets 20 % of the training draws, whatever its frame count. As the data come, mini_monaco
(the longest lap) would get ~1.6× the practice of generated_track, and the model gets better at what it sees most.

![share of training per track: as the data come vs equal](img/v5_builder_track_share.png)

**Inside a track, balanced** over cells of (1 m of lap × 0.2 m/s over the driver's planned speed). A sample's probability
is ∝ 1 / (cell count)^0.5. Rare situations (too fast, slow after a recovery) are drawn more often than their share of
frames, but not to the point of drowning the normal driving.

![balanced sampling cells on real data](img/v5_v4_model_cells.png)

**A batch of 64 = 16 runs of 4 consecutive samples.** Neighbours share most of their 8 pictures, so about 3× fewer
pictures are read.

![a batch: 16 runs of 4 consecutive moments](img/v5_v4_model_batch.png)

**Every expert within ±2 % of the driver is a target at once** (10_model.md): one picture, several labels,
one per nearby % (never the held-out one).

### 8.5 Loading ([v5/data.py](../code/v5/data.py))

- **CPU workers** build whole batches: which frames, the decoded pictures, the line masks, where the boxes go. Every
  random choice comes from (seed, epoch, batch, GPU), so the result doesn't depend on which worker built it. This is
  what makes a stop + resume exact.
- **The GPU** does the targets, the augmentation (09_augmentation.md), mirroring and the network.
- **Masks** are memory-mapped files made once (`make_masks()`); a builder for a new data set reuses the existing ones and
  computes only new sessions (`extend_masks()`).
- **On Kaggle** the PNG pictures are decoded once at the start of the session into raw pixels on the local disk
  (`v5/kaggle_prepare.py`): 4 CPUs can't decode PNGs fast enough to feed two T4s while training.

![data loading](img/v5_v4_model_loading.png)

### 8.6 What the data looks like (v4 audit, same method)

![usable frames per track and kind](img/v5_audit_kinds.png)
![speed per track](img/v5_audit_speed.png)
![frames per metre along each lap](img/v5_audit_lap_coverage.png)

At least ~200 frames per metre of every lap, medians 317–436 (v4). One random usable frame of each kind, per track:

![roboracingleague_1](img/v5_audit_samples_roboracingleague_1.png)
![generated_track](img/v5_audit_samples_generated_track.png)
![warren](img/v5_audit_samples_warren.png)
![warehouse](img/v5_audit_samples_warehouse.png)
![mini_monaco](img/v5_audit_samples_mini_monaco.png)

## v6: recording
State on 2026-12-04, 07:00. All v6 data is recorded and uploaded to Kaggle. Training has not started.

![v6 data: pictures per set and kind](img/v6_v6_data_sets.png)

### 1. The data sets

| Set | Roads | Pictures | Size | Kaggle datasets | Use |
|---|---|---|---|---|---|
| Main | 82 training roads | 1,243,698 | 236.6 GB | `donkey-v6-<road>` (two team accounts) | training |
| Top-up (fast) | roads that could make more fast pictures | (inside the main numbers) | 1.39 GB | `donkey-v6-topup` | training |
| Extra | the same 82 roads | 375,450 | 72.1 GB | `donkey-v6x-<road>` | training |
| Validation, moved | gtrack2, mix46, rrl3, tight1 | 65,260 | 11.8 GB | `donkey-v6-<road>` | validation only |
| Validation, held out | 12 roads (list below) | 48,881 | 9.5 GB | `donkey-v6-<road>` | validation only |
| Test | the 5 original tracks | the v5 recordings | (v5 datasets) | v5 datasets, never deleted | final test |

`<road>` is written with dashes, for example `donkey-v6-loop-v6-mix26`. Every dataset contains one folder per road:
`<road>/<expert>/<kind>_<nnn>/frames.csv`, `session.json`, `images/*.png`.

The 12 held-out validation roads are mix8, mix9, mix12, mix18, mix26, mix38, mix60, mix62, mix63, mix71, warehouse3 and
warren3. The road lists are in `v6/roads/training_roads.json`: `training` has 82 roads, `validation` has 16,
`recorded_but_validation` has the 4 moved roads, `heldout` has the 12, and `test` has the 5 tracks.

**Storage.** Kaggle limits private datasets per account. The account filled up at a listed ~208 GB (the error
said 127 MB left), so later uploads went to a second team account.
Every dataset has the whole team as writers.

### 2. The kinds of driving

Every picture is labelled with the command of the **best** expert at the car's real position (`rec.seq`). The car
itself may be driven by another expert (`rec.drive_seq`), for example a smooth expert or a recovery. The label is
therefore always the best way to drive from where the car really is.

| Kind | What the car does | Main | Extra | Validation (12) |
|---|---|---|---|---|
| clean | an expert drives its own line | 29.9 % | 39.6 % | 59.9 % |
| noise | the expert is pushed off its line by small steering / pedal pushes | 29.9 % | none | none |
| edge | the car is placed off its line, towards an edge, and must come back | 15.1 % | 35.3 % | 15.8 % |
| start | standing start | 10.1 % | 10.6 % | 10.9 % |
| fast | the car arrives too fast before a braking zone and must brake | 15.0 % | 14.6 % | 13.4 % |

The experts are the best line plus the smooth family (smooth1-8, each a little slower and gentler) and the safe
expert, see v6_experts.md. An expert whose plain laps go over the line in the car model is refused on
that road (`v6/roads/unsafe_experts.json`, empty since 2026-12-01).

**Clean laps.** Rule (2026-12-03): every expert drives at least 2 clean laps on every road. They are laps 2
and 3 of its 3-lap live check (lap 1 starts from the line and is not saved). An expert whose live lap is more than its
planned gap + 1.15 points slower than best is dropped on that road. On the main set the clean pictures are 30 % of the
road, and the other kinds follow the planned split.

**Extra set** (user, 2026-12-03 and 12-04: "+70 GB, more of the same roads", "all the situations the model must see
that are not harmful", then "no noise kind"). Per road, 0.32 x its good main pictures, split clean 40 / edge 35 /
start 10 / fast 15. It adds a situation the main set does not have: **edge recoveries in bends** (0.5 < |curvature|
<= 1.0 per m). Before, edge pushes were only made on fairly straight road; on some roads 70 % of the road is bends.

**Validation set (12 held-out roads).** `record_v6.py --validation`: 1 saved clean lap per expert, the events at half
the main split, no noise. That is about 0.25 x a training road. It is smaller because the account had only ~10-15 GB left
after the extra set, and validation needs a stable measure, not volume. On mix26 no fast pictures exist: only best has
a safe fast setup there and no point matched.

### 3. Safety: never 3 wheels over the line

The rule (user): no expert ever puts 3 or more wheels over the line, not even in a try that is thrown away.

**Recovery limits per point.** For edge and fast events, `v6/research/recovery_limits_gpu.py` simulates, in the fitted
car model, every start the recorder can make: every point of the road, every expert, every push size and nose angle
(edge 0 / 4 / 8 degrees), from the worst start state (speed +0.27 m/s, travel direction off, landing error of the
teleport). A size is allowed at a point only if every start comes back with at most 2 wheels over the line, where the
line is moved in by the model's measured error (0.14 m while pushed off the line, 0.07 m while on it). The recorder
draws sizes up to 90 % of that limit, and the point's limit is the smallest of the point and its neighbours. The
tables are `v6/roads/recovery_limits/<road>.npz`. The bend edge tables of the extra set are
`v6/roads/recovery_limits_v2/<road>.npz` (`noise_limits_gpu.py --edge-only`), made the same way.

**Acceptance test.** `v6/research/recovery_verify.py` is independent of how the limits were computed: it draws setups
exactly as the recorder does and simulates them from the worst starts. Every one must be safe.

| Roads | Test | Setups per draw | Unsafe |
|---|---|---|---|
| 82 training roads | 3 random draws, after 4 rounds of refusals | 1,279,039 | 0 |
| 12 validation roads | 3 random draws, after 1 round | 210,897 | 0 |
| bend edge tables, 49 roads | 3 random draws | 73,138 | 0 |
| bend edge tables, the 12 validation roads | 3 random draws | 3,584 | 0 |

**Refused points.** Safety is not monotone in the push size: a point can be safe at 0.5 m and not at 0.075 m. Where the
acceptance test finds an unsafe setup that the limits allowed, that point is refused (limit 0, so its neighbours too).
The list is `v6/roads/recovery_refused.json`: 11 points on 6 roads. `recovery_limits_gpu.py` applies it every time the
limits are rebuilt, and `v6/research/add_refusals.py` adds new ones from a test.

**Stale limits on mix11 (found 2026-12-04).** mix11's experts were re-planned on Dec 2 (grip 6.0), but its limits were
from Dec 1, and the first acceptance test (one draw, Dec 1) ran before the re-plan. A second and third draw found 193
unsafe setups on mix11. Its limits were recomputed and pass. Its main and extra recordings used the old limits; only
clean sessions were kept (6 sessions rejected in the main set, 3 in the extra). **Rule from now on:** whenever an
expert family is re-planned, recompute that road's limits and run the acceptance test with 3 draws.

**Strict acceptance.** A session with any picture where 3+ wheels are over the line is rejected whole, and no
picture of it is kept.

### 4. The off-road events of the main recording, and the fix

In the main recording, 129 edge / fast events went 3+ wheels out in the real simulator (61 edge, 68 fast hand-overs
of kind C), about 0.85 % of the started events. All were rejected, but the rule says none may happen.

**Causes** (found in the car model, 2026-12-03):
1. During the edge / fast recovery window the noise pushes kept running, but the limits were computed without
   noise. In the car model: 0 % out without noise, 0.84 % edge and 0.72 % fast with it, the same rate as the real
   recording. Fix: no noise in recovery windows.
2. The noise laps themselves: 217 noise sessions (86,455 pictures) have pictures with 3+ wheels out. They are listed
   in `recordings_v6/excluded_sessions.json`, and **training must skip them**. Open-loop pushes in tight bends proved
   chaotic: a push that was safe from one start went out from nearby starts. The noise kind was retired.
3. Noise sessions were accepted without the strict rule. Every kind is now accepted strictly.

**Result in the real simulator after the fix:**

| Recording | edge events | fast events | start events | 3+ wheels out |
|---|---|---|---|---|
| Main (before the fix) | 6,759 | many tries, 68 out | 2,089 | **129** |
| Extra (after) | 2,202 | 4,103 | 658 | **0** |
| Validation (after) | 127 | 580 | 88 | **0** |

At the main recording's edge rate (0.9 %), 0 out of 2,202 edge events would happen by chance with a probability of
about 10^-9. (Event counts are the recorder's tries, including tries skipped before a push, for example "no safe size
here".)

### 5. What training must do with this data

- Training: the 82 `donkey-v6-*` training roads + `donkey-v6-topup` + the 82 `donkey-v6x-*`.
- Skip every session in `recordings_v6/excluded_sessions.json`.
- Never train on the 16 validation roads; the 4 moved roads' datasets still exist and must be skipped.
- The 5 original tracks (v5 data) are the final test.

### 6. Files

| File | What |
|---|---|
| `recording/record_v6.py` | the recorder: kinds, quotas, `--extra F`, `--validation`, strict acceptance |
| `recording/night_v6.py` | runs 1-4 simulators, adapts their number to freezes, uploads; `V6_EXTRA`, `V6_VALIDATION` |
| `recording/val_chain.sh`, `val_chain2.sh` | the night of 2026-12-04: limits, tests, then the validation recording |
| `v6/research/recovery_limits_gpu.py` | the per-point limits; `LIMITS_PART_NAME`, `--merge 3`, refusals |
| `v6/research/noise_limits_gpu.py` | the bend edge tables (`--edge-only`) |
| `v6/research/recovery_verify.py` | the acceptance test (`VERIFY_ROADS`, `VERIFY_SEED`, `VERIFY_LIM`) |
| `v6/research/add_refusals.py` | adds unsafe setups from a test to `recovery_refused.json` |
| `v6/data_check/kaggle_complete.py` | every Kaggle dataset complete (file list vs what was zipped) |
| `recordings_v6/_uploaded.json`, `recordings_v6_extra/_uploaded.json` | which dataset holds which road |
| `docs/figures/v6_data_figures.py` | the figure above |
