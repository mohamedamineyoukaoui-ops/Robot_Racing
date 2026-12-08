# Experiments and explainability

## v5: lab findings
Before v5 was designed, the v4 data and models were taken apart to find out what the targets say, why v4 drove badly,
and what a camera network can learn. These are the measurements; each one led to a v5 choice. Numbers come from the
v4 dataset (112,666 frames, 5 tracks, pace-1.0 labels unless noted) and the v4 models.

### 15.1 The five findings in one look

1. **Steering is mostly the curve 0.5–1 m ahead.** Nothing else comes close. → steering from the current picture.
2. **Knowing the speed doesn't help steering, but helps the pedal a lot** (pedal error 0.080 → 0.050). → the motion
   encoder feeds the pedal only (the split).
3. **Copying the last command is as good as reading the road** (0.036 vs 0.033). → why history-fed networks become
   copycats.
4. **The pedal is nearly an on/off switch:** full throttle 66 % of the time; "how far below the planned speed am I"
   decides the rest. → braking weights, too-fast recordings.
5. **The paces differ in pedal, not in steering:** steering at 0.8 vs 1.0 correlates 0.94, pedal only 0.63. → the % input
   in the heads.

### 15.2 What steering follows

![steering vs curvature and heading](img/v5_lab_steer_vs.png)

| Steering vs | r |
|---|---|
| curvature 0.5 m ahead | **−0.80** |
| curvature 1 m ahead | −0.74 |
| curvature 2 m ahead | −0.56 |
| position % | −0.31 |
| heading | −0.18 |
| speed | −0.16 |

Each track forms its own band, all with the same slope. roboracingleague_1 is the odd one: the only track at full lock
(11 % of its samples, 0.2–1 % elsewhere); its turns are tighter than the car can follow at that speed.

### 15.3 Does knowing the speed help steering?

The same small model (gradient boosting) trained three times with more knowledge each time, given the **true** values
instead of a camera, scored on the validation laps:

| Knows | Steering error | Pedal error |
|---|---|---|
| the road (curvatures, heading, position) | 0.039 | 0.080 |
| the road + the speed | **0.039** (no change) | **0.050** (−38 %) |
| the road + the speed + the last command | 0.018 | 0.022 |

![what each piece of knowledge is worth](img/v5_lab_speed_helps.png)

- **For steering, the speed adds nothing:** the expert steers by the road, at any speed it drives.
- **For the pedal, the speed matters a lot:** "accelerate or not" depends on how fast you already go.
- **The last command halves both errors:** that's the copycat temptation, measured. Offline it looks like a great clue;
  driving, the "last command" is the network's own, so its mistakes get copied forward.

**The ceiling for a camera network** (v4 experiment E2): from the car's true state, a gradient-boosted model reaches
steering 0.033 and pedal 0.068 (guessing a constant: 0.245 / 0.331). Steering depends mostly on the curvature 0.5 m ahead
and the heading; the pedal on speed, curvature and the pace. v3's camera network on its one track reached 0.034, near
that ceiling.

![feature importance from the true state](img/v5_v4_exp_e2_state.png)

### 15.4 The copycat shortcut in numbers

"Repeat the command of k frames ago" against "read the current state":

| | Copy 1 frame ago (0.05 s) | Copy 2 frames ago | Copy 4 frames ago | From the current state |
|---|---|---|---|---|
| Steering error | **0.036** | 0.063 | 0.115 | 0.033 |
| Pedal error | **0.043** | 0.078 | 0.133 | 0.068 |

![copying the past vs reading the road](img/v5_lab_memory.png)

A network that sees 8 past frames can work out the last command from how the picture moved. Training rewards that
shortcut, and it fails in closed loop (Wen et al. 2020; de Haan et al. 2019, "causal confusion").

### 15.5 The pedal

![pedal](img/v5_lab_pedal.png)

- Full throttle 66 % of the time; hard braking only 0.6 %. The rest sits mostly between 0.5 and 1.
- The pedal follows **planned speed − current speed**: above zero, full throttle; near zero, it modulates; below zero,
  it brakes.
- Braking samples are rare (≈ 650 hard-brake samples in v4).

### 15.6 The paces on the same frames

![pace 1.0 vs pace 0.8 labels](img/v5_lab_paces.png)

| Target | 1.0 vs 0.9 (r) | 1.0 vs 0.8 (r) | Mean gap 1.0 vs 0.8 |
|---|---|---|---|
| Steering | 0.97 | 0.94 | 0.10 |
| Pedal | 0.76 | **0.63** | 0.40 |
| Planned speed | 0.98 | 0.97 | 0.31 m/s |
| Braking distance | 0.86 | 0.65 | 2.5 m |

Where they differ (v4 experiment E1): on 74–87 % of frames the steering differs by more than v3's error. The slower
experts also keep a bigger margin, so they drive a slightly different line everywhere. Around corners the planned speeds
differ by up to 1.4 m/s; on long straights they're almost equal.

![planned speed, pace 1.0 minus 0.8, along the lap](img/v5_v4_exp_e1_paces.png)

**Is the expert left-right symmetric?** (E6) Against the curvature of the line it follows, its steering has no bias
(constant term −0.002 to +0.004; +0.022 on roboracingleague_1). So mirroring is safe.

![left vs right turns](img/v5_v4_exp_e6_symmetry.png)

### 15.7 The tracks are different worlds

![per-track distributions](img/v5_lab_tracks.png)

| Track | Mean steering (abs) | Mean speed | Full-lock steering |
|---|---|---|---|
| roboracingleague_1 | **0.49** | **2.9 m/s** | **11.1 %** |
| generated_track | 0.29 | 3.6 m/s | 0.2 % |
| warren | 0.19 | 4.2 m/s | 0.2 % |
| warehouse | 0.23 | 3.8 m/s | 1.0 % |
| mini_monaco | 0.28 | 3.7 m/s | 0.4 % |

v3 trained on 65,640 samples of roboracingleague_1 alone (with DAgger); v4 had 17,352 of it, 3.8× fewer. The warren and
warehouse expert cuts corners (position near ±75 %); mini_monaco drives closer to the middle.

### 15.8 Why v4 drove badly: the diagnosis

v4 P3 and P4 trained 40 epochs on Kaggle without a problem: every loss fell steadily, no overfitting. Driving, both left
the road within seconds. Step by step:

**1. The test itself had a trap: reaction delay.** The first test made even the expert fail at ~28 m, where v3 always
got stuck: the model ran inside the loop (~15 ms, peaks of 140 ms). The full-pace expert fails from ~10 ms of extra delay
(its line is very tight); the pace-0.8 expert completes 3 clean laps even with 40 ms. → fair tests at pace 0.8, then the
fast loop (12_testing.md).

![the expert vs added delay](img/v5_v4_diag_delay.png)

**2. The speed control was fine, the steering wasn't** (pace 0.8, metres driven, roboracingleague_1):

| | P3 | P4 |
|---|---|---|
| expert steers, **model pedal** | 131, 131 (clean) | 131, 131 (clean) |
| **model steers**, expert pedal | 13, 13 | 94, 132 |
| model does both | 28, 28 | 11, 11 |

![who steers, who brakes](img/v5_v4_diag_split.png)
![P4 vs the expert on the first corner](img/v5_v4_diag_lap.png)

**3. Not the augmentation:** without it, P3 learned 4× faster and drove just as badly. Something the validation error
doesn't measure was at work.

**4. The clue: the network continued its own motion.** At each change of direction it was late and too weak, and kept
steering into the old turn while the expert straightened.

![model vs expert in the same situations](img/v5_v4_diag_lag.png)

**5. Only the current frame:** worse offline (0.091 vs 0.081), but **steering 3× better on the track** (30–45 m vs 13 m)
and 0 frames late instead of 1–2. That's the signature of the copycat problem. Alone it was no better: one picture can't
show the speed, so its pedal was poor. → **the split** (v4.6, then v5.1).

**6. Too weak on some tracks:** the slope of the network's steering against the expert's was 0.54 on warren and 0.70 on
warehouse: too little steering drifts the car wide.

**7. Too little training per track:** on the same roboracingleague_1 frames, v3 (one track, 40 epochs + DAgger) was 2–10×
more accurate than v4 on every target. v4 had ~5× less training per track and no DAgger.

![errors relative to v3, target by target](img/v5_v4_diag_targets.png)

**8. Where they looked:** v3 followed the white line just ahead of the car. v4 looked at the far road; without
augmentation, at ceiling lights and banners (it recognised **where** it was on the lap).

![v3](img/v5_v4_diag_attention_v3_run_2.png)
![v4 P3](img/v5_v4_diag_attention_v4_p3.png)
![v4 P3 without augmentation](img/v5_v4_diag_attention_v4_p3_no_aug.png)
![v4 P4](img/v5_v4_diag_attention_v4_p4.png)
![v4 P3, current frame only](img/v5_v4_diag_attention_v4_p3_no_aug_1_frame.png)

### 15.9 Where v4 looked, and why

v4 P2 (epoch 103) on 300 frames of a clean warren lap:

| Test | Result | So |
|---|---|---|
| Where is the peak, frame by frame? | row 8 of 25 in 294 of 300 frames; columns 13–20 | one fixed row near the horizon, sliding left and right |
| No picture, only the position vectors | already looks at row 8 | the **row** comes from the position vectors |
| Mirror the picture | the map flips with it | the **column** comes from the content |
| Which pixels move the steering? | 12 % on the white lines (8 % of the picture), most around the far road band | the near lines are barely used |
| Which frames move the steering? | current frame **18 %**, the 7 older **82 %** | the past weighs 4× the present |

![where v4 looked, and why](img/v5_v4_attention_why.png)

Each token sees a 53 × 53 px patch. The token at the vanishing point sees both lines meeting and whether they bend: the
curve ahead and the heading, in one patch. A cheap shortcut. But the network **did** know where the car sat between the
lines (its summary gave the position within 3 % of the half-width) and where the lines were (the mask head found 90 % of
the line tokens). The problem was how the steering used it: 82 % from the past frames.

### 15.10 Every target, the same way: what v4 knew

Validation, 4,480 samples. "Removed" = how much of a blind guess's error (always the median answer) the network takes
away: 100 % = perfect, 0 % = no better than guessing.

| Target | Error | Blind guess | Removed |
|---|---|---|---|
| **steering** | 0.053 | 0.260 | **80 %** |
| **pedal** | 0.059 | 0.142 | **58 %** (warren **−4 %**: no better than "always full throttle") |
| planned speed | 0.046 m/s | 0.688 | 93 % |
| speed now | 0.112 m/s | 0.779 | 86 % |
| margins | 0.02 m | 0.25 | 92 % |
| **position** | **3.2 % of the half-width** | 42.6 | **93 %** |
| heading | 0.028 rad | 0.176 | 84 % |
| curvature 0.5–4 m ahead | 0.056–0.061 1/m | ~0.28 | 78–80 % |
| plan: steering in 1.5 s | 0.085 | 0.240 | 65 % |

![every target](img/v5_v4_target_quality.png)

- **Where the car is, is known very well** (position to 3 % of the half-width); the road shape and heading well.
- **The weakest targets are the commands themselves**, the pedal most.
- Offline almost everything looked good, yet the car failed: the weak link was not seeing, but turning what it saw into
  commands, plus the copycat channel.

**v3 before DAgger, v3 after DAgger and v4, on the same frames** (roboracingleague_1, error and % removed):

| | v3 before DAgger | v3 after DAgger | v4 |
|---|---|---|---|
| **laps driven (of 3), 3 runs** | **0, 0, 0** | **3, 3, 3** | **0, 0, 0** |
| steering | 0.046 (90 %) | 0.040 (92 %) | 0.055 (88 %) |
| pedal | 0.061 (81 %) | 0.058 (82 %) | 0.071 (78 %) |
| position | 0.022 m | 0.018 m | 0.019 m |

![v3 vs v4, every target](img/v5_v4_v3_targets.png)

**Before and after DAgger, v3 scores almost the same on every target, but one drives 0 laps and the other 3/3/3.** The
scores on recorded frames barely tell who can drive; DAgger's gain is in recovering from the model's own mistakes, which
recorded frames hardly contain. On the other 4 tracks, v3 was worse than a blind guess; v4 removed 45–93 %.

### 15.11 What these findings became in v5

| Finding | v5 |
|---|---|
| Steering = the curve 0.5–1 m ahead; speed adds nothing to it | the split: steering from the current picture only |
| Speed matters for the pedal (−38 %) | a motion encoder over the 8 frames, feeding the pedal and speeds |
| Copying the last command ≈ reading the road | no command input; the split removes the copy channel |
| The paces differ in pedal, not steering | the % enters the heads only, late |
| The pedal is on/off around "planned − current speed"; braking is rare | braking ×3 / ×2, too-fast recoveries ×2, too-fast sessions |
| The tracks differ; roboracingleague_1 is hardest | tracks drawn equally; the same laps per track |
| Not enough training per track, no DAgger | 2× the data, every expert labels every frame (up to ~5 labels per picture), DAgger (v5.6) |
| v4 looked at landmarks and the far road | augmentation kept (lighter), a 5-class mask of the road layout |
| At full pace even the expert fails with > 10 ms delay | the CUDA-graph loop (15–18 ms), the car model with its real delay |

## v5: explainability
This section collects the attention maps and the explainability studies run on v5.1 and on the older versions.

### 17.1 What the maps show (and what they don't)

The network reads steering and pedal from one **summary token** that, in each of the 2 attention layers, collects
information from the 800 image patches (10_model.md). The maps show, for each patch, **how much the summary
token collects from it** (the attention weights of the summary token, mean of the 4 heads). Per frame they sum to 100 %.

Two cautions, important for everything below:
- **Attention is where the summary token reads, not everything the network uses.** From layer 1 on, every patch has
  already mixed with the others, so a far patch can carry information from the near lines. Whether attention weights are
  an explanation at all is debated (Jain & Wallace 2019, "Attention is not Explanation"; Wiegreffe & Pinter 2019,
  "Attention is not not Explanation").
- **The videos scale each frame to its own peak;** the mean maps use the raw shares.

Tools: [v5/attention_video.py](../code/v5/attention_video.py) drives a model live exactly as in the tests, keeps one flying lap
per track and saves every frame's raw attention, line pixels and situation. [v5/mean_map.py](../code/v5/mean_map.py) makes the
maps below.

### 17.2 v5.1 at 3 %

**Video:** one flying lap on each of the 5 tracks, both layers painted over the camera picture, with speed, steering and
pedal. All 5 laps clean: roboracingleague_1 14.00 s, generated_track 7.05 s, warren 10.75 s, warehouse 10.05 s,
mini_monaco 17.10 s.

<video src="media/v51_p3_attention.mp4" controls width="100%" poster="img/v51_p3_video_preview.png"></video>

If the player doesn't show, click the picture to open the video:

![v5.1 attention video (click to play)](media/v51_p3_attention.mp4)

**Map 1: mean over all 1,184 frames, black, with colour bars** (the raw share of attention per patch, in %):

![mean attention, black, colour bars](img/v5_v51_p3_mean_attention_black.png)

**Map 2: the same, black, in the style of the maps below** (each panel scaled to its own peak):

![mean attention, black](img/v5_v51_p3_mean_attention.png)

**Map 3: with synthetic lines**, only to help imagine the road: an idealised straight road, the car centred, painted
lines at ±0.5 m, projected with the fitted camera model, with distance marks. Not data.

![mean attention, synthetic lines](img/v5_v51_p3_mean_attention_synthetic_lines.png)

**Map 4: with the real lines:** grey / yellow = where the painted lines really were in those frames (the detected
white-line target and yellow line, averaged; rare positions faded so the usual ones dominate).

![mean attention, real lines](img/v5_v51_p3_mean_attention_real_lines.png)

**Map 5: by situation** (all tracks; situations from the road's curvature 1 m ahead and the pedal), with the real lines:

![by situation](img/v5_v51_p3_by_situation.png)

**Map 6: by track**, with the real lines:

![by track](img/v5_v51_p3_by_track.png)

What they show:
- **On average it looks at the far road, ~1.5–4 m ahead, where the two lines meet** (row 7–8 of 25). Layer 1 is
  concentrated (the 10 strongest patches hold 32 % of its attention); layer 2 spreads along the horizon band (12 %).
- **Straights:** one tight spot where the lines meet (peak 8.3 %).
- **Bends: it moves towards the outside line**: right of centre in left bends, left of centre in right bends.
- **Braking:** the most concentrated (peak 9.6 %), on the far road where the corner appears.
- **By track:** where the lines converge on warren and mini_monaco; spread along the horizon on the wide warehouse.
- **The near road (closer than ~0.5 m) gets almost nothing,** although it fills the lower half of the picture (150° lens,
  camera 0.19 m up).

### 17.3 What the mask head sees (v5.1)

The mask head predicts, for each of the 800 image patches, its class: outside / road / left line / right line / yellow line
(07_line_masks.md). Unlike attention, this is a direct, checkable output: it can be compared with the
real mask. Scored on **750 validation frames** (150 per track, chosen at random, sessions never trained on), per patch,
as the head is trained (the true class of a patch = its majority class in the real mask). Tool:
[v5/mask_samples.py](../code/v5/mask_samples.py).

| Track | Patches right | Mean IoU | Line precision | Line recall |
|---|---|---|---|---|
| roboracingleague_1 | 97.7 % | 0.85 | 90 % | 89 % |
| generated_track | 98.2 % | 0.78 | 88 % | 83 % |
| warren | 99.3 % | 0.83 | 91 % | 84 % |
| warehouse | 96.8 % | 0.76 | 84 % | 83 % |
| mini_monaco | 98.5 % | 0.76 | 89 % | 75 % |
| **all** | **98.1 %** | **0.80** | **88 %** | **83 %** |

- **Patches right:** share of the 800 patches whose predicted class is the true one (most are road or outside, so this
  is high).
- **Mean IoU:** intersection over union per class, averaged over the classes present: harder, since a thin line counts as
  much as the road.
- **Line precision / recall:** of the patches predicted as a line, how many are that line / of the real line patches, how
  many were found.

In each sheet: the camera picture, the real mask (the training target), the prediction (colours weighted by the
predicted probabilities, so unsure patches look blended) and the wrong patches in magenta.

**The 6 best** (all perfect or nearly: warren's clean grass edges, and one warehouse straight):

![the 6 best mask predictions](img/v5_v51_mask_best.png)

**A typical frame per track** (the median of its 150):

![a typical frame per track](img/v5_v51_mask_typical.png)

**The 6 worst, all on warehouse.** Two different reasons:
- **The real mask is wrong, not the model** (rows 1, 5, 6): the target marks large parts of the road as "outside"
  (warehouse's slightly distorted track model, 02_tracks.md), while the model predicts road where the
  road really is. These frames show the network generalising past a faulty label.
- **Tiny classes** (rows 2–4): a short far yellow dash covers 1–3 patches; missing or adding one patch costs a whole
  class in the mean IoU, while 97–99 % of the patches are right.

![the 6 worst mask predictions](img/v5_v51_mask_worst.png)

What it says for explainability: the image tokens know the road layout well (which line is which, where the road is),
including near the car where the attention rarely looks. So "it doesn't look at the near road" (17.2) doesn't mean it
doesn't see it: the information is there in the tokens; the summary token simply reads it elsewhere.

### 17.4 Older versions (maps already made at the time)

**v1 (3 frames, 255 px, one track), epoch 54, validation lap.** Layer 1 looked far ahead (vanishing point, far line
ends); layer 2 split the work between heads: one followed the near white line, one far points, others the floor
(plausibly the moving texture, for speed). Warning sign: at the braking point two heads looked at **landmarks** (a carpet
patch, the wall): recognising *where the expert brakes* rather than judging speed.

![v1 attention, epoch 54](img/v5_v1_attention.png)

Epoch 54 vs epoch 151 on the same frames: layer 1 barely changed; layer 2 became more spread out.

![v1, epoch 54 vs 151](img/v5_v1_attention_compare.png)

During its own failing drive: compact far spots while on plan; **scattered over the floor, the hall and the barrier
when too fast**, with no focus on the coming hairpin; while leaving the track, one head follows the line it is
crossing.

![v1 on its own drive](img/v5_v1_own_drive_attention.png)

**v2 (MSE loss), same drive:** no meaningful difference from Huber.

![v2 (MSE) on its own drive](img/v5_v2_mse_own_drive_attention.png)

**v3 run 1 (8 frames, 384 px), epoch 18:** still follows the white lines and the far end of the track; looks less at the
walls and banners; one head spreads over the floor texture.

![v3 attention](img/v5_v3_attention.png)

**v3 run 2 vs v4 (5 tracks), 8 points of a lap, last layer:**
- **v3 follows the white line from just ahead of the car to mid-distance**, in every frame.
- **v4 P3 / P4 look mostly at the far road** (horizon, far line pieces, far barriers and cones).
- **v4 without augmentation looks at the background**: ceiling lights, wall banners, signs, i.e. it recognised where it
  was on the lap.

![v3 run 2](img/v5_v4_diag_attention_v3_run_2.png)
![v4 P3](img/v5_v4_diag_attention_v4_p3.png)
![v4 P4](img/v5_v4_diag_attention_v4_p4.png)
![v4 P3 without augmentation](img/v5_v4_diag_attention_v4_p3_no_aug.png)
![v4 P3, current frame only](img/v5_v4_diag_attention_v4_p3_no_aug_1_frame.png)

**v4 P2 (epoch 103), why it looked at one spot** (15_lab_findings.md): the peak was in **row 8 of 25
in 294 of 300 frames**; the row came from the position vectors (it was there even with no picture), the column from the
content (it flipped with a mirrored picture); and 82 % of what moved the steering came from the 7 past frames. Video of a
live warren lap (v4 P2, both layers):

<video src="media/v4_attention_warren.mp4" controls width="100%" poster="img/v4_attention_warren_preview.png"></video>

![v4 attention video, warren (click to play)](media/v4_attention_warren.mp4)

![v4: where it looked, and why](img/v5_v4_attention_why.png)

**v5.1 vs v4:** the same kind of place on average (the far road near the horizon), but v5.1's steering reads only the
current picture, and its spot moves with the road: towards the outside line in bends, tighter on straights and when
braking.

### 17.4b What the CNNs produce (v5.1, 2026-11-28)

The comparison asks how v5.1 responds to unfamiliar roads:
- v5.1 drives its 5 tracks cleanly, but fails on new roads.
- Before the v6 roads are recorded, we want to know which part of the network is the weak link.

This section looks inside the **image CNN** (the backbone: 7 conv layers on the current picture, the steering path of
the split model). The **motion CNN** (8 frames, the speed path) is in 17.4c. Tool: [v5/explain_cnn.py](../code/v5/explain_cnn.py).
To rerun the comparison, set `V5_REC` to the dataset with DAgger sessions and masks. The 99 road views and the five saved drive traces (254 MB) are not included in this repository; `v6/` keeps the projection inputs and mask helpers. The archived results describe the original study.

Frames:
- 300 frames of the 5 trained tracks, from v5.1's own DAgger drives;
- 297 car-camera pictures of the v6 roads in their real-road looks.

The backbone's layers:

| Layer | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Channels | 16 | 32 | 32 | 64 | 64 | 128 | 128 |
| Grid | 294 × 384 | 147 × 192 | 147 × 192 | 74 × 96 | 74 × 96 | 25 × 32 | 25 × 32 (the 800 tokens) |

**Each layer as one colour picture.** For each layer, the 3 main patterns across all its channels are shown as red,
green and blue. They are computed over all frames together, so a colour means the same thing in every frame.

![v5.1 backbone, layer by layer](img/v5_v51_cnn_layers.png)

**The 6 most varying channels of layers 2, 4 and 7,** on warren and on the v6 road mix13 (the same channels on both):

![v5.1 backbone channels](img/v5_v51_cnn_channels.png)

What it shows:
- **The backbone is a line and edge detector.**
  - Layers 1-3 keep textures (grass blades, asphalt grain, cracks) and every edge.
  - By layers 4-5 almost only the white lines, the road edges and the horizon remain.
  - In layer 6 the **left and right lines get different colours** (magenta and red, as in the mask head's classes): it
    already knows which line is which.
  - The yellow centre line is weak from layer 6 on: the network mostly uses the white lines.
- **On the new roads it finds the lines as well as on the tracks.** The same channels pick out the same lines on
  mix13 (layer 4: channels 27, 42, 30, 56; layer 7: channel 73 follows the right line on both).
- **Clutter at the horizon.** Buildings, trees and posters beside the v6 roads light up strongly in layers 1-5 (layer 2,
  channel 17: on warren the right line; on mix13 the left line **and** the whole horizon). The tracks have far less
  there. By layer 7 most of it is gone, but some far objects still show as activity on the 25 × 32 grid.
- **A band along the top row** in layers 6-7 on every frame, a border effect of the convolutions (padding). It carries
  no information about the road, but the attention neck gets it on every frame.

**Measured on all 597 frames** (mean activation over the channels, on the white-line, road and outside pixels, from the
masks):

![line response and track-vs-v6 separability per layer](img/v5_v51_cnn_response.png)

| Layer | Lines / road, trained tracks | Lines / road, v6 roads | Features tell track from v6 road |
|---|---|---|---|
| 1 | 2.4 | 2.4 | 89 % |
| 2 | 3.1 | 4.1 | 89 % |
| 3 | 2.7 | 3.6 | 85 % |
| 4 | 4.0 | 4.7 | 86 % |
| 5 | 3.5 | 4.2 | 81 % |
| 6 | 2.2 | 2.5 | 88 % |
| 7 | 2.4 | 2.6 | 88 % |

- **Every layer responds 2-5 times more to the lines than to the road around them,** and a little more on the v6 roads
  than on the tracks (their lines are bright and clean).
- **The looks still differ:** from any layer's average features, a simple classifier tells "track" from "v6 road" 81-89 %
  of the time (50 % = no difference), from layer 1 on, so mostly from low-level colour and texture.
- *Caution:* the v6 frames are taken with the car standing on the road centre, the track frames while driving, so part
  of that difference is the pose, not the look.

**The mask head and the position on the new real-road looks** (the same test as in research 1b, now on the new looks):

| | 5 tracks | v6 roads, old looks | **v6 roads, real-road looks** |
|---|---|---|---|
| Near white-line pieces found | 94 % | 24 % | **82 %** |
| Position error (% of the half-width, median) | ~2 | 10.1 | **5.6** |
| Heading error (median) | ~1.2° | 4.7° | **3.5°** |

**So far:**
- On the new looks the **CNN sees the lines**: the line-finding gap closed from 24 % to 82 %.
- What remains: **where the car is on the road and which way it points**, about 3 times less accurate than on the
  tracks.
- And **its speed**: on new roads it reads it 28 % too slow (research, investigation 4).
- The next step is the motion CNN (17.4c), then the attention neck that turns the lines into a position.

### 17.4c The motion CNN: how v5.1 reads its speed (2026-11-28)

**What the speed path is:**
- 4 strided convolutions over all 8 pictures at half resolution.
- Joined with the current picture's summary, they feed the speed and pedal heads (10_model.md).
- On new roads v5.1 reads its speed far too low, so it keeps accelerating (18_new_roads.md, investigation 4, 18.6).

Tool: [v5/explain_motion.py](../code/v5/explain_motion.py).

**Frames:**
- the trained tracks: 10 of v5.1's own DAgger drives, 944 inputs;
- 5 v6 roads in their real-road looks: v5.1 test drives with the camera pictures kept (mix13, gtrack, mix1, mix3,
  monaco), 184 inputs.

Each input is 8 pictures picked as in the drive loop. "Dependence" = |gradient × input| of the speed estimate, summed
over a picture or over an image band.

![how v5.1 reads its speed](img/v5_v51_motion_speed.png)

| | Trained tracks | v6 roads |
|---|---|---|
| Speed estimate / real speed | **0.99** | **0.74** (26 % too slow) |
| Picture change between consecutive frames, per m/s (road part) | 5.0 | **4.0** (20 % less) |
| Dependence on the current picture (of 8) | 19 % | **34 %** |
| Dependence on the horizon band (rows 60-120) | 44 % | 48 % |
| Dependence on the near road (rows 200-294) | 13 % | 12 % |

What it shows:
1. **On the tracks it reads its speed almost exactly** (0.99 of the real speed, tight around the diagonal). **On the v6
   roads it reads 26 % too slow, at every speed.**
2. **The v6 pictures move less.** At the same real speed, the road part of the picture changes 20 % less from one frame
   to the next. A network that judges speed from how fast the picture changes then reads lower speeds, which is about
   the size of the error.
3. **It judges speed from the horizon, not from the road under the car.**
   - Per pixel, the horizon band counts about 5 times more than the near road (44 % of the dependence on 60 rows, against
     13 % on 94 rows).
   - On the tracks the horizon is full of close things that move fast in the picture: hall walls, banners, fences,
     roboracingleague_1's stands.
   - On the v6 roads the horizon is 12-50 m away (the distant scenery), so it barely moves.
4. **On the v6 roads it leans more on the current picture** (34 % against 19 %): with little motion to read, it falls
   back on what the place looks like. On the tracks that is a memory of the speed at that spot; on a new road it means
   nothing.

**What this means for v6:**
- **Close things beside the road matter for speed:** walls, fences, posts, kerbs 1-3 m from the road, as on the test
  tracks. So does a road surface with visible grain (smooth asphalt shows little motion).
- **Training must make the speed path read the road, not the horizon.** One way is the background replacement already in
  the augmentation, which stops the horizon from being a reliable speed cue. Another is to weigh the speed target more.
- **The alternative is to give the network the measured speed** (telemetry) instead of making it read it from the
  pictures. That is a design decision, not tested here.

*Cautions:*
- The v6 inputs come from drives that left the road after 20-25 m on 3 of the 5 roads, so they are fewer and include the
  moments before an excursion.
- Gradient × input says where the output is sensitive, not what causes it. The causal test is the scene intervention of
  17.5 D16: the same road with and without close walls.

### 17.4d The attention neck: where the position gets lost (2026-11-28)

**The question.** The CNN sees the lines on the v6 roads (17.4b), yet the position and heading come out about 3 times
less accurate. Is it **where** the neck looks, or **what it makes** of what it sees?

Tool: [v5/explain_neck.py](../code/v5/explain_neck.py). The neck (2 layers × 4 heads) is run by hand to keep its attention.

**Frames, with their true position and heading:**
- 1,203 frames of the trained tracks (v5.1's own DAgger drives);
- 345 frames of v5.1's test drives on 5 v6 roads (the camera kept; the truth from the drive's trace; only frames while
  moving and on or near the road).

On these driving frames v5.1's own outputs are off by:

| | Trained tracks | v6 roads |
|---|---|---|
| Position (% of the half-width, median) | 2.3 | **9.5** |
| Heading (median) | 1.4° | **4.3°** |

**1. Where the summary token reads: the same on both.** The rollout combines the 2 layers, with the paths that skip
the attention.

| Share of the attention | Tracks | v6 roads |
|---|---|---|
| Top border row | 2.6 % | 2.6 % |
| Above the horizon (rows 1-5) | 6.4 % | 6.4 % |
| **Horizon band (rows 6-9)** | **60 %** | **59 %** |
| Road below (rows 10-24) | 31 % | 32 % |

- **Clutter does not steal the attention.** The share above the horizon is the same, and frame by frame it does not go
  with a worse position (correlation 0.05).

**2. The 8 heads keep their jobs on the new roads** (mean maps, top: tracks, bottom: v6 roads):

![v5.1 attention per head](img/v5_v51_neck_heads.png)

| Head | What it reads |
|---|---|
| Layer 1, heads 1-2 | the vanishing point, where the lines meet |
| Layer 1, head 3 | a wide strip along the horizon |
| Layer 1, head 4 | the right line, mid-distance |
| Layer 2, head 1 | the vanishing point |
| Layer 2, head 2 | the horizon strip |
| Layer 2, heads 3-4 | spread over both lines down to the near road |

Every head looks at the same kind of place on the v6 roads as on the tracks.

**3. Where the position stops being read right: layer 2.** For each stage, a simple linear read-out of the position and
heading is trained **on track frames only**, then tested on held-out track frames and on v6 frames (median error):

| Stage | Position: tracks | Position: v6 | Heading: tracks | Heading: v6 |
|---|---|---|---|---|
| CNN tokens (averaged) | 27 % | 41 % | 8.2° | 5.2° |
| Summary after layer 1 | 8.5 % | **15.7 %** (1.9 ×) | 3.6° | **5.2°** (1.4 ×) |
| Summary after layer 2 | 7.6 % | **22.3 %** (2.9 ×) | 2.3° | **6.0°** (2.6 ×) |
| Shared layer (what the heads read) | 6.4 % | 20.1 % (3.1 ×) | 2.1° | 7.0° (3.4 ×) |

- Averaging the CNN's tokens throws away where things are (27 % even on the tracks): the attention is needed to read
  a position at all.
- **Layer 1 reads the position almost as well on the new roads** (1.4-1.9 × worse).
- **Layer 2 and the shared layer make it worse on the new roads** while they make it better on the tracks: the gap grows
  from 1.9 × to 3 ×.
- Layer 2's two spread-out heads gather from the whole road and its surroundings. On the tracks that adds detail and
  context (which track, which corner); on new roads that same context is wrong.

**Single frames** (top: tracks; bottom: the 3 v6 frames with the largest position error):

![rollout on single frames](img/v5_v51_neck_examples.png)

*Caution:* the worst v6 frames are the car already leaving the road (the lines out of view), so they show the result
of a failure more than its cause.

**So far, for v6:**
- Not where it looks: the attention is placed the same way.
- **What layer 2 adds is track-specific.** The first layer's geometric reading carries over to new roads; the second
  layer's mixing of context does not.
- Training on 98 different roads gives layer 2 no single context to learn, which should push it towards the geometry.

Ideas to test later:
- a **position / heading target read from layer 1** as well (a side head);
- **stronger background and surroundings changes**, so the context layer 2 gathers carries no information;
- comparing the **same probes on v6 once trained**, to check that the gap closes.

### 17.4e Eight studies of v5.1 on the new roads (2026-11-29 / 30)

Questions left by 17.4b-d, answered with saved v6 drives and the simulator (no training data recorded). The archived study tables contain the results; the full console output of every study run is in results/studies/logs/. The live interventions used the separate v6 simulator tooling.
Scripts: [v5/explain_common.py](../code/v5/explain_common.py) (shared: model, saved drives, inputs) and one script per study, linked in each heading. Studies 1 and 3 drive the simulator through `drive_v6.py` of the v6 project and save their drives in `v6/roads/explain_runs/` (4.7 GB, not in the repo); the other studies only read those saved drives and `recordings_v5`.
Checkpoint: v5.1 `best_val_e033`. Frames: v5.1's drives on 11-14 v6 roads (real-road looks), and the 5 tracks' sessions.

#### Study 1: who is at fault, the steering or the pedal? ([explain_swap.py](../code/v5/explain_swap.py))

On 11 roads where v5.1 leaves the road and the expert drives cleanly, the drive is repeated with one half handed to the
expert (14 laps per arm).

| Who drives | Clean laps of 14 |
|---|---|
| v5.1 alone | 3 |
| the expert steers, v5.1 the pedal | 6 |
| v5.1 steers, the expert the pedal | 7 |
| the expert alone | 14 |

Per road: **both halves wrong on 6**, the pedal alone on 2, the steering alone on 1, either fix enough on 2.

![who is at fault](img/v5_v51_swap.png)

**So:** not one broken half; both the steering and the pedal fail on new roads.

#### Study 2: what goes wrong first before each excursion? ([explain_autopsy.py](../code/v5/explain_autopsy.py), [explain_braking.py](../code/v5/explain_braking.py))

For each failure, which signal went bad first (position, heading, speed reading, steering, pedal, too fast, line
offset), and how long before leaving the road.

- "**Too fast**" is the most common first alarm (5 of 11 failures, ~0.65 s before), then the pedal (2).
- **v5.1 never brakes on the v6 roads:** 0.0 % of 1,628 frames, while the expert would brake on 18.9 %. When the expert
  brakes, v5.1's pedal is +0.88 (throttle). It reads its speed **1.08 m/s too slow**.
- **On the tracks it does brake:** 12.2 % of frames vs the expert's 12.9 % (its DAgger drives).

![autopsy](img/v5_v51_autopsy.png)

**So:** on new roads v5.1 believes it is slower than it is and never brakes. On its own tracks it brakes where the
expert does: a hint that it brakes at **memorised places**.

#### Study 3: does changing the scene fix it? ([explain_scene.py](../code/v5/explain_scene.py))

The same roads with one change of the look at a time: walls near the road, no near objects, no far scenery, no objects,
the rrl floor, a plain ground, daylight, the horizon gloss.

- **No change fixes the driving.** The speed reading moves by **at most 0.05 m/s** (the gap is ~1 m/s).
- Daylight improves the position reading (−0.75 points); near walls make it worse (+0.59).

![scene variants](img/v5_v51_scene.png)

**So:** the speed gap is not a property of the scene; it comes from what v5.1 learned on its 5 tracks.

#### Study 4: which parts of the picture move the outputs? ([explain_occlude.py](../code/v5/explain_occlude.py))

One region greyed at a time on 355 v6 frames (mean change of each output); each line has a "control" of the same size
next to it.

| Hidden | Share of the picture | Steering change | Position change (points) |
|---|---|---|---|
| horizon band (rows 60-120) | 20 % | **0.212** | **15.8** |
| all lines | 8 % | 0.158 | **19.9** (control 1.2) |
| right line / left line | 3 % each | 0.107 / 0.079 | 11.0 / 14.5 (controls 0.9 / 0.7) |
| outside the road | 44 % | 0.064 | 6.2 |
| near road | 32 % | 0.010 | 1.5 |

![occlusion](img/v5_v51_occlusion.png)
![occlusion examples](img/v5_v51_occlusion_examples.png)

**So:** the white lines and the horizon band carry the decisions; the near road matters little.

#### Study 5: which stage stops transferring? ([explain_heads.py](../code/v5/explain_heads.py))

Identical small readers trained on each stage's features, **on the tracks only**, tested on unseen track sessions and on
v6 roads (3 seeds). Position error (% of the half-width):

| Stage | Tracks | v6 roads | v6 / tracks |
|---|---|---|---|
| CNN grid | 3.5 | 14.0 | 4.0 |
| layer 1 | 2.5 | 9.8 | 3.9 |
| **layer 2** | 1.7 | **6.3** | 3.7 |
| shared | 1.7 | 7.3 | 4.2 |
| v5.1 itself | 2.0 | 6.3 | 3.1 |

Heading: 0.8-1.0° on the tracks, 3.9-4.9° on the v6 roads at every stage.

![readers per stage](img/v5_v51_heads.png)

**So:** layer 2 transfers **best** (this overturns the lead of 17.4d, which came from 345 frames). The new-road error is
4-7× the tracks' at **every** stage from the CNN on: not one bad layer, everything is tuned to the tracks.

#### Study 6: can each stage tell which place it is? ([explain_identity.py](../code/v5/explain_identity.py))

A linear classifier per stage, tested on other sessions of the same places.

| Stage | 5 trained tracks | 14 v6 roads (chance 7 %) |
|---|---|---|
| raw pixels (12 × 16) | | 96.6 % |
| CNN layers 1-7 | | 99.1-99.6 % |
| layer 1 / layer 2 | | 83 % / 81 % |
| shared (what the heads read) | **99.5 %** | **62 %** |
| motion + road | 99.0 % | 63 % |

![identity](img/v5_v51_identity.png)

**So:** on its own tracks, "which track is this" survives intact up to the heads: the heads can act on the place.
A number to watch during v6 training.

#### Study 7: a residual from attention layer 1 ([explain_residual.py](../code/v5/explain_residual.py))

The shared MLP retrained with layer 1's summary added to layer 2's (all other weights frozen; control: the same MLP
retrained on layer 2 only; 3 seeds).

| | v5.1 as is | layer 2 only (control) | layer 1 + 2 |
|---|---|---|---|
| tracks: position % | 2.56 | 2.35 | 2.30 |
| v6 roads: position % | 12.9 | 13.0 | 12.9 |
| v6 roads: brakes when the expert brakes | 0 % | 0 % | 0 % |

**So:** no gain on new roads; not the fix.

#### Study 8: is the frozen CNN good enough if the rest learns new roads? ([explain_frozen.py](../code/v5/explain_frozen.py))

Readers on the frozen stages, trained on **other v6 roads** (4 groups of roads, each held out in turn).

| Position % on unseen roads | Trained on tracks (study 5) | Trained on other v6 roads |
|---|---|---|
| layer 1 | 9.8 | 9.1 |
| layer 2 | 6.3 | 7.3 |
| shared | 7.3 | 7.5 |

Heading 3.3-4.1°, steering 0.10-0.13: still 4-5× the tracks'.

**So:** v5.1's frozen vision does not carry what new roads need, even when what follows learns on new roads. **Don't
freeze the CNN** for v6; train the whole network on the new roads.

#### What the eight studies say for v6

- Both steering and pedal fail; the pedal fails by **never braking** and **reading the speed too slow** on new roads.
- No scene change helps; every stage is track-tuned; freezing the CNN doesn't work.
- The place is recognisable up to the heads on the trained tracks: a shortcut v6 training should be checked against
  (identity probe, braking on held-out roads).

### 17.6 Sources

- Zablocki et al., *Explainability of deep vision-based autonomous driving systems: review and challenges*
  ([arXiv 2101.05307](https://arxiv.org/pdf/2101.05307v2.pdf))
- Atakishiyev et al., *Explainable AI for autonomous driving: overview and field guide* ([arXiv 2112.11561](https://arxiv.org/pdf/2112.11561))
- Kuznietsov et al., *Explainable AI for safe and trustworthy autonomous driving: a systematic review* ([arXiv 2402.10086](https://arxiv.org/html/2402.10086v2))
- *Safety implications of explainable AI in end-to-end autonomous driving* ([arXiv 2403.12176](https://arxiv.org/pdf/2403.12176))
- Tampuu et al., *A survey of end-to-end driving* ([arXiv 2003.06404](https://arxiv.org/pdf/2003.06404))
- Abnar & Zuidema, *Quantifying attention flow in transformers*, ACL 2020 ([arXiv 2005.00928](https://arxiv.org/abs/2005.00928))
- Chefer, Gur & Wolf, *Transformer interpretability beyond attention visualization*, CVPR 2021 ([arXiv 2012.09838](https://arxiv.org/abs/2012.09838v2))
- Jain & Wallace 2019, *Attention is not explanation*; Wiegreffe & Pinter 2019, *Attention is not not explanation* ([arXiv 1908.04626](https://arxiv.org/pdf/1908.04626))
- Bojarski et al., *VisualBackProp* ([arXiv 1611.05418](https://arxiv.org/pdf/1611.05418v2)); *Explaining how a deep neural network trained with end-to-end learning steers a car* ([arXiv 1704.07911](https://ar5iv.labs.arxiv.org/html/1704.07911)); [NVIDIA blog](https://developer.nvidia.com/blog/explaining-deep-learning-self-driving-car/)
- Kim & Canny, *Interpretable learning for self-driving cars by visualizing causal attention*, ICCV 2017 ([arXiv 1703.10631](https://arxiv.org/abs/1703.10631))
- Adebayo et al., *Sanity checks for saliency maps*, NeurIPS 2018 ([arXiv 1810.03292](https://arxiv.org/abs/1810.03292))
- Petsiuk et al., *RISE* ([arXiv 1806.07421](https://arxiv.org/pdf/1806.07421)); Hama et al., *Deletion and insertion tests in regression models* ([arXiv 2205.12423](https://arxiv.org/pdf/2205.12423))
- Sundararajan et al. 2017, *Integrated Gradients*; Selvaraju et al. 2017, *Grad-CAM*; Zeiler & Fergus 2014, occlusion; Hooker et al. 2019, *ROAR*
- Kim et al., *TCAV* ([arXiv 1711.11279](https://arxiv.org/pdf/1711.11279)); Nicolson et al., *Recommendations for concept activation vectors* ([arXiv 2404.03713](https://arxiv.org/html/2404.03713v2))
- Lundberg & Lee, *A unified approach to interpreting model predictions (SHAP)*, NeurIPS 2017 ([arXiv 1705.07874](https://arxiv.org/pdf/1705.07874))
- Stevens et al., *Interpretable and testable vision features via sparse autoencoders* ([arXiv 2502.06755](https://arxiv.org/pdf/2502.06755))
- Causal attribution via activation patching (CAAP) and visual circuit discovery for vision transformers (2025–2026 preprints)
- SAFE, saliency-aware counterfactuals for automated driving; OCTET, CVPR 2023 ([paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Zemni_OCTET_Object-Aware_Counterfactual_Explanations_CVPR_2023_paper.pdf)); CF-Driver ([arXiv 2409.17605](https://arxiv.org/html/2409.17605v1))

## v5: new roads
v6 is trained on generated roads (the "v6 roads", about 100 closed loops in the generated_road scene, each with its own look:
`v6/simdata/loops/`). Before building v6, the v5 models were driven on those roads and studied. This chapter holds
every one of those tests and investigations; the eight network studies of v5.1 on the same roads are in
17_explainability.md, section 17.4e.

### 18.1 Live tests: v5.1, v5.6 and v4.6 on the v6 roads (2026-11-26)

Each cell: laps completed of the laps asked, the lap times (s), seconds with 3+ wheels over the painted line, and how the run ended. Standing start on the start line, the model drives from the camera (`drive_v6.py` of the v6 project, the v5 test with the v6 road and look installed). Results: results/new_roads/road_tests.json, logs: results/new_roads/drive_logs/. The roads' shapes and looks: `v6/simdata/loops/`.

#### v5.1 at 3 %, 2 laps: finished 1 of 7 roads, clean 1

| Road | Laps | Lap times (s) | Seconds over | Metres before the first excursion | Ended | When |
|---|---|---|---|---|---|---|
| gtrack | 0/2 | - | 1.3 | 15.9 | off the road | 2026-11-26 02:24 |
| mix1 | 2/2 | 9.40 8.00 | 0.0 | 78.3 | finished | 2026-11-26 02:26 |
| mix2 | 0/2 | - | 1.5 | 11.7 | off the road | 2026-11-26 02:26 |
| monaco | 0/2 | - | 3.2 | 4.0 | off the road | 2026-11-26 02:25 |
| rrl | 0/2 | - | 3.05 | 10.9 | off the road | 2026-11-26 02:24 |
| warehouse | 0/2 | - | 2.7 | 1.6 | off the road | 2026-11-26 02:25 |
| warren | 0/2 | - | 1.65 | 16.6 | off the road | 2026-11-26 02:25 |

#### v5.1 at 6 %, 2 laps: finished 0 of 1 roads, clean 0

| Road | Laps | Lap times (s) | Seconds over | Metres before the first excursion | Ended | When |
|---|---|---|---|---|---|---|
| rrl | 0/2 | - | 2.85 | 13.2 | off the road | 2026-11-26 02:27 |

#### v5.6 at 3 %, 2 laps: finished 0 of 2 roads, clean 0

| Road | Laps | Lap times (s) | Seconds over | Metres before the first excursion | Ended | When |
|---|---|---|---|---|---|---|
| gtrack | 0/2 | - | 2.35 | 15.8 | off the road | 2026-11-26 02:28 |
| rrl | 0/2 | - | 2.0 | 13.8 | off the road | 2026-11-26 02:28 |

#### v5.6 at 6 %, 2 laps: finished 0 of 5 roads, clean 0

| Road | Laps | Lap times (s) | Seconds over | Metres before the first excursion | Ended | When |
|---|---|---|---|---|---|---|
| gtrack | 0/2 | - | 2.45 | 15.9 | off the road | 2026-11-26 02:29 |
| rrl | 0/2 | - | 2.6 | 14.0 | off the road | 2026-11-26 02:29 |
| warehouse | 0/2 | - | 1.8 | 2.5 | off the road | 2026-11-26 02:30 |
| warren | 0/2 | - | 2.55 | 16.3 | off the road | 2026-11-26 02:30 |
| mix5 | 0/2 | - | 1.7 | 1.6 | off the road | 2026-11-26 02:31 |

#### v4.6 at pace 0.8, 3 laps: finished 2 of 11 roads, clean 2

| Road | Laps | Lap times (s) | Seconds over | Metres before the first excursion | Ended | When |
|---|---|---|---|---|---|---|
| rrl | 0/3 | - | 2.0 | 13.0 | off the road | 2026-11-26 02:51 |
| gtrack | 0/3 | - | 2.45 | 15.2 | off the road | 2026-11-26 02:51 |
| warren | 0/3 | - | 1.45 | 18.9 | off the road | 2026-11-26 02:51 |
| warehouse | 0/3 | - | 1.3 | 30.5 | off the road | 2026-11-26 02:52 |
| monaco | 0/3 | - | 11.15 | 6.3 | off the road | 2026-11-26 02:52 |
| mix1 | 3/3 | 9.45 8.15 8.10 | 0.0 | 117.2 | finished | 2026-11-26 02:53 |
| mix2 | 2/3 | 15.60 14.40 | 15.95 | 23.9 | off the road | 2026-11-26 02:54 |
| mix3 | 3/3 | 15.25 13.95 14.00 | 0.0 | 175.9 | finished | 2026-11-26 02:55 |
| mix4 | 0/3 | - | 1.7 | 20.2 | off the road | 2026-11-26 02:55 |
| mix5 | 0/3 | - | 1.4 | 3.0 | off the road | 2026-11-26 02:56 |
| chain1 | 1/3 | 10.70 | 3.1 | 6.4 | off the road | 2026-11-26 02:56 |

#### v5.1 at 3 %, 3 laps: finished 1 of 11 roads, clean 1

| Road | Laps | Lap times (s) | Seconds over | Metres before the first excursion | Ended | When |
|---|---|---|---|---|---|---|
| rrl | 0/3 | - | 3.1 | 10.9 | off the road | 2026-11-26 02:57 |
| gtrack | 0/3 | - | 2.3 | 15.8 | off the road | 2026-11-26 02:57 |
| warren | 0/3 | - | 2.65 | 19.5 | off the road | 2026-11-26 02:58 |
| warehouse | 1/3 | 9.45 | 8.35 | 1.7 | off the road | 2026-11-26 02:58 |
| monaco | 0/3 | - | 3.25 | 4.1 | off the road | 2026-11-26 02:59 |
| mix1 | 3/3 | 9.50 8.15 8.15 | 0.0 | 117.4 | finished | 2026-11-26 03:00 |
| mix2 | 0/3 | - | 1.5 | 11.4 | off the road | 2026-11-26 03:00 |
| mix3 | 0/3 | - | 3.6 | 2.7 | off the road | 2026-11-26 03:01 |
| mix4 | 0/3 | - | 1.7 | 13.1 | off the road | 2026-11-26 03:01 |
| mix5 | 0/3 | - | 1.25 | 2.3 | off the road | 2026-11-26 03:02 |
| chain1 | 0/3 | - | 2.75 | 5.9 | off the road | 2026-11-26 03:02 |

#### v5.1 at 6 %, 3 laps: finished 1 of 11 roads, clean 1

| Road | Laps | Lap times (s) | Seconds over | Metres before the first excursion | Ended | When |
|---|---|---|---|---|---|---|
| rrl | 0/3 | - | 2.7 | 13.5 | off the road | 2026-11-26 03:02 |
| gtrack | 0/3 | - | 2.7 | 15.8 | off the road | 2026-11-26 03:03 |
| warren | 0/3 | - | 2.5 | 20.2 | off the road | 2026-11-26 03:04 |
| warehouse | 0/3 | - | 2.65 | 1.8 | off the road | 2026-11-26 03:04 |
| monaco | 0/3 | - | 3.35 | 3.9 | off the road | 2026-11-26 03:04 |
| mix1 | 3/3 | 9.85 8.65 8.60 | 0.0 | 117.2 | finished | 2026-11-26 03:05 |
| mix2 | 0/3 | - | 4.7 | 11.4 | off the road | 2026-11-26 03:06 |
| mix3 | 0/3 | - | 3.3 | 2.9 | off the road | 2026-11-26 03:06 |
| mix4 | 0/3 | - | 2.3 | 22.8 | off the road | 2026-11-26 03:07 |
| mix5 | 0/3 | - | 1.25 | 2.2 | off the road | 2026-11-26 03:07 |
| chain1 | 0/3 | - | 2.9 | 6.0 | off the road | 2026-11-26 03:08 |

#### v5.6 at 3 %, 3 laps: finished 1 of 11 roads, clean 1

| Road | Laps | Lap times (s) | Seconds over | Metres before the first excursion | Ended | When |
|---|---|---|---|---|---|---|
| rrl | 1/3 | 14.20 | 5.55 | 23.8 | off the road | 2026-11-26 03:09 |
| gtrack | 0/3 | - | 2.6 | 15.8 | off the road | 2026-11-26 03:09 |
| warren | 0/3 | - | 1.3 | 18.9 | off the road | 2026-11-26 03:10 |
| warehouse | 0/3 | - | 1.9 | 2.5 | off the road | 2026-11-26 03:10 |
| monaco | 0/3 | - | 3.0 | 3.7 | off the road | 2026-11-26 03:10 |
| mix1 | 3/3 | 9.75 8.40 8.55 | 0.0 | 117.3 | finished | 2026-11-26 03:11 |
| mix2 | 0/3 | - | 2.5 | 24.9 | off the road | 2026-11-26 03:12 |
| mix3 | 0/3 | - | 2.75 | 2.3 | off the road | 2026-11-26 03:12 |
| mix4 | 0/3 | - | 1.3 | 22.5 | off the road | 2026-11-26 03:13 |
| mix5 | 0/3 | - | 1.8 | 1.6 | off the road | 2026-11-26 03:13 |
| chain1 | 0/3 | - | 2.95 | 6.2 | off the road | 2026-11-26 03:14 |

#### v5.6 at 6 %, 3 laps: finished 2 of 11 roads, clean 1

| Road | Laps | Lap times (s) | Seconds over | Metres before the first excursion | Ended | When |
|---|---|---|---|---|---|---|
| rrl | 3/3 | 13.95 13.05 13.70 | 12.15 | 14.1 | finished | 2026-11-26 03:15 |
| gtrack | 0/3 | - | 2.8 | 15.9 | off the road | 2026-11-26 03:16 |
| warren | 0/3 | - | 2.7 | 16.6 | off the road | 2026-11-26 03:16 |
| warehouse | 0/3 | - | 1.8 | 2.5 | off the road | 2026-11-26 03:16 |
| monaco | 0/3 | - | 1.55 | 4.1 | off the road | 2026-11-26 03:17 |
| mix1 | 3/3 | 9.85 9.05 8.95 | 0.0 | 117.3 | finished | 2026-11-26 03:18 |
| mix2 | 0/3 | - | 3.55 | 25.1 | off the road | 2026-11-26 03:18 |
| mix3 | 0/3 | - | 2.75 | 2.1 | off the road | 2026-11-26 03:19 |
| mix4 | 0/3 | - | 1.3 | 22.8 | off the road | 2026-11-26 03:19 |
| mix5 | 0/3 | - | 1.3 | 1.6 | off the road | 2026-11-26 03:20 |
| chain1 | 0/3 | - | 2.7 | 6.3 | off the road | 2026-11-26 03:20 |

### Investigations of v5.1 on the new roads

### 18.2 What our own results already tell us

![v5 on its tracks vs on new roads](img/v5_v6_research_gap.png)

*(numbers: 12_testing.md, section 18.1 below; figure script
[v6/research/v6_research_gap.py](../code/v6/research/v6_research_gap.py))*

- On the 5 tracks they trained on, v5.1 and v5.6 finish **every** run at 3 % and 6 %.
- On 11 v6 roads they finish **1 or 2**, and most runs leave the road within the first 2-20 m.
- 5 of those roads were drawn **to look like the test tracks in shape** (rrl, gtrack, warren, warehouse, monaco). The
  models still fail on them, often in the first metres. The shape is familiar; what changed is the **look** (ground,
  light, objects beside the road).
- **Conclusion:** v5 learned "these 5 places", not "follow the painted lines". The look gap matters at least as much as
  the shape gap. v6 faces the same gap in the other direction: from our generated looks to the 5 tracks' own scene art.


#### 18.3 Investigation 1 (2026-11-27): does v5.1 still see the road on a new look?

**How.**
- v5.1 reads its road outputs from the current picture only: the line mask, its position on the road and its
  heading. So single pictures are enough. No simulator was used and nothing was recorded.
- **Known looks:** 3,000 pictures of the 5 tracks from `recordings_v5`. Half are DAgger sessions, which v5.1 never
  trained on; half are clean sessions. Truth: each session's mask and telemetry.
- **New looks:** the 3 car-camera pictures of each v6 road (297 pictures). The car sits on the road centre, facing
  along it. Truth: the road's geometry.
- The track masks come from v5's line detector, which only marks paint it can see. So the fair comparison is on the
  **near half** of the picture (rows 150-293), where both kinds of mask are reliable.
- Scripts: `v6/research/look_gap.py`, `line_contrast.py`, `line_contrast_near.py`,
  `line_contrast_cause.py`, `line_width.py`. Results are in the `.csv` files beside them.

**Result: v5.1 finds the road, but not the lines.**

| | 5 tracks, clean | 5 tracks, DAgger (unseen) | v6 roads |
|---|---|---|---|
| Road area found (IoU, median) | 0.98-0.995 | 0.975-0.995 | 0.97 |
| Near white-line pieces found (mean) | | 94 % (both kinds together) | **24 %** |
| Position error (% of the half-width, median) | 1.5-2.4 | 1.8-3.6 | **10.1** |
| Heading error (degrees, median) | 0.8-1.4 | 0.9-2.1 | **4.7** |

![truth vs v5.1 on new roads and on two tracks](img/v5_v6_look_gap_examples.png)

*Each row: the camera picture, the truth, and v5.1's mask (red = left line, blue = right line, yellow = centre line).
On the tracks it marks the lines almost exactly; on the new roads it keeps only pieces of them.*

On the new roads v5.1 knows roughly where the road is, but it is 4× less sure where it sits on it and 3-4× less sure
of its heading. That is enough to explain cars that drift off within 2-20 m.

**Finding 2: our own roads' lines are often faint.**

![line brightness, tracks vs v6 roads](img/v5_v6_line_contrast.png)

- On the near half of the picture, the tracks' lines are 58 (warehouse) to 150 (warren) grey levels brighter than the
  road beside them. Our roads have a median of 60.
- 45 % of our roads are fainter than warehouse, the faintest test track, and 9 % are under 30.
- The textures themselves are not the problem: the lines are painted at 82-100 % white. Three causes, of similar
  weight (correlation with the camera contrast):
  - pale road surfaces, where the line is less bright than the road even in the texture (0.40);
  - dim light: sun 0.40, sky 0.48;
  - wide roads (-0.39): 9 of the 10 faintest roads are 1.4-1.8 m wide.
- A hint, not a measurement: the lines also look 2-3× thinner in our pictures (6 px against 16-41 px at row 160).
  Two things are mixed into that number: the detector marks the whole blurred line, and our car sits on the centre
  while on the tracks it is often near a line.

**Which matters more, faint lines or the new scene?**

| Our roads, near-line brightness | Pictures | Line pieces v5.1 finds | Position error |
|---|---|---|---|
| ≤ 30 | 15 | 7 % | 16.5 % |
| 30-60 | 70 | 14 % | 9.0 % |
| 60-100 (the range of warehouse, generated_track, mini_monaco) | 74 | 29 % | 5.7 % |
| > 100 | 13 | 69 % | 4.0 % |

Brighter lines help, but at the tracks' own brightness v5.1 still finds only 29 % of the line pieces, against 94 % on
the tracks. **The new scene is the main cause; faint lines make it worse.**

**What this changes:**
- The look-gap theory (section 18.2) is confirmed at the level of what the network sees, not only from lap results.
- Option 2.1 of the v6 research (measure the look gap before recording) is half done. It still needs the other direction: whether the 5 tracks' looks fall inside our
  generated range.
- A **new question for the looks, before recording**:
  - 45 % of our roads have lines fainter than any test track. Is that useful variety, or does it teach the model to
    drive without seeing lines?
  - Possible answers: a minimum line brightness; keeping a small share of faint roads; or brighter lines and thinner
    variety on wide roads.
  - Not decided.

#### Fix applied (2026-11-27/28): no road's lines far fainter than the tracks'

**Rule:** some roads may have fainter lines than the tracks, but only a little.

**How:** `v6/research/fix_line_contrast.py`, a closed loop in the simulator.
- Each road is measured with the car 0.3 m inside each line, at 4 places along the lap. The score is the near-line
  contrast.
- Any road under **45** (warehouse, the faintest test track, measures 58) gets a darker road surface, never darker than
  ×0.35 and never touching the lines. If that's not enough, it gets brighter light: sky, ambient light and sun, up to
  ×3.
- The setting is stored in `simdata/loops/<road>.visibility.json` and applied by `make_looks.py` without any extra
  random draw, so every other part of the look stays identical.
- Then the road is re-measured. Full history: `fix_line_contrast.json`.

| | Before | After |
|---|---|---|
| Roads under 45 | 31 | 2 (mix34 41, warehouse2 42: "a little fainter") |
| Roads under 30 | 16 | 0 |
| Median | 61 | 66.5 |

**v5.1 on monaco2** (an indoor road picked at random; its lines already passed the floor): 3 % went off the road at
18 m, 6 % at 18 m, 12 % at 20 m. No laps.

#### 18.4 Investigation 2 (2026-11-28): the pale band at the horizon of the open roads

**The old training tracks don't have it.** roboracingleague_1, warren, warehouse and mini_monaco are closed in by
walls, roofs or fences. generated_track, the only open one, stays green grass to the horizon.

**Tests** (`v6/research/horizon_tests.py`): the same road and place, with only the look changed.

![horizon tests](img/v5_v6_horizon_tests.png)

**What causes the band:**
1. **The ground reflects the sky.**
   - generated_road's ground is Unity's Standard material with **glossiness 0.5** and reflections on, as logged by
     the patch.
   - With a black ground a grey strip remains at the horizon. With black ground **and gloss 0** the ground is black
     to the horizon. So that strip is the sky's reflection.
   - The patch now has an optional per-road setting, `ground_gloss` (V6Style.dll; the old DLL is backed up in
     `sim/backup_V6Style_before_gloss/`). Without it, every road is unchanged.
2. **Pale ground colours.** The plain "tinted sand" grounds (mix26, mix49, warren4) blend far away into one pale
   colour. With gloss 0 this stays, but it is the ground's real colour, like a pale floor, not an artefact.

**What each fix does:**
- **Gloss 0** removes the reflection. On a textured ground (mix71) the band disappears; on pale plain grounds the
  real pale ground remains.
- **Far scenery** (buildings, walls, tree lines 12-50 m beyond the road) breaks up the horizon. The band shows
  between the pieces.
- **Fog** (density 0.0035) changes almost nothing: it turns the far ground into the fog's own pale colour, a band of
  its own. It is not a fix.

#### 18.5 Investigation 3 (2026-11-28): original tracks vs generated roads, what differs in the picture

**Clue.** v5.1 drove two unseen original looks cleanly: generated_road's own look (3/3 laps) and mountain_track.
It fails on our v6 roads, which run in the same scene with the same car physics. So the difference lies in what we
made.

**Measured** (`v6/research/track_vs_generated.py`, on the cropped 294 × 384 picture the model sees):

| | 5 test tracks | v6 roads |
|---|---|---|
| **Picture brightness** (median) | 109 (warren) - 160 (generated_track) | **83**: 72 of 99 darker than the darkest track, 23 under 60 |
| **Road width** | 1.0 m (4 tracks), 1.6 m (warehouse) | 1.0 m: 64; 1.2-1.6: 17; **1.8 m: 18 (wider than any track)** |
| Painted white line width | 3.9-5.2 cm (measured on straights) | 2.5-5.0 cm (median 4.0) |
| Contrast (std), colour saturation | 33-53, 27-109 | 36, 53 |
| Road texture detail (mean \|Laplacian\|) | 2 (warehouse) - 29 (warren) | 5.4 |
| Share of the picture that is road | 0.51-0.65 | 0.63 |

**What this says:**
- **Light is the biggest difference.** Every test track is well lit, and so was generated_road's own look. Most v6
  roads are dusk, overcast, dim or indoor, and the line fix darkened some surfaces further.
- **Very wide roads** (1.8 m) are outside the test range.
- **The line width is fine.** The earlier "2-3× thinner" hint came from where the car was placed in the pictures.
- Not measured yet (no stored pictures): generated_road's own look and mountain_track.

**Tests proposed, to turn the theory into evidence:**
1. Pictures of those two looks, added to this table.
2. v5.1 on one v6 shape three ways: its v6 look, generated_road's own look, and the v6 look with the light raised to
   the tracks' brightness. This separates shape, look and light.

#### 18.6 Investigation 4 (2026-11-28): does v5.1 drive faster than its own planned speed on the new roads?

**How** ([v6/research/speed_vs_plan.py](../code/v6/research/speed_vs_plan.py), table
results/new_roads/speed_vs_plan.csv): saved drives of v5.1 at 6 %, 1 lap, on
the 14 roads of the gen-4 test (the same roads as the studies of 17_explainability.md, 17.4e).
Every road was driven twice:
- **no cap**: the model alone;
- **cap 0.99**: a hard limit outside the network; the pedal is cut whenever the model's own camera speed estimate
  goes over 0.99 x the speed the model itself plans for that spot.

Per frame (after the first 2 s): the real speed (telemetry), the model's planned speed, and the model's camera speed
estimate. A run "left the road" when 3 or more wheels went over the line.

| | No cap | Cap 0.99 |
|---|---|---|
| Runs that left the road (of 14) | 11 | 9 |
| Frames faster than its own plan (mean share) | 75 % | 50 % |
| Mean excess over the plan | 0.46 m/s | 0.26 m/s |
| Excess in the 2 s before leaving the road | 0.64 m/s | 0.49 m/s |
| Camera speed estimate, mean error | 1.17 m/s | 0.99 m/s |

**What it says:**
- On the new roads v5.1 drives faster than its own plan most of the time, by about 0.5 m/s, and more just before it
  leaves the road.
- Its camera speed estimate is off by about 1 m/s: on the new roads it reads its speed 26 % too low, while on its own
  tracks it reads it almost exactly (17_explainability.md, 17.4c, which also shows why). So it
  keeps accelerating past its plan. The cap judges the speed with that same estimate, so it cannot hold the real speed
  down: with the cap the car still runs over its plan half the time.
- The cap helps a little (2 more roads without leaving the road). But over-speed alone does not decide which runs leave
  the road: without the cap, the runs that stayed on were over their plan as often as those that left (80 % vs 73 % of
  frames). The position and heading errors of 18.3 come first.

## v4: v4 diagnosis
> **Summary.** Four causes, from most to least important:
> 1. **Too little training per track:** about 5× less than v3 had on its one track, and no DAgger data. On v3's
>    own track, every v4 model is **2–10× less accurate than v3 on every target**, on the same frames.
> 2. **The 8-frame history creates a "copycat" shortcut:** the models continue their own recent motion and are late
>    at every change of direction. With only the current frame, steering on the track is **3× better**.
> 3. **Shortcuts in what they look at:** without augmentation, the models recognise **landmarks** (ceiling lights,
>    wall banners). With augmentation they look at the **far** road. v3 looks along the white line just ahead of the
>    car.
> 4. **The test itself:** at full pace even the expert fails with more than ~10 ms of reaction delay. The pace-0.8
>    expert tolerates 40 ms, so fair tests use pace 0.8.
>
> **What's fine:** the driving setup, the data, the labels, the models' speed control (they drive clean laps with the
> expert steering), and mirroring. The proposed changes are in section 6.

P3 and P4 trained 40 epochs on Kaggle without a problem: every loss fell steadily, with no overfitting. Driving,
both leave the road within seconds. This document follows the investigation step by step. Each step rules something
out or confirms it, with the measurement behind it.

**The scored test** (v4/drive.py `--auto`) is the same rule as v3's driving test: **metres driven
before 3 wheels are over the white line**. The car's position comes from the expert's own progress tracking, which
never confuses two sections of road that run close together. **3 clean laps of roboracingleague_1 ≈ 131 m.**

### 1. The driving setup isn't the problem

| Check | Result |
|---|---|
| Camera | identical to the recordings (fov 150°, position, 30° tilt, 384 px) |
| Steering / pedal sent to the simulator | the same mapping as the recorder (checked on 160 braking frames) |
| Frame timing | the telemetry clock = the recordings' clock (0.05 s steps, difference < 0.0001 s) |
| A recorded session replayed through the driving code | P3 follows the expert's steering with correlation 0.97 (error 0.098) |

### 2. A trap in the test: reaction delay

The first test made **even the expert** fail at about 28 m, exactly where v3 always got stuck. The cause was the time
the loop took: the model running between each picture and the command (about 15 ms on average, peaks of 140 ms).
With the model removed from the loop (0.5 ms per step), the expert drives 3 clean laps. Then the expert alone with
an added delay:

![expert vs delay](img/v4_v4_diag_delay.png)

- **The full-pace expert fails from about 10 ms of delay.** At 25 ms it stops at exactly v3's 28 m. Its line on
  roboracingleague_1 is very tight, and the recordings were made at about 2 ms.
- **The pace-0.8 expert completes 3 clean laps even with 40 ms of delay.** Its bigger margin from the edges leaves
  room for the delay.

**What it means:**
- At full pace, a model that copied the expert perfectly would still fail with our loop. v3's 28 m was this
  limit, not only v3's fault.
- At **pace 0.8**, the delay doesn't matter, so **pace 0.8 measures the models themselves.**
- The loop is now faster: decoding with OpenCV, the 8-frame history kept on the GPU, Python's memory clean-up paused,
  high process priority. It still takes about 15 ms, because the GPU drops to low clocks between frames.

### 3. At pace 0.8: the speed control is fine, the steering isn't

Splitting the two jobs between the model and the expert, live (2 runs each):

![who steers, who brakes](img/v4_v4_diag_split.png)

| | P3 | P4 |
|---|---|---|
| expert steers, **model pedal** | 131, 131 (clean) | 131, 131 (clean) |
| **model steers**, expert pedal | 13, 13 | 94, 132 |
| model does both | 28, 28 | 11, 11 |

- **The models' pedal is good enough:** with the expert steering, both drive 3 clean laps.
- **Their steering is the weak part:** clearly for P3. P4's steering works with the expert's pedal.
- **Together, small errors add up:** P4 brakes a little too late for the first corner, drifts to the left line,
  over-corrects and leaves on the right:

![P4 vs the expert on the first corner](img/v4_v4_diag_lap.png)

**On the other tracks** (pace 0.8, alone, 2 laps; the expert's own result in brackets):

| | generated_track | warren | warehouse | mini_monaco |
|---|---|---|---|---|
| P3 | 15 m | 31 m | 7 m | **117 m** |
| P4 | 11 m | 31 m | 8 m | 10 m |
| expert | (55 m: 2 laps) | (101 m: 2 laps) | (86 m) | (135 m: 2 laps) |

The weak steering is general, not specific to one track.

### 4. Why is the steering weak? (experiments running)

**What we know:**
- On validation, the steering error is **0.071** for P3 and 0.072 for P4.
- From the car's **true state**, a simple model reaches **0.033** (v4_experiments.md, E2).
  v3, trained on one track, reached 0.034.
- Even on a **training** session, P3's steering error is 0.098: it doesn't fit its own training data closely.
- During training, the training loss (on augmented images) stayed **above** the validation loss (on clean images):
  0.014 against 0.008. **The augmented images are much harder than the clean ones.**

**Suspects, with the experiment for each:**

| Suspect | Experiment | Result |
|---|---|---|
| **The augmentation is too strong** for this model and this amount of training | P3 trained 10 epochs **without augmentation**, compared with Kaggle's P3 (offline and driving) | **not the cause of the bad driving** (below) |
| Too few epochs | Kaggle P3 at epochs 10 / 20 / 30 / 40, driving | *to do* |
| Too small a model for 5 tracks | a wider P3, 10 epochs | *to do* |
| Drifting into situations it never saw | the noise and edge sessions should cover it; next step would be DAgger | *depends on the above* |

#### 4a. Without augmentation: it learns 4× faster, and drives just as badly

| | Kaggle P3 (augmented), epoch 10 | Kaggle P3, epoch 40 | **P3 without augmentation, epoch 10** |
|---|---|---|---|
| validation driving loss | 0.0141 | 0.0081 | **0.0078** |
| steering error, pace 1.0 / 0.8 | 0.097 / 0.101 | 0.071 / 0.077 | 0.079 / 0.081 |
| pedal error when braking, pace 1.0 / 0.8 | 0.42 / 0.28 | 0.33 / 0.16 | 0.31 / 0.13 |

Driving (pace 0.8, metres before 3 wheels out):

| | roboracingleague_1 | generated_track | warren | warehouse | mini_monaco |
|---|---|---|---|---|---|
| no-augmentation P3, alone | 14 | 10 | 41 | 7 | 19 |
| no-augmentation P3 steering, expert pedal | 13, 13 | | | | |

**What it means:** the augmentation costs training time (about 4× here), but it isn't why the cars leave the road. A
model as good as the 40-epoch one offline drives just as badly. **Something the validation error doesn't measure is
at work.**

The training loss stays above the validation loss even without augmentation (0.0131 against 0.0078). That gap comes
from the balanced sampling, which draws the rare hard moments more often, not from the augmentation.

#### 4b. The clue: the model continues its own motion

The test logs, at every step, the model's steering **and the expert's command for the same situation**:

![model vs expert in the same situations](img/v4_v4_diag_lag.png)

Through the first corner the model matches the expert. At **each change of direction** it's late and too weak (at
8 m), and in the shaded part (12–14 m) it **keeps steering into the old turn** while the expert straightens. The car
then points further and further off the road and leaves it.

**This looks like the "copycat" problem of behaviour cloning with past frames as input** (Wen et al., 2020, "Fighting
Copycat Agents in Behavioral Cloning from Observation Histories"):
- In the recordings, steering changes smoothly, so the motion visible across the 8 past frames already predicts
  most of the current steering.
- The network takes that shortcut. On recorded data it looks accurate, because the expert's past motion was right.
- Driving itself, it **copies its own past motion, mistakes included**: late at every change of direction.

**A first quick test** (8 copies of the current frame at driving time, so no motion) made things worse (4–11 m), but
it's inconclusive: the models never saw a frozen history while moving.

**The real test, running now:** the same P3, without augmentation, trained on **only the current frame**, 10
epochs. If its steering switches on time, the history is the cause.

#### 4c. Only the current frame: steering 3× better on the track, worse offline

The same P3, no augmentation, trained on **the current frame only** (10 epochs):

| | 8 frames | **1 frame** |
|---|---|---|
| validation steering error (pace 0.8) | 0.081 | 0.091 (worse) |
| **model steering + expert pedal**, roboracingleague_1 | 13, 13 m | **30, 45 m** |
| model steering's delay behind the expert's, same situations | 1–2 frames | **0 frames** |
| alone, 5 tracks | 7–41 m | 6–24 m |

- **Worse offline, better on the track:** the signature of the copycat problem. Part of the 8-frame model's
  offline accuracy came from copying the motion in the history, and that's what made it late when driving itself.
- **Alone, the 1-frame model is no better:** a single picture can't show how fast the car goes, so its pedal is poor
  (the history *is* useful for speed).
- **Its steering is still not clean** (30–45 m, not 131).

#### 4d. Per track: the models steer too weakly on warren and warehouse

Validation, pace 0.8. **"Strength"** is the slope of the model's steering against the expert's (1.0 = as strong as
the expert):

| | generated_track | mini_monaco | roboracingleague_1 | warehouse | warren |
|---|---|---|---|---|---|
| steering error, 8 frames | 0.072 | 0.082 | 0.089 | 0.077 | 0.080 |
| **steering strength, 8 frames** | 0.84 | 0.84 | 0.93 | **0.70** | **0.54** |
| steering strength, 1 frame | 0.78 | 0.83 | 0.94 | 0.62 | 0.44 |

The errors look alike everywhere, but on **warren the model steers about half as much as the expert, and on
warehouse about two-thirds**. Too little steering drifts the car wide, the failure seen on the track. The two
possible reasons:
- **too small a network for 5 tracks**, so it averages;
- **the expert's choice can't be fully read from the picture.** It plans its line from the whole track, including
  what's beyond the camera's view, so identical views can come with different steering, and the network learns the
  average.

**Test running:** the 1-frame model trained on **roboracingleague_1 only**. If it gets much closer to what's
reachable, fitting 5 tracks is the bottleneck.

**Result:** the 1-frame model trained on **roboracingleague_1 only** (15 short epochs, no augmentation) steers to
14 m (against 30–45 m for the 5-track version). A single track isn't the fix: training amount and what the model
looks at matter more.

### 5. Against v3, target by target, and where the models look

### 5a. On the same frames, v3 is 2–10× more accurate

All models answer on **the same validation frames** of roboracingleague_1 (new sessions, never seen by v3 or by the
v4 models), with pace-1.0 labels. Each output is converted to physical units with the model's own normalisation
(v4/checks/compare_targets.py):

![errors relative to v3](img/v4_v4_diag_targets.png)

| Target | v3 run 2 | v4 P3 | v4 P4 | P3 no aug | P3 1 frame |
|---|---|---|---|---|---|
| steering | **0.031** | 0.071 | 0.076 | 0.077 | 0.085 |
| pedal | **0.052** | 0.104 | 0.108 | 0.112 | 0.135 |
| speed (m/s) | **0.042** | 0.075 | 0.074 | 0.074 | 0.124 |
| planned speed (m/s) | **0.013** | 0.060 | 0.054 | 0.056 | 0.063 |
| braking distance (m) | **0.078** | 0.717 | 0.771 | 0.552 | 0.604 |
| position n (m) | **0.014** | 0.027 | 0.027 | 0.028 | 0.032 |
| heading xi (rad) | **0.017** | 0.042 | 0.041 | 0.043 | 0.058 |
| curvature 0.5 / 1 / 2 m (1/m) | **0.055 / 0.054 / 0.056** | 0.097 / 0.119 / 0.108 | 0.102 / 0.121 / 0.108 | 0.097 / 0.127 / 0.105 | 0.099 / 0.128 / 0.116 |
| 1.5 s plan: speed / steering / pedal | **0.028 / 0.028 / 0.027** | 0.076 / 0.067 / 0.060 | 0.098 / 0.064 / 0.059 | 0.077 / 0.066 / 0.053 | 0.081 / 0.076 / 0.051 |

**Why v3 is so much better on its track:** it trained 40 epochs on this one track, with all its sessions plus 23,000
DAgger frames (the model drove, the expert corrected). v4 shares the same 40 epochs across 5 tracks, with about
13,000–16,000 usable frames per track and no DAgger. That's roughly **5× less training per track**, and v4's
validation curves were still falling at epoch 40.

#### 5b. Where the models look (attention heatmaps)

The summary token's attention over the image, last layer, averaged over the heads, at 8 points of a lap (bright =
where it looks):

![v3](img/v4_v4_diag_attention_v3_run_2.png)
![v4 P3](img/v4_v4_diag_attention_v4_p3.png)
![v4 P4](img/v4_v4_diag_attention_v4_p4.png)
![v4 P3 without augmentation](img/v4_v4_diag_attention_v4_p3_no_aug.png)
![v4 P3, 1 frame](img/v4_v4_diag_attention_v4_p3_no_aug_1_frame.png)

- **v3 follows the white line from just ahead of the car to mid-distance**, in every frame.
- **v4 P3 and P4 look mostly at the far road** (horizon, far line pieces, far barriers and cones), and little at
  the line near the car.
- **Without augmentation, the v4 models look at the background:** ceiling lights, wall banners, signs. They learned
  to recognise *where* they are on the lap from landmarks. That works on recorded laps, and fails as soon as the car
  is off its usual path. So the background augmentation is needed; it just isn't enough.
