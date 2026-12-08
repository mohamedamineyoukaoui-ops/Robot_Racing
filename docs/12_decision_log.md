# Decision log (as written at the time)

## v5: data

### Experts

**Decision (2026-11-22):** a smooth racer (fastest lap with a penalty on sudden changes of curvature and acceleration)
and a minimum-curvature expert, each in versions from 1% to 6% slower than the best expert. The model's input is each
expert's exact measured %, so the dial is continuous. **Result (2026-11-22):** smooth racer +1..6% on all 5 tracks;
minimum curvature out everywhere (its own gap +7.6% to +9.7%).

**Decision (2026-11-22):** the hybrid limited-view expert is in: it plans only over the road the camera sees, plus
where the original expert's lap path is at the edge of its view (+5% on roboracingleague_1). Kept only on the tracks
where it stays within 7% of the best expert. **Result (2026-11-22):** kept on roboracingleague_1, generated_track, warren,
warehouse; out on mini_monaco (+7% to +14%).

**Decision (2026-11-22):** the hybrid is rebuilt on the new car model (delay, slide, throttle) with a penalty on
changing its steering, then re-tested live; kept only where it is smooth and within the time rule.
**Result (2026-11-22): out on every track.** Rebuilt (command-delay queue, travel direction, steering-change
penalties): live with the recording camera generated_track +5.1% but over the line, then +7.4% in the recorder's clean
laps; warren +6.6% and 0.64 m from the centre (line 0.5); warehouse +10.4%; roboracingleague_1 1 lap in 110 s (98 ms per
decision while the recording shared the computer).

**Decision (2026-11-22):** the pure camera-only expert (no lap path at all) is in only on the tracks where it stays
within 7% of the best expert. **Result (2026-11-22): within 7% on no track (+8% to +14%), so it is out.**

### Tracks

**Applied (kept from v4; no new decision needed):** the 5 tracks without obstacles on the road: roboracingleague_1,
generated_track, warren, warehouse, mini_monaco (`TRACKS` in `v5/settings.py`).
- **Why these:** each was measured (centre line, painted edges, widths) and the expert drives it clean live; together they
  cover hairpins at full lock (roboracingleague_1), a short fast loop with tree shade (generated_track), fast sweepers
  (warren), a wide road with cream lines (warehouse) and long hairpins with cones at the exits (mini_monaco).
- **Excluded:** circuit_launch (cones and a barrier on the road: removed for good, the car got stuck on the barrier);
  mountain_track, sparkfun_avc, waveshare and the closed generated_road are kept for tests on never-seen tracks only.
- Explained: ../01_simulator.md (1.6), ../02_tracks.md.

### Weight of each track

**Decision (2026-11-22):** the same number of laps on every track (long tracks get more frames than short ones).
Total budget ~250,000 frames (62 GB free, ~10 GB kept free). **Applied:** 0.214 MB per frame -> 200 lap-equivalents per track (not 218)
to keep 10 GB free; roboracingleague_1 and mini_monaco recorded at 218 are trimmed to 200 when the training set is built.

### Recording kinds

**Decision (2026-11-22):** all kinds (clean laps, noisy laps, edge recoveries, standing starts, too fast into a
corner), each recorded by every expert of the family. In every recovery kind the label is the expert's clean command,
never the disturbed one that was sent. An important share of the standing starts is from the start line.

**Decision (2026-11-22):** noise on about 1 frame in 3 overall, on steering AND pedal (v4: 16%): noisy laps ~60% of
their time (bursts), edge recoveries and too-fast-into-a-corner ~40%, standing starts ~20%, clean laps 0%. Noise size
matched to the trained model's real mistakes (DART). Safety rules stay (noise cut before the car nears the line).

**Decision (2026-11-22), too fast into a corner:** made two ways: (A) the expert's throttle held open too long before
a braking point (pedal only), (B) the car teleported into the straight before a corner above the planned speed. Only
the recovery is saved (from the moment the expert takes over), and only if it succeeds; the frames of the push /
teleport that created the situation are never saved.
**Applied:** a recovery counts only if it starts >= 0.15 m/s over the expert's plan (the first ones were ordinary
driving and were deleted); excess 0.2-0.6 m/s (0.3-1.0 failed ~90%); braking points taken from each expert's own speed
plan. **mini_monaco has no too-fast recordings:** every braking point leads into a hairpin with cones at its exit, and
even 0.04-0.25 m/s too fast ended in the cones. **warren has none either:** it hardly brakes (8% of a lap, small speed drops) and the
car drives below its plans there, so no method (A late braking, B teleport, C best expert hands over to a slower one)
made any expert >= 0.15 m/s too fast.
**Applied:** method C (best drives the approach, the slower expert takes over at its braking point; excess
measured against that expert's own plan) gives 1-2 real recoveries per 2-min session: the too-fast kind is capped at 4
sessions per expert (its 15% share is not reached; whatever real lessons are found are kept).

**Decision (2026-11-22), share of each kind (by frames, per expert):** clean laps 30%, noisy laps 30%, edge
recoveries 15%, standing starts 10%, too fast into a corner 15%.

**Applied (2026-11-22, autonomous, for review):** the safety rules silence 23-65% of a lap (no noise inside braking
zones; the guard), so 1 frame in 3 can't be reached on corner-heavy tracks. Kept: no noise inside braking zones.
Changed: the quiet window before a braking zone 0.8 s -> 0.3 s; noise duty where allowed: noisy laps 90%, edge and
too-fast 70%, starts 35%. Guard judged from the car's distance to its LINE 0.3 s ahead (the old one from its heading
alone blocked the noise wherever the line crosses the track).
Measured live on roboracingleague_1 with those rules: pushes in only 12-16% of noisy-lap frames. Added (safe kinds of
push only): near an edge, pushes that steer towards the centre; before / in braking zones, pushes that brake LESS
(0.2-0.5), never more and never steering. Offline on roboracingleague_1: noisy laps 48%, edge / too-fast 42%,
starts 20% -> ~29% of all frames. Recording restarted with these rules (the 10 old-rule noisy laps deleted).
mini_monaco (cones right at the edge): noisy laps hit them 3-4 times in 5. Added for every track from then on: no noise
in mini_monaco's cone zones (hairpin exits s 9-15, 19-24, 46-53 m); steering pushes in bends at most 0.1 (a push that
unwinds the steering at 4.5 m/s sends the car straight to the outside); guard 0.5 s ahead and at 0.2 m from the line
(was 0.3 s / 0.3 m). roboracingleague_1 kept the rules it started with.

**Applied (2026-11-22):** an expert is kept only if its clean laps are < 6% slower than best's clean laps (live, under
recording conditions).
**Decision (2026-11-22, evening):** the limit is **7.1%** live (applied as <= 7.15%). Recorder: `code/recording/record_v5.py.

### DAgger

**None in v5 / v5.1 / v5.2 / v5.3. Then decided for v5.6 (2026-11-24):**
- the trained v5.1 drives at 2, 3 and 4 %; the kept expert closest to that % takes over early (car > 0.30 m off its line,
  > 0.3 m/s over its plan or > 0.35 rad off; hands back within 0.10 m, ≤ 0.15 m/s over, ≥ 1 s later; never before the
  car rolls at 1.5 m/s);
- per %, half the DAgger draws on the worst tracks (roboracingleague_1, generated_track, warehouse), half on the others;
  DAgger frames are 50 % of the fine-tune's draws; 18 sessions recorded;
- fine-tune from v5.1 (lr 5e-5, 2 short epochs); v5.1 itself left unchanged.
- **Why:** the network reaches states nobody recorded; DAgger was v3's biggest gain. **Result:** 33 / 35 sweep runs
  finished, all clean (v5.1: 30 / 28). Explained: ../13_dagger.md.

### Cleaning: frames refused

**Decision (2026-11-22):** frames with 3+ wheels out are KEPT (their labels are the expert's recovery), but the
frames that led there are removed. Applied when the training set is built (nothing re-recorded):
- an excursion = a run of frames with 3+ wheels out;
- its lead-up = from the last frame before it where the car was on its line (within 0.10 m, at most 1 wheel out),
  at most 3 s back, to the excursion: **removed**;
- the excursion and the recovery after it: **kept**, as a new segment (no history across the removed gap);
- not safe to separate (no on-line frame within 3 s before it, or it starts a segment): the whole episode is removed,
  lead-up, excursion and recovery until the car is back on its line.

### Validation split

**Decision (2026-11-22):** as v4 (~20% of whole sessions, seeded random, balanced over tracks, kinds and experts; a
session is all training or all validation), plus every session of one middle expert per track held out (~3%): checks
that the % dial works for a % never trained on.

### Paces

**Decision (2026-11-22):** the 3 paces (1.0 / 0.9 / 0.8) are replaced by a family of experts labelled by how much
slower than the best expert they are: 1%, 2%, 3% ... up to 6%, all coexisting; that % is the model's input.

## v5: targets

### Driving commands

**Applied (kept from v4):** steering and **one pedal** (throttle when positive, −brake when negative), for every
expert within ±2 % of the driver (`steer`, `pedal` in `DRIVE_COLS`); LeCun's scaled tanh 1.7159·tanh(2x/3) on both;
Huber loss δ 0.2, weight 1.0 each, braking frames ×3 and the 0.5 s before ×2.
- **Why one pedal:** the expert never brakes and accelerates at once, and braking = brake + reverse throttle together
  (measured: 5.7 m/s² vs ~3 for either alone), so one signed number says everything.
- **Why the scaled tanh:** 66 % of the pedal labels are full throttle; plain tanh only reaches ±1 at infinity and
  training stalls there. Explained: ../10_model.md (10.5), ../11_training.md.

### Speed

**Applied (kept from v4):** two targets, weight 0.5 each:
- `speed`, the car's measured speed (shared by all experts): a camera-only network must read it from the motion between
  frames; v1, which couldn't, braked late;
- `plan_speed`, each expert's planned speed at the car's spot: what the % changes most.
- In the split models both are read by the motion head (all 8 frames), not the steering head. Measured: knowing the speed
  cuts the pedal error by 38 % and doesn't help steering (../15_lab_findings.md).

### Position on the road

**Applied (kept from v4):** left and right **wheel margins** (m, from the outermost wheel on each side to the
painted line; negative = a wheel over) + the position as a **% of the half-width** (`margin_left`, `margin_right`,
`position_pct`), weight 0.25.
- **Why not `n` in metres (v3):** 0.4 m off centre is mid-road on warehouse (0.8 m half-width) but on the line elsewhere;
  margins mean the same danger on every track, and their sign says directly whether a wheel is out.
- Checked: on 93,119 frames the margins agree with the recorder's wheels-out count except 3 frames (rounding).
  Explained: ../02_tracks.md (2.6).

### Heading

**Applied (kept from v4):** `xi`, the car's heading relative to the track direction (radians), in the position group
(weight 0.25). An angle means the same on every track, so no change was needed. It flips sign with mirroring.

### Curvatures

**Applied (kept from v4):** the track's curvature **0.5, 1, 2 and 4 m ahead** (`CURV_AHEAD`), weight 0.25, from each
session's own measured track.
- **Why:** steering follows the curve 0.5–1 m ahead (r = −0.80); 2–4 m tells what is coming. A fact about the road, the
  same for every expert and speed, with no threshold to tune.
- **Replaced:** v3's "metres to the next / since the last turn", whose radius threshold meant something else on every
  track. Explained: ../02_tracks.md (2.5), ../06_labels_targets.md.

### Plans

**Applied (kept from v4):** each expert's plan **0.25, 0.5, 0.75, 1.0, 1.25 and 1.5 s ahead** along the lap: speed,
steering and pedal at each (18 numbers), weight 0.25.
- **Why:** predicting only "now" lets the network discover from the picture alone that braking is 0.25 s away; the plan
  forces it to anticipate, while driving still uses only the current command. The plan is the expert's intent from the
  current position, so it isn't blurred by future noise like recorded future commands.
- In v5 the plan is also what **safety loss A** drives forward with the car model. Explained:
  ../10_model.md (10.5), ../11_training.md.

### Braking distance

**Decision (2026-11-22):** replaced by a geometry-only target: the distance along the track to the next corner (where
the road's centreline curvature passes 0.3 1/m) and that corner's sharpness (its maximum curvature). From the car's
position and the track shape only: the same for every expert and speed.

### Line mask

**Decision (2026-11-22):** a 5-class picture mask (outside / road surface / left edge line / right edge line / yellow
line), weight 0.2: road vs outside and the side of each line from geometry (car pose + track lines + camera model);
the exact line pixels from the picture (v4's guided detector, searching inside the geometry band).
**Confirmed (2026-11-22):** built as in lines/mask5_demo.py (`mask5_picture`): line pixels = v4's line target, side from the
nearest geometry line, yellow = yellow detector inside the geometry band, road between the detected lines (edges
continued from nearby rows down to the car, geometry only far up). Figure: docs/lab.md. Computed once,
offline, stored per session (no cost in training). Mirroring swaps the left / right classes.

### Loss weight of each target

**Decision (2026-11-22):** as v4 (steer 1.0, pedal 1.0, speed and planned speed 0.5, position, curvature ahead and plan
0.25) except: distance to the next corner + its sharpness (geometry) instead of the braking distance; the 5-class mask
0.2 (v4's line mask 0.1).

## v5: images

### Clean share and strength

**Decision (2026-11-22):** coin flip first: 50% of samples untouched, 50% get the changes; the changes milder than
v4 (exact odds to set). New experts' data treated exactly like the rest. One flip per sample, for all its frames: the
whole sequence clean, or the whole sequence with the same change.

**Decision (2026-11-22), strengths:** the same kinds as v4, at half the strength: every range halved (floor blur
sigma up to 4, floor colour hue shift up to 80 deg / value x0.8-1, floor noise amplitude 20, background blur sigma up
to 12, brightness / contrast / saturation x0.85-1.15, colour cast +-7.5%, gamma 0.9-1.1, hue +-5 deg), and the
replacing changes (generated floor texture, background photo / other track / generated / noise, random convolution,
boxes) half as often. Example sheets: docs/lab.md.

### Camera and crop

**Applied (kept from v3 / v4):** 384 × 384 picture, field of view 150°, 1.0 up and 2.0 forward, tilted 30° down;
the **top 90 rows cropped** → 294 × 384 (`SIZE`, `CROP_TOP`).
- **Why 384 px (v1: 255):** far thin lines keep a few pixels; cost doesn't matter (1.6 ms per decision).
- **Why crop 90:** removes sky and ceiling; cropping more would cut the corner ahead and a car 2 m ahead. The background
  that stays is handled by augmentation instead.
- The camera is identical in recording, training and driving. Explained: ../01_simulator.md (1.5),
  ../10_model.md (10.2).

### Line target

**Applied (kept from v4):** v4's line target (`lines/detect.py line_target()`): a ridge detector per track, guided by
the camera-projected geometry band, far pieces cleaned, smoothed. In v5 it supplies the left / right line classes of the
5-class mask, and it is what the augmentation keeps real (grown by 1/10 of the line width).
- **Why not geometry alone:** it gets the layout right but not the pixels (only 55–70 % of the detected paint explained).
- Measured: v5.1's mask head gets 88 % line precision and 83 % recall on validation. Explained:
  ../07_line_masks.md.

### Floor

**Applied (v4's kinds at the light setting):** unchanged 30 %, blur 25 % (σ up to 4), random floor colour 25 % (hue up
to 80°, value ×0.8–1), noise 15 % (amplitude 20), the lines on a generated background 5 % (`FLOOR_P_LIGHT`); on half the
samples only, the same change on all 8 frames, the lines kept real.
- **Why:** without it, v4 recognised landmarks; removing texture makes networks rely on shape (Geirhos 2019).
- **Why half strength:** decided in "Clean share and strength" above. Explained: ../09_augmentation.md.

### Background

**Applied (v4's kinds at the light setting):** rows 0–77 of the cropped picture: unchanged 53 %, light blur 10 %, a
Places365 photo 10 %, another track's background 5 %, a generated background 5 %, noise 5 %, strong blur (σ up to 12)
or average colour 12 % (`BG_P_LIGHT`).
- **Why keep the background in the input and change it:** the network sees it on race day; replacing it in training
  teaches it to ignore it (backgrounds are a known shortcut, Xiao et al. 2021). Explained:
  ../09_augmentation.md.

### Occluders

**Applied:** boxes on **20 %** of samples (v4: 40 %), the same place on all 8 frames, below the horizon: anywhere,
avoiding the lines, or partly covering one line; 10 % of them are **opponent-car cut-outs** (271, captured in the
simulator, shadow pasted as a darkening).
- **Why cars stay rare:** the labels come from an expert on an empty track, so a pasted car teaches the network to see
  past other cars, not to avoid them; racing other cars needs recordings with opponents (later).
- Measured on v3: a box on a line moves the steering 4× more than one on plain road, but still little. Explained:
  ../09_augmentation.md.

### Colour

**Applied:** on 50 % of samples: brightness / contrast / saturation ×0.85–1.15, colour cast ±7.5 % per channel, gamma
0.9–1.1, hue ±5° (yellow stays yellow); random convolution on 5 % (`P_COLOUR_LIGHT`, `P_RANDCONV_LIGHT`): all v4's
ranges halved.
- **Why:** lines in shade turn blue, lines in warm light cream; another PC's rendering may differ. Explained:
  ../09_augmentation.md.

### Mirroring

**Applied (kept from v4):** 50 % of samples, all 5 tracks (`P_MIRROR`); all 8 frames flipped and every left / right
target with them (steering and planned steerings, position %, heading and curvatures change sign; the margins and the
mask's left / right line classes swap).
- **Why it's safe:** the expert uses the whole road and crosses the yellow centre line about half the time (no lane rule),
  and its steering has no left / right bias against the line it follows (v4 experiment E6). It also balances left and
  right turns. Explained: ../09_augmentation.md, ../06_labels_targets.md.

### Yellow line

**Decision (2026-11-23):** the yellow line is NOT removed (v4 removed it in 50% of samples). v5's mask
teaches the yellow line as its own class, so a picture without it would contradict its target; and making the
removed copies cost over an hour of every Kaggle session (and crashed the first v5.1 / v5.3 runs at 51 min).

### Perfect laps

**Applied:** no separate "perfect laps" in v5. v4 recorded 5-lap perfect sessions and gave them a lighter
augmentation; v5 records clean laps for every expert (30 % of frames) and uses that light setting for **every** augmented
sample, with half the samples untouched. So the idea is kept, applied to all the data.

## v5: model

### Input frames (history)

**Decision (2026-11-22):** as v4: 8 pictures over the last 0.5 s (both v5 and v5.1).

### Backbone

**Applied (kept from v4):** 7 convolutions 3×3, BatchNorm + Leaky ReLU (0.01), residual where the shape allows (layers
3, 5, 7), widths 16 → 32 → 64 → 128, strides 1, 2, 1, 2, 1, 3, 1 → a **25 × 32 grid = 800 tokens** of 128 numbers
(`BACKBONE`).
- **Why:** gradual shrinking keeps the thin far lines and the small motion of a standing start; widths double at every
  shrink to balance the work; residual blocks train reliably; convs first because attention alone (a ViT) needs far more
  data.
- **Split models (v5.1, v5.3, v5.6):** this backbone sees only the **current** picture (3 channels); a separate motion
  encoder (4 strided convs over all 8 frames at half resolution, pooled 2 × 2) feeds the pedal and speeds. Explained:
  ../10_model.md (10.3, 10.7).

### Neck

**Applied (kept from v4):** a learned **summary token** in front of the 800 image tokens, learned position vectors
(64 for the row stacked with 64 for the column: 3,648 weights instead of 102,656), **2 transformer layers** (width 128,
4 heads, feed-forward 256, pre-norm, dropout 0.1), a final LayerNorm; the heads read only the summary token.
- **Why:** attention lets one step relate "the corner ahead" and "where I am"; the summary token learns what to collect
  (cheaper and less prone to memorising than flatten + dense). Explained: ../10_model.md (10.4);
  where it looks: ../17_explainability.md.

### Heads

**Applied:** a shared layer (128 → 128) on the summary token, then:
- the **driving head**, conditioned on the % (`PctHead`: the % through 1 → 32 → 128 added to the features, so the head
  runs once per nearby expert while the backbone runs once per frame): steer, pedal, planned speed, the 1.5 s plan (21);
- the **shared head**: the 11 shared targets;
- the **mask head**: 5 class logits on each image token.
- Split models: a road head (steering outputs, position, curvatures, corner, mask) and a motion head (pedal, speeds),
  so steering never sees the past frames.
- **Why the % enters late:** the paces differ in pedal, not steering, and branched / late conditioning let one picture
  train every nearby % at once. Explained: ../10_model.md (10.5–10.7).

### Steering vs pedal paths

**Decision (2026-11-22):** two models from the same data, trained at the same time on Kaggle:
**v5** without the split (steering sees the past frames, as in v4); **v5.1** with the 4.6 split (steering, position
and mask from the current frame only; pedal and speed also get the motion encoder over all frames).

### Pace input

**Decision (2026-11-22):** the input is each expert's measured live % (0 = best, up to 7.1%). Every frame is trained
with ALL the experts within +-2% of its own driver at once (their labels recomputed offline from the frame's car state,
family_labels), not one at random: the % enters late (in the heads), so the image part runs once per frame and only the
heads run once per nearby expert; each frame's loss is averaged over its nearby experts.

### Size

**Applied (counted from `v5/model.py`):** no split (v5, v5.2) **603,845** weights; split (v5.1, v5.3, v5.6)
**924,341** (the extra current-frame backbone and the motion encoder).
- **Why this small:** behaviour cloning overfits its training tracks (Codevilla 2019); variety comes from the data (5
  tracks, every expert, augmentation), not from size. The network runs in 1.6 ms as one CUDA graph. Explained:
  ../10_model.md (10.8).

## v5: training

### Loss

**Decision (2026-11-22), braking:** v4's frame weights kept (3x when the expert brakes, 2x in the 0.5 s before),
and the too-fast recoveries (kind "fast") count 2x on top of that.

### Optimiser and schedule

**Applied (kept from v4):** AdamW (fused), learning rate 3e-4, **linear warm-up over 2 epochs, then cosine to 0**,
weight decay 0.05 (not on norms, biases, position vectors, the summary token), gradient clip 1.0, **EMA 0.999** (the EMA
copy is validated, saved and driven), fp16 + loss scaling on the T4 (bf16 on newer GPUs), `torch.compile`, channels-last.
- **Why:** the AdamW / cosine / EMA combination came in v3 and trained stably; v1's constant rate after warm-up was meant
  for a long double-descent run. The speed settings are 40 % faster and change nothing learned. Explained:
  ../11_training.md (11.4–11.6).

### Epochs

**Applied:** **35 epochs** for v5 / v5.1 / v5.2 / v5.3 (`EPOCHS`), 2,507 batches each, ~18–44 min per epoch on 2× T4
(1–3 Kaggle sessions with exact resume); v5.6: 2 short epochs (1,500 batches) from v5.1's weights.
- **Why 35:** v4's 40 epochs on 5 tracks were still improving; v5 has ~2× the data and up to ~5 labels per picture, and
  the run had to fit the Kaggle quota. The best-validation checkpoints came at epochs 32–35. Explained:
  ../11_training.md.

### Regularisation

**Decision (2026-11-22), copycat cures, v5 only (not v5.1):** (1) frames where the expert's command changes count more
(weight growing with how much the command differs from a moment before: turn-ins, straightening, braking points);
(2) past pictures hidden at random for some samples (strength to keep the speed judgement working: to be measured).

### Batch and sampling

**Applied (kept from v4):** batch 64 = **16 runs of 4 consecutive samples** (they share most of their pictures: ~3×
fewer to read), split 32 + 32 on 2 GPUs.
- **Tracks equal:** each gets 20 % of the draws, whatever its frame count.
- **Inside a track, balanced** over cells of 1 m of lap × 0.2 m/s over the driver's planned speed, probability ∝ 1 /
  count^0.5: rare moments (too fast, recovering) drawn more often, without drowning normal driving.
- **Every expert within ±2 % of the driver** is a target of each sample. Explained: ../08_dataset.md (8.4).

### Safety loss and the four models

**Decision (2026-11-22):** two ways to make leaving the road cost more than ordinary imitation error, never both in one
model:
- **A (simulated):** the model's commands for the next 1.5 s (its plan outputs) are driven forward from the frame's real
  car state with the fitted car model (docs/car_model.md); zero penalty while the simulated car stays inside, growing
  steeply (squared) once a wheel would cross the painted line.
- **B (side-aware):** near an edge, a steering error towards that edge counts 3x more than one away from it.
Every model reports A's check on validation: % of frames whose commands would leave the road within 1.5 s.
**Applied (2026-11-23):** A looks **0.5 s** ahead, not 1.5 s, and "leaving the road" = a 3rd wheel over the line
(the racing line often runs 1-2 wheels over). Measured on 20,000 frames with the experts' OWN commands (which never
leave the road: real rate 0.01-0.1%): the fitted car model (fitted on 0.5 s windows) drifts 0.15-0.36 m over 1.5 s
even with the real sent commands, so a 1.5 s look-ahead flags 18% of the experts' correct commands as leaving the road
(1.0 s: 9%, 0.75 s: 4%, **0.5 s: 0.7%**, penalty ~0). At 1.5 s it would punish good driving. The validation check
uses the same 0.5 s.

| Model | Steering split (4.6) | Copycat cures | Safety | Trained on |
|---|---|---|---|---|
| v5 | no | yes | B | the main Kaggle account |
| v5.1 | yes | no | none | a second Kaggle account |
| v5.2 (= v5 with A) | no | yes | A | the main Kaggle account |
| v5.3 (= v5.1 with A) | yes | no | A | a second Kaggle account |

Accounts switched 2026-11-23 (v5 <-> v5.3): one safety-A model (the heavier one) on each account.

### Hardware (PC / Kaggle)

**Decision (2026-11-22):** all four on Kaggle at the same time (table above).

### Checkpoints saved

**Applied:** in `runs/<model>/`: `best_val_eXXX.pt` at every new best validation, `epoch_XXX.pt` every 5 epochs,
`last.pt` (also before each validation, after an epoch was once lost to a Windows error), `log.csv`, `curves.png`,
`settings.json`, and the exact-resume state (`state.pt`, `rng_rank*.pt`, written to a temporary file then renamed; plus
`STOPPED` when a Kaggle session ends).
- **Why keep several:** in v3 driving peaked at epochs 10–15 while validation kept improving, and a good driver was lost
  once by keeping only the best validation. Explained: ../11_training.md (11.8).

## v6: design inputs
One place to bring back every experiment, measurement and idea before each v6 design step. Each line: **what was
found** (number, where it comes from) → **what it suggests for v6** → status: **decided** (with date), **open**, or
**idea** (never tested). Details stay in the linked docs; this page is the index of the lessons.

Sources: donkey-v5/docs/14_history.md,
15_lab_findings.md, 16_research.md,
17_explainability.md, v6_research.md,
v5/6_tests.md, v6_road_tests.md, the v5.1 studies 1-8 of 2026-11-29/30
(`code/v5/explain_*.py`, results in `code/v5/explain_out/`), and the 2026-11-30 recording checks.

---

### 0. The problem v6 must solve

| Found | Source |
|---|---|
| v5.1 / v5.6 finish **every** run on their 5 tracks at 3 % and 6 % (v5.6: 33 / 35 runs over 0-6 %, all clean) | 6_tests |
| On new v6 roads they finish **1 of 7** roads (v5.1 at 3 %); most leave the road after 2-20 m | v6_road_tests |
| Even roads **shaped like** the tracks fail: the shape is familiar, the **look** is new | v6_research 1 |
| v5.1 drove two unseen *original* looks cleanly (generated_road's own look 3/3, mountain_track) | v6_research 1d |

→ v5 learned "these 5 places", not "follow the painted lines". v6 = generalisation: trained only on generated roads,
the 5 tracks kept as the final exam. **Decided** (2026-11-26).

---

### 1. Roads and looks

| Found | Suggests | Status |
|---|---|---|
| Procgen: 500-1,000 generated levels before new levels play like trained ones; 100 levels overfit badly. PGDrive: same for driving | as many **different** roads as possible; several looks per shape are cheap (experts stay valid) | 98 roads in use; more looks per shape = **idea** |
| v5.1 finds the road on new looks (IoU 0.97) but only **24 %** of the near line pieces (94 % on tracks); position error 10.1 % vs ~2 % | the look gap is in what the network sees | fixed by the real-road looks (gen 4): **82 %** line pieces, position 5.6 % |
| 45 % of roads had lines fainter than warehouse (the faintest track) | minimum line brightness | **decided + applied** 2026-11-28: no road under 45 (2 at 41-42) |
| The pale band at the horizon = the ground reflecting the sky (gloss 0.5) | gloss 0 | **decided + applied** on all roads 2026-11-28 |
| Light is the biggest difference: v6 roads median brightness 83 vs tracks 109-160; 1.8 m roads wider than any track | brighter looks / fewer very wide roads | **done** 2026-11-28 (fix_brightness.py: median 120, 88 % in 109-160, 15 roads kept darker on purpose); light-grey grounds and 1.8 m roads **kept** as variety (2026-12-02; they pass the no-white-ground rule) |
| Study 3: no scene change (walls, scenery, light) fixes v5.1 on new roads; speed reading moves ≤ 0.05 m/s | the fix is in the training data, not the scene | (study 3, 2026-11-29) |
| Look-gap check: are the tracks' looks inside our generated range (DINOv2 distance)? | measure before recording | **idea** (~1 h, simulator) |
| Held-out roads: 15 (11 mix by difficulty, monaco3, warehouse3, warren3, tight5; 5 halls) | choose settings on them, tracks only at the end | **decided** 2026-11-30 (heldout_roads.json) |
| Road split (2026-12-03, final): **training 82** (79 original + monaco3, tight5, mix29); **validation 16** = 12 held-out (mix12, mix18, mix26, mix38, mix60, mix62, mix63, mix71, mix8, mix9, warehouse3, warren3) + gtrack2, mix46, rrl3, tight1 moved from training (the closest set to the training roads; real-track copies kept in training; one tight road so every kind is validated; score 0.476, was 0.789). Those 4 are recorded and on Kaggle but training SKIPS them (training_roads.json 'recorded_but_validation'). **Test = only the 5 original tracks.** Training shares stay 29.9 / 29.9 / 15.1 / 10.1 / 15.0 % | validation picks settings / checkpoints by driving | **decided** (training_roads.json) |
| Tracks with obstacles on the route are never used; circuit_launch removed | | **decided** (standing rule) |
| Cones at edge lines on 4 tracks (none inside); line target uses the old rule | | **open, parked** |
| Opponent cars: avoid / overtake not taught; cars only ~10 % of occluders until the model drives well | | **later** |

---

### 2. Experts and labels

| Found | Suggests | Status |
|---|---|---|
| Plain behaviour cloning **averages** experts; telling the model **which style** (an input) lets one network drive each cleanly | the % input | kept from v5 |
| The paces differ in **pedal** (r 0.63), not steering (0.94) | the % enters late, in the heads | kept from v5 |
| A **smoother** expert is learned better (Pfrommer 2024) | smooth racers | kept |
| v3: the two places the best models failed = the two places the expert had **no margin** | lines keep a margin (0.12 m) + slower, safer experts | kept |
| v1: side targets that are "**s in disguise**" (planned speed, braking distance at a place) teach localisation | side targets must be visible in the picture | kept |
| Experts: best + 1-8 % on all 98 roads; **safe** expert (≈10 % slower, pulled to the middle, ≤ 10 % rougher than the 8 %): 93 / 98 pass, 5 flagged rougher (gentle roads) | every expert drives every road | **decided** 2026-11-29/30; recorder drives 1–8 % + safe (coded 2026-12-01) |
| Safe expert gets a **separate 0 / 1 mode input** (not "pct 99": the % is a continuous scale) | | **decided** 2026-11-29, not built |
| Labels are exact: best = recorded labels on 238,680 frames; the driving expert = what it sent on all 224,923 expert-driven frames | every expert labels every picture, offline, exactly | **verified** 2026-11-30 |
| Recorder's v5 keep rule drops any expert > 7.1 % slower live → would drop the 8 % and safe experts | change the rule for v6 | **decided** 2026-12-01 (option A, coded): kept if live gap ≤ its planned gap + 1.1 points (v6_experts.md) |

---

### 3. Recording: kinds, recovery, safety

| Found | Suggests | Status |
|---|---|---|
| v1 failed because the data had **no too-fast states** (0.35 % of training frames vs 21.8 % of its own drive) | the data must contain the states the car will reach: too fast, near the edge, its own mistakes | kept |
| DART / CARLA / PilotNet / ChauffeurNet: recovery data with the **expert's clean label**, never the push | pushes and setups never in the labels | kept (v5 does exactly this) |
| v5 kinds: clean 30 / noise 30 / edge 15 / start 10 / fast 15 % | same split | **decided** 2026-11-30 (option A) |
| v5 **fast** reached 0-36 % of its quota on 3 tracks, silently (really 4 % of the data): the hand-over judged the excess at the wrong point; the teleport at speed was hardly tried; gave up after 4 sessions | count in pictures, report shortfalls, fast setup fixed, **top-up** on roads that can | **decided + coded** 2026-11-30 (record_v6, v6_shares.py) |
| Dry test (rrl2): fixed hand-over 8/14 (smooth4), 8/8 (smooth8) kept; **the best expert's held throttle overshot 0.5-1.0 m/s and the car went out 16 / 31** | **any expert going out is a strict NO**, even in discarded tries; setups gentle enough that recovery is certain | **decided** 2026-11-30; fast rework **open** |
| Offline re-planner vs the follower (97 edge recoveries): the follower is within **0.03-0.09 s** of the optimal recovery; but it goes **2 wheels over in 62 / 97** | keep the follower for labels; make it **favour all wheels inside** (soft, not hard) | **decided** 2026-11-30; check running |
| The solver's car model has less grip than the simulator at high speed (fast recoveries "impossible" in the model happened) | don't trust the planner at high speed | finding |
| Early recovery: many **small** pushes (DART: noise the size of the model's own errors), DAgger on its own drifts, the expert's look-ahead | more small noise; DAgger rounds | **idea** |
| v3 / v5.6: **DAgger was the biggest gain** every time (v3: 0 → 3 laps; v5.6: 30 → 33 / 35 runs) | DAgger rounds on generated roads (never on the tracks) | **idea**, not run |
| Re-verification (2026-12-01, v6_car_model.md section 7): the recorder's real starts were not what the limits assumed (16,174 unsafe of 643,146); the car model needed a speed-dependent delay; 25 experts go 3+ wheels over in plain laps | limits **per road point**, from the recorder's real worst starts (+0.27 m/s, travel 4.5°, teleport 0.045 m), margins 0.07 / 0.14 / 0.18 m; edge pushes only at tested sizes; recorder guards; acceptance test 0 unsafe of 1,285,197; the 25 unsafe experts fixed by a **planning grip per road** (v6_car_model.md section 9, 10 roads at 5.1–6.15 m/s²), none refused | **decided + coded** |
| 25 experts refused (5 training roads lose their best: mix7, mix10, mix27, mix39, mix40) | re-solve those lines more cautiously, or keep them refused | **fixed** 2026-12-01 (user: "work until everything is fixed"): planning grip per road, 0 refused (v6_car_model.md section 9) |
| Live check of all 830 expert lines (2026-12-02, v6_experts.md): 829 clean, mix11 best out (tyres saturate in a long bend at 6.4 m/s², v6_car_model.md section 10); 36 of 37 rule-A drops = **simulator freezes** (~0.55 s, then −0.2–0.35 m/s), also in v5's data (2,468 in 238,680 frames) | the freezes must be understood / kept out of recordings; mix11 best can't be recorded as it is | freezes: **decided 2026-12-02 (option C)**: cause = throttled sim; sim on NVIDIA + High priority + ultimate power plan → 0 freezes in 27 min (was 673); guard `FREEZE_GAP` in record_v6.py rejects any session/window with one (and no saved stretch starts < 1 s after one). Later: the freezes return whenever the **display is off** → screen never off on AC, keep the lid open. mix11: **fixed** 2026-12-02: family at grip 6.0, all 10 lines clean live (v6_car_model.md section 10) |
| Recording budget never set for v6: record_v6 still had v5's 200 lap-equivalents per TRACK (~3 M pictures on 83 roads); the 3-lap live checks alone (10 experts) were ~6,000 pictures per road | **3,000 pictures per road** (~250k, v5's size; variety over repetition); live check = kind `check`, numbers only; clean / noise saved from a random place on the road; each kind's share aimed at the ROAD's total, split over the experts that can make it (fast: often 4 of 10) | **decided + built** 2026-12-02 (user away: "solve everything"); dry runs mix41 / mix4 / mix21: shares within ~1 point of plan, 0 freezes; runner `recording/record_all_v6.py`. Checks found and fixed: random seeds built from len(name) (smooth1-8 drew the same start points and noise) and from a letter sum (mix12 = mix21) → crc32 of the names; fast top-ups leaking between experts. Scratch recording WITH pictures (mix4, deleted after): 351 pictures, 0 problems in `check_v6_data.py --images` |
| Rule (2026-12-03): at least 2 clean laps by every expert on every road + noise and recoveries | budget from the clean laps: road total = 2 laps x every expert / 30 %; the live check's laps 2-3 are saved as the clean pictures; fast: target never above what best can give (fast_spots), experts with < 3 safe spots skip fast | **decided + coded** 2026-12-03: ~1.26 M pictures, ~288 GB, ~2 days (HANDOFF 2d) |
| Recording rules: lock file per port, ≤ 2 simulators, nothing heavy while recording, inspect every new kind first | | standing rules |

---

### 4. The network

### 4.1 What v1-v5 established

| Found | Suggests | Status |
|---|---|---|
| Steering = the curve 0.5-1 m ahead (r -0.80); speed adds nothing to steering, -38 % pedal error | **the split**: steering from the current picture, a motion path for pedal / speed | kept (v5.1 = split) |
| Copying the last command ≈ reading the road (0.036 vs 0.033): histories make copycats; v4 took 82 % of its steering from past frames | no command input; steering never sees the past | kept |
| v5 (no split, copycat cures) vs v5.1 (split): v5.1 better by far live, though offline numbers were close | | kept |
| Validation loss does **not** rank driving models (v3: driving peaked at epochs 10-15 while validation kept improving) | choose by driving on held-out roads | kept |
| None of the failures came from the model being too small (v3 review) | | finding |

#### 4.2 Inside v5.1 (studies 2026-11-28 to 30)

| Found | Suggests | Status |
|---|---|---|
| **CNN** = a line and edge detector; finds the lines on new roads; clutter at the horizon lights up layers 1-5; a border band on the top row (padding) | | finding (17.4b) |
| **Motion CNN** reads speed from the **horizon** (5× per pixel vs the near road); on new roads 26 % too slow; leans on the current picture (34 % vs 19 %) = "what this place looks like" | the speed path must read the road, not the horizon: surroundings augmentation, or weight the speed target | **open** |
| Motion CNN sees the **whole** picture (no crop below the horizon): v5.1's augmentation already changes the surroundings | | **decided** 2026-11-29 |
| **Neck**: attention placed the same on new roads; layer 1 reads position nearly as well (1.9×), layer 2 / shared make it worse (3×) | side target from layer 1; stronger surroundings changes | first lead; **study 5 overturned it** (below) |
| Study 1 (who drives, 14 laps): model alone 3 clean, expert steers 6, expert pedal 7, expert alone 14 | **both** halves fail on new roads | finding |
| Study 2: on new roads v5.1 **never brakes** (0 % of frames vs the expert's 19 %), reads speed ~1.08 m/s too slow; it does brake on the tracks | v5.1 brakes at **memorised places** (test: drive a track in reverse, **idea**) | finding |
| Study 4 (occlusion): outputs depend most on the **horizon band** (rows 60-120) and the white lines; the near road matters little | | finding |
| Study 5 (readers per stage, trained on tracks): layer 2 transfers **best**; new-road errors are 4-7× the tracks' at **every** stage from the CNN on | not one bad layer: everything is track-tuned | finding (retracted "layer 2 is the culprit") |
| Study 6 (which place is this?): trained-track identity kept at 99 % up to the heads; unseen roads 62 % (chance 7 %) | track identity is a shortcut to watch **during v6 training** | **idea**: identity probe as a training check |
| Study 7: residual from layer 1 into the MLP: tracks position 2.56 → 2.30; v6 roads no change, still 0 % braking | not the fix | finding |
| Study 8: CNN frozen, readers trained on other v6 roads: position 7.3 (worse than track-trained), errors 4-5× tracks | **don't freeze** the CNN; train it on the new roads | finding |

#### 4.3 v6 variants

| Variant | Status |
|---|---|
| **v6.1** = v5.1's network exactly, from scratch | **decided** 2026-11-29 |
| **v6** = v5.1 with the image CNN 1.5× wider, from scratch | **decided** |
| **v6.2** = the wider network, started from v5.1's weights (new channels at zero) | **decided** |
| Safe-expert 0 / 1 mode input in all three | **decided**, not built |

### 5. Augmentation

| Found | Suggests | Status |
|---|---|---|
| v4 without augmentation looked at ceiling lights and banners (recognised **where** it was) | augmentation is needed | kept |
| v5 **halved** the augmentation because the test tracks were the training tracks; in v6 the test looks are unseen | back to full strength or stronger, **aimed away from the road** (road mask: strong changes outside the road and lines) | **open** (v6_research 2.3) |
| Strong colour changes helped most on unseen looks (Grigsby & Qi 2020); control-aware augmentation (Zhao 2024) | | research |
| Speed path reads the horizon (17.4c) → background replacement makes the horizon useless as a speed cue | | **open** |

---

### 6. Training and checks

| Found | Suggests | Status |
|---|---|---|
| Kaggle: T4 ×2, 2 sessions OK; test on CPU sessions first; full Kaggle-style PC test before launch; watch runs | | standing rules |
| Validation doesn't rank driving | choose checkpoints by driving on the held-out roads | **decided** (held-out roads) |
| Checks during training: braking on held-out roads (v5.1: 0 %), speed reading, **track / road identity probe** | catch "memorised places" early | **idea** |
| Model soups / averaged checkpoints are more robust under change | | **idea** (v6_research 2.8) |
| Use the GPU whenever it's faster | | standing rule (2026-11-30) |

---

### 7. Driving and testing

| Found | Suggests | Status |
|---|---|---|
| At full pace even the expert fails with > 10 ms extra delay | the CUDA-graph loop (1.6 ms network, 15-18 ms loop) | kept |
| Few plain measures: laps done of 3, lap time, seconds over the line | | standing rule |
| ACT temporal ensembling (blend "now" with earlier predictions for this moment) | cuts compounding errors; can be tried on v5.1 today | **idea** (v6_research 2.7) |
| Braking strategies, live (2026-12-01, v6_car_model.md section 8): 0 of 230 braking trials slid with the default camera; **with the recording camera on, 3 of 23 slid** (a 47.6° spin off the road: brake + reverse 0.6 at 5 m/s²) | the model must **not brake hard in fast corners**; check braking per cornering level in drive tests (model vs expert) | **finding**; why the camera matters is open |
| RL fine-tuning after imitation | only once imitation stops improving | later |

---

### 8. Process lessons (rules)

- Change one thing per experiment; look at new data before training on it.
- Ideas are theories until checked offline on our own data; ask before installs and simulator use.
- No bricolage: refuse unacceptable data or fix the root cause; never patch.
- Measure the car before planning with it (the expert missed its plan by 6-7 % before the v5 re-measure).
- Explain topics in an md first; one topic per message.
