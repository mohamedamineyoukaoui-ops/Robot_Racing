# Picture changes (augmentation)

## v5: augmentation
**Why:** without augmentation, v4's network recognised **landmarks** (ceiling lights, wall banners) instead of reading
the road. With only 5 tracks, anything track-specific in the picture is a shortcut. The changes below remove those
shortcuts while keeping what the expert's decision depends on, **the painted lines**, real.

### 9.1 Rules that apply to every change

- **Never change what the correct command is:** no shifts, no rotations, no crops (the label is tied to the picture's
  geometry). Mirroring is the one geometric change, and it flips the labels with it.
- **Half the samples are untouched** (`P_AUG` 0.5; v5): the network must also do well on clean pictures, which is
  what it sees when driving (SODA, SVEA: keep clean images in training).
- **One change per sample, the same on all 8 pictures,** so the motion between them stays real: it is how speed is
  judged.

  ![the same change on every frame](img/v5_pipeline_augment_history.png)

- **The line pixels are protected:** the line target (07_line_masks.md), grown by 1/10 of the line
  width (1–3 px, `assets/line_grow.npy`), is pasted back over every change. A first version grew it by 1/3 and carried a
  halo of the real floor along each line (a green strip on warren, a grey border on roboracingleague_1), a giveaway.
- **Nothing is stored:** drawn fresh on the GPU each time a sample is used (fused with `torch.compile`). Validation and
  driving always use clean pictures.
- **v5 strength = half of v4's:** every range halved, and the replacing changes half as often.

### 9.2 The steps (in order)

### Floor (everything that isn't a white line, below the horizon)

| Share v4 | **Share v5** | What the floor gets | Why |
|---|---|---|---|
| 25 % | **30 %** | nothing | race pictures are clean; the road texture sliding past is a speed cue |
| 25 % | 25 % | blur (v4 σ 3–8, **v5 up to 4**) | removes texture, so the network relies on the lines (Geirhos 2019: no texture → shape) |
| 25 % | 25 % | random floor colour (v4 hue any, **v5 hue up to 80°, value ×0.8–1**) | road colours differ between tracks |
| 15 % | 15 % | noise (v4 40, **v5 20**) | small leftover texture changes |
| 10 % | **5 %** | the lines pasted onto a generated background | the most extreme: nothing but the lines is real |

The floor options compared (v4's choice was made from this sheet):

![floor options](img/v5_lines_options_floor.png)

**The 10 generated backgrounds** (`lines/backgrounds.py` → `v5/assets/backgrounds/`): multi-scale noise in varied
palettes, never a flat colour, never thin bright streaks (anything line-like would confuse the target).

![the 10 backgrounds](img/v5_lines_backgrounds.png)
![lines pasted on 4 backgrounds](img/v5_lines_backgrounds_pasted.png)

#### Background (rows 0–77 of the cropped picture)

Row 78 = the camera's horizon row used by the line detector (76: horizon ~72 + a margin for pitch) + 2 rows. Walls or
cones that come down below it (mini_monaco's wall) stay in the picture. The background is **kept** in the input rather
than cropped away: the network sees it on race day, and replacing it in training teaches it to ignore it (backgrounds
are a known shortcut, Xiao et al. 2021).

| Share v4 | **Share v5** | What rows 0–77 get |
|---|---|---|
| 28 % | **53 %** | nothing (the real background) |
| 10 % | 10 % | the real background, lightly blurred |
| 20 % | **10 %** | a real photo of a random place (Places365; the best-tested way to learn to ignore backgrounds, SODA) |
| 10 % | **5 %** | another track's background (always a different track) |
| 10 % | **5 %** | a generated background |
| 10 % | **5 %** | noise |
| 12 % | 12 % | strong blur (v5 σ up to 12) or the average colour (keeps the light and colour mood) |

The floor step and this one are drawn separately; when the floor step picks "lines on a generated background", the whole
picture is already replaced and this step is skipped.

![background options](img/v5_lines_options_background.png)

#### Occluders (boxes): v4 40 %, **v5 20 %** of samples

The same place on all 8 pictures, below the background cut.

| Share | Placement |
|---|---|
| 32 % | anywhere (a line can be fully hidden) |
| 26 % | avoiding the lines |
| 32 % | partial cover: part of a line, never a whole line, never both lines |
| 10 % | an **opponent car** cut out of real simulator pictures |

Fill of the first three: half plain grey, half random content (noise or a patch of another picture). Research: Cutout /
Random Erasing (DeVries & Taylor 2017, Zhong et al. 2020). Measured on v3: a box on a line moves the steering 4× more
than a box on plain road, but still little (0.0105 vs 0.0028; normal error 0.034).

**The opponent-car cut-outs** (271, in `v5/assets/cars/`): 5 car bodies (donkey, bare, car01, f1, cybertruck), random
colours, on all 5 tracks, 0.3 to 2.75 m ahead (median 0.65 m).
- **How one is made:** two cars in one simulator. The camera car stands still; the other is teleported in front. The
  camera takes the same picture without and with the car: the pixels that differ are the car. A third picture without
  the car checks the road itself didn't change (trees shimmer).
- **Body and shadow are split:** the body is pasted as it is; the shadow is stored as "how much darker", so it falls on
  the **new** floor. A first version pasted the whole difference, and each car carried a patch of its own track's floor
  in its shadow, a giveaway. The shadow must keep the floor's texture and can't be darker than 35 %, so dark tyres
  aren't counted as shadow.
- **Pasted at the picture row it was captured at,** because the row sets its size for that distance (with the 150° lens
  a car 1.2 m ahead is only ~180 px), at any column.
- **Refused, not patched:** cars too far (< 60 px), a difference that isn't one clean car, a road that changed by itself,
  a body that can't be separated from its shadow.

![how a cut-out is made](img/v5_v4_cars_capture.png)
![cut-outs pasted onto other tracks](img/v5_v4_cars_pasted.png)

**Why only 10 %:** the labels come from an expert that drove an empty track. With a pasted car in front, the label still
says "drive as if nothing is there", so the network learns to **see past** other cars, not to avoid or overtake them.
Race craft would need recordings with opponents and an expert that reacts to them: later.

#### Colour (whole picture): 50 % of samples

| Part | How often (of those) | v4 range | **v5 range** | Why |
|---|---|---|---|---|
| brightness, contrast, saturation | always | × 0.7–1.3 | **× 0.85–1.15** | general lighting |
| colour cast (each channel its own gain) | half | × 0.85–1.15 | **±7.5 %** | lines in shade turn blue, lines in warm light cream |
| gamma | a third | 0.8–1.25 | **0.9–1.1** | exposure |
| small hue shift | a quarter | ±10° | **±5°** | small, so yellow lines stay yellowish |

Plus **random convolution** (random colour mixing, Lee et al. 2020), the strongest change: v4 10 %, **v5 5 %** of all
samples.

#### Mirroring: 50 % of samples

Done in `data.py`, together with the labels (06_labels_targets.md). Safe on every track: the
expert uses the whole road and crosses the yellow centre line about half the time, so there is no lane rule to protect:

| Track | Expert's position, 5 % to 95 % of the time | Time left of centre |
|---|---|---|
| generated_track | −0.32 to +0.41 m | 56 % |
| warren | −0.30 to +0.42 m | 55 % |
| warehouse | −0.64 to +0.65 m | 47 % |
| mini_monaco | −0.25 to +0.30 m | 50 % |

(v1 ruled mirroring out, believing the track asymmetric; the recordings showed otherwise.)

### 9.3 The v5 strength, on real v5 frames

The same changes at v4 strength, 1/2 and 1/4 (decisions/3_images.md: half):

![floor changes](img/v5_v5_aug_floor.png)
![background changes](img/v5_v5_aug_background.png)
![colour changes](img/v5_v5_aug_colour.png)
![occluders and the other changes](img/v5_v5_aug_other.png)

What v4 training samples looked like straight out of the loader (newest frame left, oldest of the 8 right, line target in
magenta):

![augmented training samples](img/v5_v4_check_augmented_0.png)
![augmented training samples, sheet 2](img/v5_v4_check_augmented_1.png)

### 9.4 How it got here

- **v1–v3:** four changes: colour; a random band over the hall (don't memorise the hall); erased boxes (other cars); noise
  everywhere except the white lines (rely on the lines).

  ![v3's four augmentations](img/v5_pipeline_augment.png)
  ![the v1 image changes](img/v5_r_augment.png)

- **v4:** the full pipeline above at full strength, plus **yellow-line removal** on 50 % of samples. The removal filled
  each row of the line with real road texture copied from beside it (inpainting left a smudge the network could use),
  with three guards so a white line was never touched.

  ![first try: inpainting left a smudge](img/v5_lines_yellow_inpaint_first_try.png)
  ![yellow removed, before / after](img/v5_lines_yellow_removed.png)
  ![warehouse, with its own guards](img/v5_lines_yellow_removed_warehouse.png)
- **v4, "perfect laps":** new 5-lap clean sessions got the same changes about half as often and milder. That is where
  v5's light setting comes from.
- **v5:** everything at the light setting, and the **yellow line kept**. The mask teaches it as its own class, and
  removing it cost over an hour per Kaggle session.

### 9.5 Assets ([v5/assets/](../code/v5/assets))

| Asset | In git | Made by |
|---|---|---|
| `line_grow.npy` | yes | `v5/make_assets.py`, from the camera model and the per-track line widths |
| `backgrounds/` | yes | `lines/backgrounds.py` (10 generated backgrounds) |
| `cars/` + `cars.json` | yes | captured in the simulator (two-car capture, above); `cars.json` holds the row each was captured at |
| `places365/images/` | **no** | 3,000 photos picked (fixed seed) by `v5/make_assets.py` from [Places365](http://places2.csail.mit.edu/) scene photos (36,500 in the working project); the augmentation draws 2,000 per run. Download Places365, put the photos in `lines/places365/images/`, run `make_assets.py` |

### 9.6 Research behind it

| Idea | Source |
|---|---|
| Protect the task pixels, change the rest | TLDA (2022) |
| Removing texture makes networks rely on shape | Geirhos et al. 2019 |
| Colour and texture need different changes; random convolution | Lee et al. 2020; SODA (2020) |
| Keep clean pictures in training | SODA (2020), SVEA (2021) |
| Backgrounds are a shortcut | Xiao et al. 2021 |
| Cutout / Random Erasing | DeVries & Taylor 2017; Zhong et al. 2020 |
| Domain randomisation for driving | ROADS (CVPRW 2019) |

## v6: training plan

### Topic 3. Picture changes (decided 2026-12-05)

Not a race change: v5's kinds and structure, each range moved about halfway towards v4's full strength, and the
background band (the horizon, v5.1's speed shortcut, 17.4c) changed more. No "outside the road only" zone (new code;
left out on purpose). Profile **"v6"** for v6.0, v6.1 and v6.2; profile **"v5"** (v5's exact settings) for v6.3, the
control. Code: `v6/train/augment.py` `PROFILES`, chosen by `train.py` per model (environment variable
`V6_AUG_PROFILE`, also read by `settings.P_AUG` and by the data workers).

| Setting (per changed sample unless said) | v5 (v6.3) | **v6** (v6.0-6.2) | v4 full |
|---|---|---|---|
| **Samples changed at all** | 50 % | **60 %** | 50 % |
| Floor: no change | 30 % | 27 % | 25 % |
| Floor: blur | 25 %, σ 1.5-4 | 25 %, σ 2-5 | 25 %, σ 3-8 |
| Floor: recolour (hue shift, saturation) | 25 %, 20-160, ×0.8-1.0 | 25 %, 30-240, ×0.7-0.95 | 25 %, 40-320, ×0.6-0.9 |
| Floor: pixel noise | 15 %, ±20 | 15 %, ±30 | 15 %, ±40 |
| Floor: whole picture -> generated scene (real lines kept) | 5 % | 8 % | 10 % |
| Background band: untouched | 53 % | **33 %** | 28 % |
| Background: light blur | 10 %, σ 1-1.5 | 10 %, σ 1-1.5 | 10 %, σ 2-3 |
| Background: **still photo** | 10 % | **23 %** | 20 % |
| Background: another road's | 5 % | 8 % | 10 % |
| Background: generated | 5 % | 8 % | 10 % |
| Background: noise | 5 % | 6 % | 10 % |
| Background: strong blur / flat colour | 12 %, σ 4-12 | 12 %, σ 6-18 | 12 %, σ 8-25 |
| Pasted boxes / cars | 20 % | 25 % | 40 % |
| Colour: brightness, contrast, saturation (50 % of changed) | ×0.85-1.15 | ×0.8-1.2 | ×0.7-1.3 |
| Colour cast (half of those) | ×0.925-1.075 | ×0.9-1.1 | ×0.85-1.15 |
| Gamma (a third of those) | 0.9-1.1 | 0.85-1.18 | 0.8-1.25 |
| Hue shift (a quarter of those) | ±5 | ±7 | ±10 |
| Random convolution | 5 % | 7 % | 10 % |
| Mirroring / past pictures = current (all samples) | 50 % / 15 % | 50 % / 15 % | 50 % / 15 % |

Over all training samples:

| | v5 | **v6** | v4 |
|---|---|---|---|
| Completely clean | 50 % | 40 % | 50 % |
| See the **real horizon** | 76.5 % | **59.8 %** (target: 60 %) | 64 % |
| Still-photo background | 5 % | **13.8 %** | 10 % |
| Boxes or cars | 10 % | 15 % | 20 % |

The yellow centre line stays in the pictures (decided for v5, 2026-11-23) and is recoloured by the floor recolouring
like any paint except the white lines, as in v5.

Visual check (2026-12-05, the test bundles on the PC; 48 samples each; orange frame = changed, grey = clean):

**v6 profile:**
![v6 profile](img/v6_v6_aug_sheet_v6.png)

**v5 profile (v6.3):**
![v5 profile](img/v6_v6_aug_sheet_v5.png)
