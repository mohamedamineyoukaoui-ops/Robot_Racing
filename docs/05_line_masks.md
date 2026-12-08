# Line detection and the 5-class mask

## v5: line masks
The network gets a picture-mask target: for every image patch, how much of it is outside the road, road surface, the
left painted line, the right painted line or the yellow line. The same line pixels also protect the lines from the
augmentation (09_augmentation.md). Making it needs three tools in [lines/](../code/lines), computed
**once, offline**.

### 7.1 Why a new line detector

The v3 rule called a pixel "white line" if it was bright (all channels above 190) and grey. It was written for
roboracingleague_1 and fails elsewhere:
- **lines in shade** are blue-grey and darker than 190, so they're missed (and got noise in augmentation);
- **warehouse's lines are cream**, on a beige floor;
- **bright things that aren't lines** pass: white walls, signs, tents.

What the lines look like, 6 random frames per track:

![roboracingleague_1](img/v5_lines_sheet_roboracingleague_1.png)
![generated_track](img/v5_lines_sheet_generated_track.png)
![warren](img/v5_lines_sheet_warren.png)
![warehouse](img/v5_lines_sheet_warehouse.png)
![mini_monaco](img/v5_lines_sheet_mini_monaco.png)

v3's old rule and its line-mask target, for comparison:

![v3: white lines and the line-mask target](img/v5_pipeline_lines.png)

### 7.2 The camera model: a geometric referee ([lines/camera.py](../code/lines/camera.py))

A pinhole model of the simulator camera, fitted by [lines/fit_camera.py](../code/lines/fit_camera.py) (→ `lines/camera.json`).
Its fit lands on the simulator's own settings: tilt 30°, field of view 150°, 0.20 m up, 0.24 m forward.

From a frame's recorded car pose, it projects the track's measured painted lines into the picture. Each line's offset from
the track centre was refitted on the images ([lines/fit_lines.py](../code/lines/fit_lines.py) → `lines/lines.json`), using
only the part 0.6–3 m ahead, where the projection is accurate: changes of 1–3 cm, 5 cm for warehouse's left line. The
model also gives each row's line width in pixels: ~2 px near the horizon, ~50 px at the bottom.

It doesn't depend on colour at all, so it can judge the colour detector. It is close far away and a few centimetres off
near the car, where the 150° lens magnifies every error. Cyan = white lines, magenta = yellow lines:

![referee, roboracingleague_1](img/v5_lines_referee_roboracingleague_1.png)
![referee, generated_track](img/v5_lines_referee_generated_track.png)
![referee, warren](img/v5_lines_referee_warren.png)
![referee, warehouse](img/v5_lines_referee_warehouse.png)
![referee, mini_monaco](img/v5_lines_referee_mini_monaco.png)

### 7.3 The white-line detector ([lines/detect.py](../code/lines/detect.py))

A painted line is a **thin bright ridge**. A pixel is a line if:
1. it is **brighter than the road on both sides** (in the darkest of R, G, B), at a distance equal to the line's width
   at that row, tested in 4 directions:
   - a sun patch or a shadow edge has only one darker side, so it fails;
   - a wall or the sky has no darker side, so it fails;
   - lines at any angle pass;
2. it is **bright enough**, both in absolute grey levels and relative to its surroundings, so lines in shade still pass;
3. it is **not colourful**: white and cream pass, yellow doesn't (yellow has its own detector, `yellow()`);
4. it is **on the floor**: rows above the horizon are ignored;
5. each piece is **line-shaped**: at least 2.5 line-widths long at its row, and twice as long as wide. This removes sun
   patches on grass and texture streaks on asphalt.

~11 ms per picture.

| Track | Settings | Why |
|---|---|---|
| roboracingleague_1 | threshold 45 | very bright lines, grainy floor that makes streaks |
| generated_track | threshold 20, + "not green" | lines in tree shade are faint; sunlit grass is green |
| warren | threshold 28, + "not red" | sunlit cones are reddish |
| warehouse | threshold 30, lines treated as 12 cm wide, + sharpening | cream lines on a beige floor, blurred wide (7.5) |
| mini_monaco | threshold 36 | |

Scored against the referee on 60 frames per track that the tuning never saw (all session kinds). The numbers are
conservative because the referee is a few cm off near the car; the sheets are the real check.

| Track | Detections on a real line | Real lines found |
|---|---|---|
| roboracingleague_1 | 79 % | 69 % |
| generated_track | 90 % | 88 % |
| warren | 90 % | 79 % |
| mini_monaco | 95 % | 72 % |
| warehouse | not measurable: the referee's lane geometry is off on this track (judged on the sheet) | |

Red = detections, cyan = the referee's lines, yellow = the horizon:

![roboracingleague_1](img/v5_lines_detect_roboracingleague_1.png)
![generated_track](img/v5_lines_detect_generated_track.png)
![warren](img/v5_lines_detect_warren.png)
![warehouse](img/v5_lines_detect_warehouse.png)
![mini_monaco](img/v5_lines_detect_mini_monaco.png)

Known weak spots:
- lines in deep shade are only partly found (generated_track under trees, one mini_monaco wall shadow);
- wide lines near the car are found in their bright core; their blurred edges are added back by growing the mask a
  little;
- very thin lines at the horizon are sometimes broken into pieces;
- roboracingleague_1's start line (a checkerboard) is white paint and is detected where its squares are line-shaped.

### 7.4 Guided by geometry: fainter lines accepted where the track says a line is

`white_guided()` in `detect.py` (sheets by [lines/guided_check.py](../code/lines/guided_check.py)). For the training target
only: it needs the car's recorded pose.

1. **The search band:** where the camera model says each white line should be, widened by ~3 px far away and up to 25 px
   near the car.
2. **Inside the band,** a stripe needs only 60 % of the normal contrast, and blue-grey (a line in shade) is allowed.
3. **It still has to be a line in the picture:** brighter than both sides, long, clearly elongated, the same shape test
   as outside. Every pixel comes from the picture; a hidden line (by a cone, out of view) stays empty.

| Track | Added by the band | What it adds |
|---|---|---|
| generated_track | +33 % | the lines in tree shade |
| mini_monaco | +10 % | the lines in wall shadow |
| warehouse | +5 % | faint far lines |
| roboracingleague_1 | +5 % | faint far lines |
| warren | +1 % | (already almost complete) |

Red = normal detector, **green = what the band adds**, cyan = the band:

![generated_track](img/v5_lines_guided_generated_track.png)
![mini_monaco](img/v5_lines_guided_mini_monaco.png)
![warehouse](img/v5_lines_guided_warehouse.png)
![roboracingleague_1](img/v5_lines_guided_roboracingleague_1.png)
![warren](img/v5_lines_guided_warren.png)

A first version with a looser shape test inside the band added floor texture (a misplaced band in a roboracingleague_1
hairpin) and sunlit specks on generated_track. Both were blob-shaped, so the shape test inside the band is now the same
as outside. Still left: a few specks along the line in dappled tree shade on generated_track.

### 7.5 Warehouse: a transform before detecting

Warehouse pictures are blurred: a line near the car looks 2–3 times wider than a 6 cm painted line should. The "brighter
than both sides" test samples the sides at the expected width, so on a blurred line both samples land on the line.
Four fixes compared on the same frames (`lines/pre_test.py` in the working project):

| Variant | Line pixels found (60 frames) | Seen on the sheet |
|---|---|---|
| before | 241 k | near lines only partly found |
| lines treated as 12 cm wide | 374 k | near lines covered across their width; very clean |
| **+ sharpening (unsharp mask)** | **401 k** | the same, plus the faint far lines almost complete |
| + contrast boost (CLAHE) | 486 k | more far lines, but speckle and a false blob |
| both | 515 k | the most pixels, the most false patches |

**Chosen: 12 cm + sharpening.**

![warehouse transforms](img/v5_lines_pre_warehouse.png)
![warehouse close-up](img/v5_lines_pre_zoom.png)

### 7.6 The final line target ([lines/detect.py](../code/lines/detect.py) `line_target()`)

1. **Cleaning far pieces:** a piece is kept only if at least 30 % of it lies in a line band. Applied only **far away**
   (where a line is under 10 px wide): the geometry is accurate there and that's where the stray patches were. Near the
   car the detector is strong and the geometry weakest; a first version that filtered everywhere wrongly removed
   warehouse's main line (34 % of its pixels).
2. **Smoothing:** small gaps closed, holes filled, jagged edges rounded, every amount scaled to the line width at that
   row.

Pixels removed by the cleaning: roboracingleague_1 0.1 %, generated_track 0.2 %, warehouse 0.5 %, mini_monaco and warren
0 %. Left: the guided detection in red, with the pieces the cleaning removes in yellow; right: the final target.

![warehouse](img/v5_lines_target_warehouse.png)
![generated_track](img/v5_lines_target_generated_track.png)
![mini_monaco](img/v5_lines_target_mini_monaco.png)
![roboracingleague_1](img/v5_lines_target_roboracingleague_1.png)
![warren](img/v5_lines_target_warren.png)

Not chosen: filling in the geometry lines everywhere (wrong near the car, and it draws hidden lines), and a "not sure"
label.

**The yellow line** has its own detector (`yellow()`, with `yellow_fill.py`): yellow paint inside the geometry's yellow
band.

![the yellow detector](img/v5_lines_yellow_generated_track.png)
![yellow, warren](img/v5_lines_yellow_warren.png)
![yellow, warehouse](img/v5_lines_yellow_warehouse.png)
![yellow, mini_monaco](img/v5_lines_yellow_mini_monaco.png)

How it works: a stripe that stands out in a "yellow-ness" channel (min(R, G) − B), with per-track settings (warren: two
widths, orange cone pixels rejected; warehouse: thin far dashes and wide blurred near ones), a looser shape test because
dashes are short, and never a pixel of the white-line target. Below each frame, the channel itself:

![the yellow-ness channel](img/v5_lines_yellow_channel.png)

### 7.7 The 5-class mask ([lines/mask5_demo.py](../code/lines/mask5_demo.py), run by [recording/v5_masks.py](../code/recording/v5_masks.py))

**From geometry alone?** Projecting the track's lines through the camera model gets the **layout** right (where the road
is, which side each line is on), but not the exact pixels:

| Track | Detected white paint explained by the geometry | Geometry line pixels confirmed in the picture |
|---|---|---|
| roboracingleague_1 | 59 % | 55 % |
| generated_track | 80 % | 61 % |
| warren | 63 % | 66 % |
| warehouse | 55 % | 60 % |
| mini_monaco | 70 % | 68 % |

The fixed-width strips are too wide near the car and a few pixels off in places, and the colour detector misses faint far
lines. Left: picture; middle: the geometry mask (grey road, red left, blue right, yellow); right: overlay.

![5-class mask from geometry alone](img/v5_v5_mask5_demo.png)

**So the mask mixes both:**

| Class | From |
|---|---|
| left line, right line | the line target (7.6), each pixel given the side of the nearest geometry line |
| yellow line | the yellow detector inside the geometry's yellow band |
| road | between the detected left and right lines, row by row; an edge not seen is continued from the nearest rows where it is (straight fit, down to the car); geometry only far up; edges smoothed over 7 rows |
| outside | everything else |

Columns: picture, the line target, the v5 mask, overlay:

![5-class mask from the pictures](img/v5_v5_mask5_picture.png)

When an edge line is out of view, the road runs to the picture's edge (it does continue). The yellow line is sometimes
only partly marked, and there are a few specks off-road far up on warren.

```bash
py -3.13 recording/v5_masks.py --workers 8      # every session without masks5.npz
```

Each session gets `masks5.npz` (one class per pixel, 294 × 384). Before training, `v5/data.py make_masks()` turns them
into two memory-mapped files:
- the **line bits** (left + right lines), which augmentation keeps real;
- the **target per image token**: 800 tokens × 5 class shares.

They are made once on the PC (60–210 ms per frame, far too slow for training) and uploaded to Kaggle, so no CPU work
happens in the GPU sessions.

### 7.8 Why a mask at all: v4's network looked at one spot

v4 had a 1-class line mask (weight 0.1). Its tokens **did** learn where the white lines are:

| Track | Found (of the real line tokens) | Right (of the marked tokens) |
|---|---|---|
| all 5 | 90.1 % | 91.3 % |

![mask head on validation](img/v5_v4_mask_quality.png)

But the summary token that steering is read from looked at **one fixed spot**: the far end of the road, always in row 8
of 25. That spot sees both lines meeting, a cheap summary of the road ahead. And 82 % of what moved the steering came
from the 7 past frames (15_lab_findings.md, 10_model.md).

![where v4 looked, and why](img/v5_v4_attention_why.png)

v5's answer has two parts:
- the **split** (steering from the current picture only);
- a **richer mask**: the road surface, which line is which (left / right), and the yellow line as its own class.

**The yellow line is kept** in every picture. v4 removed it from half the samples, so the network couldn't use it as a
"road centre" marker. v5 teaches it as its own mask class, and a picture without it would contradict its target.
Removing it also cost over an hour per Kaggle session, and crashed the first v5.1 / v5.3 runs at 51 minutes.

### 7.9 Cones (checked, parked)

[lines/cones.py](../code/lines/cones.py) located red cones on the ground through the camera model:
- **No track has cones in the middle of the road.** warren, warehouse, mini_monaco and generated_track have cones on or
  just past the white edge lines (mini_monaco's big cones also lean over the road).
- Every collision in the data happened with at least one wheel already out.

![cone map](img/v5_lines_cones_map.png)

The sightings counted as "inside", checked by eye: none is a cone on the road (the red start-line block, a huge cone's
body seen from beside it, far cones in a curve).

![cones checked](img/v5_lines_cones_inside.png)
