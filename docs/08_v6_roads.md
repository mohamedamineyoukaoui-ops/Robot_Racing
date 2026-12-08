# v6 generated roads

## v6: road generation decisions
**v6 = the v5 variants, trained on randomly generated closed roads only.** The 5 tracks v5 trained on become the
**evaluation** tracks. This file covers only **how the roads are generated**, and lists the options found for each
point. 

Explored on 2026-11-25:
- the simulator's game code (decompiled with ILSpy);
- its scene files (read with UnityPy);
- the 5 tracks' centre lines (`simdata/`);
- our road maker and simulator patch (`donkey-v5/tools/sim_loop_patch/`);
- the published methods for procedural race tracks.

---

### 0. What the simulator gives, measured

### The 5 evaluation tracks

![the 5 test tracks to scale](img/v6_test_tracks.png)

| | roboracingleague_1 | generated_track | warren | warehouse | mini_monaco |
|---|---|---|---|---|---|
| Length | 48.5 m | 28.4 m | 51.0 m | 46.5 m | 68.7 m |
| Footprint | 9 × 7 m | 5 × 11 m | 19 × 8 m | 8 × 19 m | 19 × 16 m |
| Road width (between the lines) | 1.0 m | 1.0 m | 1.0 m | **1.6 m** | 1.0 m |
| Mean bend sharpness (mean \|curvature\|) | **0.56** | 0.32 | 0.18 | 0.21 | 0.27 |
| Sharpest bend (1/m) | **1.43** | 0.87 | 0.72 | 0.84 | 1.29 |
| Share of the lap turning left / right | 27 / 43 % | 14 / 42 % | 7 / 45 % | 17 / 42 % | 18 / 46 % |
| Bends (stretches with \|curvature\| > 0.3) | 9 | 5 | 3 | 3 | 10 |
| Biggest single bend | 234° | 136° | 98° | 206° | 173° |
| Hairpins (one bend ≥ 150°) | 3 | 0 | 0 | 1 | 1 |
| Longest straight (\|curvature\| < 0.1) | 6.1 m | 2.4 m | **13.6 m** | 5.8 m | 8.5 m |
| Closest approach of two road parts (centre to centre) | **1.13 m** | 2.31 m | 2.67 m | 1.77 m | 1.87 m |
| Direction | clockwise | clockwise | clockwise | clockwise | clockwise |
| Could a "distorted circle" draw it? | no | no | no | no | no |

The last row checks whether a ray from the track's centre crosses the road only once at every angle, which is what
our current road maker can produce. **None of the 5 passes.** All of them fold or bend back: roboracingleague_1's
four S-hairpins, warehouse's long U, mini_monaco's inner loop.

#### How the simulator builds a road (game code)

- **The path:**
  - A list of points. The road's direction at each point = the direction from the previous point to the next one.
  - The list wraps around, so a path can be closed.
  - An optional Chaikin smoothing step exists (`smoothPathIter`, 0 in generated_road, 1 in warren).
- **The road** (`RoadBuilder`):
  - One flat strip, drawn as a mesh from point to point.
  - Half-width `roadWidth` = 5 units = 0.625 m, shifted sideways by `roadOffsetW` (2.2 units = 0.275 m in
    generated_road).
  - **The painted lines are part of the texture.** The white edges sit at ±0.5 m, which is why every built road has
    half-width 0.5 m.
- **The texture repeats every 5 points.** With points every 0.25 m, that is every 1.25 m. Uneven point spacing would
  stretch the dashes and the asphalt.
- **2 textures exist:** material 0 is `generated_road`'s look; material 1 is the look of warren and generated_track.

  ![the two road textures](img/v6_road_textures.png)

- **The strip folds over itself in very tight bends.** On the inside of a bend whose radius is smaller than 0.625 m
  (curvature above 1.6 1/m), the inner edge crosses itself. roboracingleague_1's sharpest bend (1.43) is close to
  that limit.

#### The scenes

| Scene | Path | Road | Random trees / cones / light colour |
|---|---|---|---|
| **generated_road** | random walk (`MakeRandomPath`): 1000 steps of 0.25 m, heading ±1° per step, **open**; in our patched simulator, read from `sim/generated_road_loop.txt` if that file exists | built, material 0 | **none** |
| generated_track | a turn-by-turn script (`racePi2`: straights and arcs) | built, material 0 | 100 trees, 1 cone, light |
| warren | a drawn path, smoothed once | built, **material 1** | 20 trees, 1 cone, light |
| warehouse, roboracingleague_1, mini_monaco | drawn paths | **not built**: the road is part of the scene's art | trees, cone, light |
| sparkfun_avc, waveshare, mountain_track (not test tracks) | point files | not built: the scene's own art | trees, cone, light |

#### Simulator messages

- **`regen_road`** (seed, style, curviness) only acts in a scene with a `TrainingManager`. No scene has one, which is
  why it did nothing on 23 Nov. Its "style" would have chosen the texture, width and offset from the lists
  `roadWidths` = [5, 12, 10, 10, 12] and `roadOffsets` = [2, 6, 6, 6, 4.5].
- **Our patch** (23 Nov) makes `generated_road` read a closed points file. The file is read at every scene load (the
  path is built on load), so **a new road = rewrite the file and reload the scene**, with no restart. I read this in
  the code but have not checked it live yet.

---

### 1. Where the roads come from

| Option | What it gives | Limits |
|---|---|---|
| **A. The simulator's own random walk** (original `generated_road`) | infinite variety, no work | **open** roads (start ≠ end); no control over length or bends; its crossing check is crude (it turns away when a point 12.5 m ahead comes within 11 m of the road) |
| **B. Our current maker** (`make_loop_road.py`: a distorted circle) | closed, never crosses itself, controlled length and sharpest bend | **can't draw any of the 5 test-track shapes** (no hairpins, no folds, no S that turns back); "turny" caps bends at 1.0 1/m |
| **C. A new generator of our own** (section 2) | closed, any shape family, the statistics we choose | to be written and checked |
| **D. Changed copies of the test tracks** (stretched, bent, mirrored, cut and re-joined) | very close to the tests | they **are** the tests, slightly changed: the evaluation would no longer be on unseen shapes |

**Decision:**

---

### 2. Our own generator: methods found

All of these write the same points file, so the simulator side doesn't change.

| Method | How it works | Good at | Weak at |
|---|---|---|---|
| **2a. Distorted circle** (current) | radius = 1 + a sum of random waves, as a function of the angle | never crosses itself, simple | only shapes seen whole from the centre (§0) |
| **2b. Convex hull + midpoint displacement + spline** (the classic game method) | random points → their convex hull → push each edge's midpoint in or out by a random amount → push points apart and limit the angles → closed spline | varied, "circuit-like" shapes; well documented | the displacement can create crossings and sharp kinks: needs the checks of §5 and rejection |
| **2c. Voronoi cells** | pick random neighbouring cells of a random Voronoi diagram; their outer border is the track | blobby shapes with U-turns, naturally closed and without crossings | harder to control length and bends |
| **2d. Pieces** (straights and arcs, like the simulator's own `TrackScript` used by generated_track) | a random sequence of "straight L", "arc of radius R through angle A"; the last pieces are solved so the loop closes | exact control of straights, bend radii and hairpins; easy to read | closing needs a small solver; corners where pieces meet can jump in curvature (smooth with clothoids or a spline) |
| **2e. Curvature profile** | draw the curvature along the road, k(s), as a random function (bends and straights of chosen sizes); its integral must be −360° (clockwise loop) and the end must meet the start: two closure conditions fixed by a small least-squares correction | **direct control of what matters for driving**: the curvature mix, the sharpest bend, the length (exactly), hairpins, S-bends | can cross itself: needs the §5 check and rejection |
| **2f. Random control points + periodic spline + rejection** | random points in a box, ordered around their centre or by a random walk, a closed spline through them, rejected if it fails the checks | simple, varied | little control over the statistics; many rejected |
| **2g. Any of the above + selection** | generate many, keep those whose measurements (§3) match the targets | makes any method "representative" | wasted draws; needs the targets set first |

**Decision:**

---

### 3. "Representative": what to match

**Measurements available** (all computed above for the 5 tracks): length, footprint, mean and sharpest bend, the share
turning left and right, number of bends, biggest single bend, hairpins, longest straight, closest approach of two road
parts, direction.

**How close to the tests:**
- (a) one pool of roads matching the **range** of the 5 tracks together;
- (b) **5 families**, each centred on one test track's measurements (e.g. "roboracingleague_1-like": many tight bends,
  3 hairpins, 7 × 9 m);
- (c) a range **wider** than the tests (sharper, longer, more hairpins), so the tests fall inside it;
- (d) a mix of these.

**How to check it:** the same measurement table for every generated road, compared with the 5 tracks, for example as
histograms of curvature or a nearest-test-track distance per road.

**Decision:**

---

### 4. Length and size

- **Test lengths:** 28.4 to 68.7 m (mean 48.6 m). Footprints: up to 19 × 19 m.
- **Options:**
  - (a) uniform between ~28 and ~69 m;
  - (b) around the 5 actual lengths (e.g. ±15 % of each);
  - (c) per family (§3b), each with its track's length;
  - (d) a wider range (e.g. 20–90 m).
- **How each method hits a length:**
  - 2d and 2e: exactly, by construction.
  - 2b, 2c, 2f: by scaling the shape. **Scaling changes the bends** (half the size = twice as sharp), so length and
    curvature have to be checked together.
- **Space:** generated_road's flat ground already held the 250 m random road and our 250 m loop. Roads under 70 m
  long fit easily around the start point (50, 50).

**Decision:**

---

### 5. Avoiding roads that touch or cross

**Two different things to check:**
1. **The centre line must never cross itself.** Test each pair of segments that aren't neighbours.
2. **Two road parts must not come too close** even when they don't cross. Measure the distance between points more
   than a few metres apart along the road (`make_loop_road.py` already does this).

**Numbers to choose from:**
- The built strip reaches 0.9 m on one side of the path and 0.35 m on the other (half-width 0.625 + offset 0.275).
- Two parts closer than about 1.25 m centre to centre would **overlap visually**.
- Below about 1.0 m, the lines of the two parts would touch.
- The tests come as close as **1.13 m** (roboracingleague_1), 1.77, 1.87, 2.31 and 2.67 m.
- `make_loop_road.py` used 2.5 m ("turny") and 3.0 m ("gentle"); that would **exclude** shapes like
  roboracingleague_1, warehouse and mini_monaco.

**Options for the minimum distance:**
- (a) ~1.2–1.3 m: allows what the tests show; the closest parts nearly touch visually.
- (b) ~1.8 m: allows most test-like shapes.
- (c) ≥ 2.5 m: clearly separate roads, but excludes three test-like shapes.
- (d) a random minimum per road within a range.

**Also:**
- A nearby road part is **visible to the camera**: on roboracingleague_1 the model sees other parts of the track next
  to it. Roads that are always far apart would never show this.
- **The strip folding** (§0): a bend tighter than radius 0.625 m folds the inner edge. That is a hard limit at
  curvature 1.6 1/m, separate from the expert's own limit (1.0 1/m for its line, which can be less sharp than the
  centre line on a 1 m road).

**Decision:**

---

### 6. Closing the road and the start

- **The file:**
  - The points file must repeat its first point at the end: the builder doesn't join the last point to the first by
    itself (`make_loop_road.py` does this already).
  - The direction must also be continuous where the loop joins. Methods 2d and 2e enforce it; with splines it comes
    from a periodic spline.
- **The start:**
  - The scene starts the car at its fixed start point (50, 50), heading +z, and turns the point list so it begins
    there.
  - **Where the start sits on the road is a choice:**
    - (a) on a straight, as in the tests (the red arrows: all on or near a straight);
    - (b) anywhere;
    - (c) anywhere, with a minimum straight before the first bend.

**Decision:**

---

### 7. Direction (clockwise or not)

- **All 5 tests run clockwise:** more right turns (42–46 % of the lap) than left (7–27 %).
- **Options:**
  - (a) all generated roads clockwise, like the tests;
  - (b) a 50/50 mix;
  - (c) clockwise roads plus the image mirroring v5 already applies (which turns them into anticlockwise ones);
  - (d) a mix at another ratio.

**Decision:**

---

### 8. Bends: how sharp, which kinds

- **The tests:** sharpest 0.72–1.43 1/m; hairpins up to 234°; S-bends (left right after right) on all but warren.
- **Limits:**
  - the strip folds at 1.6 1/m (§5);
  - the expert plans its line up to 1.0 1/m (0.92 on mini_monaco), but its line can cut a 1.43 centre-line bend wider
    than that.
- **Options for the sharpest centre-line bend allowed:**
  - (a) ≤ 1.0;
  - (b) ≤ 1.45 (the test maximum);
  - (c) up to ~1.5, just under the folding limit.
- **Bend kinds to include:** gentle sweepers, 90° corners, hairpins (≥ 150°), S-bends and chicanes, bends that keep
  tightening, long straights (warren's 13.6 m). With method 2d or 2e each kind can get its own share.

**Decision:**

---

### 9. The road's look: what the simulator can vary

**Possible through messages today: nothing.** It would take an **extension of our patch**, for example by reading
settings from the first line of the points file. Each of these is a small change to the same game file:

| Can vary | How | Notes |
|---|---|---|
| **Texture**: material 0 (asphalt, solid yellow centre) or 1 (no asphalt, dashed yellow centre, warren's look) | `iRoadMaterial` | material 1 is **warren's look**, a test track's: training on it means one test track's look isn't new |
| **Width** | `roadWidth` | the lines are in the texture, so they **move outward and get thicker with the road**. roadWidth 8 → lines at ±0.8 m, warehouse's width (1.6 m), but with 1.6× thicker lines |
| Sideways shift of the road vs. the path | `roadOffsetW` | where the road sits relative to the points (geometry only) |
| Smoothing | `smoothPathIter` | the builder's Chaikin smoothing |

**Not possible in generated_road without adding objects:**
- the random trees, cone and light colour that the other scenes have (generated_road has none of these components);
- the ground and the sky.

**Another possibility: build our roads in another scene,** by patching that scene's path to read our file and
switching on its road builder:
- in **generated_track or warren**: their scenery (trees, light colour) comes for free, but those are test tracks;
- in **sparkfun_avc, waveshare or mountain_track**: their own drawn track stays visible on the ground under or next to
  ours, so there would be two sets of lines.

**Decision:**

---

### 10. How many roads, and how they're served

- **One road per scene load:** rewrite `generated_road_loop.txt`, then `load_scene`. The car spawns at the start of the
  new road.
- **Options:**
  - (a) a few hundred roads, a few laps each;
  - (b) fewer roads (tens), many laps each, like v5's 5 tracks;
  - (c) a new road for every recording session;
  - (d) a fixed set of roads made and checked once, then reused.
- **Every road needs its own expert lines** (CasADi + IPOPT on the CPU, cached per road). This cost grows with the
  number of roads, from minutes to hours per line (mini_monaco took hours).

**Decision:**

---

### 11. Checks before a road is used (possible list)

- the centre line doesn't cross itself; the minimum distance between road parts (§5);
- the sharpest bend under the chosen cap and under the folding limit (§8);
- the length within the range (§4);
- the loop closes, with no jump in position or direction at the join (§6);
- the points evenly spaced (0.25 m), so the texture isn't stretched (§0);
- the measurements in the target range (§3);
- the expert solves it and drives a clean live lap;
- **a look from above in the simulator** (camera at height ~350, pointing down), as done for the 23 Nov loop.

**Decision:**

---

### Sources

- Simulator code: `tools/ilspy/src/PathManager.cs`, `RoadBuilder.cs`, `TrainingManager.cs`,
  `tk/TcpCarHandler.cs` (`RegenRoad`), `RandAssetsChallenge.cs`, `ConeChallenge.cs`, `LightChallenge.cs`.
  Scene settings from `donkey_sim_Data/level*` (UnityPy).
- Our patch and road maker: `donkey-v5/tools/sim_loop_patch/` (README, `loop_patch.py`, `make_loop_road.py`).
- Procedural race tracks:
  - [Generating procedural racetracks (Game Developer)](https://gamedeveloper.com/programming/generating-procedural-racetracks): convex hull + midpoint displacement + spline;
  - [lukelmg/procedural-tracks](https://gh.r-mj.com/lukelmg/procedural-tracks): the same pipeline in Python, with its limits;
  - [Procedural Racetrack Generator (itch.io)](https://liamwilliamson.itch.io/procedural-racetrack-generator): Voronoi cells;
  - [Procedural road generation thesis (DiVA)](https://www.diva-portal.org/smash/get/diva2:1675311/FULLTEXT02): spline self-intersection detection;
  - [RoboRacer Arena: specification-driven track construction](https://arxiv.org/pdf/2608.23040): tracks built to a specification;
  - [Spline-based minimum-curvature trajectory optimisation](https://arxiv.org/pdf/2309.09186): closed periodic splines for race lines.
