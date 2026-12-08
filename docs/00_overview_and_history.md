# Overview and history (v1 to v6)

## v5: overview
```mermaid
flowchart LR
  subgraph S[Simulator]
    SIM[Donkey sim v25.10.06<br/>Unity, TCP 9091, 20 pictures/s]
  end
  subgraph M[Measure once]
    TR[tracks: centre line,<br/>painted edges, widths<br/>expert/fetch_nodes, measure_edges]
    CAR[car model: steering, delays,<br/>throttle, drag, brake, slide<br/>sysid/]
  end
  subgraph E[Expert]
    LINE[minimum-time lap line<br/>CasADi / IPOPT<br/>expert/driver.py]
    FAM[smooth racers<br/>1..7 % slower<br/>expert/expert_family.py]
    FOL[follower: the line's command<br/>+ correction back to it<br/>expert/drive_sequence.py]
  end
  subgraph D[Data]
    REC[recording: clean, noisy, edge,<br/>starts, too-fast<br/>recording/record_v5.py]
    LAB[labels of every expert<br/>+ geometry targets<br/>recording/v5_labels.py]
    MSK[5-class picture masks<br/>lines/ + recording/v5_masks.py]
    BLD[tables: cleaning, 8-frame<br/>history, split, sampling<br/>v5/build.py]
  end
  subgraph T[Learn]
    NET[network + augmentation<br/>v5/model.py, augment.py]
    TRN[training: Kaggle 2xT4 / PC<br/>v5/trainer.py]
  end
  TEST[live test, 0..6 %<br/>v5/drive.py, pct_sweep.py]
  DAG[DAgger: model drives,<br/>expert corrects<br/>recording/record_dagger_v5.py]
  SIM --> TR --> LINE
  SIM --> CAR --> LINE
  LINE --> FAM --> FOL
  LINE --> FOL --> REC --> LAB --> BLD
  REC --> MSK --> BLD --> NET --> TRN --> TEST
  TEST --> DAG --> LAB
```

### The idea in five sentences

1. The simulator gives a camera picture and the car's position 20 times per second. From the position alone, an
   **expert** computes the best possible command: it knows the track, the car's measured behaviour and the fastest line
   around the lap.
2. The expert drives, and every picture is saved with the expert's command as its **label**. To teach recoveries, the
   car is often disturbed on purpose, but the label stays what the expert would do from that exact state, never the
   disturbance (the DART idea).
3. Slower experts (the "smooth racers") drive the same track 1–7 % slower. Their **measured** % is a second input, so
   one network learns a speed dial.
4. The network sees only the camera (8 frames over the last 0.5 s) and the %. It learns to output the expert's
   steering and pedal, plus side targets (speed, position, the road ahead, a picture mask) that make it look at the
   right things.
5. It is tested live at every % on every track. Then **DAgger**: the network drives, the expert takes over when it
   drifts, those states are labelled and added, and the network is fine-tuned (v5.6).

### The v5 models

| Model | Steering sees | Copycat cures | Safety loss | Result (finished / clean, of 35 runs) |
|---|---|---|---|---|
| v5 | all 8 frames | yes | B (side-aware) | 15 / 12 |
| **v5.1** | the current frame only | no | none | 30 / 28 |
| v5.2 | all 8 frames | yes | A (simulated) | 32 / 26 |
| v5.3 | the current frame only | no | A (simulated) | 27 / 24 |
| **v5.6** = v5.1 + DAgger | the current frame only | no | none | **33 / 33** |

The terms are explained in 10_model.md (split), 11_training.md (cures, safety) and
13_dagger.md. Results: 12_testing.md.

### Where each piece came from

v5 is the fifth model generation. Most of its parts were introduced earlier and kept because they worked; the full
story is in 14_history.md.

| Piece | Introduced | Why it is there |
|---|---|---|
| Minimum-time line + MPC expert | Oct 2026 (expert phase) | consistent, optimal labels for any state |
| Follower on the solved line (`drive_sequence.py`) | Oct 2026 | looked up by where the car is on the lap, with a small correction back to the line: every recorded label comes from it |
| Clean label on disturbed driving (DART) | v1 | the network must see recoveries, not copy noise |
| 384 px camera, 8 frames, attention neck | v3 | v1 (3 frames, 255 px) could not judge its own speed |
| Edge, too-fast, multi-lap and DAgger sessions | v3 | each closes a failure the previous model showed |
| Balanced sampling (lap position × speed over plan) | v3 | rare recoveries were drowned by thousands of on-plan frames |
| 5 tracks, per-track geometry, line detector, camera model | v4 | one track was not enough to generalise |
| GPU augmentation (floor, background, boxes, cars, colour, mirror) | v4 | without it, the network recognised landmarks instead of the road |
| Steering from the current frame only (the "split") | v4.6 | with history, steering copied its own past ("copycat") |
| Car model re-measured on all tracks | v5 | the old model was fitted on one slow track; the expert missed its own plan by 6–7 % |
| Expert family + % input | v5 | replaces 3 fixed paces with a continuous speed dial |
| 5-class mask, corner target, safety losses | v5 | look at the road layout, plan for the next corner, avoid leaving the road |

## v5: history
v5 is the result of five model generations. Each one failed somewhere, the failure was measured, and the fix became
part of the next. The original write-ups stay in the working project ; everything v5 uses is here.

| Version | What was new | Best driving result |
|---|---|---|
| expert phase | minimum-time line + MPC, simulator link, car model | the expert laps roboracingleague_1 in 13.75 s |
| v1 | first camera model: 3 frames at 255 px, 16 k frames, 1 track | a clean first lap in 4 of 5 runs, then off on lap 2 |
| v2 | only the loss: MSE instead of Huber | the same failures: the loss was not the problem |
| v3 run 1 | data ×5, 8 frames at 384 px, visible targets, balanced sampling | 0 laps: off at 26–29 m |
| **v3 run 2** | + DAgger, incident cleaning, braking ×5 | **3 laps in 4 of 5 runs**, 14.05–14.6 s, brief 3-wheel excursions |
| v3 run 3 | braking back to ×3 (one change) | 3 laps in both demo runs |
| v3.5 | v3 fine-tuned on 5 tracks | 0 tracks completed |
| v4 (P2, P3, P4) | 5 tracks, pace input, line detector, full augmentation, Kaggle | off the road within seconds |
| v4.6 | the split: steering from the current frame | 37 of 45 laps at pace 0.8; 9 at pace 1.0 |
| **v5.1** | re-measured car, expert family + % input, re-recorded data, 5-class mask | 5 / 5 tracks at 2–6 %, clean at 3 %, +2.6 % to the expert |
| **v5.6** | v5.1 + one DAgger round | 33 / 35 runs, all clean |

### The expert phase (October 2026)

- **First driver:** a sampling planner (MPPI) around the minimum-curvature line. It crawled at 1–2 m/s: a few
  catastrophic samples flattened its weights, and random steering at speed spins out.
- **Rebuilt** as a true **minimum-time** optimisation of the whole lap, plus a gradient-based MPC that rejoins it from
  any state, with MPPI only as a fallback.
- **Lessons:**
  - a driver "faster than optimal" was cheating the model (the test plant had no grip limit);
  - Euler integration made the optimum 2.5 % optimistic, so it was switched to trapezoidal;
  - the fallback once drove a whole lap backwards "at the right speed": speed is now measured along the track, with
    brake-then-lock candidates for U-turns;
  - **the optimum is only as good as the car model**, which led to system identification.
- Then the simulator link, track measurements, and the **follower** that labels every frame since
  (04_expert.md).

### v1: the first camera model

- **What:** the full design of 10_model.md at 255 px with 3 frames (t, t−1, t−3); 16,136 frames, 45
  sessions (clean laps, noise laps with clean labels, bad starts); one track; 200 epochs. 640,845 weights.
- **Result:** offline it copied the expert almost perfectly. On the track: a clean **first lap** (14.15–14.4 s; the expert
  14.05 s) in 4 of 5 runs, then always off on the **second lap**, at the first hairpin or the 26–29 m corner.
- **Diagnosis: a perception failure from a coverage gap.** When the car was too fast, the network **believed it was
  slower than planned**: more than 0.2 m/s too fast, it was really +0.69 m/s over the plan and believed −0.37 m/s under.
  Its "too fast" signal never went positive, so it never braked for being too fast. In the training data the car was
  **never faster than the plan**: clean laps were on plan, the noise was quiet before braking zones, and the disturbed
  sessions were driven by a slower, safer driver.

  ![what v1 believed during its own drive](img/v5_v1_own_drive_beliefs.png)

- **Other causes:**
  - few braking labels (7 %);
  - no flying laps (1-lap sessions, so the first hairpin was never seen at full speed);
  - a line with no safety margin at the 26–29 m corner;
  - side targets that were "**s in disguise**": the expert's choices at a place (planned speed, braking distance),
    invisible in the picture, which taught the network to localise itself rather than read the road.
- **Verdict:** the bottleneck was the data, not the model.

![v1 curves](img/v5_v1_curves.png)
![where v1 looked (epoch 54)](img/v5_v1_attention.png)

### v2: tests on v1's code

- **MSE instead of Huber:** the same failures, so the loss was not the problem. Huber stayed.
- **The coverage map** (every training frame placed by where it is on the lap and how fast compared with the plan; the
  model's own drives on top) showed the gap behind v1's failures:
  - only **0.35 %** of v1's training frames were more than 0.2 m/s too fast;
  - **21.8 %** of the model's own driving frames were;
  - its last second before leaving the track was always **above the plan, where there was no data at all** (the first
    hairpin, up to +1.4 m/s, and the 26–30 m corner).

  ![coverage map: training data vs the model's drives](img/v5_v2_coverage.png)

  After v2's new recordings (multi-lap, too fast), the too-fast region is covered:

  ![coverage, v1 + v2 data](img/v5_v2_coverage_v1v2.png)

- **Where the model fails to copy the expert** (the "imitation map"), which guided the focus-zone sessions:

  ![imitation map](img/v5_v2_imitation_map.png)

- **Can a fixed formula measure speed from the frames?** Measured on 1,350 frame pairs, on the floor:

  | Formula | Correlation with the real speed |
  |---|---|
  | phase correlation (global shift of the floor texture) | ≈ 0 |
  | optical flow (Farnebäck, median over the floor) | ≈ 0 |
  | frame-difference energy | 0.27–0.28 at 50–100 ms gaps, 0.04 at 500 ms |

  The simulator renders the floor blurred and streaky, so there is little to track. → no hand-made motion input; a
  longer window of frames (v3's 8) so the network measures motion itself.

  ![speed from fixed formulas](img/v5_v2_formula_speed.png)

- **The main failure was coverage, not input:** more frames can't add a single "too fast, brake" label. That had to come
  from the data: multi-lap sessions, a "too fast" driver, then DAgger.

### v3: one track, done right

- **Data ×5** (81,786 frames), **384 px, 8 frames over 0.5 s**, attention on 800 tokens, visible side targets (centre-line
  offset, track heading and curvature), balanced sampling. Session kinds added, each closing a v1 gap:
  - multi-lap clean (flying laps);
  - **too fast** (the safer expert brakes from 0.3–1.4 m/s over the plan);
  - focus zones (mistakes only where the model failed);
  - **edge** (pushes in braking zones, teleports at speed);
  - **DAgger** (the run-1 model drives, the expert labels and takes over early).
- **Training:** 40 epochs, warm-up + cosine, EMA, streamed data, exact resume, driving tests every 5 epochs.
- **Results:**
  - run 1: 0 laps (off at 26–29 m);
  - **run 2** (+ DAgger, whole-incident cleaning, braking ×5): **epoch 15 drove 3 laps in 4 of 5 runs** at 14.05–14.6 s,
    leaving the track briefly (0.3–0.7 s, 3 wheels) 3–5 times per run;
  - later epochs got **worse** at driving while their validation kept improving (0.0025 → 0.0015): from epoch 20 they
    all failed at the 26–29 m exit, braking harder than the expert and leaving the corner 0.25 m/s too slow;
  - run 3 changed only the braking weights back to ×3 and failed at the same corner after epoch 20, so that guess was
    wrong.
- **What v3 established:**
  - its speed estimate came within 0.05–0.1 m/s, so braking points were right;
  - **DAgger was the biggest gain**;
  - **validation doesn't rank driving models** (driving peaked at epochs 10–15).

  ![v3 run 3: validation vs driving](img/v5_v3_run3_curves.png)
  ![where v3 looked](img/v5_v3_attention.png)

**The critical review after v3** (`docs/research/research_report.md` in the working project):

| Question | Answer |
|---|---|
| Right thing? | mostly: the data work produced the only big jump (0 laps → 3 laps) |
| What held it back? | (1) models picked with numbers that don't predict driving; (2) **copying a line with no safety margin** |
| Overcomplicated? | the model and targets yes, the data no: none of the failures came from the model being too small |
| Process lesson | change one thing per run, and look at the data before training |

On the expert's own clean laps, the third wheel crosses at ~0.58 m. The expert reached 0.50 m at the S-bend (2 wheels
out 39 % of the time there) and **0.64 m** at 34–36.5 m. **The two places where the best models still failed were
exactly the two places where the expert had no margin.**

What changed because of it:
- every tested model is kept;
- the score became laps, excursions and lap time over 5 runs;
- the racing line keeps a margin (0.12 m; 0.20 on mini_monaco);
- slower, safer experts became part of the data (paces, then the family);
- one change per run where possible.

Process lessons, each now a rule (05_recording.md, 01_simulator.md):

| Mistake | Cost | Rule |
|---|---|---|
| two recorders on one simulator | a full recording deleted | lock file per port |
| 3 simulators + 3 models in parallel | lagged sessions deleted | at most 2; check latency per session |
| analysis scripts during recording | a 4.5 s freeze in all simulators | nothing heavy while recording |
| trained before inspecting new data | a training start thrown away | inspect every new kind first |
| GPU memory fragmentation | a 40 min stall | free the cache per chunk |

### v3.5: v3 fine-tuned on 5 tracks

Validation steering error fell from 0.26 to 0.054 over 50 epochs, but **0 tracks completed** at any checkpoint, and it
lost roboracingleague_1. Fine-tuning one track's model did not transfer.

### v4: five tracks

- **New:**
  - the multi-track dataset (5 tracks, 93,119 frames, every session with 0 dropped frames thanks to the lossless
    recorder);
  - per-track geometry, the line detector and camera model, the full GPU augmentation;
  - pace as an input (3 paces 1.0 / 0.9 / 0.8, compared as branched heads, FiLM and a pace token);
  - wheel margins and position %, curvature at 4 m;
  - Kaggle training on 2× T4.
- **Result:** P3 and P4 trained 40 epochs cleanly, yet **both left the road within seconds**. The diagnosis is in
  15_lab_findings.md:
  - too little training per track and no DAgger;
  - **the copycat shortcut** (82 % of the steering from the past frames);
  - landmarks / far-road attention;
  - a test loop too slow for full pace.

### v4.6: the split

- **New:** steering, position and mask from the **current frame only**; pedal and speed also get a motion encoder over
  all 8 frames. Changing the past frames changes the steering by exactly 0. 951,000 weights.
- **Result**, with the fast driving loop (CUDA graph, 15–18 ms):
  - **37 of 45 laps at pace 0.8** (10–22 % off the expert);
  - at pace 1.0, 9 of 45: **at full pace it didn't brake** (hard braking is rare in the labels; it was 0.45–0.75 m/s too
    fast in the second before leaving the road);
  - warehouse never solved.
- **A DAgger loop** on the closed generated_road showed how to judge takeovers and that fine-tuning can add wobble
  (13_dagger.md).

### v5: rebuild on measured physics, a speed dial, and four variants

- **The car model re-measured** on all 5 tracks: the expert had been missing its own plan by 6–7 %
  (03_car_model.md). Everything downstream re-done: lines, family, recordings.
- **An expert family** (smooth racers measured live, ≤ 7.1 %) with a continuous **% input** in place of 3 paces; every
  expert labels every frame (04_expert.md, 06_labels_targets.md).
- **Data re-recorded from zero** (224,923 frames) with too-fast recoveries and safer, denser noise
  (05_recording.md).
- **New targets:** a geometry-only corner target, the **5-class mask** (07_line_masks.md).
- **Lighter augmentation**, half the samples clean, the yellow line kept (09_augmentation.md).
- **Four models** trained in parallel on Kaggle to test the split against the copycat cures, and safety A against B
  (11_training.md).
- **Result:** the split decides. v5.1 finished all 5 tracks at 2–6 %, within 2.6 % of the expert at 3 %. Safety A helped
  the offline check, not the driving.
- **v5.6 = v5.1 + one DAgger round:** 33 / 35 runs finished, all clean (13_dagger.md).

### What carries over, in one line each

| Lesson | Where it lives in v5 |
|---|---|
| Measure the car before planning with it | `sysid/`, 03_car_model.md |
| Label disturbed driving with clean commands | `recording/record_v5.py` |
| The data must contain the states the car will reach: too fast, near the edge, its own mistakes | too-fast and edge sessions, DAgger |
| Let the model make its own mistakes, then correct them | `recording/record_dagger_v5.py` |
| Speed comes from motion; steering from the road now | the split (10_model.md) |
| Side targets must be visible in the picture | 06_labels_targets.md |
| Remove what is track-specific from the picture, keep the lines | `v5/augment.py` |
| Copy a line with margin | `geometry.json` margins, slower experts |
| Judge by driving, not by validation loss | `v5/drive.py`, `v5/pct_sweep.py` |
| Never train on frames that contradict their label; refuse, don't patch | the cleaning in `v5/build.py`, the lossless recorder |
| Look at new data before training on it | every recorder's live window and logs |
| One change per experiment, test on the PC first, then free Kaggle CPU | 11_training.md |
