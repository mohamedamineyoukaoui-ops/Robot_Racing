# DonkeySim Driver — HachamiNet

Camera-only autonomous racing in the [Donkey Car simulator](https://github.com/tawnkramer/gym-donkeycar). A neural
driving network, **HachamiNet**, learns by imitation of an optimal-control expert and drives from a single front camera
at a chosen speed setting.

**Robocars – Group 06 (Tahfi Team)** · Mohamed Amine Youkaoui, Abdelwahab Laksiri, El Mehdi Sahhar, Youness El Assri
EMINES – Mohammed VI Polytechnic University, Data Sciences track · supervised by Pr. Réda Dehak

### Highlights

- **v5** (trained on the 5 simulator tracks): v5.1 laps all 5 tracks clean at 2.6 % from the expert's lap time;
  v5.6 (v5.1 + DAgger) finishes 33 of 35 runs, all clean, over every speed setting from 0 to 6 %.
- **v6** (trained only on 102 randomly generated roads): v6.0 finishes the 16 unseen validation roads and **all 5
  original tracks without a single wheel-over-the-line second**, although it never saw them during training.
- **Fast**: 1.6 ms per decision on a laptop GPU (the network runs as one CUDA graph), 15–18 ms from picture to command.
- **Measured, not guessed**: every design choice is backed by an offline measurement or a live test, documented in
  [docs/](docs/).

### Contents

[Demo](#demo) · [Results](#results) · [HachamiNet architecture](#hachaminet-architecture) · [Data](#data) ·
[Training](#training) · [Evaluation](#evaluation) · [Explainability](#explainability) · [Documentation](#documentation) ·
[Repository layout](#repository-layout)

## Demo

Third-person view, v5.1 at the 3 % setting on its training tracks:

| roboracingleague_1 | generated_track | warren | warehouse | mini_monaco |
|---|---|---|---|---|
| [![](media/tp_v51_3pct_roboracingleague_1.gif)](media/tp_v51_3pct_roboracingleague_1.mp4) | [![](media/tp_v51_3pct_generated_track.gif)](media/tp_v51_3pct_generated_track.mp4) | [![](media/tp_v51_3pct_warren.gif)](media/tp_v51_3pct_warren.mp4) | [![](media/tp_v51_3pct_warehouse.gif)](media/tp_v51_3pct_warehouse.mp4) | [![](media/tp_v51_3pct_mini_monaco.gif)](media/tp_v51_3pct_mini_monaco.mp4) |

Third-person view, v6.0 in safe mode + 6 % on the same tracks, **never seen during training**:

| roboracingleague_1 | generated_track | warren | warehouse | mini_monaco |
|---|---|---|---|---|
| [![](media/tp_v60_safe6_roboracingleague_1.gif)](media/tp_v60_safe6_roboracingleague_1.mp4) | [![](media/tp_v60_safe6_generated_track.gif)](media/tp_v60_safe6_generated_track.mp4) | [![](media/tp_v60_safe6_warren.gif)](media/tp_v60_safe6_warren.mp4) | [![](media/tp_v60_safe6_warehouse.gif)](media/tp_v60_safe6_warehouse.mp4) | [![](media/tp_v60_safe6_mini_monaco.gif)](media/tp_v60_safe6_mini_monaco.mp4) |

What the network sees (on-board camera, cropped to 294 × 384), v5.1 at 3 %:

| roboracingleague_1 | generated_track | warren | warehouse | mini_monaco |
|---|---|---|---|---|
| [![](media/v51_3pct_roboracingleague_1.gif)](media/v51_3pct_roboracingleague_1.mp4) | [![](media/v51_3pct_generated_track.gif)](media/v51_3pct_generated_track.mp4) | [![](media/v51_3pct_warren.gif)](media/v51_3pct_warren.mp4) | [![](media/v51_3pct_warehouse.gif)](media/v51_3pct_warehouse.mp4) | [![](media/v51_3pct_mini_monaco.gif)](media/v51_3pct_mini_monaco.mp4) |

Click a preview for the full 3-lap video. Attention videos: [docs/media/](docs/media/).

## Results

| Model | Trained on | 16 unseen validation roads | 5 original tracks |
|---|---|---|---|
| **v5.1**, 3 % | the 5 tracks | — | 5/5 finished, all clean, 2.6 % slower than the expert |
| **v5.6**, 0–6 % | the 5 tracks | 6/16 finished (best setting) | 33/35 runs finished, all clean |
| **v6.0**, safe mode + 6 % | 102 generated roads only | 16/16 finished, 15 clean | **5/5 finished, all clean** (never seen) |
| **v6.1**, safe mode + 6 % | 102 generated roads only | 16/16 finished, 13 clean | 5/5 finished, 4 clean (never seen) |

One 3-lap run per road and setting, standing start. *Finished*: 3 laps of 3. *Clean*: never 3 or more wheels over the
painted line.

<p align="center"><img src="docs/img/readme/v56_sweep.png" width="80%"></p>
<p align="center"><em>v5.6 on its training tracks, every speed setting from 0 to 6 %.</em></p>

<p align="center"><img src="docs/img/readme/v6_final_runs.png" width="95%"></p>
<p align="center"><em>v6.0 and v6.1 on the 16 unseen roads (left) and the 5 original tracks (right). Solid: clean
runs; light: finished with some seconds over the line. Dashed: v5.6's best setting.</em></p>

The v6 models trade speed for generality: their clean laps are 16–31 % slower than the fastest expert (v5 on its own
tracks: 1–12 %).

## HachamiNet architecture

```mermaid
flowchart LR
  IMG["current picture<br/>3 × 294 × 384"] --> CNN["residual CNN<br/>7 conv 3×3, stride 12<br/>→ 25 × 32 × 128"]
  CNN --> TOK["800 tokens + 2D position<br/>+ learned summary token"]
  TOK --> ENC["2 × Transformer encoder<br/>pre-norm, 4 heads,<br/>MLP 128→256→128"]
  ENC -->|summary token| SH["shared layer<br/>128 → 128"]
  ENC -->|every token| MASK["mask head<br/>5 classes per token"]
  HIST["8 pictures, 0.5 s<br/>half resolution"] --> MOT["motion CNN<br/>4 strided conv → 2 × 2"]
  SH --> FUS["fusion<br/>(128 + 128) → 128"]
  MOT --> FUS
  COND["speed setting %<br/>(+ safe mode in v6)"] --> STEER
  COND --> PEDAL
  SH --> STEER["steering head<br/>now + 1.5 s plan"]
  SH --> AUX["road targets<br/>position, heading,<br/>curvature, next turn"]
  FUS --> SPEED["speed head"]
  FUS --> PEDAL["pedal head<br/>now + 1.5 s plan"]
```

| Block | Details |
|---|---|
| Input | the current RGB picture (294 × 384 after removing the top 90 rows) for the road branch; 8 pictures over 0.5 s (gaps 0, 1, 2, 3, 4, 6, 8, 10 frames at 20 Hz) at half resolution for the motion branch |
| CNN | 7 convolutions 3 × 3 (16, 32, 32, 64, 64, 128, 128 channels; strides 1, 2, 1, 2, 1, 3, 1), BatchNorm, LeakyReLU, residual connections → 25 × 32 grid of 128-d tokens |
| Neck | factorised learned 2D positional embedding, a learned summary token (as ViT's `[CLS]`), 2 pre-norm Transformer encoder layers (d = 128, 4 heads, MLP 256, GELU, dropout 0.1) |
| Split | steering, position and the mask depend **only on the current picture**; speed and pedal also see the motion branch. This removes the "copycat" shortcut (steering copying its own past) |
| Conditioning | the speed setting (% / 7.1) and, in v6, a safe-mode flag are embedded (MLP 2 → 32 → 128) and added before the steering and pedal heads: the encoder runs once per picture for any setting |
| Heads | MLP 128 → 64 → n: steering (now + plan at 0.25 … 1.5 s, 7 outputs), road targets (10), speed (1), pedal (now, planned speed, plan of speed and pedal, 14) |
| Weights | exponential moving average (0.999) of the trained weights is the model that drives |

| Variant | Difference | Parameters |
|---|---|---|
| v5.1 | the architecture above, trained on the 5 tracks | 0.92 M |
| v5.6 | v5.1 fine-tuned with one DAgger round | 0.92 M |
| v6.1 | v5.1's architecture, trained on generated roads, + safe-mode input | 0.92 M |
| v6.0 | v6.1 with a wider CNN (192 channels in the last two layers, 1 × 1 projection to 128) | 1.17 M |

Details: [docs/07_model_and_training.md](docs/07_model_and_training.md).

## Data

The expert labels every picture; the network never sees the expert's position or the track geometry.

| | v5 | v6 |
|---|---|---|
| Places | the 5 simulator tracks | 102 generated training roads + 16 validation roads; the 5 tracks kept for the final test |
| Pictures | 224,923 | 1,846,553 (1,734,935 training, 111,618 validation) |
| Experts | best + "smooth racers" 1–7 % slower | best + 2, 4, 6, 8 % slower + a safe expert |
| Recording kinds | clean laps, noise on steering and pedal (DART-style, labels stay clean), edge starts, standing starts, too-fast corner entries, DAgger | the same + recoveries from the edge inside bends |

<p align="center"><img src="docs/img/readme/v6_roads_vs_tracks.png" width="95%"></p>
<p align="center"><em>Top: the 5 original tracks, kept for the final test. Bottom: generated roads with the same kinds of
bends, at the same scale.</em></p>

<p align="center"><img src="docs/img/readme/generated_roads.png" width="95%"></p>
<p align="center"><em>Six of the 118 generated roads (colour: curvature; arrow: start).</em></p>

Augmentation (on GPU, 50–60 % of the samples): background replacement, random convolutions, occluding boxes and cars,
colour changes, mirroring; the painted lines are never altered, so the labels stay valid.
Details: [docs/04_recording_and_dataset.md](docs/04_recording_and_dataset.md),
[docs/06_augmentation.md](docs/06_augmentation.md).

## Training

| | v5 | v6 |
|---|---|---|
| Hardware | Kaggle, 2 × Tesla T4 | Kaggle, 2 × Tesla T4, fp16, 4 accounts in parallel |
| Length | 35 epochs | 118,000 steps in 3 sessions of 11.5 h, exact resume |
| Batch | 64 (16 sequences × 4 moments) | 64 (16 sequences × 4 moments) |
| Optimiser | AdamW, lr 3 · 10⁻⁴, weight decay 0.05, gradient clipping 1.0 | same; warm-up 5k steps, constant, cosine decay from 106.2k |
| Selection | best validation on the training tracks | mean over the 16 validation roads, every 10k steps |

Loss: Huber (δ = 0.2) on steering and pedal, with frame weights (braking × 3, the 0.5 s before braking × 2); Huber
(δ = 1) on the auxiliary targets (weights 0.5 for speeds, 0.25 for plan, position, curvature and next turn);
cross-entropy (weight 0.2) on the 5-class mask of every token.

<p align="center"><img src="docs/img/readme/v6_curves_report.png" width="90%"></p>
<p align="center"><em>v6.0 and v6.1 training: no overfitting, validation improves until the last step (grey: learning-rate
decay).</em></p>

## Evaluation

Every model is judged by **driving**, not by its validation loss, which was shown not to rank driving models:

- standing start, 3 laps, camera only; the car's position is read from telemetry only to score;
- *finished* = 3 laps of 3; *clean* = 0 s with 3 or more wheels over the painted line; lap time relative to the expert;
- v5: every speed setting 0–6 % on the 5 tracks; v6: the 16 validation roads, then the 5 original tracks as the final
  test, at 0–8 %, in safe mode and in safe mode + a speed setting.

All runs: [docs/results/](docs/results/).

## Explainability

The trained networks were analysed with probes on frozen activations, occlusion, attention maps and live interventions
(the expert taking over the steering or the pedal). Main findings:

- v4 copied its own past steering (82 % of its sensitivity came from past frames): the split fixed it in v5.
- v5.1 had learned *places*: a linear probe names the track from any layer (up to 99.5 %), it underestimated its speed
  by 17 % on new roads and relied on the horizon. This motivated v6.
- v6 reads its speed correctly everywhere (100–101 % on unseen roads), no longer uses the horizon, and its position
  features transfer twice as well from roads to tracks after the attention layers.

Details: [docs/10_experiments_and_explainability.md](docs/10_experiments_and_explainability.md),
[docs/13_v6_explainability.md](docs/13_v6_explainability.md).

## Documentation

| | |
|---|---|
| [report/DonkeySim_report_fr.pdf](report/DonkeySim_report_fr.pdf) | the project report (French, 14 pages) |
| [docs/](docs/) | 14 technical notes: simulator, car model, experts, data, augmentation, network and training, generated roads, results, explainability, research, decision log |
| [docs/results/](docs/results/) | every driving run |

## Repository layout

```
code/
  v5/          network, data pipeline, augmentation, loss, training, live driving test, explainability studies
  v6/          road generator, road looks, v6 recording, live tests, research scripts
  v6/train/    v6 network variants, data pipeline, training
  lines/       camera model, line detector, 5-class masks
  recorder/, recording/   recording sessions and labels
  checks/, tools/         simulator measurements and utilities
docs/          technical notes, figures, raw results, attention videos
media/         demo videos and previews
report/        project report (PDF)
```

The trained weights, the recorded datasets and the expert implementation (trajectory solver, follower, car-model
identification) are not included in this repository.

## Acknowledgements

We thank Pr. Réda Dehak for his supervision, and the authors of the Donkey Car simulator.

## License

All rights reserved. See [LICENSE](LICENSE).
