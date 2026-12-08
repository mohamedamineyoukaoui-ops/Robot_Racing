# DonkeySim Driver

Camera-only autonomous racing in the [Donkey Car simulator](https://github.com/tawnkramer/gym-donkeycar), learned by
imitation of an optimal-control expert, with **HachamiNet**, a hybrid CNN–Transformer driving network.

**Robocars – Group 06 (Tahfi Team)** · Mohamed Amine Youkaoui, Abdelwahab Laksiri, El Mehdi Sahhar, Youness El Assri
EMINES – Mohammed VI Polytechnic University, Data Sciences track · supervised by Pr. Réda Dehak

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
| **v5.6** (v5.1 + DAgger), 0–6 % | the 5 tracks | 6/16 finished (best setting) | 33/35 runs finished, all clean |
| **v6.0**, safe mode + 6 % | 102 generated roads only | 16/16 finished, 15 clean | **5/5 finished, all clean** (never seen) |
| **v6.1**, safe mode + 6 % | 102 generated roads only | 16/16 finished, 13 clean | 5/5 finished, 4 clean (never seen) |

One 3-lap run per road and setting, standing start. *Finished*: 3 laps of 3. *Clean*: never 3 or more wheels over the
painted line. The v6 models trade speed for generality: clean laps are 16–31 % slower than the fastest expert.

## Approach

1. **Measure.** Track geometry and a car model (steering delay, throttle, drag, brakes, grip) are identified in the
   simulator.
2. **Expert.** A minimum-time line is solved by optimal control on the measured car model; a closed-loop follower
   produces a command for any state. A family of slower experts (+1 to +8 %) and a safe expert give a speed setting.
3. **Data.** The expert drives while the car is disturbed on purpose; every picture is labelled with the expert's
   command from the actual state (DART-style), by every expert of the family. Recoveries, standing starts, too-fast
   entries and DAgger states complete the data.
4. **Network: HachamiNet.** A residual CNN (7 convolutions) turns the current picture into 800 tokens; two Transformer encoder layers
   with a summary token read them; heads output steering, pedal, a 1.5 s plan and auxiliary targets (speed, position,
   heading, curvature, a 5-class line mask). Steering depends only on the current picture; speed and pedal also see a
   motion branch over 8 pictures (0.5 s). The speed setting enters late, in the heads.
5. **Generalisation (v6).** Training only on 102 randomly generated roads with random looks; the 16 validation roads and
   the 5 original tracks are never trained on.

HachamiNet variants:

| Model | Inputs | Parameters |
|---|---|---|
| v5.1 / v5.6 | 8 RGB pictures 294 × 384 (0.5 s), speed setting | 0.92 M |
| v6.1 | same + safe-mode flag | 0.92 M |
| v6.0 | same + safe-mode flag; wider CNN (192 channels in the last two layers) | 1.17 M |

Camera: 150° field of view, tilted 30° down, 384 × 384 cropped to 294 × 384, 20 pictures per second; 15–18 ms from
picture to command.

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

## License

All rights reserved. See [LICENSE](LICENSE).
