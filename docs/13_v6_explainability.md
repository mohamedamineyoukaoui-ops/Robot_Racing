# v6 explainability: what changed inside the network

The v5.1 studies (see [10_experiments_and_explainability.md](10_experiments_and_explainability.md)) repeated on the two
v6 models, with v5.1 as the reference. **All three models are evaluated on the same pictures**: drives of v6.0 and v6.1
(safe mode + 6 %) on the 5 original tracks and the 16 validation roads, and of v5.1 (3 %) on the same places; 40
moments per drive, **1,640 pictures** in total (400 on the tracks, 1,240 on the roads, 21 places). Each model runs at
its own driving setting. Figure labels are in French.

Scripts: `code/v6/research/v6_explain_drives.py` (drives that keep every camera picture) and
`code/v6/research/v6_explain.py` (the analyses).

## Summary

| Question | v5.1 | v6.0 | v6.1 |
|---|---|---|---|
| Estimated / true speed on unseen roads (median) | **83 %** | **100 %** | **101 %** |
| Estimated / true speed on the tracks | 99 % | 104 % | 104 % |
| Position output vs truth on unseen roads (correlation) | 0.79 | 0.84 | 0.85 |
| Heading output vs truth on unseen roads (correlation) | 0.45 | 0.45 | 0.49 |
| Position probe after attention layer 2, fitted on roads, tested on tracks (error, fraction of half-width) | 0.27 | **0.13** | **0.14** |
| Change of the speed estimate when the horizon is masked | 0.23 m/s | 0.10 m/s | 0.06 m/s |
| Change of the speed estimate when the near road is masked | 0.83 m/s | 0.18 m/s | 0.15 m/s |
| Place identified from the CNN features (chance: 4.8 %) | 94 % | 97 % | 96 % |

**Fixed by v6.** v5.1 underestimated its speed by 17 % on unseen roads, which is why it did not brake; both v6 models
read their speed correctly everywhere. Their representation transfers twice as well from one kind of place to the
other after the attention layers, and they no longer rely on the horizon.

**Still open.** Heading is read poorly on unseen roads by all three models. The place remains identifiable from the
features: v6.0 and v6.1 have no anti-place mechanism, so generalisation comes from the diversity of the data, not from
erasing the place.

## Speed reading and occlusion

![speed and occlusion](img/v6_v6x_speed_occlusion.png)

Left: the network's speed output divided by the true speed (median). Right: mean change of the steering when one
horizontal band of all 8 input pictures is replaced by grey.

| Masked band | output | v5.1 (tracks / roads) | v6.0 | v6.1 |
|---|---|---|---|---|
| horizon (rows 0–60) | steering | 0.013 / 0.023 | 0.002 / 0.001 | 0.002 / 0.002 |
| | speed estimate (m/s) | 0.23 / 0.24 | 0.11 / 0.09 | 0.07 / 0.05 |
| far road (60–140) | steering | 0.27 / 0.27 | 0.23 / 0.25 | 0.26 / 0.27 |
| | speed estimate (m/s) | 0.58 / 0.78 | 0.62 / 0.64 | 0.54 / 0.65 |
| near road (140–294) | steering | 0.015 / 0.033 | 0.012 / 0.013 | 0.012 / 0.012 |
| | speed estimate (m/s) | 0.76 / 0.89 | 0.21 / 0.15 | 0.16 / 0.14 |

- Steering depends almost only on the far road, for all three models.
- v6 stopped using the horizon: its effect on steering drops tenfold, on the speed estimate two- to fourfold. This was
  the aim of keeping the real background in only 60 % of the training samples.
- v5.1's speed estimate relied heavily on the near road (the ground texture moving past, specific to each track); v6's
  relies on it four to six times less and mostly reads the far road, present on every road.
- v6's sensitivities are the same on the tracks and on unseen roads; v5.1's are not.

## Probes per stage and place identity

![probes](img/v6_v6x_probes.png)

Left: a ridge regression reads the lateral position from each stage's features (CNN averaged over a 5 × 8 grid, the
summary token after attention layers 1 and 2, the shared layer). Solid: fitted on the roads, tested on the tracks;
dashed: fitted and tested on the tracks (different halves of the drives).

- On the tracks the three models are equivalent (0.06–0.07 of the half-width after layer 2).
- From roads to tracks, v5.1 stays at 0.20–0.39 while v6.0 and v6.1 reach 0.13–0.14 from layer 2 on. The CNN output
  alone transfers poorly (0.38–0.48): **the transfer happens in the attention layers**.

Right: a linear classifier names the place (21 places) from each stage, fitted on the first half of every drive and
tested on the second. All CNNs identify the place at 94–97 %, the shared layer still at 62–68 %. Both halves of a drive
share lighting and scenery, which makes identification easier.

## Attention

![attention](img/v6_v6x_attention.png)

Mean attention of the summary token over the 25 × 32 grid, over the mean picture. All three models look at the far
road near the vanishing point. On unseen roads, layer 2, v5.1 spreads its attention over the whole left half of the
road, while v6.0 and v6.1 stay on a thin band at the vanishing point, as on the tracks: **v6's attention does not
change between known and unknown places**.

## Limits

40 moments per drive and one drive per place and model; linear probes only; occlusion by horizontal bands only. v5.1
often leaves unseen roads early, so its road pictures cover mostly the first bends.
