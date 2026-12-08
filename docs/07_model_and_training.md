# Network and training

The driving network is called **HachamiNet**: a residual CNN that turns the current camera picture into 800 tokens,
two Transformer encoder layers with a learned summary token, and output heads conditioned late on the speed setting
(and, in v6, the safe-mode flag). Steering depends only on the current picture; speed and pedal also receive a motion
branch over the last 8 pictures. v5.1, v5.6, v6.0 and v6.1 are all HachamiNet variants.

## v5: model
The design was built step by step in v1 (inputs → backbone → neck → heads → loss → regularisation), then kept through v3,
v4 and v5 with a few changes. Each choice is explained here with the numbers of today's network. The concept drawings
come from the v1 design discussion (v1 used 255 px and 3 frames, so some numbers in them are v1's).

![the whole network (v4; v5 adds the % input and the split)](img/v5_v4_model_overview.png)

### 10.1 Vocabulary

| Word | Meaning | In this network |
|---|---|---|
| **Backbone** (encoder) | turns the picture into features: numbers that describe what's in it | 7 convolution layers |
| **Neck** | combines the features (e.g. the whole picture at once) | 2 attention layers with a summary token |
| **Head(s)** | small final parts that produce the outputs | driving (steer, pedal, plan), shared targets, mask |
| **Feature map** | the output of one filter: an image saying where that filter's pattern appears | |
| **Channels** | how many maps are stacked (colour = 3) | input = 24 channels (8 frames × RGB) |
| **Token** | one cell of the backbone's output grid, seen by attention as one item | 800 tokens of 128 numbers |

### 10.2 Inputs: what may enter, and in what shape

![the input questions](img/v5_d02.png)
![the whole design, step by step](img/v5_d01.png)
![what may enter on race day](img/v5_d03.png)
![what the camera gives](img/v5_1_camera_views.png)

**Only pictures**, plus the speed setting. Not the network's own previous commands: they are the **copycat trap**.
Commands change little from one tick to the next, so copying the last one is right most of the time and the training
error looks excellent, but the network is late at every corner entry, exactly where the command changes (Wen et al. 2020).
Not a lap clock either: the network could memorise "at second 7, turn left".

**Crop: the top 90 rows** (sky, ceiling, hall) of 384, keeping 294 × 384. The far end of the track sits near the horizon:
cropping more would cut the corner ahead and a car 2 m ahead. The hall that stays is handled by augmentation
(09_augmentation.md).

![crop options (v1 frame)](img/v5_in_1_crop.png)
![the crop](img/v5_r_crop.png)

**Resolution: no resize.** Far dashed lines vanish at 64 px wide and are faint at 128; the 384 px camera keeps thin far
lines a few pixels wide. Cost isn't the limit: the whole network runs in 1.6 ms.

![the same frame at six resolutions](img/v5_in_2_resolution.png)

**Colour: RGB.** The white lines are fully visible in brightness alone, but colour carries the yellow line, the cones and
other cars.

![colour representations](img/v5_in_3_colour.png)

**Scaling inside the network:** raw pixels in, ÷ 255, then per-channel mean and std of the training pictures, stored in
the model (`pix_mean`, `pix_std`), so training and driving use exactly the same numbers and the same function.

**History: 8 frames over 0.5 s** (now and 1, 2, 3, 4, 6, 8, 10 frames back). One picture can't show speed: at 2 m/s and
at 5 m/s it is identical, but the right command differs (the "inertia problem" of CILRS). The car moves 0.27 m per frame
at top speed but only 2.5–5 cm at a standing start, so short gaps measure fast motion and long gaps slow motion.
- v1 used 3 frames (t, t−1, t−3) and could not judge its own speed.
- v3's 8 frames brought the speed estimate within 0.05–0.1 m/s, and braking points came right.

![how far the car moves between frames](img/v5_in_4_spacing.png)

**Shape: early fusion.** The frames are stacked as one picture with 24 channels, so the first layer compares pixels
across time directly (fine motion detail). Considered: a shared encoder per frame, a recurrent memory (higher copycat
risk), an explicit frame difference.

![stacking the frames](img/v5_a_input_stack.png)
![frames stacked as one input](img/v5_readme_05.png)
![A: stack](img/v5_d04.png)
![B: shared encoder](img/v5_d05.png)
![C: recurrent](img/v5_d06.png)
![D: explicit motion](img/v5_d07.png)

### 10.3 The backbone: 7 convolutions

A **filter** is a small cube of weights that slides over the picture; at every position it multiplies the pixels under
it by its weights and adds them up. Learned filters find edges (the lines) and, across stacked frames, motion
("frame t − frame t−3" lights up where things moved).

![one filter on real frames](img/v5_a_one_filter.png)
![a stack of layers (PilotNet's layout on our input, for illustration)](img/v5_a_encoder_example.png)
![kernel, stride, padding](img/v5_a_kernel_stride.png)

**Receptive field:** each layer sees a window of the previous one, so the area one cell "sees" grows with depth, and much
faster after each stride. A conv stack alone never sees "the corner ahead **and** where I am" at once; that's the
attention neck's job.

![receptive field](img/v5_a_receptive_field.png)

The choices:

| Choice | Value | Why |
|---|---|---|
| Kernel | 3 × 3 | two 3 × 3 see as much as one 5 × 5, with fewer weights and one more non-linearity |
| Total shrink | ×12 (strides 2, 2, 3) → **25 × 32 grid = 800 tokens** | between ×8 (fine positions, costly attention) and ×16 |
| Shrinking | **gradual**: several layers work at full and half resolution first | thin far lines (2–3 px) and the 2–5 px motion of a standing start survive; compute is cheap here |
| Depth | 7 layers in 4 stages | the usual 1–2 layers per stage; small data |
| Width | 16 → 32 → 64 → 128, doubling at every shrink | balanced work per layer (VGG / ResNet rule) |
| Block | **residual** where the shape allows (layers 3, 5, 7): y = act(x + F(x)) | trains reliably; a layer that isn't needed can pass x through |
| Between convs | BatchNorm + Leaky ReLU (0.01); convs without bias | values stay in a healthy range at every depth (measured); Leaky = free insurance against dead units; BatchNorm's shift replaces the bias |

![shrinking fast or gradually](img/v5_a_fast.png)
![gradual](img/v5_a_gradual.png)
![filters per layer](img/v5_a_width.png)
![block types](img/v5_a_blocks.png)
![values through the backbone with and without normalisation](img/v5_a_norm_experiment.png)
![activations](img/v5_a_activations.png)
![one layer per row](img/v5_a_backbone_rows.png)

| Layer | Stride | Channels | Output |
|---|---|---|---|
| 1 | 1 | 16 | 294 × 384 |
| 2 | 2 | 32 | 147 × 192 |
| 3 | 1 | 32 (residual) | 147 × 192 |
| 4 | 2 | 64 | 74 × 96 |
| 5 | 1 | 64 (residual) | 74 × 96 |
| 6 | 3 | 128 | **25 × 32** |
| 7 | 1 | 128 (residual) | 25 × 32 |

![backbone layer by layer](img/v5_v4_model_backbone.png)
![800 tokens on a real frame](img/v5_v4_model_tokens.png)

**Why not attention all the way (a Vision Transformer)?** A conv "knows" in advance that nearby pixels belong together;
attention must learn it. ViTs trained from scratch do worse than CNNs on small and medium datasets (Dosovitskiy et al.
2020). So: **hybrid**, convs for local detail, then attention on the small grid.

![conv vs attention](img/v5_a_attention.png)
![hybrid](img/v5_a_hybrid.png)

### 10.4 The neck: attention over the picture

The backbone's 25 × 32 grid becomes **800 tokens** of 128 numbers.

![tokens](img/v5_n_tokens.png)

**Position.** Attention compares every token with every other, but nothing in that says where a token was: shuffle the
tokens and the result is the same, shuffled. For driving, position is everything (a line on the left ≠ the same line
on the right). So a learned position vector is added to every token.
- v5 uses the **stacked kind**: a 64-number row vector (25 rows) concatenated with a 64-number column vector
  (32 columns). Row and column stay in separate halves.
- That's 3,648 weights instead of 102,656 for one vector per cell. Studies found 1D, 2D and relative position
  embeddings within 0.1 % of each other.

![shuffled tokens](img/v5_n_shuffle.png)
![position encoding](img/v5_n_posenc.png)

**Inside an attention layer:**
- every token makes a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what I
  pass on");
- query · key scores, softmax per row, weighted sum of the values;
- the weights are recomputed for every picture, so attention can "look at the corner" wherever the corner is;
- 4 heads of 32 numbers each can look for different things at once.

![query, key, value](img/v5_n_qkv.png)
![several heads](img/v5_n_heads.png)

**One transformer layer:** attention (tokens exchange information), then a small MLP per token (128 → 256 → 128, GELU),
both inside a residual shortcut with LayerNorm before each (pre-norm, the most stable). Dropout 0.1. **2 layers**, then a
final LayerNorm.

![one transformer layer](img/v5_n_block.png)

**From 800 tokens to one summary: the summary token.**
- A learned token S is put in front of the image tokens. In each layer it asks a question of all tokens and collects
  what matches: layer 1 asks a general question, layer 2 a follow-up that depends on the picture.
- Only S's output goes to the driving heads. The driving errors flow back only through S, so training teaches S what to
  ask.
- Alternatives: averaging (the near line and the hall count the same); flatten + dense (millions of weights,
  memorises easily).

![readout options](img/v5_n_readout.png)
![the summary token](img/v5_n_cls.png)

### 10.5 The heads

- **Shared layer** on S: Linear 128 → 128, GELU, dropout 0.2.
- **Branches:** Linear 128 → 64, GELU, dropout 0.2, Linear 64 → outputs.
- One shared layer, then separate branches: the side tasks shape S (that's the point), while each output keeps a private
  last step (as CILRS's branches).

![heads: options](img/v5_o_heads_options.png)
![the control head and the label distributions](img/v5_o_control_head.png)
![shared then split](img/v5_o_heads_shared_split.png)

| Head | Outputs |
|---|---|
| driving (% conditioned) | per expert asked: steer, pedal, planned speed, the 1.5 s plan (21) |
| shared | the 11 shared targets (06_labels_targets.md) |
| mask | 5 class logits on each of the 800 image tokens |

**Output squash: LeCun's scaled tanh** 1.7159 · tanh(2z/3) on steer and pedal. Plain tanh only reaches ±1 at infinity,
so training stalls on the many full-throttle / full-lock labels (66 % of frames are full throttle). The scaled one
reaches ±1 at z = 1 with slope 0.76: bounded, and still easy to train. Driving clips to ±1.

![output functions](img/v5_o_squash.png)
![scaled tanh](img/v5_v4_model_squash.png)

**One command, plus the plan.** Predicting only "now" lets the network discover from the picture alone that braking is
0.25 s away. Predicting the expert's plan 0.25–1.5 s ahead forces it to **anticipate**, while driving still uses only the
current command. The plan is the expert's intent from the current position, so it isn't blurred by future noise like
recorded future commands would be.

![one command vs the next ones](img/v5_o_chunk.png)

### 10.6 The speed dial enters late (`PctHead`)

The % (÷ 7.1) goes through a small layer (1 → 32 → 128) and is **added** to the summary features at the input of the
driving head.
- The expensive part (backbone + neck) runs **once per frame**; only the small heads run once per **nearby expert**.
- One picture is trained with up to ~5 labels at once (every expert within ±2 %), at almost no cost.
- Driving asks for one %.

How v4 compared the options, from research:

| Option | How | Evidence |
|---|---|---|
| appended late | the number joins the features before the heads | CIL's "command input" was weaker than branched heads |
| **branched heads** (v4 P2) | one head per pace | CIL: 88 % vs 20 % unconditioned; every frame trains every head |
| FiLM (v4 P3) | the number rescales the backbone's channels | RT-1; often beats appending in robot control |
| token (v4 P4) | an extra attention token | decision transformers |

v5's `PctHead` keeps what made branched heads strong (every frame trains every nearby %), but with a continuous number
instead of 3 fixed heads. It enters only the heads because, measured, **the paces differ in pedal, not in steering**
(steering at 0.8 vs 1.0 correlates 0.94, pedal 0.63; 15_lab_findings.md).

![four ways to bring in the pace](img/v5_v4_model_pace_options.png)

### 10.7 The split (v5.1, v5.3, v5.6): steering sees only the current picture

**The problem it solves: the copycat shortcut.** In the recordings, steering changes smoothly, so "keep doing what the car
was just doing" is almost always right. With 8 frames, v4 learned exactly that:
- 82 % of what moved its steering came from the 7 past frames;
- simply copying the expert's steering from one frame ago (error 0.036) beat the model itself (0.053).

Driving alone, it copied its **own** past motion, mistakes included: late at every change of direction, still turning
after the bend ended.

![model vs expert: late at each change of direction](img/v5_v4_diag_lag.png)

But the history isn't useless: one picture can't show the speed. The options:

![the options](img/v5_v41_copycat_options.png)

| | What | For | Against |
|---|---|---|---|
| A. History dropout | hide the past frames in some samples | the remedy from the paper that named the problem | weakens the shortcut, doesn't remove it (v5 / v5.2's "copycat cure") |
| **B. Split** | steering from the current frame only; the pedal also gets the past frames | removes the copy channel by construction | a bigger model change |
| C. No picture history | current frame + the measured speed as a number | simplest | breaks "camera only" |

**B, as built:**

| Output | Sees |
|---|---|
| steering, planned steerings, position, heading, curvatures, corner, mask | the **current picture only** (its own backbone over 3 channels) |
| pedal, speed, planned speed, the plan's speeds and pedals | the current picture **+ a motion encoder** over all 8 pictures at half resolution (4 strided convs, pooled to a 2 × 2 grid: left/right, near/far) |

Checked: changing the 7 past pictures changes the steering output by exactly 0. The lab measurement agrees: given the
true road, **knowing the speed doesn't help steering** (error 0.039 either way) but cuts the pedal error by 38 %.

Live, the split won clearly: at 3 %, v5.1 finished 5 / 5 tracks and the non-split v5 only 2 / 5, although their
frame-by-frame validation numbers were close (12_testing.md).

![where the weights are (v4 P2)](img/v5_v4_model_params.png)
![size variants considered in v4](img/v5_v4_model_variants.png)

### 10.8 Sizes and speed

| Variant | Models | Weights |
|---|---|---|
| no split | v5, v5.2 | 603,845 |
| split | v5.1, v5.3, v5.6 | 924,341 |

Small on purpose: behaviour-cloning models overfit their training tracks (Codevilla et al. 2019), and the variety comes
from the data (5 tracks, augmentation) rather than from the size.

At driving time the whole network is captured as **one CUDA graph**: 1.6 ms per decision on the RTX 4060 laptop, against
14.7 ms when Python launches its ~240 small GPU steps one by one (12_testing.md).

## v5: training

### 11.1 The driving loss

![how each loss treats errors, and rare braking](img/v5_l_loss.png)

**Huber** (δ = 0.2) on steer and pedal: squared for small errors (smooth, precise), linear for big ones (doesn't panic
over a few large errors).
- Where the same picture has two answers, MSE settles on the **mean** (e.g. half throttle, which no expert ever did); L1
  on the **median**.
- v2 tested MSE on v1's code: the same driving failures, so the loss was not the problem. Huber stayed.

**Braking is rare** (hard braking 0.6 % of frames; the pedal is full throttle 66 % of the time), so with plain averaging
the network can be bad at braking and still look good. Yet braking decides every corner. So **frame weights** on steer
and pedal:
- braking frames ×3;
- the 0.5 s before braking ×2, where the decision to brake must be taken;
- too-fast recoveries ×2 on top;
- everything else ×1.

v3 run 2 tried ×5 / ×3: its later epochs braked harder than the expert and left the corner too slow, so it went back to
×3 / ×2.

![frame weights on a real lap](img/v5_v4_model_frame_weights.png)

![the loss weights](img/v5_v4_model_loss_weights.png)

### 11.2 The other targets

**Different units:** distance to the next corner spans 0–10 m, heading ±0.3 rad. Without care, the big-number targets
would dominate. So **every target is normalised** with the training mean and std (stored in the model file, like the
pixel stats).

![target scales before and after normalising](img/v5_l_aux_scale.png)

**How much the side targets count:** fixed weights, simple and explainable. Learned weights (Kendall et al. 2018) and
GradNorm were considered.

| Group | Loss | Weight |
|---|---|---|
| steer, pedal | Huber, δ = 0.2, × frame weights | 1.0 each |
| planned speed | Huber, δ = 1 | 0.5 |
| speed | Huber, δ = 1 | 0.5 |
| plan (18 numbers) | Huber, δ = 1 | 0.25 |
| position (margins, %, heading) | Huber, δ = 1 | 0.25 |
| curvatures | Huber, δ = 1 | 0.25 |
| next corner (distance, sharpness) | Huber, δ = 1 | 0.25 |
| 5-class mask | cross-entropy per token against its class shares | 0.2 |

**Per sample, every nearby expert** (within ±2 % of the one that drove; never the held-out %) is a target. The sample's
loss is the average over its nearby experts ([v5/loss.py](../code/v5/loss.py)).

### 11.3 The four variants: what was being tested

| | v5 | v5.1 | v5.2 | v5.3 |
|---|---|---|---|---|
| Steering split (10_model.md) | no | **yes** | no | **yes** |
| Copycat cures | yes | no | yes | no |
| Safety loss | B | none | A | A |

**Copycat cures** (the other way to fight the copycat shortcut, for the non-split models):
1. frames where the expert's command changes count more: weight 1 + 2 × min(|change over 0.2 s| / 0.3, 1), so turn-ins,
   straightening and braking points weigh up to 3×;
2. on 15 % of samples, the past pictures are replaced by the current one ("history dropout", Wen et al. 2020).

**Safety B (side-aware):** near an edge (margin < 0.15 m), a steering error **towards** that edge counts 3×.

**Safety A (simulated):** the network's own commands (steer now + its 1.5 s plan) are driven forward with the measured
car model (03_car_model.md): steering map, 0.1 s command delay, slide, along the real road curvature
(`kprof`), from the frame's real car state.
- Zero penalty while at most 2 wheels would be over the line; (overshoot / 0.05 m)² once a 3rd would cross. Weight 0.5.
- **0.5 s ahead, not 1.5 s.** Measured on 20,000 frames with the experts' own commands, which never leave the road (real
  rate 0.01–0.1 %): the fitted model drifts 0.15–0.36 m over 1.5 s even with the real commands. So the look-ahead would
  flag the experts' own correct commands as leaving the road: 18 % at 1.5 s, 9 % at 1.0 s, 4 % at 0.75 s, **0.7 % at
  0.5 s**. At 1.5 s it would punish good driving.
- The same rollout gives every model's validation **"off-road" check**: the share of frames whose commands would leave
  the road within 0.5 s.

What the live tests showed (12_testing.md): **the split matters most.** Safety A lowers the off-road
check (0.10–0.13 % vs 0.58–0.63 %) but did not make the models drive better live.

### 11.4 Regularisation

![overfitting, dropout, weight decay](img/v5_r_regularisation.png)

| Tool | Setting | Why |
|---|---|---|
| Dropout | 0.1 in the attention layers, 0.2 in the heads; none in the conv backbone | no unit can rely on one other; BatchNorm already regularises the convs, and the two don't mix well |
| Weight decay | 0.05, only on weight matrices (not biases, norms, position embeddings, the summary token) | small weights give smooth functions |
| **EMA of the weights** | 0.999 · EMA + 0.001 · model after every step; BatchNorm statistics copied; **the EMA copy is what is validated, saved and driven** | a smoother, more stable model |
| Augmentation, side targets, balanced sampling, a small network | 09, 06, 08, 10 | the data side of regularisation |

![EMA](img/v5_v4_model_ema.png)

### 11.5 Optimiser and schedule

| | |
|---|---|
| Optimiser | AdamW (fused) |
| Learning rate | 3e-4 peak, **linear warm-up over 2 epochs**, then **cosine** decay to 0, updated every step |
| Batch | 64 (16 runs of 4 consecutive samples; on 2 GPUs 32 + 32); 2,507 batches per epoch in v5 |
| Epochs | 35 |
| Gradient clip | global norm 1.0 |
| Precision | fp16 + loss scaling on the T4 (it has no fast bf16); bf16 on newer GPUs |
| Seeds | fixed; every random choice from (seed, epoch, batch, GPU) |

![learning rate](img/v5_v4_model_lr.png)
![warm-up and schedules (v1 discussion)](img/v5_r_lr.png)

**How these came to be:**
- v1 used a constant rate after warm-up and 200 epochs, to look for "double descent" (validation error falling again
  after rising), which is clearest with noisy labels; ours are clean.
- v3 moved to warm-up + cosine and 40 epochs, and found that **driving peaked at epochs 10–15** while validation kept
  improving. Hence "driving decides".
- v5 trains 35 epochs and drives the best-validation checkpoint (5 trained models, 12_testing.md).

### 11.6 Speed: making the GPU go full

Measured on the RTX 4060 laptop, each step added to the previous one (v4 model):

| Setting | Per batch of 64 | GPU memory | Changes what is learned? |
|---|---|---|---|
| v3 settings | 210 ms | 5.6 GB | — |
| channels_last | 173 ms | 5.3 GB | no |
| fused AdamW | 169 ms | 3.6 GB | no |
| **torch.compile** | **127 ms** | **2.4 GB** | no |
| batch 128 instead of 64 | −7 % per sample | 7.1 GB | yes: not taken |

![GPU speed-ups](img/v5_v4_bottleneck_gpu_speedups.png)

The augmentation was made fast the same way: blur computed on smaller pictures, line protection per band of rows, each
step only on the samples it changes, and fused with `torch.compile`. 1,297 ms → 136 ms per batch, checked to give the
same result.

**Where the time goes in a training step:** the slowest stage sets the speed. On the PC the CPU (decode PNGs with OpenCV,
2.7× faster than PIL) and the GPU are balanced. On Kaggle 4 CPUs can't decode for two GPUs, so every picture is decoded
once at the session start.

![seconds per batch, each stage](img/v5_v4_bottleneck_stages.png)

**Environment:** Python 3.13, PyTorch 2.11 (CUDA 12.8). `torch.compile` on Windows needs `triton-windows` and the MSVC
compiler (Visual Studio 2022) loaded through `vcvars64.bat`; on Kaggle (Linux) it comes with PyTorch.

### 11.7 Training on Kaggle ([v5/kaggle_publish.py](../code/v5/kaggle_publish.py))

Kaggle gives 2× Tesla T4 per session, 12 h per session, about 30 GPU hours a week per account, and two GPU sessions at
once per account (they share the quota). One v5 epoch takes 18–44 min on 2× T4, so 35 epochs need 1–3 sessions.
- The four v5 models trained in parallel on two (later three) accounts.
- The data stays on the main account and is **shared** with the others (each dataset → Settings → Sharing).

**Datasets (private):**

| Dataset | What |
|---|---|
| `donkey-v5-data-01..25` | the PNG pictures, ~2 GB parts of whole sessions, uploaded while recording ([v5/kaggle_upload_data.py](../code/v5/kaggle_upload_data.py)) |
| `donkey-v5-assets` | the tables (`v5/cache`) + `v5/assets` (line grow, backgrounds, cars, 3,000 photos) |
| `donkey-v5-maskfiles` | the two mask files, made on the PC (`data.make_masks`) |
| `donkey-v5-code` | the `v5/` folder only: self-contained, nothing imported from elsewhere at training time |

**A training session:**
1. decodes every picture once into raw pixels on the local disk (`kaggle_prepare.py`), with a progress file in
   `/kaggle/working` that survives a crash;
2. trains on both GPUs (DDP, 32 + 32 of every batch);
3. stops cleanly after an epoch if the next one might not finish before the 12 h limit (`--deadline`), writing
   `STOPPED`.

No other CPU work runs in a GPU session: the masks are made on the PC, and the yellow line isn't removed.

**Exact resume:** every random choice comes from (seed, epoch, batch, GPU), the kernels are deterministic, and the state
(`state.pt`: model, EMA, optimiser, scaler, step, log, best; `rng_rank*.pt`) includes the RNGs.
- A run stopped and resumed elsewhere (another session, another account, or the PC) ends **bit-identical** to an
  uninterrupted one. Checked on the PC: 0.0 weight difference.
- To continue a run, attach its previous output as an input: the notebook finds `runs/<model>/state.pt` and resumes.
- `--fast` allows non-deterministic kernels (faster; a resume is then not bit-identical).

```bash
py -3.13 v5/kaggle_publish.py datasets both     # once (account names in v5/kaggle_accounts.json)
py -3.13 v5/kaggle_publish.py code both         # after any code change
py -3.13 v5/kaggle_publish.py cputest user      # free CPU session: prepare + a few batches, before any GPU launch
py -3.13 v5/kaggle_publish.py launch v51 v53    # push and start
py -3.13 v5/kaggle_publish.py status
```

**Launch rules, learned the hard way:**
- every version is **self-contained**;
- before any launch, the whole Kaggle path is tested on the PC (`v5/pc_full_test.py`: prepare, train, stop, resume,
  compare);
- then on a **free Kaggle CPU session** (`cputest`). A crash on Kaggle costs hours of GPU quota.

Problems these checks caught or explained:

| Problem | Cause | Fix |
|---|---|---|
| CPU checks died with an empty log | 120 GB written through memory-mapped files | flush every 5,000 frames; a progress file that survives |
| the first v5.1 / v5.3 runs crashed at 51 min | making the yellow-removed copies took over an hour of every session | the yellow line kept (07_line_masks.md) |
| `torch.compile` failed on the split models | a module imported from another version's folder | every class copied into `v5/` |
| some Kaggle machines ran 1.4–4× slower | the hardware assigned | stop and resume elsewhere (exact resume) |
| on Windows, a memory-mapped file reserves its full size | Windows commit limits | the PC test uses one track's subset |
| "CUDA out of memory" and silent deaths on the PC | Windows commit (RAM + page file) running out, not the GPU | check free commit before training; don't "fix" the code |
| an epoch lost to a Windows error (OSError 22) when validation workers started | multiprocessing spawn on Windows | `last.pt` saved before validation; the loader retries |

### 11.8 Training on the PC

```bash
py -3.13 v5/train.py --model v51 --name v51 --workers 10          # Windows: the compiler needs vcvars64 loaded
py -3.13 v5/train.py --model v53 --name v53 --resume              # continue a run (e.g. one stopped on Kaggle)
py -3.13 v5/train.py --model v56 --name v56 --init v5/checkpoints/v51.pt --lr 5e-5 ...   # fine-tune (13_dagger.md)
```

Saved in `v5/runs/<name>/`:
- `epoch_XXX.pt` every 5 epochs;
- `best_val_eXXX.pt` at each new best validation;
- `last.pt`;
- `log.csv`, `curves.png`, `settings.json`;
- the resume state (`state.pt`, `rng_rank*.pt`), written to a temporary file then renamed, so never half-written.

![what is saved when (v4)](img/v5_v4_model_saving.png)

### 11.9 Results of training

| Model | val drive loss | steer error (held-out %) | pedal error | brake error | off-road check | min per epoch (2× T4) |
|---|---|---|---|---|---|---|
| v5 | 0.0061 | 0.043 (0.042) | 0.086 | 0.158 | 0.63 % | 18 |
| v5.1 | **0.0045** | **0.033 (0.032)** | 0.074 | 0.153 | 0.58 % | 20 |
| v5.2 | 0.0060 | 0.039 (0.039) | 0.086 | 0.165 | 0.10 % | 27 |
| v5.3 | **0.0045** | 0.034 (0.033) | **0.073** | **0.147** | 0.13 % | 44 (a slower Kaggle machine) |

Errors are mean absolute errors of the command (−1..1), last epoch. The split models are clearly better offline too.
The held-out-% error equals the normal one: the speed dial interpolates between the experts it was trained on.

v5.1's curves (training vs validation driving loss; validation errors; every side target):

![v5.1 training curves](img/v5_curves_v51.png)

The other models: v5, v5.2, v5.3,
v5.6.

## v5: dagger

### Why

The recordings show the expert's states, plus disturbances chosen by us. Driving alone, the network makes **its own**
small errors and reaches states nobody recorded. There it errs more, and errors pile up. DAgger (Ross et al., 2011)
closes the loop:
1. let the trained network drive;
2. label the states it reaches with the expert's command;
3. train on them.

It worked in v3: run 2, trained with DAgger data, was the first model to drive 3 laps.

### Before v5.6: two earlier rounds of DAgger

**v3 run 2 (one track, 2026-11-04):**
- 25 DAgger sessions, 23,000 frames: the run-1 model (epoch 18) drove ~60 % of them.
- The safer expert took over at 0.25 m off the line, 0.3 m/s over the plan or 0.35 rad off.
- In the first hairpin of lap 1, only a 0.45 m safety takeover: taking over mid-turn there made the expert crash into
  the yellow barriers.
- Result: the first model to drive 3 laps (4 runs of 5, 14.05–14.6 s, the expert ~14.05 s), though with brief
  3-wheel excursions. DAgger was the biggest single gain of v3.

**The v4.6 DAgger loop on the closed generated_road (2026-11-23):** record, fine-tune, test, and keep the new model
only if it is better on the loop and on roboracingleague_1.

| Round | Recorded | Candidate | Verdict |
|---|---|---|---|
| start | | loop 3/3 laps, 45.60 s, 0 s over the line; roboracingleague_1 3/3 clean | |
| 1 | 8 sessions, 31,048 frames, the model drove 49 %, 645 takeovers | loop 45.02 s, better in bends, but more wobble; roboracingleague_1 **1/3** | rejected (fewer laps) |
| 2 | 8 sessions, 30,772 frames, the model drove 82 %, 252 takeovers | roboracingleague_1 fixed, turns −22 %, but wobble +39 % | rejected (one measure much worse) |
| 3 | stopped during the recording | | |

What it taught, kept in v5.6:
- **Judge takeovers against the line of the expert at the model's own pace.** In round 1, 577 of 645 takeovers came
  from judging the car against **best's** line, which the slower model doesn't drive. And best's line hugs the paint,
  so its hard recoveries grazed it: every 3+-wheels-out frame was expert-driven, never the model. → v5.6 uses the kept
  expert closest to the model's %, with a 0.30 m tolerance.
- **Fine-tuning can make the steering jumpier** (the expert is smoother than the model on straights: 0.012 vs 0.016
  change per frame). → v5.6 uses a short, gentle fine-tune (low learning rate, 2 short epochs) mixed with the original
  data.
- **Accept a new model only if it is better everywhere**, measured live.

The v4.6 loop's data was not reused; v5.6 was recorded from zero.

### Recording ([recording/record_dagger_v5.py](../code/recording/record_dagger_v5.py))

```bash
py -3.13 recording/record_dagger_v5.py --scene warehouse --ckpt v5/checkpoints/v51.pt --v5-pct 3 --sessions 2 --laps 3
```

- **The network drives** (v5.1, at 2, 3 and 4 %), running as one CUDA graph as in the tests.
- **The expert watches**: the kept expert closest to that %.
- **It takes over early:** when the car is > 0.30 m off that expert's line, > 0.3 m/s over its plan, or
  > 0.35 rad off its direction. It hands back once the car is within 0.10 m of the line, at most 0.15 m/s over the
  plan, and at least 1 s later.
  - Early (v3's "prevention" rule): a late takeover, mid-turn in a hairpin, made the expert itself crash.
- **No takeover before the car rolls at 1.5 m/s.** On a standing start, the car sat 0.35 m from a family expert's line;
  the takeover steered hard from standstill and kept the car blocked for 40 s. That session was deleted.
- Every frame records who drove (`dagger_model`) and what the network asked (`model_steer`, `model_pedal`).
- Sessions are saved as `recordings_v5/<track>/<that expert>/dagger_NNN`. Labels (every expert's) and masks are then
  made as for any session (06_labels_targets.md, 07_line_masks.md).

Recorded: **18 sessions**, ~13.7 k frames, 13,602 samples after cleaning, on all 5 tracks.

### Fine-tune ([v5/v56_pipeline.sh](../code/v5/v56_pipeline.sh))

The pipeline:
1. labels and masks of the new sessions;
2. its own tables (`v5/cache_v56`; v5.1's tables untouched);
3. its mask files (the existing ones reused, only the new sessions computed);
4. then:

```bash
py -3.13 v5/train.py --model v56 --name v56 --init v5/checkpoints/v51.pt --lr 5e-5 --warmup-steps 100 \
    --epochs 2 --limit 1500 --dagger-share 0.5 --dagger-focus roboracingleague_1,generated_track,warehouse
```

| Setting | Value | Why |
|---|---|---|
| Start | v5.1's weights | keep everything it already does well; v5.1 itself stays unchanged |
| Learning rate | 5e-5 (v5.1: 3e-4), 100 warm-up steps | a gentle correction, not a retraining |
| Length | 2 epochs × 1,500 batches, ~23 min on the RTX 4060 laptop | |
| DAgger share | 50 % of the draws from DAgger frames | there are only ~14 k of them among 167 k |
| Focus | for each % (2, 3, 4): half of that %'s DAgger draws on its worst tracks (roboracingleague_1, generated_track, warehouse), half on the others | where v5.1 struggled, without forgetting the rest |

### Result

| | v5.1 | v5.6 |
|---|---|---|
| Runs finished (of 35) | 30 | **33** |
| Runs clean (of 35) | 28 | **33** |
| 0 % | 2 / 2 tracks | **4 / 4** |
| 1 % | 3 / 3 | **4 / 4** |
| Mean gap to the expert at 3 % | +2.6 % | +4.5 % |

DAgger at 2–4 % also fixed 0–1 %: generated_track and roboracingleague_1 went from failing to clean. The cost: v5.6 is
more careful, 1–5 % slower than v5.1 at the same %. Its validation numbers are not comparable with the others' (its
validation set includes DAgger sessions).



## v6: training plan

### Topic 1. Training length vs GPU time

### The facts

| | v5.1 (done) | v6 |
|---|---|---|
| Training samples | 160,448 | 1,404,056 (8.7×) |
| Batches per epoch (64 samples) | 2,507 | 21,938 |
| Epochs, steps | 35 epochs = 87,745 steps | ? |
| Time | 11.0 h on 2 × T4 (0.45 s per step, incl. validation) | ~2.7 h per epoch at the same speed |
| Best checkpoint | epoch 33 of 35 (still improving at the end) | |

v5.1's log: `v5/kaggle_out/v51/runs/v51/log.csv`. v5.3 took 12.9 h for 26 epochs (bigger loss), v5 10.3 h.

**Kaggle limits:** a session lasts at most 12 hours; GPU time is about 30 hours per account per week (Kaggle's usual
quota; each account's quota page shows the exact figure).

**Speed is an estimate.** v5 read pre-decoded pixels; v6 decodes PNG pictures on the session's 4 CPUs, and the wider
models (v6, v62) have 1.17 M weights instead of 0.92 M. The real seconds per step will be measured in the first
minutes of the first run.

#### What "35 epochs" would mean now

35 v6 epochs = 768,000 steps ≈ 96 GPU hours per model: more than 3 weeks of one account's quota. So v6 needs a
**step budget**, not an epoch count.

![training length options](img/v6_v6_training_length.png)

| Option | Steps | GPU time (2 GPUs) | Sessions of 12 h | Each sample seen |
|---|---|---|---|---|
| A. Same steps as v5.1 | 88,000 | ~11 h | 1 | 4× |
| B. Two sessions | 192,000 | ~24 h | 2 | 9× |
| C. A full week of one account | 240,000 | ~30 h | 3 (last one shorter) | 11× |

How to read it: v6 has 8.7× more different moments than v5, so each one needs to be seen fewer times. The total
number of steps is what decides how much the network can learn. v5.1 was still improving at its last epoch, which
hints that more steps than v5.1 would help.

#### What changes with any option (technical, not a choice)

v5 counted everything in epochs. With 2.7-hour epochs that no longer works:
- **Warm-up:** v5 warmed up for 2 epochs (5,000 steps). As 2 v6 epochs it would be 44,000 steps, half of option A.
  It becomes **5,000 steps**, as in v5.
- **Learning-rate decay:** it follows the chosen step budget, ending at the last step.
- **Continuing across 12-hour sessions:** v5 stopped after the last whole epoch that fit, so it would lose up to
  2.7 hours per session. v6 saves at **every phase boundary** (every ~1,300 steps, about 10 minutes) and the next
  session continues from there.

#### The second choice: how often to validate

v5 validated and saved a checkpoint every epoch (every 2,507 steps). A full v6 validation is 1,610 batches
(~5 minutes).

| | Every 2,500 steps (as v5) | Cost |
|---|---|---|
| Full validation | 35 points in option A | ~25 % of the training time |
| A fixed quarter of the validation set, full one at the end | 35 points | ~6 % |
| Full validation every 10,000 steps | 9 points in option A | ~6 % |

The best checkpoint is picked from these points, so fewer points means a coarser pick.

#### Direction (2026-12-05): option B, then the best variant gets the remaining compute

Consequence for the learning rate. v5's rate fell smoothly to almost zero at its last step. A run that ended like that
cannot simply be continued: the rate would have to go up again, which first undoes part of what was learned. The
usual fix ("warm-up, stable, decay"):
- the rate stays constant after the warm-up, then falls in a **short final stretch** (the last ~10 % of the steps);
  that gives a finished model at 192,000 steps for the comparison;
- the winner continues from the save made **just before** that fall, at the same constant rate, and falls once
  more at the very end of its extra training.

#### Validation, explained

**What validation is for.** Every few thousand steps the model is scored on moments it never trains on: the 639
validation sessions on 16 roads it never sees (4 "moved" roads: 243 sessions, 57,947 samples; 12 "held-out" roads:
396 sessions, 45,121 samples; all 10 experts). It answers three questions:
1. **Which checkpoint is best** (the one kept and driven).
2. **Which variant is best** (v61 vs v6 vs v62): plan B depends on this.
3. **Is it still improving, or starting to memorise** (training error falls while validation error rises).

**What it costs.** The full set is 103,068 samples = 1,611 batches, about 5 minutes (the network only predicts, no
learning). During that time the GPUs don't train.

![validation options](img/v6_v6_validation_options.png)

The three options over a plan-B run (192,000 steps):

1. **Full validation every 2,500 steps** (as in v5): 76 points, every point on all 639 sessions. **6.3 h** of a ~24 h
   run, a quarter of the GPU time, so plan B would get ~25 % fewer training steps in the same hours.
2. **A fixed quarter every 2,500 steps, the full set at the end**: the quarter is chosen once (160 of the 639
   sessions, spread over all 16 roads, both groups and all 10 experts) and is the same at every point, so the points
   are comparable with each other. 76 points, **1.7 h**. The price: a quarter of the sessions makes each point a bit
   noisier, so two checkpoints that are very close may be ranked the wrong way round. The full set is still run on the
   final checkpoint (and on the best ones if wanted), and that full score is the one used to compare the variants.
3. **The full set every 10,000 steps**: every point is exact, **1.6 h**, but only 19 points. The best checkpoint can
   only be picked every ~1 h 15 min of training; a good moment between two points is lost.

Note: the minutes per validation are estimated from v5; the first run measures them.

#### Decided (2026-12-05)

- **Step budget: option B, 192,000 steps per model**; afterwards the best variant gets the remaining compute.
- **Learning rate: warm-up 5,000 steps, constant, a fall over the last ~10 %** (the winner continues from the save
  made before the fall).
- **Validation: option 3, the full set every 10,000 steps** (19 points per run).
- Saves at every phase boundary so the next 12-hour session continues without losing time.

### Topic 2 reopened (2026-12-05): the v6 variants are not settled; aim at 4-5 variants

### What failed in v5.1 on new roads (the problems v6 must solve)

Sources: donkey-v5/docs/17_explainability.md (17.4b-e) and 18_new_roads.md.

| # | Problem | Evidence |
|---|---|---|
| P1 | **The vision is tuned to the 5 tracks.** On new looks the position error is 4-7× the tracks' and the heading error 3-5×, at every stage from the CNN on; freezing the CNN and retraining the rest on new roads doesn't fix it | studies 5 and 8; investigation 1 (only 24 % of the near line pieces found) |
| P2 | **It reads its speed 26 % too low** on new roads (about 1 m/s), because it judges speed from the horizon (5× more than from the road under the car) | 17.4c; study 2 (−1.08 m/s) |
| P3 | **It never brakes on new roads** (0 % of frames vs the expert's 19 %), but brakes normally on its own tracks: a hint it brakes at memorised places | study 2 |
| P4 | **It knows which place it is,** right up to the heads (99.5 % on its tracks): a shortcut | study 6 |
| P5 | Both halves fail: the expert steering or the expert pedal alone fixes only ~half the laps | study 1 |
| P6 | Hard braking in fast corners can slide (with the recording camera) | v6_car_model.md section 8 |

What v6 already does about them, whatever the variant: **82 different training roads** with their own looks (P1, P4),
the 5 tracks never trained on, **validation on 16 roads never trained on** (P4: memorising places can't score there),
braking weighted 3× and the 0.5 s before it 2× (P3).

#### Candidate changes

| Change | Aims at | Cost | Evidence / risk |
|---|---|---|---|
| **A. Full-strength picture changes, strongest outside the road** (the masks give the road) | P1, P2 (the horizon stops being a reliable cue) | settings only | Grigsby & Qi 2020, Zhao 2024; v5 halved them only because it was tested on its training tracks |
| **B. Measured speed as an input** (the car's speed from the telemetry) | P2, P3 | small model change | lab 15.3: speed cuts the pedal error 38 % and doesn't change steering; it is the car's state, not its last command, so not the copycat shortcut (15.4) |
| **C. Wider image CNN** (the old "v6") | P1 | none extra | more capacity for 82 looks |
| **D. Start from v5.1's weights** (the old "v6.2") | speed of learning | none | may also carry v5.1's track habits (P4) |
| **E. Pretrained "eyes"** (DINOv2-small, frozen) | P1 | a new model; needs a check first | 2026 driving studies: pretrained features shrink the unseen-city gap. Risks: 14-px squares vs our 1-3 px far lines; speed on the RTX 4060 (limit a few ms). Needs an install (torch hub weights) |
| **F. Steer from the predicted road map** | P1 | big new model | ChauffeurNet-style; if the map is wrong, the steering is too |
| At driving time, for any variant: plan blending (2.7), checkpoint averaging (2.8) | P5 | no training | can be tried after |
| Later: DAgger rounds on the generated roads (2.5) | P5 | needs the first models | v5.6: 30 → 33 of 35 |

#### Budget

Plan B is ~26 GPU hours per variant; 4 accounts × ~30 h a week = **4 variants per week**. A 5th variant means a second
week (or shorter runs for all, which weakens every comparison).

#### Status of the candidates (2026-12-05)

| Candidate | Status |
|---|---|
| Base: v5.1's network from scratch, strong road-aware picture changes | proposed |
| Control: the base with v5's light picture changes | proposed (measures the picture changes) |
| C. Wider CNN | **kept for a variant** |
| E. Pretrained eyes (DINOv2 or an alternative: ResNet-18 / EfficientNet-B0 / MobileNetV3, DINOv3 ConvNeXt, CLIP/SigLIP, R3M / VC-1, PPGeo, ACO, lane detectors, road segmentation / depth nets, openpilot, or our own mask pretraining) | needs a feasibility check (speed in the loop, thin lines) and a download |
| F. Steering from the predicted road map | not discussed yet |
| B. Measured speed as input | **parked**: speed telemetry is probably not available on race day; maybe later |
| D. Start from v5.1's weights | **dropped** (training it on the PC is not possible: the pictures are only on Kaggle) |
| Plan blending at driving time | **rejected** |
| Checkpoint averaging | **after training**, from the saved checkpoints; not a training variant |

#### The variants (2026-12-05)

| | Network | Changes | Picture changes and noise |
|---|---|---|---|
| **v6.0** | wider image CNN (1.17 M), from scratch | none | the common v6 settings (to be decided) |
| **v6.1** | v5.1's network (0.92 M), from scratch | none | the common v6 settings |
| **v6.2** | wider image CNN, from scratch | a side head on attention layer 1 (position + heading) and token dropout (17.4d), the speed target's weight 0.5 -> 1.0 (17.4c), an "anti-place" penalty on the shared features (domain-adversarial, study 6; ramped up from 0; checked on the PC first) | the common v6 settings |
| **v6.3** | as v6.0 | none | **v5's light settings** (the control) |

Not in this round: the pretrained eyes (E), the motion CNN fed with picture differences (17.4c), the measured speed
input (parked). Rejected: steering from the road map, plan blending. The convolution padding is **kept** (the top-row
band costs 2.6 % of the attention and nothing measured; mirror padding would put fake line pieces at the bottom corners
where the near lines leave the picture).

### Topic 4. Data: main vs extra recordings

### What the two sets are (v6_recording.md)

| | Main | Extra | Top-up |
|---|---|---|---|
| Training samples | 1,061,000 (75.6 %) | 334,000 (23.8 %) | 7,000 (0.5 %) |
| Sessions | 5,177 | 2,837 | 197 |
| Roads, experts | 82, all 10 | the same 82, all 10 | |
| Kinds (share of its samples) | clean 34 %, noise 26 %, edge 15 %, fast 13 %, start 12 % | clean 42 %, **edge 33 %**, fast 13 %, start 12 %, **no noise** | fast 100 % |
| What it adds | everything, incl. the "noise" kind (small pushes off the line) | **edge recoveries in bends** (0.5 < \|curvature\| ≤ 1.0 per m): the main set only pushed the car to an edge on fairly straight road | fast situations missing from some roads |

#### How training draws samples today (v5's rule, in build.py)

- Every training road gets the **same total weight** (1/82).
- Inside a road, each moment sits in a "cell": 1 m of lap position × 0.2 m/s of speed above the planned speed. A moment
  is drawn with weight 1 / √(number of moments in its cell): rare situations (a spot of the lap at an unusual speed)
  are drawn more, common ones less.
- Main and extra are **not** weighted separately: extra gets what this rule gives it.

![samples vs what training draws](img/v6_v6_sampling_shares.png)

Result: extra is **21 %** of what training draws (24 % of the samples).

**A side effect, found while checking:** the **standing starts are 12 % of the samples but 33 % of what training
draws** (2.8×), and the clean laps 36 % → 23 %. A start is slow, far below the planned speed, so it falls in rare cells
and gets a large weight. That belongs to the next topic (balance), but it is large.

### Topic 5. Frame weights (how much each moment counts in the loss)

Today (v5's values, `settings.W_BRAKE, W_BEFORE, W_FAST`; data.py): a moment where the driving expert brakes
(pedal < 0) counts **×3**, the 0.5 s before a brake **×2**, and every moment of the "fast" kind **×2** on top. Measured
on what training now draws (the new kind shares):

| Moments | Share drawn | Share of the learning signal |
|---|---|---|
| braking | 2.3 % | 6.4 % |
| 0.5 s before braking | 2.6 % | 4.6 % |
| neither | 95.0 % | 89.0 % |
| fast kind | 15.0 % | **25.8 %** |

Per kind, drawn → learning signal: clean 30 → 26, noise 30 → 26, edge 15 → 13, start 10 → 9, **fast 15 → 26**.

**Finding 1: the fast kind is counted twice now.** v5 doubled it because fast was under-drawn (it was 8.8 % of the
draws before this week's fix). Now it is drawn at its agreed 15 % *and* doubled, so it weighs as much as clean or noise
in the learning (26 %). With ×1 it would be 15 %, the agreed share.

**Finding 2: braking is rare and mostly light.** The expert brakes on 2.3 % of the drawn moments; the median braking
pedal is −0.07, and only 5 % of braking moments press harder than −0.5. Even at ×3 braking is 6.4 % of the signal.
v5.1's failure on new roads was never braking (study 2), but that came mostly from reading its speed too low (it
believed it was slow), not from the weight.

| Weights (brake / before / fast) | Braking | Before | Fast kind | Mean weight |
|---|---|---|---|---|
| ×3 / ×2 / ×2 (today, v5) | 6.4 % | 4.6 % | 25.8 % | 1.23 |
| ×3 / ×2 / ×1 | 6.5 % | 4.9 % | 14.8 % | 1.07 |
| ×5 / ×3 / ×1 | 10.1 % | 6.9 % | 14.6 % | 1.15 |
| ×8 / ×4 / ×1 | 14.9 % | 8.5 % | 14.4 % | 1.24 |

Risk of a high braking weight: the model learns to brake too often or too early (slower laps), and light braking
labels (−0.07) are close to "lift off" so a heavy weight amplifies small label noise.

**Decided (2026-12-05): brake ×3, before ×2, fast ×1.** Fast is drawn at its agreed 15 %, so no second boost
(learning signal: fast 14.8 %, braking 6.5 %, before 4.9 %). Braking stays at v5's weight: with it v5.1 braked on 12.2 %
of frames on its tracks vs the expert's 12.9 %, so the weight was right; the failure on new roads was the speed misread,
which the picture changes and v6.2's speed weight address. If braking fails in the drive tests, the next step is a
targeted weight on firm braking only.

### Topic 6. The safe expert's share

How a sample trains the experts (decided earlier, v5's rule + the safe rule): a sample driven by expert X trains the
outputs of **every expert within ±2 % of X** (3.5 experts on average), and the loss **averages each sample over those
experts** (`loss.py`: `per = near / near.sum`), so a sample gives each of them a share of its weight. The **safe
expert is outside the % scale**: its samples train only the safe output, which therefore gets their full weight.

Share of the learning signal per expert output (on what training now draws):

| best | smooth1 | smooth2 | smooth3 | smooth4 | smooth5 | smooth6 | smooth7 | smooth8 | safe |
|---|---|---|---|---|---|---|---|---|---|
| 8.7 | 11.3 | 11.0 | 10.4 | 9.5 | 9.9 | 10.6 | 10.6 | 8.0 | **10.2** |

**Decided (2026-12-05): keep it (×1).** The safe expert drives 10.2 % of the samples (with the agreed kind mix) and
gets 10.2 % of the signal, like the others. (A first count without the per-sample averaging wrongly gave 2.9 % and a
×3 weight was set; with the averaging ×3 would have made safe 25.5 %. Reverted; `settings.W_SAFE = 1.0`.)

### Topic 7. Holding out an expert

**Decided (2026-12-05): no expert is held out.** Every expert trains on every training road
(`HOLD_SLOT` stays unset, as it is).

### Topic 8. How validation is reported

The 16 validation roads are never trained on, in two groups:

| Group | Roads | Sessions | Samples | How they were recorded |
|---|---|---|---|---|
| **moved** | 4 | 243 | 57,947 (56 %) | as training roads (full size, with the noise kind), then moved to validation |
| **held-out** | 12 | 396 | 45,121 (44 %) | as validation roads (smaller: 1 clean lap per expert, events at half the main split, no noise) |

Today (trainer.py): the **best checkpoint is picked by one combined score over all validation samples** (`val_drive`),
so the 4 moved roads weigh 56 % of it; the log and the curves also show steering / pedal errors per group and for the
safe expert. The drive tests decide at the end anyway; this number picks the checkpoint kept from each run and gives
the first comparison of the variants.

Options for the number that picks:
1. **Keep the combined score** (the moved roads weigh 56 %, through their sample count).
2. **Every road counts the same** (each of the 16 roads 1/16): no road weighs more because more was recorded there.
3. **Held-out roads only** (12 roads); the moved roads are shown but don't pick.

**Decided (2026-12-05): option 2, every validation road counts the same.** `trainer.evaluate` computes
`val_drive_roads`: per road, the loss's own steering / pedal error with the loss's weights (each sample averaged over its
nearby experts, the frame weights), then the mean over the 16 roads. The best checkpoint is picked by it; the combined
score and the per-group errors (held-out, moved, safe) stay in the log and the curves. PC check: with one validation
road the two scores are equal (0.0740 = 0.0740), as they must be.

### Topic 9. Drive tests after training

**Tool:** `v6/drive_v6.py` (v5's test with a v6 road and its look installed; same scoring). It drives v5 models; for v6
it needs the mode input (safe = 1) and the v6 networks: a small adaptation.

**Measures (kept intuitive):** laps finished of 3, the best lap time (and its gap to the expert's lap at the same %),
seconds with 3+ wheels over the line; plus one braking check: where the expert brakes on that road, does the model
brake too (share of the expert's braking spots).

**Stage 1, picking the variant: the 16 validation roads** (never trained on: gtrack2, mix8, mix9, mix12, mix18, mix26,
mix38, mix46, mix60, mix62, mix63, mix71, rrl3, tight1, warehouse3, warren3). The 5 original tracks are not used to
choose (research 2.6: tuning on them slowly fits them, and the final number stops meaning "unseen").
- A lap of a generated road takes ~8-15 s, so a 3-lap run with its setup is ~1 minute.
- 16 roads × 4 settings (for example best 0 %, 4 %, 8 %, safe mode) = 64 runs = ~1 hour per model on one simulator;
  4 variants ≈ 4 h, ~1.5 h with 3 simulators in parallel.

**Stage 2, the final score: the 5 original tracks** (roboracingleague_1, generated_track, warren, warehouse,
mini_monaco), only for the chosen model (or the top 2), at the same settings.

To decide:
1. **Which settings** to drive (which %, and the safe mode).
2. **Runs per setting:** 1, or 3 to smooth out luck (3× the time).
3. **The rule that picks the winner:** for example most laps finished, then fewest seconds over the line, then lap time.
4. **How many go to the final:** the winner only, or the top 2.

**Decided (2026-12-05):**
- **Final test (stage 2): all 5 tracks, every % (0-8) and the safe mode, once, on the final model** (after the
  winner's extra training): 10 settings × 5 tracks = 50 runs, ~1 hour. Stage 1 (the 16 validation roads) after every
  variant's training.
- **The safe mode has no %.** Until now the safe output got its own measured % (7.9-11.4 % depending on the road) with
  mode 1. Now, when mode = 1 the % input is always 0 (`data.py`, `pct_in[:, SAFE_SLOT] = 0`): safe mode is one setting
  on every road. The other experts' % and the neighbour rule are unchanged. At driving time safe mode = mode 1, % 0.
- **Stage 1 (2026-12-05):** the 16 validation roads at % 0, 2, 4, 6, 8 and
  the safe mode, 1 run each (96 runs, ~1.5 h per model). **The winner is picked from these runs**; the results are discussed after
  training.


### Before launch: the data speed on Kaggle (2026-12-05)

The Kaggle CPU check (real inputs) delivered only one batch every ~2.6 s with 3 workers. Profile on a Kaggle CPU, one
process, per batch (226 pictures): decoding 1.54 s (6.8 ms per picture), **line masks 1.17 s, grid masks 1.06 s** (random
reads from the attached mask packs), boxes 0.01 s; on the PC's local disk the masks cost 0.01 s.

Fix (data.py, trainer.py): the 3 mask packs (~30 GB) are copied to the local disk at the start (`V6_MASK_TMP`); to stay
under the ~81 GB the session may keep, a phase trains on **one** mixed bundle (each is a random mix of 79-82 of the 82
training roads) while the next is copied, and the validation bundles v0 / v1 are brought in only to validate, at the
first phase end after every 10,000 steps (so every 10,000-11,300 steps). Disk at most ~68 GB. The last batch of a phase
is handed to the trainer only once the loader's workers have exited, so a bundle deleted for a validation really frees
its space. PC test: validations at phase ends, a stop + resume bit-identical (max difference 0.0).
Expected speed: decoding ~0.4-0.5 s per step over 4 CPUs, close to the GPU step: plan B ~27 h per model instead of 24.

### Launch (2026-12-05 20:33) and the 25-hour deliverable

Launched on 2026-12-05 on four Kaggle accounts, one per variant.
(`kaggle/launch_v6.py chain`, log `DonkeySim/mask_work/v6chain.log`). v6.2 and v6.3 started at once; v6.0 and v6.1
queued (Kaggle GPU queue; the first account showed 29 h 59 m of 30 h GPU left).

Measured on Kaggle (v6.2's first session): **~0.65-0.7 s per step** (some stretches ~1 s while the next bundle copies),
startup ~27 min per session (mask copy 2.5 min, tables and sample lists ~18 min, the first bundle).

**Decided (2026-12-05): a finished model at ~25 GPU hours per run, then continue.** The budget becomes
**110,000 steps** (~21.5 h of training + startups + validations ≈ 25 h): constant learning rate, the fall over steps
99,000-110,000, the save before the fall (`pre_decay.pt`, `state_pre_decay.pt`) kept for continuing later with a bigger
budget. Applied through the notebook template (`--steps 110000`) for every session pushed from now on; the first
sessions already pushed say 192,000, which changes nothing before step 99,000 (the rate is constant until the fall).
Side effect, v6.2 only: the anti-place strength ramps over the budget, so from session 2 on it follows the 110,000
ramp (a small step up at the session change).
