# Research and references

## v5: research

### 16.1 Several experts with different styles (the speed dial)

| Finding | Source |
|---|---|
| Plain behaviour cloning **averages** the experts: experts passing an obstacle left or right gave a learner that drove into it | Ke et al., *Imitation Learning as f-Divergence Minimization* ([arXiv](https://arxiv.org/pdf/1905.12888)) |
| A regression loss (L2, Huber) pulls toward the average of the valid behaviours | GEMINUS ([arXiv](https://arxiv.org/html/2507.14456v4)) |
| The usual fix: **tell the model which style** (an extra input); one network then drives each style cleanly | MultiGAIL ([arXiv](https://ar5iv.labs.arxiv.org/html/2308.07598)); Burn-in demonstrations ([arXiv](https://arxiv.org/pdf/1710.05090)); Mixed behaviours ([arXiv](https://arxiv.org/pdf/1903.10304)) |
| Style labels should be **given**, not discovered | BC-PMI ([arXiv](https://arxiv.org/html/2410.15910v2)) |
| Conditioning works in driving: branched heads 88 % in the training town vs 20 % unconditioned | Codevilla et al., *Conditional Imitation Learning* ([arXiv](https://arxiv.org/pdf/1710.02410)) |
| A model can latch onto a signal that merely correlates with the action, and fail when the correlation breaks | de Haan et al., *Causal Confusion in Imitation Learning* ([arXiv](https://arxiv.org/abs/1905.11979)) |
| Models follow their condition, but poorly far from what the data covers for that situation → every % on every kind of frame | Paster et al. 2022 ([arXiv](https://arxiv.org/pdf/2205.15967)) |
| FiLM conditioning | Perez et al. 2018 ([arXiv](https://arxiv.org/pdf/1709.07871)); RT-1 ([arXiv](https://arxiv.org/pdf/2212.06817)) |

**For v5:** the measured % is given as an input; every expert labels every frame; the % enters the heads.

### 16.2 Recovery data: does it teach the car to go out?

| Finding | Source |
|---|---|
| **DART:** noise added to the expert's commands while recording; the label is the expert's clean command. +62 % over plain behaviour cloning. Noise sized to the trained model's own errors | Laskey et al., CoRL 2017 ([arXiv](https://arxiv.org/abs/1703.09327)) |
| **CARLA:** 12 minutes of noisy driving out of 2 hours "dramatically improves" driving; without it 88 % → 56 % | Codevilla et al. 2018 |
| **PilotNet:** shifted / rotated views labelled with a steering that brings the car back; "otherwise the car will slowly drift off the road" | Bojarski et al. 2016 ([arXiv](https://arxiv.org/abs/1604.07316)) |
| **ChauffeurNet:** pure imitation of 30 million examples failed; synthesised bad situations + losses that penalise them let the car recover | Bansal et al. 2018 ([arXiv](https://arxiv.org/abs/1812.03079)) |
| **DAgger:** the trained model drives, the expert labels the states it reaches; error grows linearly instead of quadratically with time | Ross, Gordon, Bagnell 2011 ([arXiv](https://arxiv.org/abs/1011.0686)) |

**What makes it safe in every one:** the label is the **expert's corrective command**, never the command that pushed
the car out. v5's noise: ~29 % of frames pushed (CARLA100: 10 % of actions).

### 16.3 Is a smoother expert easier to learn?

| Finding | Source |
|---|---|
| A **smoothed** MPC expert is learned from fewer samples and imitated better than a hard-limit one, whose command jumps with the state | Pfrommer et al., CDC 2024 ([arXiv](https://arxiv.org/pdf/2306.01914)) |
| Rough, corrective demonstrations raise the error floor and give hesitant, averaged behaviour | RINSE ([arXiv](https://arxiv.org/html/2604.23000v1)) |
| But smoothness alone doesn't stop compounding errors; the escapes are coverage, action chunking, or stochastic policies | Simchowitz, Pfrommer, Jadbabaie, COLT 2025 ([arXiv](https://arxiv.org/pdf/2503.09722)) |

**For v5:** the smooth racers (smooth in lap time *and* similar situations → similar commands), plus coverage (noise,
recoveries, DAgger) and the 1.5 s plan target.

### 16.4 Histories and the copycat problem

| Finding | Source |
|---|---|
| With observation histories, behaviour cloning learns to repeat its past action ("copycat"); remedy: history dropout | Wen et al., NeurIPS 2020 ([paper](https://papers.nips.cc/paper_files/paper/2020/file/1b113258af3968aaf3969ca67e744ff8-Paper.pdf), [arXiv](https://arxiv.org/abs/2010.14876)) |
| The inertia problem: one frame can't show speed; a speed head helps | Codevilla et al., *Exploring the Limitations of Behavior Cloning* (CILRS), ICCV 2019 ([arXiv](https://arxiv.org/pdf/1904.08980)) |
| Follow-ups on copycats and single frame vs history | [2207.09705](https://arxiv.org/pdf/2207.09705.pdf), [2407.06546](https://arxiv.org/pdf/2407.06546), [2511.19011](https://arxiv.org/pdf/2511.19011) |
| Offline prediction error is not necessarily correlated with driving quality | Codevilla et al., *On Offline Evaluation of Vision-based Driving Models*, ECCV 2018 |
| Behaviour cloning models have high variance and overfit their training towns | Codevilla et al. 2019 |

### 16.5 Perception, augmentation, architecture

| Idea | Source |
|---|---|
| Protect the task pixels, change the rest | TLDA ([arXiv](https://arxiv.org/abs/2202.09982)) |
| Removing texture makes networks rely on shape | Geirhos et al. 2019 ([arXiv](https://arxiv.org/abs/1811.12231)) |
| Colour and texture need different changes; random convolution | Lee et al. 2020 ([arXiv](https://arxiv.org/abs/1910.05396)) |
| Keep clean pictures in training; photo backgrounds | SODA ([arXiv](https://arxiv.org/abs/2011.13389)), SVEA ([arXiv](https://arxiv.org/abs/2107.00644)) |
| Backgrounds are a shortcut | Xiao et al. 2021 ([arXiv](https://arxiv.org/abs/2006.09994)) |
| Cutout / Random Erasing | DeVries & Taylor 2017 ([arXiv](https://arxiv.org/abs/1708.04552)); Zhong et al. 2020 ([arXiv](https://arxiv.org/abs/1708.04896)) |
| Domain randomisation for driving | ROADS, CVPRW 2019; *Quantifying the use of domain randomization* |
| Vision Transformers need far more data than CNNs from scratch | Dosovitskiy et al. 2020 |
| Residual networks; the degradation problem | He et al. 2015 |
| Position embeddings: 1D, 2D and relative within 0.1 % | ViT appendix; Wu et al. 2021 ([arXiv](https://arxiv.org/pdf/2107.14222v1.pdf)) |
| Scaled tanh 1.7159 · tanh(2x/3) | LeCun et al., *Efficient BackProp*, 1998 |
| Multi-task loss weighting | Kendall et al. 2018; GradNorm (Chen et al. 2018) |
| Epoch-wise double descent | Nakkiran et al. 2019 |
| Action chunking (ACT) | Zhao et al. 2023 |

### 16.6 What Donkey Car racers did

| Finding | Source |
|---|---|
| Pixmoving hackathon 2019: the winner used a **baseline model on a carefully collected dataset**; stacked frames, an LSTM and RL pre-training gave no significant gain; "all the significant improvements came from the dataset" | [Felix Yu](https://flyyufelix.github.io/2019/06/04/pixmoving-hackathon.html) |
| DIYRobocars 2017: the drive loop should run at 15 Hz or more; clean the data; collect more where the autopilot fails; recovery data | [DIYRobocars](https://www.diyrobocars.com/2017/01/24/post-race-analysis-one-track-and-two-different-kinds-of-cars/) |
| The Donkey simulator with a VAE + SAC (reinforcement learning) | Raffin & Sokolkov 2019, *Learning to Drive Smoothly in Minutes* |
| Donkey Car's default model: one 120 × 160 picture | [docs.donkeycar.com](https://docs.donkeycar.com/parts/keras/) |

### 16.7 Optimal control (the expert)

| Tool / idea | Source |
|---|---|
| Nonlinear optimisation | CasADi ([casadi.org](https://web.casadi.org/)) with IPOPT |
| Minimum-time lap in curvilinear (Frenet) coordinates, friction circle | standard in racing-line optimisation |
| Sampling MPC (MPPI) | Williams et al. 2016 |

## res: research report
*Written 2026-11-04, after v3 run 2 (DAgger data) and run 3 (paused at epoch 20).
Goal reminder: drive from the camera only, as fast as possible; qualification = 3 laps with at most 2 wheels out.*

---

### 1. The short answer

| question | answer |
|---|---|
| Did we work on the right thing? | **Mostly yes.** The data was the problem, and the data work produced the only big jump: run 1 drove 0 laps, run 2 and run 3 drive 3 laps at 14.2–14.5 s (the expert drives 14.05 s). |
| What held us back most? | **(1) We picked models with numbers that don't predict driving.** **(2) We copy a line that has no safety margin**, so even a near-perfect copy fails qualification now and then. |
| Did we overcomplicate it? | **Yes, on the model and the targets; no, on the data.** The network, the 26 extra targets, the 384 px 8-frame input were never compared with anything simpler. None of our failures comes from the model being too small, and the size makes each experiment take ~6 h, so we ran few of them. |
| Biggest process lesson | **Change one thing per run, and look at the data before training.** Run 1 → run 2 changed 5 things at once, and twice we trained on data we had not looked at. |

Where we stand: the best models (run 2 epoch 15, run 3 epoch 15) complete 3 laps in most runs; they fail
qualification only by short 3-wheel excursions (0.15–0.65 s) at **two places: the S-bend at ~11 m and ~35 m.**

---

### 2. What we did well

### 2.1 Clean expert labels, and a safer car for the risky data
Every label comes from the real expert, computed from the car's true state; when we disturbed the car, a safer
expert drove it but the real expert still labelled it. This is the idea behind **DART** (Laskey et al., 2017):
inject noise while collecting, keep the expert's correct labels, and the model learns to recover.
Our noise, fast, focus and edge sessions are all versions of this.

#### 2.2 DAgger: the step that made the car finish laps
**DAgger** (Ross et al., 2011) records the states *the model's own driving* creates and labels them with the expert.
The theory says this keeps the error growing linearly with time instead of quadratically. Our results agree:

| | data | laps completed (best checkpoint) |
|---|---|---|
| run 1 | expert + disturbance data | 0 (always off at 26–29 m) |
| run 2 | + 25 DAgger sessions | 3 laps in 4 of 5 runs |

(Run 2 also changed four other things, see 3.3, so this is strong evidence, not proof.)

#### 2.3 Inspecting and cleaning the data, eventually
The best catches of the project were made by looking at the data: two cars on one track, the expert crashing into
the yellow barriers after a mid-hairpin handover, laggy sessions from overloaded parallel simulators. The "whole
incident" cleaning rule now leaves 0 stuck, 0 three-wheels-out and 0 near-standstill frames in training.

#### 2.4 Speed from the frames
v1/v2 could not tell how fast the car was going, so they braked late. Feeding 8 frames (t … t−10) fixed it: the
model's own speed estimate is within ~0.1 m/s on corner approaches, and every v3 checkpoint brakes at the right
point. (It is still wrong when the car is unusually slow: it thought 2.8 m/s at 1.4 m/s.)

#### 2.5 Testing by driving, and the tooling around it
We test in closed loop (the model actually drives), log what the model *believes* (its speed and plan
estimates) next to the truth, and training can stop and resume exactly. These made every diagnosis in this
report possible.

---

### 3. What we did not do well

### 3.1 We chose models with numbers that do not predict driving
![validation error vs driving](img/res_research_val_vs_driving.png)

Validation error improves steadily to epoch 40 (left), but driving peaks around **epochs 10–15** and then gets
worse (right). This is a known result: **offline prediction error is not necessarily correlated with driving
quality** (Codevilla et al., 2018); two models with the same error can drive very differently.

We made it worse in two ways:
- **We saved "best validation" models** and, in run 2, lost the epoch-35 model that drove 3 laps because its
  validation was not a new best (fixed now: every tested model is kept).
- **Our driving score was misleading.** "Metres before the first 3-wheels-out" gave epoch 15 a score of 11.5 m
  although it drove 3 full laps (one 0.3 s excursion at 11 m ends the count), and ranked epoch 40 higher.
  And **2 runs per test is too few**: epoch 40 drove 71 m in one training test, then 0 laps in 5 runs.

#### 3.2 We imitate a line that has no safety margin
This is the most important finding of this review. The expert drives the **minimum-time line**, which uses the
track up to the limit. On the expert's own clean laps:

| place | expert's widest offset | frames with 2 wheels out | frames with 3+ out |
|---|---|---|---|
| S-bend, 10–12 m | 0.50 m | 39 % | 0 % |
| 34–36.5 m | **0.64 m** | 38 % | **1.2 %** |
| whole lap | | 10 % | 2 of 50 laps had 3+ out |

The third wheel crosses the line at about 0.58 m. So at 35 m **the expert itself sometimes fails qualification**,
and at 11 m it has 2 wheels out 39 % of the time. Any copying error pushes the car over: at the S-bend our best
model runs only 0.15 m wider than the expert. **The two places where our best models still fail are exactly the
two places where the expert has no margin.** We optimised for lap time; qualification asks for margin first.

#### 3.3 We changed many things at once, and my guesses were often wrong
Run 1 → run 2 changed the data (DAgger), the cleaning, the braking weights, the number of epochs and the
validation. When run 2 failed at 29 m, the stronger braking weights were suspected. **Run 3, which
changed only that, disproved the guess**: it fails at the same corner after epoch 20. Earlier guesses
(e.g. about speed estimation tools) also needed experiments to correct. One controlled change per run is slower
per run but faster overall, because each run answers a question.

#### 3.4 Process mistakes that cost hours
| mistake | cost | lesson |
|---|---|---|
| two recorders on one simulator (cars saw each other) | a full recording deleted | lock file per port (done) |
| 3 simulators + 3 models in parallel | lagged sessions deleted | 2 in parallel max; check latency per session |
| analysis scripts during recording | 4.5 s freeze in all sims | nothing heavy while recording |
| trained before inspecting new data (barrier crashes) | a training start thrown away | inspect every new kind first |
| GPU memory fragmentation | 40 min stall | free cache per chunk; log peak memory (done) |

#### 3.5 A risk we never tested: the "copycat" problem
With a history of frames, a model can learn to **repeat what it was just doing** instead of reacting to the road,
because the past frames reveal the past action, and expert actions change slowly. This is called causal confusion
(de Haan et al., 2019) or the copycat problem (Wen et al., 2020); more input history can make a cloned policy
*worse*. Our failure at 29 m ("keeps steering into the turn while the expert unwinds") would fit, but we have not
tested it. It is a hypothesis, not a finding.

---

### 4. Did we overcomplicate it?

| part | what we built | simple reference | measured benefit? |
|---|---|---|---|
| input | 8 frames × 294×384 (24 channels) | DonkeyCar default: one 120×160 image; NVIDIA PilotNet: 66×200 | frames: yes (speed). Resolution: never compared in driving |
| network | 7 residual convs + 2-layer transformer + heads, 698 k weights | PilotNet ~250 k weights drove real roads | never compared |
| targets | steer, pedal + speed, plan speed + 26 extra + a line mask | steer + pedal | never compared |
| sampling / weights | balanced cells, braking ×3, 10 loss weights, EMA | plain shuffling, one loss | braking weight: no effect found (run 3) |
| data kinds | 8 kinds incl. DAgger | expert laps + recoveries | **yes**: DAgger, recoveries |

**Verdict:** each part came from a reasonable idea or paper, but we added them together and never measured them one
by one, so we cannot say which ones carry weight. Meanwhile **none of our failures points at the model**: the
failures are about which states the data covers (fixed by DAgger), how we pick checkpoints, and the margin of the
line. The cost of the complexity is real: an epoch takes ~7.5 min, a run ~5–6 h, so in two days we could test
only a handful of ideas. A model half the size at a lower resolution would allow 2–3 experiments per night, and
would be much easier to explain in an interview.

What was *not* overcomplicated: the data collection. The extra kinds of data are exactly where the gains came from.

---

### References

- Ross, Gordon, Bagnell (2011). *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online
  Learning* (DAgger). [arXiv:1011.0686](https://arxiv.org/abs/1011.0686)
- Laskey et al. (2017). *DART: Noise Injection for Robust Imitation Learning*. [arXiv:1703.09327](https://arxiv.org/abs/1703.09327)
- Bojarski et al. (2016). *End to End Learning for Self-Driving Cars* (NVIDIA PilotNet; recovery data from shifted
  cameras). [arXiv:1604.07316](https://arxiv.org/abs/1604.07316)
- Codevilla et al. (2018). *On Offline Evaluation of Vision-based Driving Models*. [ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/html/Felipe_Codevilla_On_Offline_Evaluation_ECCV_2018_paper.html)
- Codevilla et al. (2019). *Exploring the Limitations of Behavior Cloning for Autonomous Driving* (dataset bias,
  overfitting, high variance). [arXiv:1904.08980](https://arxiv.org/abs/1904.08980)
- de Haan, Jayaraman, Levine (2019). *Causal Confusion in Imitation Learning*. [arXiv:1905.11979](https://arxiv.org/abs/1905.11979)
- Wen et al. (2020). *Fighting Copycat Agents in Behavioral Cloning from Observation Histories*. [arXiv:2010.14876](https://arxiv.org/abs/2010.14876)
- Bansal et al. (2018). *ChauffeurNet: Learning to Drive by Imitating the Best and Synthesizing the Worst*
  (plain cloning is not enough; synthesised perturbations). [arXiv:1812.03079](https://arxiv.org/abs/1812.03079)
- DonkeyCar Keras parts (default `KerasLinear`, input 120×160×3). [docs.donkeycar.com](https://docs.donkeycar.com/parts/keras/)
- Raffin, Sokolkov (2019). *Learning to Drive Smoothly in Minutes* (Donkey simulator, VAE + SAC).
  [project page](https://araffin.github.io/project/learning-to-drive)

## res: research experts and recovery
Two questions for v5's data: (1) can the model learn from 3–4 experts with different driving styles? (2) do
"car in trouble, expert recovers" frames teach the model to leave the road?

### 1. Several experts with different styles

| Finding | Source |
|---|---|
| Plain behaviour cloning **averages** the experts: experts passing an obstacle left or right gave a learner that drove into it | [Ke et al., Imitation Learning as f-Divergence Minimization](https://arxiv.org/pdf/1905.12888) |
| A regression loss (L2, and our Huber) treats the answer as one bump, so it pulls toward the average of the valid behaviours | [GEMINUS](https://arxiv.org/html/2507.14456v4) |
| The usual fix: **tell the model which style** (an extra input), one network then drives each style cleanly | [MultiGAIL, game personas](https://ar5iv.labs.arxiv.org/html/2308.07598), [Burn-in demonstrations](https://arxiv.org/pdf/1710.05090), [Mixed behaviours](https://arxiv.org/pdf/1903.10304) |
| Style labels should be **given**, not discovered: unsupervised style discovery gives uncontrolled styles | [BC-PMI](https://arxiv.org/html/2410.15910v2) |
| Other fixes: mixture outputs (several possible answers + their probabilities) or mixture-of-experts heads; choosing the number of answers is hard | [MDN for highway driving](https://arxiv.org/html/2310.02477v2), [MoDE, AAAI 2022](https://ojs.aaai.org/index.php/AAAI/article/view/20000), [Ohn-Bar et al., CVPR 2020](https://www.cvlibs.net/publications/Ohn-Bar2020CVPR.pdf) |
| Conditioning works in driving: CARLA's branched model (one branch per command) 88% vs 56% without its key data ingredient | [Codevilla et al., Conditional Imitation Learning](https://arxiv.org/pdf/1710.02410) |

**For us:** our 3 paces are already 3 experts with a style input (P2 heads / P3 / P4). More experts = the same
mechanism with more values. Mixed without a style input, they'd be averaged.

### 2. Recovery data: does it teach the car to go out?

| Finding | Source |
|---|---|
| **DART:** noise is added to the expert's commands while recording, so the car drifts; the label is the expert's own (clean) command, which shows how to recover. +62% over plain behaviour cloning on grasping | [Laskey et al., DART, CoRL 2017](https://arxiv.org/abs/1703.09327) |
| The noise level is tuned to the size of the trained model's own errors | same |
| **CARLA:** 12 minutes of noisy driving out of 2 hours "dramatically improves" driving; CARLA100 perturbs 10% of the expert's actions | [Codevilla et al. 2018](https://arxiv.org/pdf/1710.02410), [Exploring the limitations of behaviour cloning](https://arxiv.org/pdf/1904.08980.pdf) |
| **NVIDIA PilotNet:** side cameras and shifted / rotated views show the car off-centre, labelled with a steering that brings it back | [Bojarski et al. 2016](https://arxiv.org/abs/1604.07316v1) |
| **Waymo ChauffeurNet:** pure imitation of 30 million examples failed; adding synthesized bad situations (off-road, collisions) + losses that penalise them let the car recover | [ChauffeurNet](https://arxiv.org/pdf/1812.03079), [Waymo blog](https://waymo.com/blog/2018/12/learning-to-drive-beyond-pure-imitation_26/) |
| **DAgger:** the trained model drives, the expert labels the states it reaches; DART's authors find DAgger costlier and riskier on real robots, not a problem in a simulator | [DART](https://arxiv.org/abs/1703.09327) |

**What makes it safe in every one of these:** the label is the **expert's corrective command**, never the
command that pushed the car out. Our data already does this (`pace_labels.py` recomputes the expert's command from
each recorded state). The danger would only be (a) frames labelled with the injected noise, or (b) frames where the
label itself is wrong (3+ wheels out, contact, stuck), which our cleaning refuses.

### 3. How much recovery data v4 already has (measured 2026-11-22, kept frames of v4/cache/frames.pkl)

| | Share of the 108,043 kept frames |
|---|---|
| noise actively pushing the car (`noise_on` in each session's frames.csv) | **16.0%** (CARLA100: 10%) |
| in noisy sessions (noise, slownoise) | 30.7% |
| edge sessions | 10.6% |
| heading more than 15° off the road direction | 25.0% |

The earlier "1.3%" was wrong: it counted only the kept frames around real incidents.

### 4. What Donkey Car winners did (little is published)

| Finding | Source |
|---|---|
| Pixmoving hackathon 2019: the winner (9.75 s) used a **baseline model on a carefully collected dataset**, with clear, consistent steering in the hard parts; an optimal-control car did ~8 s | [Felix Yu](https://flyyufelix.github.io/2019/06/04/pixmoving-hackathon.html) |
| Same write-up: stacked frames, an LSTM over 7 frames and RL pre-training gave **no significant gain**; "all the significant improvements came from the dataset"; style-transfer augmentation helped against background changes | same |
| DIYRobocars 2017: drive loop should run at 15 Hz or more; clean the data; collect more data where the autopilot fails; recovery data used by the FormulaPi winner | [DIYRobocars post-race analysis](https://www.diyrobocars.com/2017/01/24/post-race-analysis-one-track-and-two-different-kinds-of-cars/) |

### 5. Our noise and background changes, against published examples (2026-11-22)

**Recording noise** (model/record.py `Noise`): triangular pushes of 0.5–2 s (steering 0.15–0.35, pedal 0.3–0.7)
plus slow drifts; the label stays the expert's clean command. Safety rules: cut if the car is predicted past
0.45 m within 0.3 s or points > 0.3 rad off the line; never outwards near an edge; none from 0.8 s before a braking
zone to its end.

| | Ours (v4) | Published |
|---|---|---|
| Share of frames with noise on | **16.0%** | CARLA (Codevilla 2018): 12 min of 2 h ≈ 10%; CARLA100: 10% of actions |
| Shape | triangular pushes + drifts | CARLA: triangular steering impulses |
| Label | expert's clean command | same (DART, CARLA) |
| Noise size chosen from | safety rules | DART: the trained model's own error size |
| Near an edge **and** pointing > 0.3 rad off the road | 0.37% (397 frames) | — |
| Pointing > 0.7 rad off the road | 0.67% | — |
| Noise in braking zones / corner entries | none (rule) | — |

The v4 model's failures happen at corner entries and changes of direction, near the edge, pointing up to 0.75 rad
off (v4_diagnosis.md, 4b): the states the safety rules keep out of the data.

**Image changes** (v4/augment.py), per training sample:

| | Ours (v4) | Published |
|---|---|---|
| Background replaced or changed | 72% (photo, other track, generated, noise, blur) | Codevilla 2018: colour, brightness, blur, noise only (no geometry); "without augmentation, failure in new environments" |
| Floor changed | 75% | domain randomisation (ROADS, CVPRW 2019): textures, roads, lighting all randomised |
| Boxes / opponent cars | 40% | ROADS: random obstacles |
| Colour | 50%, random convolution 10% | Pixmoving winner's rival: 3 style-transfer copies of the data |
| Measured effect | without it the model reads ceiling lights and banners; with it, that shortcut is gone (attention on the far road, not the near lines); learning 4× slower; same driving on the training tracks; new tracks never tested | |

Sources: [Codevilla 2018](https://arxiv.org/abs/1710.02410v2), [Codevilla 2019](https://arxiv.org/pdf/1904.08980.pdf),
[DART](https://arxiv.org/abs/1703.09327), [ROADS](https://openaccess.thecvf.com/content_CVPRW_2019/papers/WAD/Pouyanfar_ROADS_Randomization_for_Obstacle_Avoidance_and_Driving_in_Simulation_CVPRW_2019_paper.pdf),
[Quantifying domain randomisation](https://research.birmingham.ac.uk/files/113620238/Quantifying_the_Use_of_Domain_Randomization_Preprint.pdf),
[Felix Yu](https://flyyufelix.github.io/2019/06/04/pixmoving-hackathon.html).

### 6. Is a smoother expert easier to learn? (2026-11-22)

| Finding | Source |
|---|---|
| Imitating an MPC expert: a **smoothed** MPC (log-barrier instead of hard limits) is learned from fewer samples and imitated better; the hard-limit MPC's command jumps as a function of the state | [Pfrommer et al., CDC 2024](https://arxiv.org/pdf/2306.01914), [follow-up](https://arxiv.org/html/2410.00859v1) |
| Rough, corrective demonstrations raise the irreducible error floor and give hesitant, averaged behaviour | [RINSE](https://arxiv.org/html/2604.23000v1), [spectral data-quality metric](https://arxiv.org/html/2605.01544v1) |
| **But** smoothness alone doesn't stop compounding errors: even smooth experts can be imitated with errors growing fast over time; the escapes are spread-out data (coverage), predicting short sequences of actions (chunking), or non-smooth / stochastic policies | [Simchowitz, Pfrommer, Jadbabaie, COLT 2025](https://arxiv.org/pdf/2503.09722) |
| A demonstrator's behaviour quality isn't the same as its usefulness for learning (not checked in detail) | [Objective mismatch](https://arxiv.org/pdf/2610.34839) |

**For us:** the smoothness that matters is "similar situations → similar commands" (smooth as a function of the
state), not only smooth over time. Our pedal is the opposite: full throttle 66% of the time, hard brake at a switch
point (lab.md), and it's the weakest target (58% of the blind-guess error removed, steering 80%).

## res: research
v6 trains only on our generated roads and is tested on the 5 original tracks, which it never sees. So the whole
question is **generalisation**: driving a road whose shape and look the model has never met. This file collects what
our own results and the published work say about that. It lists options and evidence; **nothing here is decided.**

---

### 1. What our own results already tell us

![v5 on its tracks vs on new roads](img/res_v6_research_gap.png)

*(numbers: v5/6_tests.md, v6/v6_road_tests.md; figure script
`figures/v6_research_gap.py`)*

- On the 5 tracks they trained on, v5.1 and v5.6 finish **every** run at 3 % and 6 %.
- On 11 v6 roads they finish **1 or 2**, and most runs leave the road within the first 2-20 m.
- 5 of those roads were drawn **to look like the test tracks in shape** (rrl, gtrack, warren, warehouse, monaco). The
  models still fail on them, often in the first metres. The shape is familiar; what changed is the **look** (ground,
  light, objects beside the road).
- **Conclusion:** v5 learned "these 5 places", not "follow the painted lines". The look gap matters at least as much as
  the shape gap. v6 faces the same gap in the other direction: from our generated looks to the 5 tracks' own scene art.

---

### 1b. Investigation 1 (2026-11-27): does v5.1 still see the road on a new look?

**How.**
- v5.1 reads its road outputs from the current picture only: the line mask, its position on the road and its
  heading. So single pictures are enough. No simulator was used and nothing was recorded.
- **Known looks:** 3,000 pictures of the 5 tracks from `recordings_v5`. Half are DAgger sessions, which v5.1 never
  trained on; half are clean sessions. Truth: each session's mask and telemetry.
- **New looks:** the 3 car-camera pictures of each v6 road (297 pictures). The car sits on the road centre, facing
  along it. Truth: the road's geometry.
- The track masks come from v5's line detector, which only marks paint it can see. So the fair comparison is on the
  **near half** of the picture (rows 150-293), where both kinds of mask are reliable.
- Scripts: `code/v6/research/look_gap.py`, `line_contrast.py`, `line_contrast_near.py`,
  `line_contrast_cause.py`, `line_width.py`. Results are in the `.csv` files beside them.

**Result: v5.1 finds the road, but not the lines.**

| | 5 tracks, clean | 5 tracks, DAgger (unseen) | v6 roads |
|---|---|---|---|
| Road area found (IoU, median) | 0.98-0.995 | 0.975-0.995 | 0.97 |
| Near white-line pieces found (mean) | | 94 % (both kinds together) | **24 %** |
| Position error (% of the half-width, median) | 1.5-2.4 | 1.8-3.6 | **10.1** |
| Heading error (degrees, median) | 0.8-1.4 | 0.9-2.1 | **4.7** |

![truth vs v5.1 on new roads and on two tracks](img/res_v6_look_gap_examples.png)

*Each row: the camera picture, the truth, and v5.1's mask (red = left line, blue = right line, yellow = centre line).
On the tracks it marks the lines almost exactly; on the new roads it keeps only pieces of them.*

On the new roads v5.1 knows roughly where the road is, but it is 4× less sure where it sits on it and 3-4× less sure
of its heading. That is enough to explain cars that drift off within 2-20 m.

**Finding 2: our own roads' lines are often faint.**

![line brightness, tracks vs v6 roads](img/res_v6_line_contrast.png)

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
- The look-gap theory (section 1) is confirmed at the level of what the network sees, not only from lap results.
- Option 2.1 below is half done. It still needs the other direction: whether the 5 tracks' looks fall inside our
  generated range.
- A **new question for the looks, before recording**:
  - 45 % of our roads have lines fainter than any test track. Is that useful variety, or does it teach the model to
    drive without seeing lines?
  - Possible answers: a minimum line brightness; keeping a small share of faint roads; or brighter lines and thinner
    variety on wide roads.
  - Not decided.

#### Fix applied (2026-11-27/28): no road's lines far fainter than the tracks'

**Rule:** some roads may have fainter lines than the tracks, but only a little.

**How:** `code/v6/research/fix_line_contrast.py`, a closed loop in the simulator.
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

### 1c. Investigation 2 (2026-11-28): the pale band at the horizon of the open roads

**The old training tracks don't have it.** roboracingleague_1, warren, warehouse and mini_monaco are closed in by
walls, roofs or fences. generated_track, the only open one, stays green grass to the horizon.

**Tests** (`code/v6/research/horizon_tests.py`): the same road and place, with only the look changed.

![horizon tests](img/res_v6_horizon_tests.png)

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

### 1d. Investigation 3 (2026-11-28): original tracks vs generated roads, what differs in the picture

**Clue.** v5.1 drove two unseen original looks cleanly: generated_road's own look (3/3 laps) and mountain_track.
It fails on our v6 roads, which run in the same scene with the same car physics. So the difference lies in what we
made.

**Measured** (`code/v6/research/track_vs_generated.py`, on the cropped 294 × 384 picture the model sees):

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

---

### 2. The options, with the evidence for each

Each option says what it is, why it might help, what it costs, and how we would know it worked.

#### 2.1 Measure the look gap before recording

- **What:** check that every test track's look falls **inside** the range of our generated looks.
  - For each camera frame of the 5 tracks, find the closest frame among the generated roads, measured with a
    pretrained image network's features (DINOv2, see 2.4).
  - If a test track's frames are far from all generated frames, its look isn't covered. Then add looks of that kind
    (darker floors, cream lines, tree shade, halls) before recording.
- **Why:** the published work on randomisation agrees that **which** factors are varied matters more than how
  strongly. Varying lighting, floor texture and camera pose together beats any single augmentation (Wang 2025).
- **Cost:** about 1 hour. It needs a few hundred pictures per road, taken with the simulator open; nothing is
  recorded for training.
- **Know it worked:** a number per test track, "distance to the nearest generated look", compared with the distance
  between two generated roads.

#### 2.2 More roads, and several looks per road

- **What:** train on as many **different** roads as possible, and give each road shape several looks.
- **Why:**
  - Procgen (OpenAI, Cobbe et al. 2019) measured how many generated levels a network needs before it plays new levels
    as well as the ones it trained on. The answer was **500 to 1,000** levels, and up to 10,000 for some games. With
    100 levels, the networks overfitted badly.
  - PGDrive (Li et al. 2020) found the same for driving: agents trained on a few fixed maps fail on new ones, and
    agents trained on many generated maps don't.
  - We have 99 shapes.
- **Cost:**
  - A new look is cheap. The shape's experts stay valid, because the look doesn't change the road. So 99 shapes × 3
    looks gives about 300 different-looking roads with no new expert solves.
  - A new shape costs its expert solve: about 13 h for the 99, 6 at a time.
  - Most of those 13 h come from a few stuck solves. Most solves take 5-15 s; a few take 20-90 min. A time limit per
    solve, with a retry from another start, could make 300 or more shapes affordable.
- **The trade-off:** a fixed number of recorded frames spread over more roads means fewer laps per road. Procgen
  suggests that variety wins over repetition.
- **Know it worked:** the score on **held-out generated roads** (see 2.6) rises with the number of roads.

#### 2.3 Stronger image changes, aimed away from the road

- **What:** go back to v4's full strength of image changes, or stronger. Apply the strongest changes (replacing
  textures, random convolution, photo backgrounds) **outside the road and lines**, using the masks we already compute
  for every frame.
- **Why:**
  - In v5, the changes were halved because the test tracks were also the training tracks, so their looks were already
    known. In v6 the test looks are unseen, so that reason is gone.
  - On a benchmark of looks a policy had never seen, data augmentation beat the other methods, and strong colour
    changes helped most (Grigsby & Qi 2020).
  - Applying strong changes only where the control doesn't depend on the picture keeps the cue that matters and breaks
    the shortcuts (Zhao et al. 2024). Our road mask gives exactly that split.
- **Cost:** settings only. The code exists in v4/v5 (`v4/augment.py`).
- **Know it worked:** an A/B pair of models (light vs strong) on the same data, scored on held-out roads and then on
  the tracks.

#### 2.4 A pretrained image network as the eyes

- **What:** replace or join our small backbone, which learns from scratch, with a network pretrained on millions of
  images. The usual choice is DINOv2, small version (22 M weights). It would be frozen or lightly tuned, with our
  attention neck and heads on top.
- **Why:**
  - A 2026 study of driving in a city never seen in training found that self-supervised pretrained features (DINOv2)
    **shrink the gap** that supervised or from-scratch features leave.
  - A 2026 study of driving under unseen weather, time of day and scenes used frozen DINO features with a small policy
    head, for the same reason.
  - In robot imitation, fine-tuning the pretrained network helped on familiar scenes but **hurt** on unfamiliar ones
    (Adapt3R 2025), which argues for keeping it frozen.
- **Risks:**
  - DINOv2 cuts the picture into 14-pixel squares. Our thin far lines are 1-3 px, so detail could be lost.
  - Speed: our network runs in 1.6 ms. DINOv2-small on 378 × 378 pictures is about 730 squares. It must be measured
    on the RTX 4060 Laptop; the limit is a few ms inside our 15-18 ms loop.
- **Cost:** a new model variant. One cheap check first: the speed, and whether the line mask can be predicted from the
  frozen features (from the v6 frames, once recorded).
- **Know it worked:** the same data and settings, our backbone vs DINOv2, scored on held-out roads.

#### 2.5 DAgger on the generated roads, in rounds

- **What:**
  1. The trained model drives many generated roads while the expert labels what it should have done.
  2. Those frames are added to the data and the model is retrained.
  3. This repeats for several rounds.
- **Why:**
  - DAgger was v3's biggest gain. v5.6 (one round) took v5 from 30 to 33 runs finished out of 35, all of them clean.
  - "Learning by Cheating" (Chen et al. 2019) is our exact setup: an expert that knows the line teaches a camera-only
    student, collecting labels **on the student's own drives**. It reached 100 % of routes in a town and weather never
    seen in training.
  - Each round fixes the states the model itself gets into, which no clean recording contains.
- **Cost:**
  - Simulator time runs at real speed, about 2 min per session.
  - A retrain or fine-tune per round.
  - It can run unattended, like the 4.6 DAgger loop.
  - Rounds on the generated roads never touch the 5 test tracks.
- **Know it worked:** the held-out roads' score after each round.

#### 2.6 Keep the 5 tracks for the final score only

- **What:** choose settings, checkpoints and variants using **held-out generated roads** (whole roads never trained
  on). Drive the 5 tracks only at the end.
- **Why:**
  - If we tune on the 5 tracks, we slowly fit them, and the final number stops meaning "unseen".
  - Codevilla et al. (2018, 2019) showed that offline numbers don't rank driving models; only driving does. So the
    driving must happen on roads we may look at: held-out generated ones.
- **Cost:** about 10-15 of the 99 roads (more if 2.2 adds roads) are kept out of training, and a sweep script drives
  them.
- **Know it worked:** the held-out-road ranking and the final 5-track ranking agree.

#### 2.7 Drive with the plan, blended over time

- **What:**
  - Today the model drives with its "now" command only, although it also predicts the next 1.5 s of commands.
  - Instead, at each step, blend "now" from this frame with the predictions earlier frames made for this moment.
    That is ACT's temporal ensembling (Zhao et al. 2023).
- **Why:**
  - Predicting a chunk of future actions and averaging the overlapping predictions cuts the build-up of small errors
    in imitation.
  - A 2026 analysis says much of the gain is simply the averaging, which smooths one-frame mistakes.
- **Risk:** less reactive. Users of ACT turned the blending off where quick corrections mattered. It would need a
  short blend window.
- **Cost:** a change to the driving script only, no retraining. It can be tried on v5.1 today, on the 5 tracks or on
  v6 roads.

#### 2.8 Average checkpoints

- **What:** average the weights of the last few epochs, or of two runs of the same model (e.g. the two Kaggle
  accounts' runs).
- **Why:** averaged weights ("model soups", Wortsman et al. 2022) are more robust under a change of conditions than
  any single checkpoint, at no driving cost. EMA, which we already use, is the simplest form of this.
- **Cost:** minutes. It only works between runs that start from the same weights (fine-tunes, or the epochs of one
  run).

#### 2.9 Steer from what the model sees on the road, not from the raw picture

- **What:**
  - Today the mask head predicts the road and lines alongside the commands.
  - Instead, make the steering read that predicted map (road, left line, right line). A wrong guess about the floor
    or the trees can't then reach the steering directly.
- **Why:**
  - Driving from a mid-level picture of the road (ChauffeurNet 2018, and BEV methods since) is reported to learn
    faster and generalise better. The road map looks the same on every track, whatever the scenery.
  - The cost of the idea: if the map is wrong, the steering is wrong too.
- **Cost:** a new model variant, bigger than 2.3 or 2.4.

#### 2.10 Reinforcement learning after imitation (later, not now)

- **What:** start from the imitation model, then let it improve its own lap times by trial and error.
- **Why:** drone racing from vision (Xing et al. 2024) gained most from imitation **then** RL fine-tuning.
- **Why not now:** the simulator runs at real speed, 20 pictures a second, so RL needs days of driving per gain, and a
  crash costs a reset. It is only worth it once imitation stops improving.

---

### Sources

- Our results: v5/6_tests.md, v6/v6_road_tests.md.
- Cobbe et al. 2019, *Leveraging Procedural Generation to Benchmark RL* (Procgen): [arXiv 1912.01588](https://arxiv.org/abs/1912.01588), [OpenAI post](https://openai.com/index/procgen-benchmark/).
- Li et al. 2020, *PGDrive: procedural generation of driving environments*: [arXiv 2012.13681](https://arxiv.org/abs/2012.13681).
- Wang 2025, *Enhancing the generalization of visuomotor policies via data augmentation*: [arXiv 2511.09932](https://arxiv.org/abs/2511.09932v1).
- Grigsby & Qi 2020, *Measuring visual generalization in continuous control*: [arXiv 2010.06740](https://arxiv.org/pdf/2010.06740.pdf).
- Zhao et al. 2024, *Control-aware augmentation*: [arXiv 2401.09258](https://arxiv.org/pdf/2401.09258).
- Fan et al. 2021, *SECANT*: [arXiv 2106.09678](https://arxiv.org/pdf/2106.09678v1.pdf).
- Zero-shot cross-city driving with self-supervised backbones (2026): [arXiv 2603.11417](https://arxiv.org/html/2603.11417).
- OOD robustness with frozen DINO features (2026): [arXiv 2602.09018](https://arxiv.org/pdf/2602.09018v1).
- DINO pre-training for imitation-learning driving agents (2024): [arXiv 2407.10803](https://arxiv.org/html/2407.10803v1).
- Adapt3R 2025 (fine-tuning hurts unfamiliar scenes): [arXiv 2503.04877](https://arxiv.org/pdf/2503.04877).
- Chen et al. 2019, *Learning by Cheating*: [arXiv 1912.12294](https://arxiv.org/abs/1912.12294).
- Codevilla et al. 2018 / 2019 (offline numbers don't rank driving; limits of behaviour cloning): see research_report.md.
- Zhao et al. 2023, *ACT: action chunking with transformers*: [arXiv 2304.13705](https://arxiv.org/pdf/2304.13705);
  *Why does action chunking improve BC?* (2026): [arXiv 2608.02547](https://arxiv.org/pdf/2608.02547).
- Wortsman et al. 2022, *Model soups*: [arXiv 2203.05482](https://ar5iv.labs.arxiv.org/html/2203.05482).
- Bansal et al. 2018, *ChauffeurNet*: [arXiv 1812.03079](https://arxiv.org/pdf/1812.03079).
- Xing et al. 2024, *Bootstrapping RL with imitation for vision-based agile flight*: [arXiv 2403.12203](https://arxiv.org/abs/2403.12203).
