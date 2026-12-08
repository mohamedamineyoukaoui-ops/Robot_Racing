"""v6 settings: every number v6's training uses, in one place (a copy of v5/settings.py, the v5.1 code's numbers;
v6 changes marked "v6:"). Self-contained: nothing is read from v5 at training time. Decisions: docs/v6/v6_builder.md.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
PROJECT = os.path.dirname(V6)
ROOT = os.path.dirname(PROJECT)
REC = os.environ.get("V6_REC", os.path.join(PROJECT, "recordings_v6"))      # main + top-up sessions (numbers on the PC)
REC_EXTRA = os.environ.get("V6_REC_EXTRA", os.path.join(PROJECT, "recordings_v6_extra"))
MASKS_REC = os.environ.get("V6_MASKS", os.path.join(PROJECT, "masks_v6"))   # <main|extra>/<road>/<expert>/<session>.npz
CACHE = os.environ.get("V6_CACHE", os.path.join(HERE, "cache"))           # tables made by build.py
RUNS = os.environ.get("V6_RUNS", os.path.join(HERE, "runs"))
WORK = os.environ.get("V6_WORK", CACHE)
ASSETS = os.environ.get("V6_ASSETS", os.path.join(HERE, "assets"))       # make_assets.py: line_grow per road + v5 pictures
ROADS_FILE = os.environ.get("V6_ROADS_FILE", os.path.join(V6, "roads", "training_roads.json"))
_R = json.load(open(ROADS_FILE)) if os.path.exists(ROADS_FILE) else {}
TRAIN_ROADS = _R.get("training", [])                                     # v6: 82 training roads
VAL_ROADS = _R.get("validation", [])                                     # v6: 16 validation roads (never trained on)
VAL_MOVED = _R.get("recorded_but_validation", [])                        # 4 of them recorded as training roads
LOOK_ROADS = _R.get("looks", [])                                         # 2026-12-06: training roads with the test
#   tracks' looks (research/clone_road.py + sim_style/track_looks.py), appended AFTER the validation roads so every
#   earlier road keeps its index (and v6.2's anti-place head its 82 outputs: it only counts roads < len(TRAIN_ROADS))
LOOK_SHARE = float(_R.get("look_share", 0.25))                           # their share of the training draws
ROADS = TRAIN_ROADS + VAL_ROADS + LOOK_ROADS
EXPERTS = ["best"] + [f"smooth{k}" for k in range(1, 9)] + ["safe"]     # v6: fixed slots; safe = slot 9 (mode input 1)
SAFE_SLOT = EXPERTS.index("safe")

# camera and input (as v4): 384 px, top 90 rows cropped, 8 pictures over the last 0.5 s
SIZE, CROP_TOP = 384, 90
H, W = SIZE - CROP_TOP, SIZE                                              # 294 x 384
FRAME_GAPS = (0, 1, 2, 3, 4, 6, 8, 10)                                    # 4_model.md: 8 pictures, as v4
N_FRAMES = len(FRAME_GAPS)
FRAME_DT, GAP_TOL = 0.05, 0.025

# experts and the % dial (1_data.md, 4_model.md)
MAX_EXPERTS = 10                                                          # v6: best, smooth1..8, safe (fixed slots)
NEAR_PCT = 2.0                                                            # every expert within +-2% of the driver
PCT_SCALE = 7.1                                                           # the % input enters as pct / 7.1

# cleaning (1_data.md): excursions = 3+ wheels out; lead-up removed back to the last on-line frame (<= 3 s)
EXC_WHEELS, ONLINE_E, ONLINE_WHEELS, LEADUP_S = 3, 0.10, 1, 3.0
# v6: no lap trim (the recording plan sized every road) and no session split: validation = the 16 validation roads

# targets (2_targets.md)
HORIZONS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
CURV_AHEAD = (0.5, 1.0, 2.0, 4.0)
WHEEL_DX, WHEEL_DY = 0.09, 0.11                                           # wheel centres (along, across), m
WHEEL_LINE_IN = 0.01                                                      # the recorder's wheels-out line = paint - 0.01
DRIVE_COLS = ["steer", "pedal", "plan_speed"] + [f"plan_{h}_{k}" for h in HORIZONS for k in ("v", "steer", "pedal")]
N_DRIVE = len(DRIVE_COLS)                                                 # 21
SHARED_COLS = ["speed", "margin_left", "margin_right", "position_pct", "xi"] + [f"kappa_{a}" for a in CURV_AHEAD] + \
              ["corner_dist", "corner_sharp"]
N_SHARED = len(SHARED_COLS)                                               # 11
N_CLASSES = 5                                                             # outside, road, left line, right line, yellow

# model (v4 P2's design; 4_model.md)
BACKBONE = [(3, 1, 16), (3, 2, 32), (3, 1, 32), (3, 2, 64), (3, 1, 64), (3, 3, 128), (3, 1, 128)]
D, HEADS, LAYERS, MLP = 128, 4, 2, 256
DROP_NECK, DROP_HEAD = 0.1, 0.2


def _grid(h, w):
    for _, s, _ in BACKBONE:
        h, w = math.ceil(h / s), math.ceil(w / s)
    return h, w


GRID = _grid(H, W)                                                        # 25 x 32 = 800 tokens

# loss (5_training.md)
WEIGHTS = dict(steer=1.0, pedal=1.0, speed=0.5, plan_speed=0.5, position=0.25, curvature=0.25, corner=0.25,
               plan=0.25, mask=0.2)
HUBER_DELTA = 0.2
W_BRAKE, W_BEFORE = 3.0, 2.0                                              # braking 3x, the 0.5 s before 2x
W_SAFE = 1.0                                                              # safe output weight (x3 was set then reverted 2026-12-05: already 10 % of the signal)
W_FAST = 1.0                                                              # the operator 2026-12-05: x1 (fast is now drawn at its agreed 15 %; v5 had x2)

# copycat cures (v5, v5.2 only). The hiding share was "to be measured": 15% is a first choice.
CHANGE_GAP = 4                                                            # compared with the label 0.2 s before
CHANGE_K, CHANGE_SCALE, CHANGE_MAX = 2.0, 0.3, 1.0                        # weight 1 + 2 * min(|change| / 0.3, 1)
P_HIDE = 0.15                                                             # past pictures replaced by the current one

# safety (5_training.md)
SAFE_B_NEAR, SAFE_B_K = 0.15, 3.0                                         # B: margin < 0.15 m, error towards it x3
SAFE_A_DT, SAFE_A_T = 0.05, 0.5                                           # A: rollout step / length (0.5 s: 5_training.md)
SAFE_A_SCALE, W_SAFE_A = 0.05, 0.5                                        # penalty (over / 0.05 m)^2, weight 0.5
KAPPA_PROFILE_DS, KAPPA_PROFILE_N = 0.25, 41                              # track curvature 0..10 m ahead (build.py)
# the fitted car model (docs/car_model.md; copied from expert/sim_drive.py, 2026-11-22 identification)
K_STEER, STEER_KNEE = 1.342, 0.75                                         # curvature per steering unit; + = clockwise
KAPPA_KNEE = STEER_KNEE * K_STEER
KAPPA_LOCK = KAPPA_KNEE + (1 - STEER_KNEE) * K_STEER * 0.783
SLIP_B = -0.0131                                                          # travel = nose + SLIP_B * lateral accel
GRIP_MAX = 7.11                                                           # m/s^2, the turn limit in the rollout

# sampling: roads equal; inside a road 1 m of lap x 0.2 m/s over plan cells (v5's rule; main / extra / top-up one pool
# for now: docs/v6/v6_builder.md decision 3)
CELL_S, CELL_OVER, BALANCE_POWER = 1.0, 0.2, 0.5
KIND_SHARE = dict(clean=0.30, noise=0.30, edge=0.15, start=0.10, fast=0.15)   # the operator 2026-12-05: drawn shares


# training (5_training.md: length B ~35 epochs)
BATCH, RUN = 64, 4                                                        # 16 runs of 4 consecutive moments
EPOCHS = 35
LR, WARMUP_EPOCHS, WEIGHT_DECAY, CLIP = 3e-4, 2, 0.05, 1.0
# v6 schedule (2026-12-05, docs/v6/v6_training_plan.md topic 1): a STEP budget (plan B), warm-up, constant,
# then a fall over the last 10 % (the winner continues later from the save made just before the fall); full validation
# every 10,000 steps; the best checkpoint by every validation road counting the same.
STEPS, WARMUP_STEPS, DECAY_FRAC, VAL_EVERY = 192_000, 5_000, 0.10, 10_000
# v6.2 / v6.3 additions (topic 2): side head on attention layer 1 (position_pct, xi), token dropout; v6.2 only: the
# speed target weight and the anti-place penalty (gradient reversal; strength ramps 0 -> PLACE_MAX over the run)
W_SIDE, TOKEN_DROP = 0.25, 0.25
W_SPEED_V62, PLACE_MAX = 1.0, 0.1
EMA = 0.999
SEED = 0

# images (3_images.md)
P_AUG = {"v5": 0.5, "v6": 0.6}[os.environ.get("V6_AUG_PROFILE", "v6")]               # share of samples changed (augment.PROFILES)
P_MIRROR = 0.5
