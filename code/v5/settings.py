"""v5 settings: every number v5 uses, in one place (decisions: docs/v5/*.md). Self-contained: nothing is read from v4 or
the expert code at training time (the few values that came from there are copied below with their source)."""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)                                           # repo root (was project/)
ROOT = PROJECT                                                            # donkey-v5/ (repo root)
REC = os.environ.get("V5_REC", os.path.join(PROJECT, "recordings_v5"))      # the recorded sessions (PNG pictures)
MASKS_REC = os.environ.get("V5_MASKS", REC)                               # where <session>/masks5.npz are
CACHE = os.environ.get("V5_CACHE", os.path.join(HERE, "cache"))           # tables made by build.py
RUNS = os.environ.get("V5_RUNS", os.path.join(HERE, "runs"))
ASSETS = os.environ.get("V5_ASSETS", os.path.join(HERE, "assets"))       # backgrounds/, places365/, cars/, line_grow
WORK = os.environ.get("V5_WORK", CACHE)                                   # writable: memory-mapped masks
TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]
YELLOW = {"generated_track", "warren", "warehouse", "mini_monaco"}        # tracks with a yellow line

# camera and input (as v4): 384 px, top 90 rows cropped, 8 pictures over the last 0.5 s
SIZE, CROP_TOP = 384, 90
H, W = SIZE - CROP_TOP, SIZE                                              # 294 x 384
FRAME_GAPS = (0, 1, 2, 3, 4, 6, 8, 10)                                    # 4_model.md: 8 pictures, as v4
N_FRAMES = len(FRAME_GAPS)
FRAME_DT, GAP_TOL = 0.05, 0.025

# experts and the % dial (1_data.md, 4_model.md)
MAX_EXPERTS = 10                                                          # best + smooth1..9 (kept ones per track)
NEAR_PCT = 2.0                                                            # every expert within +-2% of the driver
PCT_SCALE = 7.1                                                           # the % input enters as pct / 7.1

# cleaning (1_data.md): excursions = 3+ wheels out; lead-up removed back to the last on-line frame (<= 3 s)
EXC_WHEELS, ONLINE_E, ONLINE_WHEELS, LEADUP_S = 3, 0.10, 1, 3.0
LAPS_MAX = 200                                                            # lap-equivalents per track (trim)
VAL_SHARE, VAL_SEED = 0.20, 5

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
W_FAST = 2.0                                                              # too-fast recoveries x2 on top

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

# sampling: tracks equal; inside a track 1 m of lap x 0.2 m/s over plan cells
CELL_S, CELL_OVER, BALANCE_POWER = 1.0, 0.2, 0.5

# training (5_training.md: length B ~35 epochs)
BATCH, RUN = 64, 4                                                        # 16 runs of 4 consecutive moments
EPOCHS = 35
LR, WARMUP_EPOCHS, WEIGHT_DECAY, CLIP = 3e-4, 2, 0.05, 1.0
EMA = 0.999
SEED = 0

# images (3_images.md)
P_AUG = 0.5                                                               # half the samples untouched
P_MIRROR = 0.5
