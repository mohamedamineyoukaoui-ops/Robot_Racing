"""The live check of v6_car_model.md option C (2026-11-30): the 4 % expert's live lap of tight4
(v6/roads/explain_runs/live_check/tight4_smooth4.npz) vs the two car models driving the same expert (same follower).
Distance from its line and wheels over the line along the lap.
    py -3.13 project/v6/research/slow_speed_live_check.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import slow_speed_closed_loop as C

ROAD, EXPERT = "loop_v6_tight4", "smooth4"
z = np.load(os.path.join(HERE, "..", "roads", "explain_runs", "live_check", "tight4_smooth4.npz"))
cols = [str(c) for c in z["cols"]]
a = z["run1"]
C.BASE = dict(C.S.SIM_CAR); C.BASE_LAG = (C.D.LAG, C.D.LAG_SLOW); C.S.MinTimeLine = C.NoSolve
tr, L, paint = C.combo(ROAD, EXPERT)
s_live = a[:, cols.index("s")] % tr.length
k = (s_live / tr.ds).astype(int) % tr.n
e_live = np.abs(a[:, cols.index("n")] - L.n_off[k])
w_live = a[:, cols.index("wheels_out")]
m = a[:, cols.index("s")] > 3.0                                          # after the standing start
print(f"LIVE: furthest from its line {e_live[m].max():.2f} m (mean {e_live[m].mean():.2f}), most wheels over {int(w_live.max())}, "
      f"speed {a[m, cols.index('speed')].min():.1f}-{a[m, cols.index('speed')].max():.1f} m/s")
for plant in ("today", "speed"):
    w, e, lap = C.drive(ROAD, EXPERT, None, plant, laps=2, starts=(0, tr.n // 3, 2 * tr.n // 3))
    print(f"MODEL {plant:5s}: furthest from its line per start (lap 2) {np.round(e[:, 1], 2).tolist()} m, "
          f"most wheels over {w.tolist()} (4 = left the road)")
