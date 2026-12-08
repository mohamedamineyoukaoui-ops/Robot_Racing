"""slow_speed_model.py on the v6 ROADS (2026-11-30, re-verification): does the speed-dependent steering delay, measured
on the 5 v5 tracks, also hold on the generated roads (other surface looks, the closed generated_road scene)?
Data: the live drives saved by the v5.1 studies on v6 roads (v6/roads/explain_runs/*, traces_motion): position,
heading, speed and the commands really sent, 20 per second. Replay test of sysid/fit_model.py: from a recorded moment,
replay the sent commands in the car model, compare with where the car really was 0.5 s later; per speed band, which
steering delay fits best. No simulator.
    py -3.13 project/v6/research/slow_speed_model_v6.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(DRIVER, "expert"))
import slow_speed_model as M                                             # noqa: E402
from simlink import yaw_to_heading                                       # noqa: E402
import sim_drive as S                                                    # noqa: E402

F = M.F
RUNS = os.path.join(DRIVER, "project", "v6", "roads")


def windows(rng, per_file=200):
    X0s, XFs, UUs, sp, flip = [], [], [], [], []
    files = [p for p in glob.glob(os.path.join(RUNS, "explain_runs", "**", "*.npz"), recursive=True) +
             glob.glob(os.path.join(RUNS, "traces_motion", "*.npz")) if not p.endswith("_frames1.npz")]
    used = 0
    for p in sorted(files):
        z = np.load(p)
        if "run1" not in z.files:
            continue
        cols = [str(c) for c in z["cols"]]
        need = ("t", "speed", "x", "y", "yaw", "sent_steer", "sent_pedal")
        if not all(c in cols for c in need):
            continue
        a = z["run1"]
        c = {k: a[:, cols.index(k)] for k in need}
        t = c["t"]
        X = np.column_stack([c["x"], c["y"], yaw_to_heading(c["yaw"].astype(float)), c["speed"]])
        ped = c["sent_pedal"]
        U = np.column_stack([c["sent_steer"], np.clip(ped, 0, 1), np.clip(-ped, 0, 1)])
        ok = np.isfinite(U).all(1) & np.isfinite(X).all(1)
        dtt = np.diff(t)
        W = []
        for i in range(F.HIST, len(t) - F.H):
            if X[i, 3] < 0.5 or not ok[i - F.HIST:i + F.H + 1].all() or np.abs(dtt[i - F.HIST:i + F.H] - 0.05).max() > 0.012:
                continue
            x0 = X[i].copy()
            dp = X[i + 1, :2] - X[i - 1, :2]
            x0[2] = np.arctan2(dp[1], dp[0])
            W.append((x0, X[i + 1:i + F.H + 1], U[i - F.HIST:i + F.H]))
        if W:
            used += 1
        for k in rng.permutation(len(W))[:per_file]:
            x0, xf, uu = W[k]
            X0s.append(x0); XFs.append(xf); UUs.append(uu)
            sp.append(float(np.mean(np.r_[x0[3], xf[:, 3]]))); flip.append(float(np.ptp(uu[:, 0])))
    print(f"{used} live drives on v6 roads", flush=True)
    return np.array(X0s), np.array(XFs), np.array(UUs), np.array(sp), np.array(flip)


def main():
    rng = np.random.default_rng(0)
    X0, XF, UU, sp, flip = windows(rng)
    keep = (sp >= M.BANDS[0]) & (sp < M.BANDS[-1])
    X0, XF, UU, sp, flip = X0[keep], XF[keep], UU[keep], sp[keep], flip[keep]
    band = np.digitize(sp, M.BANDS) - 1
    res = {}
    for d in M.DELAYS:
        dpos, _, _ = F.errors(X0, XF, UU, dict(M.NOW, D_ST=d))
        res[d] = dpos[:, 9]
    rows = []
    for b in range(len(M.BANDS) - 1):
        m = band == b
        if m.sum() < 40:
            continue
        e = {d: float(np.median(res[d][m])) for d in M.DELAYS}
        bd = min(e, key=e.get)
        lo, hi = M.BANDS[b], M.BANDS[b + 1]
        rule = S.d_steer_at((lo + hi) / 2)
        rows.append(dict(band=f"{lo}-{hi}", windows=int(m.sum()), best_delay=bd, rule_delay=round(rule, 3),
                         cm_best=round(100 * e[bd], 1), cm_today_0125=round(100 * e[0.125], 1),
                         cm_rule=round(100 * e[min(M.DELAYS, key=lambda q: abs(q - rule))], 1)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "slow_speed_model_v6.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
