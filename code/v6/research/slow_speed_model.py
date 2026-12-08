"""Is the fitted car model right at LOW speed? (2026-11-30)

Why: in the fitted model the experts leave slow S-bend roads (chain1, tight2, ...) unless the follower looks 0.145 s
ahead, yet live the follower drives best with 0.075 s below 2.8 m/s (docs/car_model.md round 5) and the 6 % expert
drove chain1 cleanly live (v5/explain_out/swap_runs.csv).

Test (= sysid/fit_model.py's own test): from a recorded live moment, replay the commands really sent through the car
model and compare where it puts the car 0.25 / 0.5 s later with where the car really was. Split by speed band, and
try other steering delays / steering gains in each band. Data: the v5 recordings (510 sessions, 5 tracks, live).
Car model = exactly the one the recovery limits use (sim_drive constants, grip 7.11, no KU).
No simulator, nothing written except the csv / figure.
    py -3.13 project/v6/research/slow_speed_model.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(DRIVER, "sysid"))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
import fit_model as F                                                    # noqa: E402
import sim_drive as S                                                    # noqa: E402
from simlink import yaw_to_heading                                       # noqa: E402

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:                                                        # noqa: BLE001
    pass

REC = os.path.join(DRIVER, "project", "recordings_v5")
NOW = dict(K_STEER=S.K_STEER, KNEE_GAIN=(S.KAPPA_LOCK - S.KAPPA_KNEE) / (1 - S.STEER_KNEE) / S.K_STEER, TAU=S.TAU,
           D_ST=S.D_STEER, MU=7.11, A0=S.THR_A0, A1=S.THR_A1, A2=S.THR_A2, DRAG0=S.DRAG0, DRAG1=S.DRAG1, C_LAT=S.C_LAT,
           BRAKE_K=S.BRAKE_K, D_PED=S.D_PEDAL, KU=0.0)
BANDS = [0.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 6.0]
DELAYS = [0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175]
GAINS = [0.85, 0.92, 1.0, 1.08, 1.15]


def windows(per_file=150, rng=None):
    """fit_model.windows for the v5 layout (track/expert/kind/frames.csv) + the window's mean speed and how much the
    steering command changes in it (a quick flip is where the delay matters)"""
    X0s, XFs, UUs, sp, flip, trk = [], [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(REC, "*", "*", "*", "frames.csv"))):
        d = pd.read_csv(f, usecols=lambda c: c in F.COLS)
        W = []
        for _, g in d.groupby("segment"):
            g = g.reset_index(drop=True)
            if len(g) < F.H + F.HIST + 2:
                continue
            t = g.tel_time.to_numpy(float)
            ok = ((g.dropped == 0) & (g.hold == 0) & (g.stuck == 0) & (g.hit.astype(str) == "none")).to_numpy()
            X = np.column_stack([g.tel_pos_x, g.tel_pos_z, yaw_to_heading(g.tel_yaw.to_numpy(float)), g.tel_speed])
            U = np.column_stack([g.sent_steer, np.clip(g.sent_throttle, 0, 1), g.sent_brake]).astype(float)
            dtt = np.diff(t)
            P = X[:, :2]
            for i in range(F.HIST, len(g) - F.H):
                if X[i, 3] < 0.5 or not ok[i - F.HIST:i + F.H + 1].all() or np.abs(dtt[i - F.HIST:i + F.H] - 0.05).max() > 0.012:
                    continue
                x0 = X[i].copy()
                dp = P[i + 1] - P[i - 1]
                x0[2] = np.arctan2(dp[1], dp[0])
                W.append((x0, X[i + 1:i + F.H + 1], U[i - F.HIST:i + F.H]))
        if not W:
            continue
        for k in rng.permutation(len(W))[:per_file]:
            x0, xf, uu = W[k]
            X0s.append(x0); XFs.append(xf); UUs.append(uu)
            sp.append(float(np.mean(np.r_[x0[3], xf[:, 3]])))
            flip.append(float(np.ptp(uu[:, 0])))
            trk.append(f.split(os.sep)[-4])
    return np.array(X0s), np.array(XFs), np.array(UUs), np.array(sp), np.array(flip), np.array(trk)


def main():
    rng = np.random.default_rng(0)
    X0, XF, UU, sp, flip, trk = windows(rng=rng)
    keep = (sp >= BANDS[0]) & (sp < BANDS[-1])
    X0, XF, UU, sp, flip, trk = X0[keep], XF[keep], UU[keep], sp[keep], flip[keep], trk[keep]
    band = np.digitize(sp, BANDS) - 1
    print(f"{len(X0)} windows; per speed band: {np.bincount(band, minlength=len(BANDS) - 1)[:len(BANDS) - 1]}", flush=True)
    rows = []
    for dst in DELAYS:
        for gain in GAINS:
            p = dict(NOW, D_ST=dst, K_STEER=NOW["K_STEER"] * gain)
            dpos, dth, dv = F.errors(X0, XF, UU, p)
            for b in range(len(BANDS) - 1):
                for fl_name, fm in (("all", np.ones_like(flip, bool)), ("flip", flip >= 0.6)):
                    m = (band == b) & fm
                    if m.sum() < 30:
                        continue
                    rows.append(dict(band=f"{BANDS[b]:.1f}-{BANDS[b + 1]:.1f}", windows=int(m.sum()), which=fl_name,
                                     delay=dst, gain=gain, pos25_cm=100 * np.median(dpos[m, 4]),
                                     pos50_cm=100 * np.median(dpos[m, 9]),
                                     head50_deg=np.degrees(np.median(np.abs(dth[m, 9])))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "slow_speed_model.csv"), index=False)
    for which in ("all", "flip"):
        print(f"\n== windows: {which} ({'steering changes >= 0.6 within the window' if which == 'flip' else 'every window'})")
        g = df[df.which == which]
        now = g[(g.delay == NOW["D_ST"]) & (g.gain == 1.0)].set_index("band")
        best = g.loc[g.groupby("band").pos50_cm.idxmin()].set_index("band")
        bd = g[g.gain == 1.0].loc[g[g.gain == 1.0].groupby("band").pos50_cm.idxmin()].set_index("band")
        for b in now.index:
            print(f"  {b} m/s ({int(now.loc[b, 'windows']):5d}): today's model {now.loc[b, 'pos50_cm']:5.1f} cm at 0.5 s "
                  f"({now.loc[b, 'head50_deg']:.1f} deg) | best delay, same gain: {bd.loc[b, 'delay']:.3f} s -> "
                  f"{bd.loc[b, 'pos50_cm']:5.1f} cm | best of all: delay {best.loc[b, 'delay']:.3f} s gain "
                  f"x{best.loc[b, 'gain']:.2f} -> {best.loc[b, 'pos50_cm']:5.1f} cm")


if __name__ == "__main__":
    main()
