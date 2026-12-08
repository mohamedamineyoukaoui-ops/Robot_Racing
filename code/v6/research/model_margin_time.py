"""The car model's error during a recovery, as a function of DISTANCE driven since the start (compared at the same
place on the road: at the same time the two cars can be a few cm apart along the road, which is timing, not width) (2026-11-30, docs/v6/v6_car_model.md
section 6). At the start the car is placed exactly (teleport): no model error; it grows as the recovery unfolds.
128 real recoveries (v5 recordings, best expert, 97 edge / 31 fast), each replayed in the car model from its real start
(recovery_edge_favor: same follower, same model). At each time since the start: how much further from the road's
centre the real car was than the model said; the worst over all recoveries, made never-decreasing (a later moment
never gets a smaller margin than an earlier one) -> the margin envelope used by recovery_limits_gpu.py.
    py -3.13 project/v6/research/model_margin_time.py   -> model_margin_time.csv (+ printed envelope)
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T_GRID = np.round(np.arange(0.0, 12.01, 0.1), 2)                       # metres since the start


def one(job):
    import recovery_edge_favor as RF
    import sim_drive as S
    from driver import Car
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:                                                    # noqa: BLE001
        pass
    kind, track, f, seg = job
    if RF._BASE is None:
        RF._BASE = dict(S.SIM_CAR)
    S.SIM_CAR.clear(); S.SIM_CAR.update(RF._BASE); S.SIM_CAR.update(S.geometry(track).get("expert", {}))
    Car.configure(**S.SIM_CAR)
    paint = S.geometry(track).get("paint", S.geometry(track)["half_width"])
    w = pd.read_csv(f, usecols=RF.COLS)
    w = w[w.segment == seg].reset_index(drop=True)
    q = RF.make_follower(track, 0.0, 0.0, paint)
    tr = q.tr
    if float(np.median(np.abs(w.plan_speed - q.at(q.L.v, w.s.to_numpy())))) > 0.01:
        return None                                                      # stored line no longer the recorded one
    s = np.unwrap(w.s.to_numpy() / tr.length * 2 * np.pi) * tr.length / (2 * np.pi)
    s0, n0, xi0, v0 = float(s[0]), float(w.n[0]), float(w.xi[0]), float(w.speed[0])
    c = q.at(tr.c[:, 0], s0), q.at(tr.c[:, 1], s0)
    th_c = q.at(tr.th, s0, angle=True)
    p = np.array(c) + n0 * np.array([-np.sin(th_c), np.cos(th_c)])
    kap0 = -float(w.tel_gyro_y[0]) / max(v0, 0.5)
    th = th_c + xi0 + S.SLIP_B * v0 ** 2 * kap0
    R = RF.rollout(q, (p[0], p[1], th, v0), kap0, t_max=2 * (w.t.iloc[-1] - w.t.iloc[0]) + 2, s_end=s0 + (s[-1] - s[0]))
    t_real = s - s[0]                                                    # metres since the start (real)
    n_model = np.interp(t_real, R[:, 1] - R[0, 1], np.abs(R[:, 2]))      # the model at the same place
    d = np.abs(w.n.to_numpy()) - n_model                                 # real further out than the model said
    return kind, track, np.interp(T_GRID, t_real, d, right=np.nan)


def main():
    import recovery_edge_favor as RF
    jobs = []
    for kind in ("edge", "fast"):
        for f in sorted(glob.glob(os.path.join(RF.REC, "*", "best", f"{kind}_*", "frames.csv"))):
            d = pd.read_csv(f, usecols=["segment"])
            for seg, g in d.groupby("segment"):
                if len(g) >= 30:
                    jobs.append((kind, f.split(os.sep)[-4], f, int(seg)))
    rows = []
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(one, jobs):
            if r is not None:
                kind, track, d = r
                rows += [dict(kind=kind, track=track, t=t, diff=x) for t, x in zip(T_GRID, d)]
    df = pd.DataFrame(rows)
    env = df.groupby(["kind", "t"])["diff"].agg(["max", "median", "count"]).reset_index()
    env["envelope"] = env.groupby("kind")["max"].cummax()                # never decreasing with time
    env.to_csv(os.path.join(HERE, "model_margin_time.csv"), index=False)
    for kind, g in env.groupby("kind"):
        print(f"{kind}: " + " | ".join(f"{t:.0f} m {e:.3f}" for t, e in zip(g.t, g.envelope) if round(t * 10) % 10 == 0))


if __name__ == "__main__":
    main()
