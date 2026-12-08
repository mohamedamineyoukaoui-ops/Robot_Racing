"""Does the margin need to cover the START of a push? (docs/v6/v6_car_model.md section 6) For the 128 real recoveries:
how far beyond its start the real car went vs the car model. Result: even when the model says it goes straight back,
the real car went up to 0.11 (edge) / 0.18 m (fast) further out -> the full margin applies from the first moment."""
import os, sys
sys.path.insert(0, r"c:\Users\user\DonkeySim\driver\project\v6\research")
import numpy as np, pandas as pd, glob
from concurrent.futures import ProcessPoolExecutor
import model_margin_time as M

def one(job):
    import recovery_edge_favor as RF, sim_drive as S
    from driver import Car
    kind, track, f, seg = job
    if RF._BASE is None: RF._BASE = dict(S.SIM_CAR)
    S.SIM_CAR.clear(); S.SIM_CAR.update(RF._BASE); S.SIM_CAR.update(S.geometry(track).get("expert", {})); Car.configure(**S.SIM_CAR)
    paint = S.geometry(track).get("paint", S.geometry(track)["half_width"])
    w = pd.read_csv(f, usecols=RF.COLS); w = w[w.segment == seg].reset_index(drop=True)
    q = RF.make_follower(track, 0.0, 0.0, paint); tr = q.tr
    if float(np.median(np.abs(w.plan_speed - q.at(q.L.v, w.s.to_numpy())))) > 0.01: return None
    s = np.unwrap(w.s.to_numpy() / tr.length * 2 * np.pi) * tr.length / (2 * np.pi)
    s0, n0, xi0, v0 = float(s[0]), float(w.n[0]), float(w.xi[0]), float(w.speed[0])
    c = q.at(tr.c[:, 0], s0), q.at(tr.c[:, 1], s0); th_c = q.at(tr.th, s0, angle=True)
    p = np.array(c) + n0 * np.array([-np.sin(th_c), np.cos(th_c)])
    kap0 = -float(w.tel_gyro_y[0]) / max(v0, 0.5); th = th_c + xi0 + S.SLIP_B * v0 ** 2 * kap0
    R = RF.rollout(q, (p[0], p[1], th, v0), kap0, t_max=2 * (w.t.iloc[-1] - w.t.iloc[0]) + 2, s_end=s0 + (s[-1] - s[0]))
    return dict(kind=kind, track=track, start=abs(n0), real=float(np.abs(w.n).max()), model=float(np.abs(R[:, 2]).max()), paint=paint)

if __name__ == "__main__":
    import recovery_edge_favor as RF
    jobs = []
    for kind in ("edge", "fast"):
        for f in sorted(glob.glob(os.path.join(RF.REC, "*", "best", f"{kind}_*", "frames.csv"))):
            d = pd.read_csv(f, usecols=["segment"])
            for seg, g in d.groupby("segment"):
                if len(g) >= 30: jobs.append((kind, f.split(os.sep)[-4], f, int(seg)))
    with ProcessPoolExecutor(6) as ex:
        rows = [r for r in ex.map(one, jobs) if r]
    d = pd.DataFrame(rows); d.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_margin_start.csv"), index=False)
    d["ex_real"] = d.real - d.start; d["ex_model"] = d.model - d.start; d["err"] = d.real - d.model
    for k, g in d.groupby("kind"):
        print(f"{k}: {len(g)} | widest = start in model: {(g.ex_model < 0.01).mean():.0%}, in real: {(g.ex_real < 0.01).mean():.0%}")
        for lo, hi in ((-1, 0.01), (0.01, 0.05), (0.05, 0.15), (0.15, 9)):
            h = g[(g.ex_model >= lo) & (g.ex_model < hi)]
            if len(h): print(f"   model goes {lo:+.2f}..{hi:.2f} m beyond its start ({len(h):2d}): real beyond start worst {h.ex_real.max():.3f} | error worst {h.err.max():.3f}")
        print("   error on the EXCESS beyond the start (real excess - model excess): worst", round((g.ex_real - g.ex_model.clip(lower=0)).max(), 3))
