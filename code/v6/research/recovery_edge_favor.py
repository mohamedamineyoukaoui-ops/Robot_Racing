"""Offline: can the experts' follower recover while FAVOURING all wheels inside the paint (2026-11-30:
"not a hard constraint, just favouring it"; exit = 4 wheels out, losing a little time is better than exiting)?

The follower (expert/drive_sequence.Sequence.command) + a soft edge term, driving the FITTED car model of
sysid/closed_loop_sim.py (command delays, steering lag, slide, grip limit) from the recorded start of each saved edge /
fast recovery of recordings_v5 that the best expert drove (its line is the one stored in the frames).
    edge term: when the car, predicted LAG s ahead, is wider than the all-wheels-inside limit (paint - 0.12 m, or the
    line itself where the line is wider), add K_EDGE x excess of curvature towards the centre, and lift the speed
    target by K_LIFT x excess (soft: grows with the excess, nothing changes inside the limit)
Step 1, trust: K = 0 (today's follower) vs what really happened (time over the stretch, widest point).
Step 2: K_EDGE / K_LIFT grid: time over the stretch, wheels over the line, exits (4 wheels).
No simulator, nothing recorded.
    py -3.13 project/v6/research/recovery_edge_favor.py
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
REC = os.path.join(DRIVER, "project", "recordings_v5")
COLS = ["segment", "t", "s", "n", "xi", "speed", "tel_gyro_y", "wheels_out", "plan_speed", "e_line"]
GRID = [(0.0, 0.0), (2.0, 0.0), (5.0, 0.0), (10.0, 0.0), (5.0, 2.0), (10.0, 2.0), (10.0, 5.0), (20.0, 5.0)]
DT, SUB = 0.05, 10
GRIP = 7.11                                                              # fitted grip (car model)


def make_follower(scene, k_edge, k_lift, paint):
    import drive_sequence as D
    import sim_drive as S
    from driver import Car, wrap

    class Favour(D.Sequence):
        def command(self, x, dt=0.05):                                   # drive_sequence.Sequence.command + edge term
            L = self.L
            fresh = self.i_last is None
            s, n, xi = self.locate(x, dt)
            v = max(x[3], 0.0)
            lag = D.lag_at(v)
            s_ff = s + max(v, 1.0) * lag
            self._prev = np.array(x[:3], float)
            xi = xi + S.SLIP_B * v ** 2 * self.at(L.kappa, s)
            d_xi = wrap(self.at(L.xi, s, True) - xi)
            e_pred = (self.at(L.n_off, s) - n) + v * lag * d_xi
            kap = self.at(L.kappa, s_ff) + D.K_E * e_pred + D.K_PSI * d_xi
            n_pred = n + v * lag * np.sin(xi)                            # where the car will be when this acts
            safe = max(paint - 0.12, abs(self.at(L.n_off, s)))           # all wheels inside (or the line's own width)
            excess = max(0.0, abs(n_pred) - safe)
            kap -= np.sign(n_pred) * k_edge * excess                     # soft: towards the centre, grows with excess
            kap = float(np.clip(kap, -S.KAPPA_LOCK, S.KAPPA_LOCK))
            e = n - self.at(L.n_off, s)
            over = float(np.clip((abs(e) - 0.25) / 0.25, 0.0, 1.0))
            lift = float(np.clip(k_lift * excess, 0.0, 0.5))
            dv = (1 - 0.4 * over) * (1 - lift) * self.at(L.v, s) - v
            k_v = D.K_V if dv > 0 else D.K_V_OVER
            a = (1 - over) * self.at(L.a, s + v * S.D_PEDAL) + k_v * dv
            lat = v ** 2 * abs(self.at(L.kappa, s))
            w = float(np.clip((dv - 0.1) / 0.3, 0.0, 1.0)) * (1 - over)
            a = (1 - w) * a + w * Car.a_hi(v, lat)
            vp = self.at(L.v, s)
            a = max(a, float(Car.a_lo(vp, vp ** 2 * abs(self.at(L.kappa, s)))))
            return S.to_controls((np.arctan(kap * Car.L), a), v), s, n
    return Favour(scene)


def rollout(q, x0, kap0, t_max, s_end):
    """sysid/closed_loop_sim.drive from a given state, until the car passes s_end (unwrapped) -> rows"""
    import sim_drive as S
    tr = q.tr
    x, y, th, v = x0
    kap = kap0
    cmds, out, t = [], [], 0.0
    q.i_last = None
    s_prev, s_run = None, None
    while t < t_max:
        lat = v ** 2 * kap
        nose = th - S.SLIP_B * lat
        (st, thr, brk), s, n = q.command(np.array([x, y, nose, v]), DT)
        cmds.append((t, st, thr, brk))
        s_run = s if s_prev is None else s_run + (s - s_prev + tr.length / 2) % tr.length - tr.length / 2
        s_prev = s
        xi = float((th - q.at(tr.th, s, angle=True) + np.pi) % (2 * np.pi) - np.pi)
        out.append((t, s_run, n, xi, v))
        if s_run >= s_end:
            break
        h = DT / SUB
        for _ in range(SUB):
            def last(delay):
                c = [r for r in cmds if r[0] <= t - delay + 1e-9]
                return c[-1] if c else (0, cmds[0][1], cmds[0][2], cmds[0][3])
            cs, cp = last(S.d_steer_at(v)), last(S.D_PEDAL)          # speed-dependent (v6_car_model.md)
            kc = -S.steer_to_kappa(cs[1])
            kap += (kc - kap) * (1 - np.exp(-h / S.TAU))
            vv = max(v, 0.3)
            k_eff = float(np.clip(kap, -GRIP / vv ** 2, GRIP / vv ** 2))
            lat_ = v ** 2 * abs(k_eff)
            drag = S.DRAG0 + S.DRAG1 * v + S.C_LAT * lat_
            a = -S.BRAKE_K * cp[3] - drag if cp[3] > 0 else S.thr_force(v) * max(cp[2], 0) - drag
            x += v * np.cos(th) * h; y += v * np.sin(th) * h
            th += v * k_eff * h
            v = max(v + a * h, 0.0)
            t += h
        if len(cmds) > 20:
            cmds = cmds[-20:]
    return np.array(out)


def wheels(n, xi, line):
    c, s = np.cos(xi), np.sin(xi)
    return np.array([sum(abs(n[k] + dx * s[k] + dy * c[k]) > line for dx in (-0.09, 0.09) for dy in (-0.11, 0.11))
                     for k in range(len(n))])


_BASE = None


def one(job):
    kind, track, f, seg = job
    import sim_drive as S
    from driver import Car
    global _BASE
    if _BASE is None:                                                    # a worker serves several tracks: start every
        _BASE = dict(S.SIM_CAR)                                          # job from the untouched car settings (else one
    S.SIM_CAR.clear(); S.SIM_CAR.update(_BASE)                           # track's settings leak into the next and the
    S.SIM_CAR.update(S.geometry(track).get("expert", {}))                # stored lines no longer match: re-solves)
    Car.configure(**S.SIM_CAR)
    paint = S.geometry(track).get("paint", S.geometry(track)["half_width"])
    w = pd.read_csv(f, usecols=COLS)
    w = w[w.segment == seg].reset_index(drop=True)
    rows = []
    for k_edge, k_lift in GRID:
        q = make_follower(track, k_edge, k_lift, paint)
        tr = q.tr
        if k_edge == 0 and k_lift == 0:                                  # trust: is this today's line?
            line_err = float(np.median(np.abs(w.plan_speed - q.at(q.L.v, w.s.to_numpy()))))
            if line_err > 0.01:
                return [dict(kind=kind, track=track, segment=seg, skipped=f"line changed ({line_err:.3f} m/s)")]
        s = np.unwrap(w.s.to_numpy() / tr.length * 2 * np.pi) * tr.length / (2 * np.pi)
        s0, n0, xi0, v0 = float(s[0]), float(w.n[0]), float(w.xi[0]), float(w.speed[0])
        c = q.at(tr.c[:, 0], s0), q.at(tr.c[:, 1], s0)
        th_c = q.at(tr.th, s0, angle=True)
        nrm = np.array([-np.sin(th_c), np.cos(th_c)])
        p = np.array(c) + n0 * nrm
        kap0 = -float(w.tel_gyro_y[0]) / max(v0, 0.5)
        th = th_c + xi0 + S.SLIP_B * v0 ** 2 * kap0                     # travel direction (the frames store the nose)
        R = rollout(q, (p[0], p[1], th, v0), kap0, t_max=2 * (w.t.iloc[-1] - w.t.iloc[0]) + 2, s_end=s0 + (s[-1] - s[0]))
        done = R[-1, 1] >= s0 + (s[-1] - s[0]) - 1e-6
        wo = wheels(R[:, 2], R[:, 3], paint - 0.01)
        e_end = abs(R[-1, 2] - q.at(q.L.n_off, R[-1, 1]))
        rows.append(dict(kind=kind, track=track, segment=seg, k_edge=k_edge, k_lift=k_lift, metres=s[-1] - s[0],
                         t_real=w.t.iloc[-1] - w.t.iloc[0], n_real=float(w.n.abs().max()), wheels_real=int(w.wheels_out.max()),
                         reached=bool(done), t=float(R[-1, 0]) if done else np.nan, n_max=float(np.abs(R[:, 2]).max()),
                         wheels=int(wo.max()), exit=bool((wo >= 4).any()), back_on_line=bool(e_end <= 0.15)))
    return rows


def main():
    jobs = []
    for kind in ("edge", "fast"):
        for f in sorted(glob.glob(os.path.join(REC, "*", "best", f"{kind}_*", "frames.csv"))):
            d = pd.read_csv(f, usecols=["segment"])
            for seg, g in d.groupby("segment"):
                if len(g) >= 30:
                    jobs.append((kind, f.split(os.sep)[-4], f, int(seg)))
    print(len(jobs), "recoveries driven by best", flush=True)
    with ProcessPoolExecutor(8) as ex:                                  # 8: commit memory (11 ran out)
        rows = []
        for k, rr in enumerate(ex.map(one, jobs, chunksize=2)):
            rows += rr
            if (k + 1) % 16 == 0:
                print(f"  {k + 1} / {len(jobs)} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "recovery_edge_favor.csv"), index=False)
    if "skipped" in df:
        sk = df[df.skipped.notna()]
        print(f"skipped (stored line no longer the recorded one): {len(sk)} -> {sk.track.value_counts().to_dict()}")
        df = df[df.skipped.isna()]
    base = df[(df.k_edge == 0) & (df.k_lift == 0)]
    print(f"\nTRUST (today's follower in the fitted model vs what really happened), {len(base)} recoveries:")
    for kind, g in base.groupby("kind"):
        print(f"  {kind}: time over the stretch median |model - real| {np.median(np.abs(g.t - g.t_real)):.3f} s "
              f"(real median {g.t_real.median():.2f} s) | widest point: model {g.n_max.median():.2f} m, real "
              f"{g.n_real.median():.2f} m | wheels over, model vs real (rows = real): "
              f"{pd.crosstab(g.wheels_real, g.wheels).to_dict()}")
    print("\nGRID (each setting on the same recoveries; time vs today's follower in the model):")
    for kind, g in df.groupby("kind"):
        b = g[(g.k_edge == 0) & (g.k_lift == 0)].set_index("segment")
        print(f" {kind}:")
        for (ke, kl), h in g.groupby(["k_edge", "k_lift"]):
            h = h.set_index("segment")
            dt_ = (h.t - b.t.reindex(h.index)).dropna()
            print(f"   K_EDGE {ke:4.0f} K_LIFT {kl:3.0f}: time {dt_.median():+.3f} s (worst {dt_.max():+.3f}) | "
                  f"2+ wheels over in {100 * (h.wheels >= 2).mean():3.0f} % | 3+ {100 * (h.wheels >= 3).mean():3.0f} % | "
                  f"exits {int(h.exit.sum())} | back on line {100 * h.back_on_line.mean():.0f} % | widest "
                  f"{h.n_max.median():.2f} m")


if __name__ == "__main__":
    main()
