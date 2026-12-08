"""Offline: how good are the experts' recoveries? (2026-11-30: "recovering without exiting and losing some
time is better than exiting and entering with optimal time"; exit = 4 wheels out)

For each saved edge / fast recovery of recordings_v5 (the recorded car, driven by the expert's follower), the same
stretch of road is re-planned from the car's recorded state at the window's start with the experts' own solver
(same car model, steering lag, grip, limits, that expert's smoothness weight): minimum time, ending back on the
expert's line (within the recorder's own "recovered" tolerance: 0.15 m, 0.25 m/s), never further out than the edge
limit. Compared over the same stretch (start point -> end point of the window):
    time lost      vs the expert driving its own line through that stretch at plan speed
    closest edge   the largest |n| and the most wheels out along the way
No simulator; nothing is recorded.
    py -3.13 project/v6/research/recovery_compare.py [--edge 200] [--fast 999]
-> project/v6/research/recovery_compare.csv + a printed summary
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
REC = os.path.join(DRIVER, "project", "recordings_v5")
COLS = ["segment", "t", "s", "n", "xi", "speed", "tel_gyro_y", "wheels_out", "hit", "plan_speed", "e_line", "xi_line"]


def windows(kinds_n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for kind, n_max in kinds_n.items():
        found = []
        for f in sorted(glob.glob(os.path.join(REC, "*", "*", f"{kind}_*", "frames.csv"))):
            track, expert = f.split(os.sep)[-4], f.split(os.sep)[-3]
            if expert != "best":                                         # the frames store BEST's line (e_line, xi_line,
                continue                                                 # plan_speed), whoever drives: exact only for best
            d = pd.read_csv(f, usecols=COLS)
            for seg, w in d.groupby("segment"):
                if len(w) >= 30:
                    found.append((kind, track, expert, f, int(seg)))
        pick = rng.permutation(len(found))[:n_max]
        out += [found[i] for i in sorted(pick)]
    return out


_cache = {}


def setup(track):
    import sim_drive as S
    from driver import Car
    if track not in _cache:
        S.SIM_CAR.update(S.geometry(track).get("expert", {}))
        Car.configure(**S.SIM_CAR)
        k = S.geometry(track).get("kappa_max")
        if k:
            Car.delta_max = float(np.arctan(k * Car.L))
        tr = S.load_track(track)
        _cache[track] = (tr, S.geometry(track).get("margin", 0.12))
    return _cache[track]


def line_of(track, expert, tr, margin):
    import sim_drive as S
    import expert_family as X
    if expert == "best":
        b = S.load_line(tr, track, margin)
        return dict(n_off=b.n_off, xi=b.xi, v=b.v), 1.0, 1.0
    fam = json.load(open(os.path.join(S.DATA, f"family_{track}.json")))
    r = fam["smooth"][expert.replace("smooth", "")]
    sol = X.load_solution(os.path.join(S.DATA, f"family_{track}_{expert}.npz"))
    return sol, float(r.get("W") or 1.0), float(r.get("grip_scale") or 1.0)


def plan(tr, margin, L, i0, N, x0, d0, W, mu_scale, n_lim):
    """L: the expert's line ALONG THIS STRETCH (arrays of N: n_off, xi, v), rebuilt from the recording"""
    """open stretch i0 .. i0+N-1 (track points), start = the recorded state, end = back on the line"""
    import casadi as ca
    import sim_drive as S
    from driver import Car, _frenet_step
    idx = (i0 + np.arange(N)) % tr.n
    ds, kc = tr.ds, tr.kappa[idx]
    v_max, dm, mu = Car.v_max, Car.delta_max, Car.mu_g * mu_scale
    opti = ca.Opti()
    n, xi, v = opti.variable(N), opti.variable(N), opti.variable(N)
    d, dc, a = opti.variable(N), opti.variable(N), opti.variable(N)
    kap = ca.tan(d) / Car.L
    lat = v ** 2 * ca.sqrt(kap ** 2 + 1e-4)
    T = 0
    for i in range(N - 1):
        dt = _frenet_step(opti, (n[i + 1], xi[i + 1], v[i + 1]), (n[i], xi[i], v[i]), kap[i], kap[i + 1], a[i],
                          kc[i], kc[i + 1], ds)
        opti.subject_to(d[i + 1] == dc[i] + (d[i] - dc[i]) * ca.exp(-dt / S.TAU))
        T += dt
    reg = W * (1e-3 * ca.sumsqr(dc[1:] - dc[:-1]) / ds + 1e-4 * ca.sumsqr(a[1:] - a[:-1]) / ds)
    opti.minimize(T + reg)
    e = -1
    opti.subject_to([opti.bounded(-n_lim, n, n_lim), opti.bounded(0.3, v, v_max), opti.bounded(-dm, d, dm),
                     opti.bounded(-dm, dc, dm), a <= Car.a_hi(v, lat), a >= Car.a_lo(v, lat),
                     opti.bounded(-1.2, xi, 1.2), (v ** 2 * kap) ** 2 + a ** 2 <= mu ** 2,
                     n[0] == x0[0], xi[0] == x0[1], v[0] == x0[2], d[0] == d0,
                     opti.bounded(L["n_off"][e] - 0.15, n[-1], L["n_off"][e] + 0.15),
                     opti.bounded(L["v"][e] - 0.25, v[-1], L["v"][e] + 0.25),
                     opti.bounded(L["xi"][e] - 0.1, xi[-1], L["xi"][e] + 0.1)])
    w = np.linspace(0, 1, N)                                                # start: from the state to the line
    opti.set_initial(n, (1 - w) * x0[0] + w * L["n_off"])
    opti.set_initial(xi, (1 - w) * x0[1] + w * L["xi"])
    opti.set_initial(v, np.clip((1 - w) * x0[2] + w * L["v"], 0.4, v_max))
    opti.set_initial(d, (1 - w) * d0)
    opti.set_initial(dc, (1 - w) * d0)
    opti.solver("ipopt", {"print_time": False, "expand": True, "error_on_fail": False},
                {"print_level": 0, "max_iter": 2000, "tol": 1e-6, "acceptable_tol": 1e-4, "sb": "yes"})
    try:
        sol = opti.solve_limited()
        st = opti.stats()
        ok = st["success"] or st["return_status"] == "Solved_To_Acceptable_Level"
        val = sol.value
    except RuntimeError:
        return None
    if not ok:
        return None
    return dict(T=float(val(T)), n=np.array(val(n)).ravel(), xi=np.array(val(xi)).ravel())


def wheels(n, xi, line):
    c, s = np.cos(xi), np.sin(xi)
    return max(sum(abs(n[k] + dx * s[k] + dy * c[k]) > line for dx in (-0.09, 0.09) for dy in (-0.11, 0.11))
               for k in range(len(n)))


def one(job):
    kind, track, expert, f, seg = job
    try:
        import sim_drive as S
        tr, margin = setup(track)
        W = 1.0
        if expert != "best":                                                # that expert's smoothness weight
            fam = json.load(open(os.path.join(S.DATA, f"family_{track}.json")))
            W = float((fam["smooth"].get(expert.replace("smooth", "")) or {}).get("W") or 1.0)
        w = pd.read_csv(f, usecols=COLS)
        w = w[w.segment == seg].reset_index(drop=True)
        s = np.unwrap(w.s.to_numpy() / tr.length * 2 * np.pi) * tr.length / (2 * np.pi)
        i0 = int(np.ceil(s[0] / tr.ds))
        i1 = int(np.floor(s[-1] / tr.ds))
        N = i1 - i0 + 1
        if N < 20:
            return None
        sa, sb = i0 * tr.ds, i1 * tr.ds
        grid = sa + tr.ds * np.arange(N)
        # the expert's line as it was WHEN RECORDED (the stored lines were re-solved later): every frame stores the
        # car's offset from the line (e_line), its heading relative to it (xi_line) and the plan speed
        L = dict(n_off=np.interp(grid, s, w.n - w.e_line), xi=np.interp(grid, s, w.xi - w.xi_line),
                 v=np.interp(grid, s, w.plan_speed))
        t_fol = float(np.interp(sb, s, w.t) - np.interp(sa, s, w.t))   # the follower, same stretch
        x0 = [float(np.interp(sa, s, w[c])) for c in ("n", "xi", "speed")]
        g0 = float(np.interp(sa, s, w.tel_gyro_y))
        d0 = float(np.clip(np.arctan(-g0 / max(x0[2], 0.5) * __import__("driver").Car.L), -0.6, 0.6))
        v_line = np.maximum(L["v"], 0.3)
        t_nom = float(np.sum(tr.ds / ((v_line[1:] + v_line[:-1]) / 2)))   # the expert on its own line
        paint = S.geometry(track).get("paint", tr.hw)
        sel = (s >= sa) & (s <= sb)
        row = dict(kind=kind, track=track, expert=expert, session=os.path.basename(os.path.dirname(f)), segment=seg,
                   metres=round(sb - sa, 2), n0=round(x0[0], 3), over_plan0=round(x0[2] - float(L["v"][0]), 3),
                   t_line=round(t_nom, 3), t_follower=round(t_fol, 3),
                   follower_max_n=round(float(np.abs(w.n[sel]).max()), 3),
                   follower_wheels=int(w.wheels_out[sel].max()))
        # A: every wheel inside the paint (the start may already be wider: then no wider than the start)
        # B: up to 2 wheels over the line (centre on the paint), the recorder's own limit (3 = failed)
        for tag, lim in (("A", paint - 0.12), ("B", paint - 0.01)):
            r = plan(tr, margin, L, i0, N, x0, d0, W, 1.0, max(lim, abs(x0[0]) + 0.02))
            row[f"{tag}_ok"] = r is not None
            if r is not None:
                row.update({f"{tag}_t": round(r["T"], 3), f"{tag}_max_n": round(float(np.abs(r["n"]).max()), 3),
                            f"{tag}_wheels": int(wheels(r["n"], r["xi"], paint - 0.01))})
        return row
    except Exception as e:                                                  # noqa: BLE001
        return dict(kind=kind, track=track, expert=expert, session=os.path.basename(os.path.dirname(f)),
                    segment=seg, error=repr(e)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", type=int, default=200)
    ap.add_argument("--fast", type=int, default=999)
    ap.add_argument("--workers", type=int, default=11)
    args = ap.parse_args()
    jobs = windows({"edge": args.edge, "fast": args.fast})
    print(len(jobs), "recoveries", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for r in ex.map(one, jobs, chunksize=4) if r is not None]
    df = pd.DataFrame(rows)
    out = os.path.join(HERE, "recovery_compare.csv")
    df.to_csv(out, index=False)
    if "error" in df:
        print("errors:", df.error.notna().sum(), df.error.dropna().head(3).tolist())
        df = df[df.error.isna()]
    for kind, g in df.groupby("kind"):
        print(f"\n{kind}: {len(g)} recoveries (median {g.metres.median():.1f} m, start {g.n0.abs().median():.2f} m off "
              f"the centre, {g.over_plan0.median():+.2f} m/s vs plan)")
        print(f"  follower: time lost vs the line {np.median(g.t_follower - g.t_line):+.3f} s | widest "
              f"{g.follower_max_n.median():.2f} m | most wheels out {g.follower_wheels.value_counts().sort_index().to_dict()}")
        for tag, name in (("A", "planner, all wheels in"), ("B", "planner, <= 2 wheels over")):
            ok = g[g[f"{tag}_ok"] == True]                                  # noqa: E712
            if not len(ok):
                print(f"  {name}: no way back in any"); continue
            print(f"  {name}: found in {100 * len(ok) / len(g):.0f} % | time lost {np.median(ok[f'{tag}_t'] - ok.t_line):+.3f}"
                  f" s (follower on the same: {np.median(ok.t_follower - ok.t_line):+.3f}) | faster than the follower in "
                  f"{100 * (ok[f'{tag}_t'] < ok.t_follower).mean():.0f} %, median gain "
                  f"{np.median(ok.t_follower - ok[f'{tag}_t']):.3f} s | widest {ok[f'{tag}_max_n'].median():.2f} m | "
                  f"wheels {ok[f'{tag}_wheels'].value_counts().sort_index().to_dict()}")
    print("->", out)


if __name__ == "__main__":
    main()
