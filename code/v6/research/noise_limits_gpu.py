"""Per-point SAFE noise sizes + edge recoveries in tighter bends (2026-12-03; the operator: "make sure the final 70 GB adds
all kinds of situations the model must see that are not harmful", "make sure it's perfect").

Why: the v6 noise laps had 217 sessions with frames at 3+ wheels over (live 0.59 % of noise frames). In the car model
the old noise left the road in 10 % of 20 s stretches; hand-made corner rules brought it to ~0.03 % but not 0, and
they were checked WITHOUT the model's measured margin. Here every noise push is treated like the edge / fast setups
(recovery_limits_gpu.py, same car model, same follower, same margins, same "safe"):

NOISE   at EVERY road grid point, every expert: the car starts as badly as the recorder lets a push start
        (E0 m off its line and H0 deg off its heading, both towards the push; DV0 m/s over the plan; the slow drift at
        its cap, towards the push, all through the window), then ONE triangular push (as record_v6.Noise):
            steering  STEER_A x STEER_D (s) x both directions
            pedal     PEDAL_A x PEDAL_D (s) x both signs (+ = more gas / less braking, - = more braking); start
                      offset towards the nearer edge of the line
        window T_NOISE s. SAFE = never more than 2 wheels over the line moved in by the margins (0.14 m off the
        line, 0.07 m on it) AND back at the end as with no push (judge() of recovery_limits_gpu). The size limit per
        point = the largest size safe with every smaller size safe too; 0 when even NO push (the worst start + drift)
        is unsafe there (then: no noise and no drift at that point).
EDGE    the recorder's edge starts (recovery_limits_gpu.starts, unchanged sizes, angles, speed, teleport error) at the
        points with 0.5 < |line curvature| <= KAPPA_TIGHT that had none (the old limits only covered <= 0.5).
NOT DONE: starts with wheels already over the line. model_margin_start.py (v6_car_model.md section 6): the real car
        went up to 0.11 m further out than its start even when the model said straight back; with the teleport error
        (0.045 m) a car placed over the line can not be shown to stay <= 2 wheels over. Refused (never-out rule).

-> v6/roads/recovery_limits_v2/<road>.npz, keys (arrays over the road grid):
   <expert>__edge0/4/8   m, the tight-bend points only (0 elsewhere; the old file has the gentle ones)
   <expert>__ns+05 ..    steering push limit for direction + / -, duration 0.5 .. 2.0 s (x10 in the key)
   <expert>__np+05 ..    pedal push limit, sign + / -, duration
   <expert>__nbase       1 where the worst allowed start + drift with no push is safe
    py -3.13 project/v6/research/noise_limits_gpu.py --check
    py -3.13 project/v6/research/noise_limits_gpu.py --part k/n     (n processes)   then  --merge n
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import recovery_limits_gpu as G                                          # noqa: E402  (car model, follower, margins)
from recovery_limits_gpu import S, Car, dev, FT, DT, SUB, wrap_t          # noqa: E402

STEER_A = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]                    # the recorder draws ONLY these sizes
STEER_D = [0.5, 1.0, 1.5, 2.0]                                           # and these durations
PEDAL_A = [0.1, 0.2, 0.3, 0.5, 0.7]
PEDAL_D = [0.5, 1.0, 2.0]
E0, H0, DV0 = 0.05, 2.0, 0.15                                            # a push starts only within these (record_v6)
DRIFT_S, DRIFT_P = 0.03, 0.05                                            # the drift's caps (record_v6)
T_NOISE = 4.0                                                            # longest push 2 s + 2 s to settle
KAPPA_TIGHT = 1.0
MARGIN = G.MODEL_MARGIN["edge"]                                          # pushed off its line: 0.14 m (clean 0.07)
OUT = os.path.join(G.DRIVER, "project", "v6", "roads", "recovery_limits_v2")


def key_s(sign, dur):
    return f"ns{'+' if sign > 0 else '-'}{int(round(dur * 10)):02d}"


def key_p(sign, dur):
    return f"np{'+' if sign > 0 else '-'}{int(round(dur * 10)):02d}"


def noise_rows(tr, L, points):
    """(kind, size, angle, point, x, y, th, v, kappa, offset, variant, a_s, dur_s, a_p, dur_p, bias_s, bias_p)"""
    rows = []
    h0 = math.radians(H0)
    for i in points:
        for sig in (-1.0, 1.0):                                          # + steering moves the car to -n
            n = L.n_off[i] - sig * E0
            p = tr.c[i] + n * tr.nrm[i]
            th = L.th[i] - sig * h0
            base = ("noise", 0.0, 0.0, int(i), p[0], p[1], th, L.v[i] + DV0, L.kappa[i], E0)
            rows.append(base + (key_s(sig, 0) + "b", 0.0, 1.0, 0.0, 1.0, sig * DRIFT_S, DRIFT_P))
            for d in STEER_D:
                for a in STEER_A:
                    rows.append(base[:1] + (a,) + base[2:] + (key_s(sig, d), sig * a, d, 0.0, 1.0, sig * DRIFT_S, DRIFT_P))
        side = 1.0 if L.n_off[i] >= 0 else -1.0                          # the nearer edge of the line
        n = L.n_off[i] + side * E0
        p = tr.c[i] + n * tr.nrm[i]
        th = L.th[i] + side * h0
        for rho in (-1.0, 1.0):
            base = ("noise", 0.0, 0.0, int(i), p[0], p[1], th, L.v[i] + DV0, L.kappa[i], E0)
            rows.append(base + (key_p(rho, 0) + "b", 0.0, 1.0, 0.0, 1.0, -side * DRIFT_S, rho * DRIFT_P))
            for d in PEDAL_D:
                for a in PEDAL_A:
                    rows.append(base[:1] + (a,) + base[2:] + (key_p(rho, d), 0.0, 1.0, rho * a, d, -side * DRIFT_S,
                                                              rho * DRIFT_P))
    return rows


def edge_rows(tr, L, rng):
    """recovery_limits_gpu.starts' edge starts, only at 0.5 < |kappa| <= KAPPA_TIGHT (+ their no-push rows)"""
    k = np.abs(L.kappa)
    keep = set(np.flatnonzero((k > 0.5) & (k <= KAPPA_TIGHT)).tolist())
    if not keep:
        return []
    kap0 = L.kappa
    L.kappa = np.where(k <= KAPPA_TIGHT, 0.0, 9.0)                         # starts() picks |kappa| <= 0.5 points
    try:
        rr = G.starts(None, 0, "", "", tr, L, rng, None)
    finally:
        L.kappa = kap0
    out = []
    for q in rr:
        if q[0] == "edge" and q[3] in keep:
            q = list(q); q[8] = float(kap0[q[3]])                         # the real curvature as the start state
            out.append(tuple(q) + (0.0, 1.0, 0.0, 1.0, 0.0, 0.0))
    return out


def run_push(sim, x, y, th, v, kap, i0, T, push, margin=0.0, tol=0.0):
    """= recovery_limits_gpu.Sim.run (unchanged car model) + the push and drift added to the follower's commands
    before the delays, as record.py Rec.step adds the noise (steering clipped to +-1, pedal = throttle or -brake)"""
    a_s, d_s, a_p, d_p, b_s, b_p = push
    P = sim.P
    B = x.shape[0]
    hist = []
    i_last = i0.clone()
    wmax = torch.zeros(B, dtype=torch.long, device=dev)
    tail = []
    steps = int(round(T / DT))
    h = DT / SUB
    wl0 = P.paint[sim.c] - 0.01 - tol
    for k in range(steps):
        nose = th - S.SLIP_B * v ** 2 * kap
        st, thr, brk, s, n, xi, i_last = sim.command(x, y, nose, v, i_last, DT)
        t_now = k * DT
        ps = torch.clamp(t_now / d_s, 0.0, 1.0)
        tri_s = torch.where(t_now < d_s, 1 - (2 * ps - 1).abs(), torch.zeros_like(ps))
        pp = torch.clamp(t_now / d_p, 0.0, 1.0)
        tri_p = torch.where(t_now < d_p, 1 - (2 * pp - 1).abs(), torch.zeros_like(pp))
        st = torch.clamp(st + a_s * tri_s + b_s, -1.0, 1.0)
        ped = torch.where(brk > 0, -brk, thr) + a_p * tri_p + b_p
        ped = torch.clamp(ped, -1.0, 1.0)
        thr, brk = torch.clamp(ped, min=0.0), torch.clamp(-ped, min=0.0)
        hist.append((st, thr, brk))
        base = k + 1 - len(hist)
        xr = wrap_t(th - sim.at(P.th, s, True))
        c_, s_ = torch.cos(xr), torch.sin(xr)
        off = (n - sim.at(P.n_off, s)).abs() > 0.10
        wl = wl0 - torch.where(off, torch.full_like(n, margin), torch.full_like(n, min(margin, G.MARGIN_CLEAN)))
        wo = sum((n + dx * s_ + dy * c_).abs() > wl for dx in (-0.09, 0.09) for dy in (-0.11, 0.11))
        wmax = torch.maximum(wmax, wo)
        tail.append(((n - sim.at(P.n_off, s)).abs(), v - sim.at(P.v, s)))
        tail = tail[-5:]
        t0 = k * DT
        Hs = torch.stack([q[0] for q in hist])
        bi = torch.arange(B, device=dev)
        for j in range(SUB):
            t = t0 + j * h
            dst = torch.clamp(S.D_STEER_SLOPE * (v - S.D_STEER_V0), 0.0, S.D_STEER)
            ks = torch.clamp(torch.floor((t - dst) / DT + 1e-9).long(), 0, k) - base
            kp = max(0, min(k, int(math.floor((t - S.D_PEDAL) / DT + 1e-9))))
            cs, cp = (Hs[torch.clamp(ks, min=0), bi],), hist[max(kp - base, 0)]
            a_ = cs[0].abs()
            kk = torch.where(a_ <= S.STEER_KNEE, a_ * S.K_STEER,
                             S.KAPPA_KNEE + (a_ - S.STEER_KNEE) * (S.KAPPA_LOCK - S.KAPPA_KNEE) / (1 - S.STEER_KNEE))
            kc = -torch.sign(cs[0]) * kk
            kap = kap + (kc - kap) * (1 - math.exp(-h / S.TAU))
            vv = torch.clamp(v, min=0.3)
            k_eff = torch.maximum(torch.minimum(kap, 7.11 / vv ** 2), -7.11 / vv ** 2)
            lat_ = v ** 2 * k_eff.abs()
            drag = S.DRAG0 + S.DRAG1 * v + S.C_LAT * lat_
            a = torch.where(cp[2] > 0, -S.BRAKE_K * cp[2] - drag,
                            (S.THR_A0 - S.THR_A1 * v - S.THR_A2 * v ** 2) * torch.clamp(cp[1], min=0) - drag)
            x = x + v * torch.cos(th) * h
            y = y + v * torch.sin(th) * h
            th = th + v * k_eff * h
            v = torch.clamp(v + a * h, min=0.0)
        hist = hist[-5:]
        if dev.type == "cuda":
            torch.cuda.synchronize()
            time.sleep(G.PAUSE)
    e_end = torch.stack([e for e, _ in tail]).max(0).values
    dv_end = torch.stack([dv for _, dv in tail]).max(0).values
    return wmax, e_end, dv_end


@torch.inference_mode()
def simulate(P, rows, cids, T, margin, tol, chunk=G.CHUNK):
    out = [], [], []
    for a in range(0, len(rows), chunk):
        while G.gpu_temp() >= 80:
            print("  GPU at 80 C: pausing 30 s", flush=True)
            time.sleep(30)
        r = rows[a:a + chunk]
        cid = torch.as_tensor(cids[a:a + chunk], device=dev)
        col = lambda j: torch.as_tensor([q[j] for q in r], dtype=FT, device=dev)  # noqa: E731
        sim = G.Sim(P, cid)
        w, x, b = run_push(sim, col(4), col(5), col(6), col(7), col(8), torch.as_tensor([q[3] for q in r], device=dev),
                           T, tuple(col(j) for j in range(11, 17)), margin, tol)
        for o, z in zip(out, (w, x, b)):
            o.append(z.cpu())
    return tuple(torch.cat(o).numpy() for o in out)


def judge_noise(df):
    """per road x expert x point x key: the largest size safe with all smaller safe; 0 if the no-push row is unsafe"""
    import pandas as pd
    base = df[df.variant.str.endswith("b")].copy()
    base["key"] = base.variant.str[:3]                                   # ns+ / ns- / np+ / np-
    base["base_ok"] = base.wheels <= 2
    b = base.set_index(["road", "expert", "point", "key"])[["e_end", "dv_end", "base_ok"]]
    b.columns = ["base_e", "base_dv", "base_ok"]
    d = df[~df.variant.str.endswith("b")].copy()
    d["key"] = d.variant.str[:3]
    d = d.join(b, on=["road", "expert", "point", "key"])
    d["back"] = ((d.e_end <= np.maximum(0.15, d.base_e + 0.05) - G.BACK_TOL)
                 & (d.dv_end <= np.maximum(0.25, d.base_dv + 0.05) - G.BACK_TOL))
    d["safe"] = (d.wheels <= 2) & d.back & d.base_ok
    d = d.sort_values(["road", "expert", "point", "variant", "size"])
    d["ok_so_far"] = d.groupby(["road", "expert", "point", "variant"]).safe.cummin()
    lim = d[d.ok_so_far].groupby(["road", "expert", "point", "variant"])["size"].max()
    pts = d[["road", "expert", "point", "variant"]].drop_duplicates().set_index(["road", "expert", "point", "variant"])
    pts["limit"] = lim.reindex(pts.index).fillna(0.0)
    nb = base.groupby(["road", "expert", "point"]).base_ok.all().reset_index()
    return pts.reset_index(), nb


def check():
    """the push rollout vs the CPU drive the recorder test uses (scratch noise test = recovery_edge_favor model with
    the noise added before the delays), no margin, on random push rows of one road"""
    import recovery_edge_favor as RF
    road = "loop_v6_mix3"
    combos = [(road, "best", G.load_combo(road, "best"))]
    P = G.Pack(combos)
    tr, L, paint = combos[0][2]
    rng = np.random.default_rng(1)
    rows = noise_rows(tr, L, rng.choice(tr.n, 30, replace=False))
    rows = [rows[k] for k in rng.choice(len(rows), 60, replace=False)]
    w, _, _ = simulate(P, rows, [0] * len(rows), T_NOISE, 0.0, 0.0)
    q = RF.make_follower(road, 0.0, 0.0, paint)
    agree, worst = 0, 0
    for k, r in enumerate(rows):
        wo = cpu_drive(q, r, paint, RF)
        agree += int(wo == w[k]); worst = max(worst, abs(int(wo) - int(w[k])))
        if k < 10:
            print(f"  {r[10]:>6} a_s {r[11]:+.2f} a_p {r[13]:+.2f}: wheels GPU {w[k]} CPU {wo}")
    print(f"check: most wheels over agree on {agree} / {len(rows)} starts (largest difference {worst})")


def cpu_drive(q, r, paint, RF):
    """recovery_edge_favor.rollout's model, written out with the push (same as scratch noise_offroad_test.drive)"""
    x, y, th, v, kap = r[4], r[5], r[6], r[7], r[8]
    a_s, d_s, a_p, d_p, b_s, b_p = r[11:17]
    tr = q.tr
    cmds, t, worst = [], 0.0, 0
    q.i_last = None
    while t < T_NOISE - 1e-9:
        nose = th - S.SLIP_B * v ** 2 * kap
        (st, thr, brk), s, n = q.command(np.array([x, y, nose, v]), RF.DT)
        xi = float(wrap(th - q.at(tr.th, s, angle=True)))
        tri = lambda tt, dd: (1 - abs(2 * tt / dd - 1)) if tt < dd else 0.0  # noqa: E731
        st = float(np.clip(st + a_s * tri(t, d_s) + b_s, -1, 1))
        ped = float(np.clip((-brk if brk > 0 else thr) + a_p * tri(t, d_p) + b_p, -1, 1))
        thr, brk = max(ped, 0.0), max(-ped, 0.0)
        cmds.append((t, st, thr, brk))
        worst = max(worst, int(RF.wheels(np.array([n]), np.array([xi]), paint - 0.01)[0]))
        h = RF.DT / RF.SUB
        for _ in range(RF.SUB):
            def last(delay):
                c = [c for c in cmds if c[0] <= t - delay + 1e-9]
                return c[-1] if c else cmds[0]
            cs, cp = last(S.d_steer_at(v)), last(S.D_PEDAL)
            kc = -S.steer_to_kappa(cs[1])
            kap += (kc - kap) * (1 - np.exp(-h / S.TAU))
            vv = max(v, 0.3)
            k_eff = float(np.clip(kap, -RF.GRIP / vv ** 2, RF.GRIP / vv ** 2))
            drag = S.DRAG0 + S.DRAG1 * v + S.C_LAT * v ** 2 * abs(k_eff)
            a = -S.BRAKE_K * cp[3] - drag if cp[3] > 0 else S.thr_force(v) * max(cp[2], 0) - drag
            x += v * np.cos(th) * h; y += v * np.sin(th) * h
            th += v * k_eff * h
            v = max(v + a * h, 0.0)
            t += h
        t = round(t, 6)
        cmds = cmds[-20:]
    return worst


from driver import wrap  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--roads", default=None)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--group", type=int, default=2)
    ap.add_argument("--merge", type=int, default=0)
    ap.add_argument("--edge-only", action="store_true", help="only the tight-bend edge starts (the noise grid was "
                    "dropped 2026-12-03: open-loop pushes are too sensitive to the start state, see the docstring)")
    args = ap.parse_args()
    Car.configure(**S.SIM_CAR)
    G.guard("at start")
    if args.check:
        return check()
    if args.merge:
        return merge(args.merge)
    import pandas as pd
    roads = args.roads.split(",") if args.roads else json.load(
        open(os.path.join(G.DRIVER, "project", "v6", "roads", "training_roads.json")))["training"]
    kp, npart = (int(q) for q in args.part.split("/"))
    roads = roads[kp::npart]
    print(f"{len(roads)} roads (part {kp}/{npart}) | {dev}", flush=True)
    rng = np.random.default_rng(0)
    t_all = time.time()
    for g0 in range(0, len(roads), args.group):
        part_f = os.path.join(HERE, "noise_limits_parts", f"{roads[g0]}{'.edge' if args.edge_only else ''}.done")
        if os.path.exists(part_f):                                       # resumable: one file per group
            continue
        G.guard(f"before roads {g0 + 1}-{min(g0 + args.group, len(roads))}")
        combos = [(r, e, G.load_combo(r, e)) for r in roads[g0:g0 + args.group] for e in G.experts_of(r)]
        P = G.Pack(combos)
        nres, eres = [], []
        for k, (r, e, (tr, L, paint)) in enumerate(combos):
            if not args.edge_only:
                nr = noise_rows(tr, L, range(tr.n))
                w, x, b = simulate(P, nr, [k] * len(nr), T_NOISE, MARGIN, G.NUM_TOL)
                nres += [(r, e, q[1], q[3], q[10], int(w[m]), float(x[m]), float(b[m])) for m, q in enumerate(nr)]
            er = edge_rows(tr, L, rng)
            if er:
                w, x, b = simulate(P, er, [k] * len(er), G.T_EDGE, G.MODEL_MARGIN["edge"], G.NUM_TOL)
                eres += [(r, e, "edge", q[1], q[2], q[3], q[10], int(w[m]), float(x[m]), float(b[m]))
                         for m, q in enumerate(er)]
        os.makedirs(os.path.dirname(part_f), exist_ok=True)
        tag = roads[g0]
        if nres:
            nd = pd.DataFrame(nres, columns=["road", "expert", "size", "point", "variant", "wheels", "e_end", "dv_end"])
            pts, nb = judge_noise(nd)
            pts.to_csv(os.path.join(HERE, "noise_limits_parts", f"{tag}_noise.csv"), index=False)
            nb.to_csv(os.path.join(HERE, "noise_limits_parts", f"{tag}_nbase.csv"), index=False)
        if eres:
            ed = pd.DataFrame(eres, columns=["road", "expert", "kind", "size", "angle", "point", "variant", "wheels",
                                             "e_end", "dv_end"])
            agg, _, epts = G.judge(ed)
            epts.to_csv(os.path.join(HERE, "noise_limits_parts", f"{tag}_edge.csv"), index=False)
            agg.to_csv(os.path.join(HERE, "noise_limits_parts", f"{tag}_edge_agg.csv"), index=False)
        open(part_f, "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        del P, combos, nres, eres
        print(f"  roads {g0 + 1}-{min(g0 + args.group, len(roads))} done ({time.time() - t_all:.0f} s)", flush=True)
    G.guard("at the end")


def merge(_n):
    """the tight-bend edge limits -> recovery_limits_v2/<road>.npz (<expert>__edge0/4/8; 0 where not computed).
    (The per-point noise tables were dropped 2026-12-03: open-loop pushes proved too sensitive to the start state.)"""
    import glob
    import pandas as pd
    d = os.path.join(HERE, "noise_limits_parts")
    edge = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "*_edge.csv"))))
    os.makedirs(OUT, exist_ok=True)
    for road, g in edge.groupby("road"):
        n = G.load_combo(road, "best")[0].n
        arrs = {}
        for (e, ang), h in g.groupby(["expert", "angle"]):
            a = np.zeros(n, np.float32)
            a[h.point.to_numpy(int)] = h.limit.to_numpy(float)
            arrs[f"{e}__edge{int(ang)}"] = a
        tmp = os.path.join(OUT, f"_{road}.tmp.npz")                     # atomic: the recorder may be reading
        np.savez(tmp, **arrs)
        os.replace(tmp, os.path.join(OUT, f"{road}.npz"))
    print("->", OUT, f"({edge.road.nunique()} roads with tight bends)")
    print("tight-bend edge (0.5 < |kappa| <= 1.0): share of points x experts with a push (>= 0.1 m), per angle")
    for ang, h in edge.groupby("angle"):
        print(f"  {int(ang)} deg: {100 * (h.limit >= 0.1).mean():.0f}%, median limit "
              f"{h.limit[h.limit > 0].median() if (h.limit > 0).any() else 0:.2f} m, {len(h)} points x experts")


if __name__ == "__main__":
    main()
