"""Every expert of every training road driving plain laps in the car model (2026-11-30, re-verification): does any
expert, with NO push, come close to the paint? Current car model (speed-dependent steering delay), the live follower.
3 laps from 3 starts per road x expert. Reported against the REAL paint (no margin) and with the following-its-line
margin (MARGIN_CLEAN): most wheels over, furthest over its own line, most speed over the plan.
    py -3.13 project/v6/research/expert_laps_audit.py  -> expert_laps_audit.csv
"""
import json
import math
import os
import sys
import time

os.environ.setdefault("RL_DEVICE", "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
import torch                                                             # noqa: E402

import recovery_limits_gpu as G                                          # noqa: E402

S = G.S
torch.set_num_threads(int(os.environ.get("AUDIT_THREADS", "4")))


@torch.inference_mode()
def laps(sim, x, y, th, v, kap, i0, T):
    """recovery_limits_gpu.Sim.run, kept per car: most wheels over the paint / over the paint moved in by MARGIN_CLEAN,
    furthest from its line, most speed over its plan"""
    P = sim.P
    B = x.shape[0]
    hist, i_last = [], i0.clone()
    w0 = torch.zeros(B, dtype=torch.long); w1 = torch.zeros(B, dtype=torch.long)
    emax = torch.zeros(B); dvmax = torch.zeros(B); smax = torch.zeros(B)
    wl = P.paint[sim.c] - 0.01
    h = G.DT / G.SUB
    bi = torch.arange(B)
    for k in range(int(round(T / G.DT))):
        nose = th - S.SLIP_B * v ** 2 * kap
        st, thr, brk, s, n, xi, i_last = sim.command(x, y, nose, v, i_last, G.DT)
        hist.append((st, thr, brk))
        base = k + 1 - len(hist)
        xr = G.wrap_t(th - sim.at(P.th, s, True))
        c_, s_ = torch.cos(xr), torch.sin(xr)
        far = [(n + dx * s_ + dy * c_).abs() for dx in (-0.09, 0.09) for dy in (-0.11, 0.11)]
        w0 = torch.maximum(w0, sum(f > wl for f in far))
        w1 = torch.maximum(w1, sum(f > wl - G.MARGIN_CLEAN for f in far))
        if k * G.DT > 1.0:                                               # after the start settles
            emax = torch.maximum(emax, (n - sim.at(P.n_off, s)).abs())
            dvmax = torch.maximum(dvmax, v - sim.at(P.v, s))
        Hs = torch.stack([q[0] for q in hist])
        for j in range(G.SUB):
            t = k * G.DT + j * h
            dst = torch.clamp(S.D_STEER_SLOPE * (v - S.D_STEER_V0), 0.0, S.D_STEER)
            ks = torch.clamp(torch.floor((t - dst) / G.DT + 1e-9).long(), 0, k) - base
            kp = max(0, min(k, int(math.floor((t - S.D_PEDAL) / G.DT + 1e-9)))) - base
            cs, cp = Hs[torch.clamp(ks, min=0), bi], hist[max(kp, 0)]
            a_ = cs.abs()
            kk = torch.where(a_ <= S.STEER_KNEE, a_ * S.K_STEER,
                             S.KAPPA_KNEE + (a_ - S.STEER_KNEE) * (S.KAPPA_LOCK - S.KAPPA_KNEE) / (1 - S.STEER_KNEE))
            kap = kap + (-torch.sign(cs) * kk - kap) * (1 - math.exp(-h / S.TAU))
            vv = torch.clamp(v, min=0.3)
            k_eff = torch.maximum(torch.minimum(kap, 7.11 / vv ** 2), -7.11 / vv ** 2)
            drag = S.DRAG0 + S.DRAG1 * v + S.C_LAT * v ** 2 * k_eff.abs()
            a = torch.where(cp[2] > 0, -S.BRAKE_K * cp[2] - drag,
                            (S.THR_A0 - S.THR_A1 * v - S.THR_A2 * v ** 2) * torch.clamp(cp[1], min=0) - drag)
            x = x + v * torch.cos(th) * h
            y = y + v * torch.sin(th) * h
            th = th + v * k_eff * h
            v = torch.clamp(v + a * h, min=0.0)
            smax = torch.maximum(smax, v)
        hist = hist[-5:]
    return w0, w1, emax, dvmax


def main():
    G.Car.configure(**S.SIM_CAR)
    which = os.environ.get("AUDIT_ROADS", "training")
    rr = json.load(open(os.path.join(G.DRIVER, "project", "v6", "roads", "training_roads.json")))
    roads = rr["training"] + (rr["heldout"] if which == "all" else [])
    out, t0 = [], time.time()
    for r in roads:
        combos = [(r, e, G.load_combo(r, e)) for e in G.experts_of(r)]
        P = G.Pack(combos)
        rows, cids, T = [], [], 0.0
        for k, (_, e, (tr, L, paint)) in enumerate(combos):
            for i0 in (0, tr.n // 3, 2 * tr.n // 3):
                rows.append((L.p[i0, 0], L.p[i0, 1], L.th[i0], L.v[i0], L.kappa[i0], i0)); cids.append(k)
            T = max(T, 3.0 * float(np.sum(tr.ds / np.maximum(L.v, 0.3))) + 1.0)
        col = lambda j: torch.as_tensor([q[j] for q in rows], dtype=G.FT)  # noqa: E731
        sim = G.Sim(P, torch.as_tensor(cids))
        w0, w1, e, dv = laps(sim, col(0), col(1), col(2), col(3), col(4), torch.as_tensor([q[5] for q in rows]), T)
        for m, k in enumerate(cids):
            out.append(dict(road=r, expert=combos[k][1], start=rows[m][5], wheels=int(w0[m]), wheels_margin=int(w1[m]),
                            off_line=float(e[m]), over_plan=float(dv[m])))
        print(f"  {r} ({time.time() - t0:.0f} s)", flush=True)
    d = pd.DataFrame(out)
    d.to_csv(os.path.join(HERE, "expert_laps_audit.csv"), index=False)
    g = d.groupby(["road", "expert"]).agg(wheels=("wheels", "max"), wheels_margin=("wheels_margin", "max"),
                                          off_line=("off_line", "max"), over_plan=("over_plan", "max")).reset_index()
    print(f"\n{len(g)} road x expert pairs, 3 laps x 3 starts each")
    print("most wheels over the REAL paint:", g.wheels.value_counts().sort_index().to_dict())
    print("most wheels over the paint moved in by the following margin:", g.wheels_margin.value_counts().sort_index().to_dict())
    print("furthest from its own line (m): p50 %.2f p90 %.2f p99 %.2f max %.2f" % tuple(np.percentile(g.off_line, [50, 90, 99, 100])))
    print("most speed over its plan (m/s): p50 %.2f p90 %.2f p99 %.2f max %.2f" % tuple(np.percentile(g.over_plan, [50, 90, 99, 100])))
    print("\npairs with 3+ wheels over the real paint or 4 with the margin:")
    print(g[(g.wheels >= 3) | (g.wheels_margin >= 4)].sort_values("off_line", ascending=False).round(2).to_string(index=False))
    if which == "all":                                                   # the recorder's refusal list (never-out rule)
        bad = g[g.wheels_margin >= 3]
        roads_bad = {}
        for _, q in bad.iterrows():
            roads_bad.setdefault(q.road, {})[q.expert] = dict(wheels=int(q.wheels), wheels_with_margin=int(q.wheels_margin),
                                                              off_line_m=round(float(q.off_line), 2),
                                                              over_plan_mps=round(float(q.over_plan), 2))
        f = os.path.join(G.DRIVER, "project", "v6", "roads", "unsafe_experts.json")
        json.dump(dict(note="experts whose PLAIN laps, in the car model (speed-dependent delay) with the following margin "
                            f"{G.MARGIN_CLEAN} m, get 3+ wheels over the line: the recorder must not drive them (never-out "
                            "rule). Written by expert_laps_audit.py (AUDIT_ROADS=all); per-road grips: v6/grip_fit.py",
                       roads=roads_bad), open(f, "w"), indent=1)
        print(f"\n-> {f}: {len(bad)} refused pairs on {len(roads_bad)} roads")


if __name__ == "__main__":
    main()
