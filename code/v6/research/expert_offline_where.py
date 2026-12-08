"""WHERE and WHY do the refused experts (v6/roads/unsafe_experts.json) leave their line in plain laps? (2026-12-01)
Same car model and follower as expert_laps_audit.py, one lap from the start line with a full per-frame trace:
road position, off its line, speed vs plan, the line's curvature, the steering asked, the car's real curvature, wheels
over the moved-in paint. Prints the worst stretch of every refused pair, saves the traces.
    py -3.13 project/v6/research/expert_offline_where.py   -> expert_offline_where.npz
"""
import json
import math
import os
import sys

os.environ.setdefault("RL_DEVICE", "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                                       # noqa: E402
import torch                                                             # noqa: E402

import recovery_limits_gpu as G                                          # noqa: E402

S = G.S


@torch.inference_mode()
def trace(sim, x, y, th, v, kap, i0, T):
    P = sim.P
    B = x.shape[0]
    hist, i_last, rec = [], i0.clone(), []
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
        w1 = sum(f > wl - G.MARGIN_CLEAN for f in far)
        rec.append(torch.stack([s, n, sim.at(P.n_off, s), v, sim.at(P.v, s), sim.at(P.kap, s), st, kap,
                                w1.float(), thr, brk]).numpy())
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
        hist = hist[-5:]
    return np.stack(rec, 0).transpose(2, 0, 1)                           # car x frame x field


def main():
    G.Car.configure(**S.SIM_CAR)
    bad = json.load(open(os.path.join(G.DRIVER, "project", "v6", "roads", "unsafe_experts.json")))["roads"]
    if os.environ.get("WHERE_ROADS"):
        bad = {r: bad.get(r, {}) for r in os.environ["WHERE_ROADS"].split(",")}
    save = {}
    for r, ex in bad.items():
        combos = [(r, e, G.load_combo(r, e)) for e in G.experts_of(r)]   # all experts of the road (compare)
        P = G.Pack(combos)
        rows, T = [], 0.0
        for k, (_, e, (tr, L, paint)) in enumerate(combos):
            rows.append((L.p[0, 0], L.p[0, 1], L.th[0], L.v[0], L.kappa[0], 0))
            T = max(T, 1.3 * float(np.sum(tr.ds / np.maximum(L.v, 0.3))))
        col = lambda j: torch.as_tensor([q[j] for q in rows], dtype=G.FT)  # noqa: E731
        sim = G.Sim(P, torch.arange(len(combos)))
        R = trace(sim, col(0), col(1), col(2), col(3), col(4), torch.zeros(len(combos), dtype=torch.long), T)
        print(f"\n== {r}  (paint {combos[0][2][2]:.2f} m)")
        for k, (_, e, (tr, L, paint)) in enumerate(combos):
            s, n, noff, v, vp, kl, st, kc, w1 = R[k, :, :9].T
            off = np.abs(n - noff)
            j = int(np.argmax(off[20:]) + 20)
            save[f"{r}__{e}"] = R[k]
            mark = "REFUSED" if e in ex else "ok"
            print(f"  {e:8s} {mark:7s} worst off-line {off[j]:.2f} m at s {s[j]:6.1f} | n {n[j]:+.2f} line {noff[j]:+.2f} | "
                  f"v {v[j]:.2f} plan {vp[j]:.2f} | line kappa {kl[j]:+.2f} car kappa {kc[j]:+.2f} steer {st[j]:+.2f} | "
                  f"max wheels(m) {int(w1[20:].max())} | |steer|>=0.99 frames {int((np.abs(st) >= 0.99).sum())}")
    np.savez_compressed(os.path.join(HERE, "expert_offline_where.npz"), **save)


if __name__ == "__main__":
    main()
