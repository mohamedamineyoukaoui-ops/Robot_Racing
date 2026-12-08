"""Does a SPEED-DEPENDENT steering delay make the car model agree with what was measured LIVE? (2026-11-30)

slow_speed_model.py: replaying live commands, the car's path answers the steering after ~0.05 x (v - 1.75) s
(0 below 1.75 m/s, 0.125 s from 4.25 m/s), not after 0.125 s at every speed.
Check, never fitted on it: docs/car_model.md round 4 measured LIVE the follower's furthest distance from its line with
look-ahead 0.075 / 0.10 / 0.145 s on 5 tracks (best look-ahead differs by track). The follower drives 3 laps of each
track in the car model with each look-ahead, plant = today's (0.125 s at every speed) or the speed-dependent delay.
Part 2: the v6 roads that exit in today's model (live-tuned follower) -> exits with the speed-dependent delay?
CPU, low priority. Nothing is written except the csv.
    py -3.13 project/v6/research/slow_speed_closed_loop.py
"""
import math
import os
import sys

os.environ.setdefault("RL_DEVICE", "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
import torch                                                             # noqa: E402

import recovery_limits_gpu as G                                          # noqa: E402

S, D, Car = G.S, G.D, G.Car
DT, SUB = G.DT, G.SUB
LIVE = {"roboracingleague_1": (0.069, 0.071, 0.191), "mini_monaco": (0.098, 0.106, 0.155),
        "warehouse": (0.163, 0.120, 0.067), "warren": (0.151, 0.129, 0.086), "generated_track": (0.343, 0.252, 0.112)}
LOOKS = (0.075, 0.10, 0.145)
SLOW7 = ["loop_v6_chain1", "loop_v6_chain2", "loop_v6_mix7", "loop_v6_mix30", "loop_v6_mix39", "loop_v6_tight2",
         "loop_v6_tight4", "loop_v6_mix10", "loop_v6_mix40"]


def delay_of(v, plant):
    if plant == "today":
        return torch.full_like(v, S.D_STEER)
    return torch.clamp(S.D_STEER_SLOPE * (v - S.D_STEER_V0), 0.0, S.D_STEER)   # = S.d_steer_at


def run(sim, x, y, th, v, kap, i0, T, plant, lap_t):
    """recovery_limits_gpu.Sim.run with a per-car steering delay; -> wheels max, furthest from the line per lap"""
    P = sim.P
    B = x.shape[0]
    hist = []
    i_last = i0.clone()
    wmax = torch.zeros(B, dtype=torch.long)
    steps = int(round(T / DT))
    h = DT / SUB
    wl = P.paint[sim.c] - 0.01
    n_laps = int(T // lap_t.max().item()) + 1
    emax = torch.zeros(B, n_laps + 1)
    nmax = torch.zeros(B, n_laps + 1)                                     # widest from the road centre, per lap
    for k in range(steps):
        nose = th - S.SLIP_B * v ** 2 * kap
        st, thr, brk, s, n, xi, i_last = sim.command(x, y, nose, v, i_last, DT)
        hist.append(torch.stack([st, thr, brk]))
        base = k + 1 - len(hist)
        xr = G.wrap_t(th - sim.at(P.th, s, True))
        c_, s_ = torch.cos(xr), torch.sin(xr)
        wo = sum((n + dx * s_ + dy * c_).abs() > wl for dx in (-0.09, 0.09) for dy in (-0.11, 0.11))
        wmax = torch.maximum(wmax, wo)
        lap = torch.clamp((k * DT / lap_t).long(), max=n_laps)
        e = (n - sim.at(P.n_off, s)).abs()
        emax[torch.arange(B), lap] = torch.maximum(emax[torch.arange(B), lap], e)
        nmax[torch.arange(B), lap] = torch.maximum(nmax[torch.arange(B), lap], n.abs())
        H = torch.stack(hist)                                            # (len, 3, B)
        dst = delay_of(v, plant)
        for j in range(SUB):
            t = k * DT + j * h
            ks = torch.clamp(torch.floor((t - dst) / DT + 1e-9).long(), 0, k) - base
            kp = max(0, min(k, int(math.floor((t - S.D_PEDAL) / DT + 1e-9)))) - base
            cs = H[torch.clamp(ks, min=0), 0, torch.arange(B)]
            cp = H[max(kp, 0)]
            a_ = cs.abs()
            kk = torch.where(a_ <= S.STEER_KNEE, a_ * S.K_STEER,
                             S.KAPPA_KNEE + (a_ - S.STEER_KNEE) * (S.KAPPA_LOCK - S.KAPPA_KNEE) / (1 - S.STEER_KNEE))
            kc = -torch.sign(cs) * kk
            kap = kap + (kc - kap) * (1 - math.exp(-h / S.TAU))
            vv = torch.clamp(v, min=0.3)
            k_eff = torch.maximum(torch.minimum(kap, 7.11 / vv ** 2), -7.11 / vv ** 2)
            drag = S.DRAG0 + S.DRAG1 * v + S.C_LAT * v ** 2 * k_eff.abs()
            a = torch.where(cp[2] > 0, -S.BRAKE_K * cp[2] - drag,
                            (S.THR_A0 - S.THR_A1 * v - S.THR_A2 * v ** 2) * torch.clamp(cp[1], min=0) - drag)
            x = x + v * torch.cos(th) * h
            y = y + v * torch.sin(th) * h
            th = th + v * k_eff * h
            v = torch.clamp(v + a * h, min=0.0)
        hist = hist[-8:]
    global LAST_NMAX
    LAST_NMAX = nmax.numpy()                                             # (read by model_margin_clean_v6.py)
    return wmax, emax


class NoSolve:                                                           # never re-solve a line here (minutes, new file)
    load = staticmethod(S.MinTimeLine.load)

    def __init__(self, *a, **k):
        raise RuntimeError("line not cached for these settings: refusing to re-solve")


def combo(road, expert):
    base = dict(BASE)
    S.SIM_CAR.clear(); S.SIM_CAR.update(base); S.SIM_CAR.update(S.geometry(road).get("expert", {}))
    Car.configure(**S.SIM_CAR)
    return G.load_combo(road, expert)


def drive(road, expert, look, plant, laps=3, starts=(0,)):
    tr, L, paint = combo(road, expert)
    P = G.Pack([(road, expert, (tr, L, paint))])
    D.LAG_SLOW = D.LAG = look if look else BASE_LAG[0]
    if not look:
        D.LAG_SLOW = BASE_LAG[1]
    lap_t = float(np.sum(tr.ds / np.maximum(L.v, 0.3)))
    rows = [(L.p[i, 0], L.p[i, 1], L.th[i], L.v[i], L.kappa[i], i) for i in starts]
    col = lambda j: torch.as_tensor([r[j] for r in rows], dtype=G.FT)  # noqa: E731
    sim = G.Sim(P, torch.zeros(len(rows), dtype=torch.long))
    with torch.inference_mode():
        w, e = run(sim, col(0), col(1), col(2), col(3), col(4), torch.as_tensor([r[5] for r in rows]),
                   laps * lap_t, plant, torch.full((len(rows),), lap_t))
    return w.numpy(), e.numpy(), lap_t


def main():
    global BASE, BASE_LAG
    BASE = dict(S.SIM_CAR)
    BASE_LAG = (D.LAG, D.LAG_SLOW)
    S.MinTimeLine = NoSolve
    rows = []
    print("PART 1: the 5 tracks, best expert, 3 laps; furthest from its line, mean of laps 2-3 (m) | LIVE (round 4)")
    for tr_ in LIVE:
        for plant in ("today", "speed"):
            got = []
            for look in LOOKS:
                w, e, _ = drive(tr_, "best", look, plant)
                got.append(float(e[0, 1:3].mean()))
                rows.append(dict(part=1, road=tr_, plant=plant, look=look, furthest=got[-1], live=LIVE[tr_][LOOKS.index(look)],
                                 wheels=int(w[0])))
            best_m, best_l = LOOKS[int(np.argmin(got))], LOOKS[int(np.argmin(LIVE[tr_]))]
            print(f"  {tr_:19s} {plant:5s}: " + "  ".join(f"{l:.3f}s {g:.3f}" for l, g in zip(LOOKS, got)) +
                  f" | live " + "  ".join(f"{x:.3f}" for x in LIVE[tr_]) + f" | best look-ahead: model {best_m}, live {best_l}"
                  + ("  AGREE" if best_m == best_l else "  differ"), flush=True)
    print("\nPART 2: v6 roads, every expert, today's live-tuned follower, 3 laps from 3 starts: exits (4 wheels)")
    for road in SLOW7:
        for plant in ("today", "speed"):
            ex, n = 0, 0
            for e_ in G.experts_of(road):
                tr, L, _ = combo(road, e_)
                w, e, _ = drive(road, e_, None, plant, starts=(0, tr.n // 3, 2 * tr.n // 3))
                ex += int((w >= 4).sum()); n += len(w)
                rows.append(dict(part=2, road=road, plant=plant, expert=e_, exits=int((w >= 4).sum()),
                                 furthest=float(e[:, 1:3].mean())))
            print(f"  {road:16s} {plant:5s}: exits {ex} of {n} drives", flush=True)
    S.SIM_CAR.clear(); S.SIM_CAR.update(BASE)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "slow_speed_closed_loop.csv"), index=False)


if __name__ == "__main__":
    main()
