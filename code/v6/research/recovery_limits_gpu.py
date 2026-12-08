"""Offline, on the GPU: how far can an edge / fast setup push the car and every expert still recover SAFELY?
(2026-11-30: only doable situations, spread up to the edge of doable; never out; at least 2 wheels inside)

The experts' follower (expert/drive_sequence.Sequence.command, unchanged) driving the FITTED car model
(sysid/closed_loop_sim.py: command delays 0.125 / 0.10 s, steering lag, slide, grip limit), both written as batched
torch code: thousands of recovery starts at once, the CPU stays free. Checked against the CPU rollout first (--check).

Starts, on every training road and every expert (best, smooth1-8, safe):
    edge   a fairly straight point (|line curvature| <= 0.5, as the recorder), the car at plan speed, moved d m
           sideways from the line towards an edge (clipped at the road limit like the recorder), its travel direction
           turned a deg further outwards (conservative: in the simulator the velocity keeps its old direction)
    fast   a straight point (|curvature| < 0.3) before a braking zone of that expert (its plan slows >= 0.3 m/s within
           0.3-1.5 s), on the line, dv m/s over the plan
Outcome (the recorder's windows: edge 3.0 s, fast 2.5 s): most wheels over the line, exit (4 wheels), back on the line
(last 5 frames within 0.15 m and <= 0.25 m/s over the plan).  SAFE = never more than 2 wheels over, no exit, back.
-> recovery_limits.csv (one row per road x expert x kind x size), recovery_limits_summary.csv (per road x expert: the
   largest size that is safe at EVERY start point), printed summary.
    py -3.13 project/v6/research/recovery_limits_gpu.py [--check] [--roads loop_v6_mix3,...] [--points 24]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
import sim_drive as S                                                    # noqa: E402
import drive_sequence as D                                               # noqa: E402
from driver import Car, wrap                                             # noqa: E402

dev = torch.device(os.environ.get("RL_DEVICE", "cuda") if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.environ.get("RL_THREADS", "8")) if dev.type == "cpu" else 2)                     # RL_DEVICE=cpu: 8 of 12 threads, low priority
FT = torch.float32                                                       # NEVER float64 here: ~1/64 speed on the laptop
CHUNK = 4000                                                             # GPU, long kernels froze the screen (2026-11-30)
PAUSE = 0.004                                                            # s idle after every 0.05 s step: the display
                                                                         # (same GPU) always gets its turn
try:                                                                     # low priority: the operator's work comes first
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:                                                        # noqa: BLE001
    pass
DT, SUB = 0.05, 10
EDGE_D = [0.0, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]   # = the ONLY sizes
#   the recorder may push (record_v6.EDGE_SIZES draws from these): safety is not monotone in size (2026-12-01)
EDGE_A = [0.0, 4.0, 8.0]
FAST_DV = [0.0] + [round(0.1 + 0.05 * k, 2) for k in range(19)]   # 0.1 .. 1.0 every 0.05 m/s: the recorder's excess
#   is NOT a chosen size (car speed - plan, anywhere in [target, limit]) and how far off the line the car ends is not
#   monotone in it (acceptance test 2026-12-01: 3 grazes between 0.1-steps)
BACK_TOL = 0.01                                  # m and m/s: limits require 'back' this much tighter than the
#   acceptance test judges (same idea as NUM_TOL for the wheels: a safe grid point must not be a graze)
T_EDGE, T_FAST = 3.0, 2.5
# SAFETY (2026-11-30: "better safety than crazy"): the real car went up to this much WIDER than the car model
# predicted, over 97 edge / 31 fast real recoveries of the v5 recordings (best expert, replayed in the model:
# docs/v6/v6_car_model.md, section 6). Every wheel count here is taken against the painted line moved IN by it, so a
# setup is only called safe if even a car going that much wider would keep <= 2 wheels over the real line.
MODEL_MARGIN = {"edge": 0.14, "fast": 0.18}      # worst measured 0.135 / 0.171 m (car model with S.d_steer_at), rounded
#   UP; the lowest margin that is never optimistic (model_margin_calibration.py, docs/v6/v6_car_model.md section 6)
MARGIN_CLEAN = 0.07          # car FOLLOWING its line: worst error over 72 real clean stretches 0.066 m, rounded up
NUM_TOL = 0.01               # computing the LIMITS only: the line moved in 1 cm more (float32 grazing at the wheel
#                              thresholds flips verdicts by a few mm; the acceptance test, recovery_verify.py, uses 0)
# The starts the RECORDER can really produce (recording/record_v6.py; re-verification 2026-11-30, recovery_verify.py):
DV_REAL = 0.27               # edge: the car's speed over its plan when pushed: p99 of real clean driving at gentle points
FAST_HEAD = (-4.0, 0.0, 4.0)  # fast B: the teleport keeps the old travel direction, up to 4 deg off the line
TRAVEL_DEV = 4.5             # edge: the car's travel vs its line before the push: p99 of real driving at gentle points
#                              (the teleport keeps the old travel; the recorder only pushes within it, EDGE_TRAVEL_MAX)
TELEPORT_ERR = 0.045         # a teleport lands up to this much further out than asked (checks/teleport_check.py, live,
#                              2026-12-01, 30 teleports: worst +0.039 m in the push direction once one frame of driving
#                              is removed, +0.042 m if the car's turn during that frame is counted too; rounded UP)


class FamilyLine:                                                        # = record_family.FamilyLine
    def __init__(self, track, path):
        z = np.load(path)
        for k in ("n_off", "xi", "v", "kappa", "a"):
            setattr(self, k, np.asarray(z[k], float))
        self.th = wrap(track.th + self.xi)
        self.p = track.c + self.n_off[:, None] * track.nrm


def experts_of(road):
    fam = json.load(open(os.path.join(S.DATA, f"family_{road}.json")))
    out = ["best"] + [f"smooth{X}" for X in sorted(fam["smooth"], key=int) if (fam["smooth"][X] or {}).get("ok")]
    if (fam.get("safe") or {}).get("ok"):
        out.append("safe")
    return out


def load_combo(road, expert):
    tr = S.load_track(road)
    margin = S.geometry(road).get("margin", 0.12)
    if expert == "best":                                                 # the road's own planning settings
        keep = dict(S.SIM_CAR)                                           # (geometry.json "expert", e.g. its grip
        try:                                                             # mu_g, 2026-12-01): the cached line's key
            S.SIM_CAR.update(S.geometry(road).get("expert", {}))         # includes them, and a re-solve must use them
            Car.configure(**S.SIM_CAR)
            L = S.load_line(tr, road, margin)
        finally:
            S.SIM_CAR.clear(); S.SIM_CAR.update(keep); Car.configure(**S.SIM_CAR)
    else:
        L = FamilyLine(tr, os.path.join(S.DATA, f"family_{road}_{expert}.npz"))
    paint = S.geometry(road).get("paint", S.geometry(road)["half_width"])
    return tr, L, paint


class Pack:
    """every (road, expert) line and track as padded tensors"""
    def __init__(self, combos):
        self.names = [(r, e) for r, e, _ in combos]
        n_max = max(c[2][0].n for c in combos)
        C = len(combos)
        z = lambda: torch.zeros(C, n_max, dtype=FT)                     # noqa: E731
        self.cx, self.cy, self.th, self.kc = z(), z(), z(), z()
        self.n_off, self.xi, self.v, self.kap, self.a, self.lth = z(), z(), z(), z(), z(), z()
        self.n = torch.zeros(C, dtype=torch.long)
        self.ds = torch.zeros(C, dtype=FT)
        self.paint = torch.zeros(C, dtype=FT)
        for k, (_, _, (tr, L, paint)) in enumerate(combos):
            m = tr.n
            self.n[k], self.ds[k], self.paint[k] = m, tr.ds, paint
            for dst, src in ((self.cx, tr.c[:, 0]), (self.cy, tr.c[:, 1]), (self.th, tr.th), (self.kc, tr.kappa),
                             (self.n_off, L.n_off), (self.xi, L.xi), (self.v, L.v), (self.kap, L.kappa),
                             (self.a, L.a), (self.lth, L.th)):
                dst[k, :m] = torch.as_tensor(np.asarray(src, np.float32))
        for name in ("cx", "cy", "th", "kc", "n_off", "xi", "v", "kap", "a", "lth", "n", "ds", "paint"):
            setattr(self, name, getattr(self, name).to(dev))


def wrap_t(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


class Sim:
    def __init__(self, P, cid):
        self.P, self.c = P, cid
        self.n = P.n[cid]
        self.ds = P.ds[cid]
        self.L = self.n.to(FT) * self.ds

    def at(self, arr, s, angle=False):
        f = torch.remainder(s, self.L) / self.ds
        i0 = torch.floor(f).long() % self.n
        i1 = (i0 + 1) % self.n
        w = f - torch.floor(f)
        a0, a1 = arr[self.c, i0], arr[self.c, i1]
        return a0 + w * wrap_t(a1 - a0) if angle else a0 + w * (a1 - a0)

    def locate(self, x, y, h, v, i_last, dt):
        """drive_sequence.Sequence.locate: search only around the last point, progress capped by speed x time"""
        P = self.P
        back = torch.clamp((0.3 / self.ds).long(), min=1)
        offs = torch.arange(-8, 120, device=dev)
        reach = torch.clamp(v, min=0.5) * min(dt, 0.3) * 1.3 + 0.1                # metres the CAR can have covered
        ahead = reach / self.ds
        idx = (i_last[:, None] + offs[None, :]) % self.n[:, None]
        # = drive_sequence.locate (2026-11-30): progress counted in the car's metres, h = 1 - n kappa per centre step
        t0 = P.th[self.c, i_last]
        n0 = -(x - P.cx[self.c, i_last]) * torch.sin(t0) + (y - P.cy[self.c, i_last]) * torch.cos(t0)
        hk = torch.clamp(1 - n0[:, None] * P.kc[self.c[:, None], idx], min=0.05) * self.ds[:, None]
        hk = torch.where(offs[None, :] >= 0, hk, torch.zeros_like(hk))
        car_m = torch.cumsum(hk, 1) - hk                                      # car metres to each point
        ok = (offs[None, :] >= -back[:, None]) & ((offs[None, :] <= ahead[:, None].long() + 1)
                                                  | (car_m <= reach[:, None] + self.ds[:, None]))
        d = torch.hypot(P.cx[self.c[:, None], idx] - x[:, None], P.cy[self.c[:, None], idx] - y[:, None])
        d = torch.where(ok, d, torch.full_like(d, 1e9))
        i = idx.gather(1, d.argmin(1, keepdim=True)).squeeze(1)
        thc = P.th[self.c, i]
        rx, ry = x - P.cx[self.c, i], y - P.cy[self.c, i]
        s = torch.remainder(i.to(FT) * self.ds + rx * torch.cos(thc) + ry * torch.sin(thc), self.L)
        n = -rx * torch.sin(thc) + ry * torch.cos(thc)
        return s, n, wrap_t(h - thc), i

    def command(self, x, y, nose, v, i_last, dt):
        """drive_sequence.Sequence.command (MEASURED_SLIDE False) + S.to_controls, batched"""
        P = self.P
        s, n, xi, i = self.locate(x, y, nose, v, i_last, dt)
        v = torch.clamp(v, min=0.0)
        lag = torch.clamp(D.LAG_SLOW + (v - D.V_SLOW) / (D.V_FAST - D.V_SLOW) * (D.LAG - D.LAG_SLOW),
                          min=D.LAG_SLOW, max=D.LAG)
        s_ff = s + torch.clamp(v, min=1.0) * lag
        xi = xi + S.SLIP_B * v ** 2 * self.at(P.kap, s)
        d_xi = wrap_t(self.at(P.xi, s, True) - xi)
        e_pred = (self.at(P.n_off, s) - n) + v * lag * d_xi
        kap = self.at(P.kap, s_ff) + D.K_E * e_pred + D.K_PSI * d_xi
        kap = torch.clamp(kap, -S.KAPPA_LOCK, S.KAPPA_LOCK)
        e = n - self.at(P.n_off, s)
        over = torch.clamp((e.abs() - 0.25) / 0.25, 0.0, 1.0)
        vl = self.at(P.v, s)
        dv = (1 - 0.4 * over) * vl - v
        k_v = torch.where(dv > 0, torch.full_like(dv, D.K_V), torch.full_like(dv, D.K_V_OVER))
        a = (1 - over) * self.at(P.a, s + v * S.D_PEDAL) + k_v * dv
        kl = self.at(P.kap, s).abs()
        lat = v ** 2 * kl
        w = torch.clamp((dv - 0.1) / 0.3, 0.0, 1.0) * (1 - over)
        a_hi = Car.a_max - Car.a_max_v * v - Car.a_max_v2 * v ** 2 - Car.c_lat * lat
        a = (1 - w) * a + w * a_hi
        a_lo = Car.a_min - Car.a_min_v * vl - Car.c_lat * (vl ** 2 * kl) + Car.brake_lat * (vl ** 2 * kl)
        a = torch.maximum(a, a_lo)
        # S.to_controls
        k_grip = S.GRIP_CLIP / torch.clamp(v, min=0.5) ** 2
        kap = torch.maximum(torch.minimum(kap, k_grip), -k_grip)
        ak = kap.abs()
        st = torch.where(ak <= S.KAPPA_KNEE, ak / S.K_STEER,
                         S.STEER_KNEE + (ak - S.KAPPA_KNEE) * (1 - S.STEER_KNEE) / (S.KAPPA_LOCK - S.KAPPA_KNEE))
        steer = torch.clamp(-torch.sign(kap) * st, -1.0, 1.0)
        drag = S.DRAG0 + S.DRAG1 * v + S.C_LAT * v ** 2 * ak
        thrf = torch.clamp(S.THR_A0 - S.THR_A1 * v - S.THR_A2 * v ** 2, min=0.2 * S.THR_A0)
        thr = torch.where(a >= -drag, torch.clamp((a + drag) / thrf, 0.0, 1.0), torch.zeros_like(a))
        brk = torch.where(a >= -drag, torch.zeros_like(a), torch.clamp((-a - drag) / S.BRAKE_K, 0.0, 1.0))
        return steer, thr, brk, s, n, xi, i

    def run(self, x, y, th, v, kap, i0, T, margin=0.0, tol=0.0):
        """sysid/closed_loop_sim.drive from the given states for T s -> per start: most wheels over, exit, back"""
        P = self.P
        B = x.shape[0]
        hist = []                                                         # (steer, thr, brk) per 0.05 s step
        i_last = i0.clone()
        wmax = torch.zeros(B, dtype=torch.long, device=dev)
        tail = []
        steps = int(round(T / DT))
        h = DT / SUB
        wl0 = P.paint[self.c] - 0.01 - tol
        for k in range(steps):
            nose = th - S.SLIP_B * v ** 2 * kap
            st, thr, brk, s, n, xi, i_last = self.command(x, y, nose, v, i_last, DT)
            hist.append((st, thr, brk))
            base = k + 1 - len(hist)                                      # hist[0] is step `base`
            # wheels over the paint (car 0.18 m wheelbase, 0.22 m wide), from the travel direction vs the road
            xr = wrap_t(th - self.at(P.th, s, True))
            c_, s_ = torch.cos(xr), torch.sin(xr)
            # the line moved in by the model's measured error: following its line (within 0.10 m) the clean error,
            # pushed off it the recovery error (MODEL_MARGIN; both measured on real drives, docs/v6/v6_car_model.md 6)
            off = (n - self.at(P.n_off, s)).abs() > 0.10
            wl = wl0 - torch.where(off, torch.full_like(n, margin), torch.full_like(n, min(margin, MARGIN_CLEAN)))
            wo = sum((n + dx * s_ + dy * c_).abs() > wl for dx in (-0.09, 0.09) for dy in (-0.11, 0.11))
            wmax = torch.maximum(wmax, wo)
            tail.append(((n - self.at(P.n_off, s)).abs(), v - self.at(P.v, s)))
            tail = tail[-5:]
            t0 = k * DT
            Hs = torch.stack([q[0] for q in hist])                       # steering sent, (len, B)
            bi = torch.arange(B, device=dev)
            for j in range(SUB):
                t = t0 + j * h
                # = S.d_steer_at(v) per car: the path answers the steering sooner at low speed (v6_car_model.md)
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
            if dev.type == "cuda":                                        # let the display have the GPU
                torch.cuda.synchronize()
                time.sleep(PAUSE)                                              # the delays need <= 3 steps back
        e_end = torch.stack([e for e, _ in tail]).max(0).values           # the last 5 frames: furthest from the line
        dv_end = torch.stack([dv for _, dv in tail]).max(0).values        # and most over the plan
        return wmax, e_end, dv_end


def starts(P, cid, road, expert, tr, L, rng, n_pts, best=None):
    """edge and fast start states of one (road, expert). n_pts None = EVERY eligible point (as the recorder may push
    anywhere). Edge starts at the plan + DV_REAL; fast: heading FAST_HEAD (method B) and, with `best`, starts on the
    best expert's line with this expert's excess (method C hand-over). Tuple: kind, size, angle, point, x, y, th, v,
    kappa, offset, variant"""
    rows = []
    k_line = np.abs(L.kappa)
    hw = tr.hw
    edge_pts = np.flatnonzero(k_line <= 0.5)
    if len(edge_pts):
        pick = edge_pts if n_pts is None else np.sort(rng.choice(edge_pts, min(n_pts, len(edge_pts)), replace=False))
        for i in pick:
            for side in (-1.0, 1.0):
                for d in EDGE_D:
                    if d == 0 and side > 0:                              # the unpushed start, once per point
                        continue
                    n1 = float(np.clip(L.n_off[i] + side * d, -hw + 0.12, hw - 0.12))   # what the recorder asks
                    if d > 0:
                        n1 += side * TELEPORT_ERR                        # where it may really land (further out)
                    for ang in (EDGE_A if d > 0 else [0.0]):
                        th = L.th[i] + np.radians(ang + (TRAVEL_DEV if d > 0 else 0.0)) * side
                        p = tr.c[i] + n1 * tr.nrm[i]
                        rows.append(("edge", d, ang, int(i), p[0], p[1], th, L.v[i] + (DV_REAL if d > 0 else 0.0),
                                     L.kappa[i], abs(n1 - L.n_off[i]), "edge"))
    v = L.v
    n = tr.n
    fast_pts = []
    for i in np.flatnonzero(k_line < 0.3):
        look = (np.linspace(0.3, 1.5, 8) * max(v[i], 0.5) / tr.ds).astype(int)
        if np.any(v[(i + look) % n] < v[i] - 0.3):
            fast_pts.append(i)
    if fast_pts:
        pick = fast_pts if n_pts is None else np.sort(rng.choice(fast_pts, min(n_pts, len(fast_pts)), replace=False))
        for i in pick:
            for dv in FAST_DV:
                for hd in (FAST_HEAD if dv > 0 else (0.0,)):
                    for dn in ((-TELEPORT_ERR, 0.0, TELEPORT_ERR) if dv > 0 else (0.0,)):   # teleport landing error
                        p = L.p[i] + dn * tr.nrm[i]
                        rows.append(("fast", dv, 0.0, int(i), p[0], p[1], L.th[i] + np.radians(hd), v[i] + dv,
                                     L.kappa[i], 0.0, f"B{hd:+.0f}{dn:+.2f}"))
                if dv > 0 and best is not None:                         # C: hand-over on the best expert's line
                    rows.append(("fast", dv, 0.0, int(i), best.p[i, 0], best.p[i, 1], best.th[i], v[i] + dv,
                                 best.kappa[i], 0.0, "C"))
    return rows


def gpu_temp():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:                                                    # noqa: BLE001
        return 0


@torch.inference_mode()
def simulate(P, rows, cids, T, chunk=CHUNK, margin=0.0, tol=0.0):
    out_w, out_x, out_b = [], [], []                                      # wheels, end error, end over-speed
    for a in range(0, len(rows), chunk):
        while gpu_temp() >= 80:                                          # temperature guard
            print("  GPU at 80 C: pausing 30 s", flush=True)
            time.sleep(30)
        r = rows[a:a + chunk]
        cid = torch.as_tensor(cids[a:a + chunk], device=dev)
        col = lambda j: torch.as_tensor([q[j] for q in r], dtype=FT, device=dev)  # noqa: E731
        sim = Sim(P, cid)
        w, x, b = sim.run(col(4), col(5), col(6), col(7), col(8), torch.as_tensor([q[3] for q in r], device=dev), T,
                          margin, tol)
        out_w.append(w.cpu()); out_x.append(x.cpu()); out_b.append(b.cpu())
    return torch.cat(out_w).numpy(), torch.cat(out_x).numpy(), torch.cat(out_b).numpy()


def check():
    """the GPU rollout vs the CPU one (recovery_edge_favor.rollout with K = 0) on the same starts"""
    sys.path.insert(0, HERE)
    import recovery_edge_favor as RF
    road = "loop_v6_mix3"
    combos = [(road, "best", load_combo(road, "best"))]
    P = Pack(combos)
    tr, L, paint = combos[0][2]
    rng = np.random.default_rng(1)
    rows = starts(P, 0, road, "best", tr, L, rng, 4)
    rows = [rows[k] for k in rng.choice(len(rows), 40, replace=False)]
    w, x, b = simulate(P, rows, [0] * len(rows), T_EDGE)
    q = RF.make_follower(road, 0.0, 0.0, paint)
    agree = 0
    for k, r in enumerate(rows):
        R = RF.rollout(q, (r[4], r[5], r[6], r[7]), r[8], T_EDGE, 1e9)
        wo = RF.wheels(R[:, 2], R[:, 3], paint - 0.01).max()
        agree += int(wo == w[k])
        if k < 8:
            print(f"  {r[0]} {r[1]:.2f}: wheels GPU {w[k]} CPU {wo}")
    print(f"check: most wheels over agree on {agree} / {len(rows)} starts")


def memory_gb():
    """(free commit, free RAM, this process's commit) in GB: the PC once froze when the commit ran out"""
    import ctypes
    import psutil

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 2 ** 30, m.ullAvailPhys / 2 ** 30, psutil.Process().memory_info().private / 2 ** 30


MIN_COMMIT_GB, MIN_RAM_GB = 8.0, 3.0                                     # refuse / pause below these


def guard(where):
    c, r, mine = memory_gb()
    print(f"  memory {where}: free commit {c:.1f} GB, free RAM {r:.1f} GB, this process {mine:.2f} GB", flush=True)
    while c < MIN_COMMIT_GB or r < MIN_RAM_GB:
        print(f"  LOW MEMORY: waiting 30 s (need commit >= {MIN_COMMIT_GB}, RAM >= {MIN_RAM_GB} GB)", flush=True)
        time.sleep(30)
        c, r, mine = memory_gb()


REFUSED_PATH = os.path.join(DRIVER, "project", "v6", "roads", "recovery_refused.json")
REFUSED = json.load(open(REFUSED_PATH))["roads"] if os.path.exists(REFUSED_PATH) else {}


def write_point_limits(pts):
    """-> project/v6/roads/recovery_limits/<road>.npz, read by recording/record_v6.py: per expert, one array per
    setup over the road's grid points (0 = no push at this point): <expert>__edge0 / __edge4 / __edge8 (m), __fast (m/s)"""
    folder = os.path.join(DRIVER, "project", "v6", "roads", "recovery_limits")
    os.makedirs(folder, exist_ok=True)
    for road, g in pts.groupby("road"):
        n = load_combo(road, "best")[0].n
        arrs = {}
        for (e, kind, ang), h in g.groupby(["expert", "kind", "angle"]):
            a = np.zeros(n, np.float32)
            a[h.point.to_numpy(int)] = h.limit.to_numpy(float)
            arrs[f"{e}__{kind}{int(ang) if kind == 'edge' else ''}"] = a
        for q in REFUSED.get(road, []):                                  # points the ACCEPTANCE TEST proved unsafe
            key = f"{q['expert']}__{q['kind']}{int(q['angle']) if q['kind'] == 'edge' else ''}"   # (2026-12-04): no
            if key in arrs:                                              # push there (the recorder takes the min of
                arrs[key][int(q["point"])] = 0.0                         # the point and its neighbours: those too)
        tmp = os.path.join(folder, f"_{road}.tmp.npz")                  # atomic: recorders may be reading (2026-12-04)
        np.savez(tmp, **arrs)
        os.replace(tmp, os.path.join(folder, f"{road}.npz"))
    print("->", folder, f"({pts.road.nunique()} roads)")


def write_limits(lim):
    """-> project/v6/roads/recovery_limits.json, read by recording/record_v6.py:
    {road: {expert: {"edge": {"0": m, "4": m, "8": m}, "fast": m/s}}}"""
    out = {}
    for _, r in lim.iterrows():
        e = out.setdefault(r.road, {}).setdefault(r.expert, {"edge": {}, "fast": 0.0})   # overview: the BEST spot
        if r.kind == "edge":
            e["edge"][str(int(r.angle))] = round(float(r.limit), 3)
        else:
            e["fast"] = round(float(r.limit), 3)
    path = os.path.join(DRIVER, "project", "v6", "roads", "recovery_limits.json")
    json.dump(dict(note="OVERVIEW ONLY (the recorder reads the per-point limits in roads/recovery_limits/<road>.npz): "
                        "the best spot's largest edge offset (m, per nose angle in deg) / fast excess (m/s) whose every start "
                        "of this road and expert recovered from in the fitted car model (<= 2 wheels over the line MOVED IN by "
                        "the model's measured error: edge 0.14 / fast 0.18 m while pushed off its line, 0.07 m while on it; starts as the recorder makes them (+0.27 m/s, fast heading +-4 deg, hand-overs from best's line); "
                        "back as close to its line as with no push); recovery_limits_gpu.py", **out),
              open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)
    print("->", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--roads", default=None)
    ap.add_argument("--points", type=int, default=0, help="random points per road x expert; 0 = EVERY eligible point")
    ap.add_argument("--part", default="0/1", help="k/n: this process does roads k, k+n, ... (run n processes in parallel)")
    ap.add_argument("--group", type=int, default=6, help="roads loaded at once (memory)")
    ap.add_argument("--baseline", action="store_true", help="only starts ON the line, no push")
    ap.add_argument("--merge", type=int, default=0, help="n: only merge the n parts' results into the limits")
    args = ap.parse_args()
    Car.configure(**S.SIM_CAR)
    guard("at start")
    if args.check:
        return check()
    global EDGE_D, EDGE_A, FAST_DV
    if args.baseline:
        EDGE_D, EDGE_A, FAST_DV = [0.0], [0.0], [0.0]
    roads = args.roads.split(",") if args.roads else json.load(
        open(os.path.join(DRIVER, "project", "v6", "roads", "training_roads.json")))["training"]
    import pandas as pd
    if args.merge:
        return merge(args.merge)
    kp, npart = (int(q) for q in args.part.split("/"))
    roads = roads[kp::npart]
    print(f"{len(roads)} roads (part {kp}/{npart}), groups of {args.group} | {dev}", flush=True)
    rng = np.random.default_rng(0)
    t_all = time.time()
    aggs, bases, ppts = [], [], []
    for g0 in range(0, len(roads), args.group):                          # a few roads at a time: little memory
        guard(f"before roads {g0 + 1}-{min(g0 + args.group, len(roads))}")
        combos = [(r, e, load_combo(r, e)) for r in roads[g0:g0 + args.group] for e in experts_of(r)]
        bests = {r: load_combo(r, "best")[1] for r in roads[g0:g0 + args.group]}
        P = Pack(combos)
        rows, cids = [], []
        for k, (r, e, (tr, L, paint)) in enumerate(combos):
            rr = starts(P, k, r, e, tr, L, rng, args.points or None, None if e == "best" else bests[r])
            if args.baseline:                                            # one start per point (both sides identical)
                rr = [q for q in rr if q[1] == 0]
                seen, keep = set(), []
                for q in rr:
                    if (q[0], q[3]) not in seen:
                        seen.add((q[0], q[3])); keep.append(q)
                rr = keep
            rows += rr; cids += [k] * len(rr)
        res = []
        for kind, T in (("edge", T_EDGE), ("fast", T_FAST)):
            sel = [j for j, q in enumerate(rows) if q[0] == kind]
            if not sel:
                continue
            w, x, b = simulate(P, [rows[j] for j in sel], [cids[j] for j in sel], T, margin=MODEL_MARGIN[kind],
                               tol=NUM_TOL)
            for m, j in enumerate(sel):
                q = rows[j]
                r, e = P.names[cids[j]]
                res.append((r, e, kind, q[1], q[2], q[3], q[10], int(w[m]), float(x[m]), float(b[m])))
        df = pd.DataFrame(res, columns=["road", "expert", "kind", "size", "angle", "point", "variant", "wheels", "e_end",
                                        "dv_end"])
        agg, base, pts = judge(df)
        aggs.append(agg); bases.append(base); ppts.append(pts)
        del P, combos, rows, cids, res, df
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  roads {g0 + 1}-{min(g0 + args.group, len(roads))} done ({time.time() - t_all:.0f} s)", flush=True)
    guard("at the end")
    tag = "_baseline" if args.baseline else ""
    sfx = os.environ.get("LIMITS_PART_NAME", f"{kp}of{npart}")       # validation roads 2026-12-04: own names (part4of3...)
    pd.concat(aggs).to_csv(os.path.join(HERE, f"recovery_limits{tag}_part{sfx}.csv"), index=False)
    pd.concat(bases).to_csv(os.path.join(HERE, f"recovery_limits{tag}_base_part{sfx}.csv"), index=False)
    pd.concat(ppts).to_csv(os.path.join(HERE, f"recovery_limits{tag}_points_part{sfx}.csv"), index=False)
    if npart == 1 and not args.baseline and "LIMITS_PART_NAME" not in os.environ:
        merge(1)


def judge(df):
    """each push judged against the SAME point with no push (the follower tracks hairpins less tightly than 0.15 m)
    -> per road x expert x kind x angle x size: starts, all safe?, exits, 3+ wheels, not back; + the no-push rows"""
    base = df[df["size"] == 0].drop_duplicates(["road", "expert", "kind", "point"]).set_index(
        ["road", "expert", "kind", "point"])[["e_end", "dv_end", "wheels"]]
    base.columns = ["base_e", "base_dv", "base_wheels"]
    d = df[df["size"] > 0].join(base, on=["road", "expert", "kind", "point"])
    d["back"] = ((d.e_end <= np.maximum(0.15, d.base_e + 0.05) - BACK_TOL)
                 & (d.dv_end <= np.maximum(0.25, d.base_dv + 0.05) - BACK_TOL))
    d["safe"] = (d.wheels <= 2) & d.back
    agg = d.groupby(["road", "expert", "kind", "angle", "size"]).agg(
        starts=("safe", "size"), safe=("safe", "all"), unsafe=("safe", lambda s: int((~s).sum())),
        exits=("wheels", lambda s: int((s >= 4).sum())), three_plus=("wheels", lambda s: int((s >= 3).sum())),
        not_back=("back", lambda s: int((~s).sum()))).reset_index()
    b0 = base.reset_index()
    # PER POINT (the recorder pushes at road grid points and looks the size up for that exact point): the largest
    # size whose every start there (both sides, every variant) is safe, with every smaller size safe too
    pp = d.groupby(["road", "expert", "kind", "angle", "point", "size"]).safe.all().reset_index()
    pp = pp.sort_values(["road", "expert", "kind", "angle", "point", "size"])
    pp["ok_so_far"] = pp.groupby(["road", "expert", "kind", "angle", "point"]).safe.cummin()
    lim = pp[pp.ok_so_far].groupby(["road", "expert", "kind", "angle", "point"])["size"].max()
    pts = pp[["road", "expert", "kind", "angle", "point"]].drop_duplicates().set_index(["road", "expert", "kind", "angle", "point"])
    pts["limit"] = lim.reindex(pts.index).fillna(0.0)
    return agg, b0, pts.reset_index()


def merge(npart):
    """the parts -> largest all-safe size per road x expert x setup -> recovery_limits.json"""
    import glob as _g
    import pandas as pd
    agg = pd.concat(pd.read_csv(f) for f in sorted(_g.glob(os.path.join(HERE, f"recovery_limits_part*of{npart}.csv"))))
    base = pd.concat(pd.read_csv(f) for f in sorted(_g.glob(os.path.join(HERE, f"recovery_limits_base_part*of{npart}.csv"))))
    agg.to_csv(os.path.join(HERE, "recovery_limits.csv"), index=False)
    print("")
    print(f"NO PUSH (the reference): {len(base)} starts | 3+ wheels {int((base.base_wheels >= 3).sum())} | "
          f"exits {int((base.base_wheels >= 4).sum())} (against the paint moved in by the margins)")
    g = agg.groupby(["kind", "angle", "size"]).agg(starts=("starts", "sum"), unsafe=("unsafe", "sum"),
                                                   exits=("exits", "sum")).reset_index()
    g["safe_share"] = 1 - g.unsafe / g.starts
    print("")
    print("all roads and experts, share SAFE per setup size:")
    print(g.round(4).to_string(index=False))
    pts = pd.concat(pd.read_csv(f) for f in sorted(_g.glob(os.path.join(HERE, f"recovery_limits_points_part*of{npart}.csv"))))
    pts.to_csv(os.path.join(HERE, "recovery_limits_points.csv"), index=False)
    write_point_limits(pts)
    lim = pts.groupby(["road", "expert", "kind", "angle"]).limit.max().reset_index()   # best spot (json overview)
    write_limits(lim)
    print("")
    print("largest size safe at every start point (per road x expert): distribution")
    print(lim.groupby(["kind", "angle"]).limit.describe(percentiles=[0.1, 0.25, 0.5]).round(2).to_string())


if __name__ == "__main__":
    main()
