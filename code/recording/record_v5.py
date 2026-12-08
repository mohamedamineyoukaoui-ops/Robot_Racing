"""v5 recorder (docs/decisions/1_data.md): every expert of a track records every kind of session.

Experts: best (drive_sequence.Sequence) + the smooth racers smooth1..12 (expert/expert_family.py, solved with the new
car model, docs/car_model.md) + the hybrid (expert/hybrid_expert.py, added on top with --hybrid). An expert is kept
only if its clean laps are < 6% slower than best's clean laps, live.

Kinds (share of each expert's frames): clean 30%, noise 30%, edge 15%, start 10%, fast 15%.
    clean   3 laps from the start line, no noise; strict acceptance (no dropped frame, never 3+ wheels out, no hit)
    noise   1 lap from the start line, noise on ~60% of the time (steering AND pedal pushes, bursts)
    edge    the moving car is moved sideways towards the edge (0.2-0.4 m from its line, nose turned up to 8 deg);
            the recovery is saved (3 s, noise ~40%), only if it succeeds
    start   standing starts (half on the start line, half anywhere, small offsets); 3 s saved, noise ~20%
    fast    too fast into a corner: (A) throttle held open before a braking point until 0.2-0.6 m/s over the plan,
            (B) teleported at speed onto the straight before a corner whose plan is slower; only the recovery is
            saved (2.5 s), only if it succeeds. The push / teleport frames are never saved.
A recovery succeeds if: never 3+ wheels out, no hit, not stuck, and at its end within 0.15 m of the line and at most
0.25 m/s over the planned speed. The label is always the clean command (best's: label_*; the driving expert's:
drive_*; every expert's: family_labels.py, offline). Noise never runs before / in braking zones (the car slides).
Budget: the same number of laps on every track; ~250,000 frames in all (LAPS_PER_TRACK lap-equivalents per track).

    py -3.13 recording/record_v5.py --scene warren --port 9091 [--hybrid] [--only best,smooth1]
-> recordings_v5/<scene>/<expert>/<kind>_NNN, log.txt, experts.json (live gaps, kept / dropped)
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

import record_384 as Q                                      # camera 384, crop 90, lock file, recorder imports
V, R, MC = Q.V, Q.R, Q.MC
import record_family as F                                   # FamilySeq (a solved family line + the follower)
from drive_sequence import Sequence                         # noqa: E402
from driver import Car, wrap                                # noqa: E402
from fetch_nodes import POS_SCALE                           # noqa: E402
import sim_drive as S                                       # noqa: E402

ROOT = os.environ.get("V5_REC_ROOT", os.path.join(V.HERE, "recordings_v5"))
SHARE = dict(clean=0.30, noise=0.30, edge=0.15, start=0.10, fast=0.15)
DUTY = dict(noise=0.90, edge=0.70, start=0.35, fast=0.70)   # share of the ALLOWED time a push runs (the safety
                                                            # rules silence 35-75% of a lap; aim: ~1 frame in 3)
PRE_BRAKE = 0.3                                             # s of quiet before a braking zone (v4: 0.8)
LAPS_PER_TRACK = 200                                        # lap-equivalents per track (218 fit 250k frames, but the disk
                                                            # needs a 10 GB margin; rrl / mini_monaco ran at 218: trim at build)
QUIET = {"mini_monaco": [(9.0, 15.0), (19.0, 24.0), (46.0, 53.0)]}   # no noise here (+1.5 m before): hairpin exits
                                                            # with cones right at the edge (noisy laps hit them 3 in 4)
NO_LESSBRAKE = {"mini_monaco"}                              # its hairpins follow its braking zones and the cones leave no
                                                            # room to run wide: a car left 0.8 m/s too fast hits them
NO_FAST = {"mini_monaco", "warren"}                                # every braking point leads into a hairpin with cones at
                                                            # its exit: even 0.04-0.25 m/s too fast ends in the cones
MAX_LIVE = 7.15                                             # kept if its clean laps are <= 7.1% slower than best's (user, 22 Nov)
MIN_FREE_GB = 10.0
MAX_TRIES = 3


# ----------------------------------------------------------------------------- the recorder, with "don't save"
class Rec(R.Recorder):
    """model/record.py's Recorder + `saving` (False: drive, but keep nothing) + mark / rollback of saved frames."""
    saving = True

    def write_image(self, path, png):
        if self.saving:
            super().write_image(path, png)

    def _frame(self, tel, noise, hold, act, late, lost):
        row = super()._frame(tel, noise, hold, act, late, lost)
        if not self.saving:                                               # drove this frame, but it is not data
            self.rows.pop()
            self.total -= 1
        return row

    def mark(self):
        """a saved window starts: its own segment (its frame history never joins another moment), no 'gap' at
        its first frame. The experts keep their track position (no re-localisation mid-drive)."""
        self.segment += 1
        self.t_seg, self.t_prev = None, None
        return len(self.rows)

    def rollback(self, mark):
        """forget the frames saved since `mark` (a failed recovery): rows and their images"""
        if hasattr(self, "wq"):
            self.wq.join()
        for r in self.rows[mark:]:
            p = os.path.join(self.dir, "images", r["image"])
            if os.path.exists(p):
                os.remove(p)
        self.total -= len(self.rows) - mark
        del self.rows[mark:]


class Noise(R.Noise):
    """Pushes (triangular, 0.5-2 s) on steering and pedal (half each) + slow drifts; the label stays the clean command.
    v5 additions (to reach ~1 frame in 3 without unsafe pushes): near an edge (on its line) only pushes steering
    towards the centre; before / in braking zones only pushes that brake LESS (0.2-0.5), never steering.
    Duty: the share of the time a push runs (the gaps between pushes are sized for it). Safety rules (model/record.py,
    with the guard corrected for v5): no noise when the car is predicted, 0.3 s ahead, to be > 0.3 m from its LINE
    (the line itself may cross the track steeply) or past GUARD_N, or points > 0.35 rad off it; pushes only inwards
    near the edges; none from 0.8 s before a braking zone to its end (a disturbed car slides there); after a guard,
    none until the car is back within 0.1 m of its line."""

    def __init__(self, seq, rng, duty):
        super().__init__(seq, rng)
        self.duty = duty
        self.next_t = rng.uniform(0.3, 1.0)

    def braking_soon(self, s, v):
        """in a braking zone, or reaching one within PRE_BRAKE s (no noise there: the car slides)"""
        return any(self.seq.at(self.L.a, s + d) < -0.5 for d in np.linspace(0, max(v, 1.0) * PRE_BRAKE, 5))

    def gap(self):
        return self.rng.uniform(0.5, 1.5) * 1.25 * (1 - self.duty) / self.duty   # mean push 1.25 s

    def __call__(self, t, s, n, xi, v, dt):
        q, L, r = self.seq, self.L, self.rng
        sl = s % q.tr.length
        if any(a - 1.5 <= sl <= b for a, b in QUIET.get(MC.SCENE, [])):  # cone zones: never disturbed
            self.ev, self.drift[:] = None, 0.0
            return 0.0, 0.0, False
        T = 0.5                                                          # guard horizon (record.py: 0.3 s)
        line_xi = q.at(L.xi, s, angle=True)
        head_err = abs(float(wrap(xi - line_xi)))
        n_line_ahead = q.at(L.n_off, s + max(v, 0.5) * T)
        n_pred = n_line_ahead + (n - q.at(L.n_off, s)) + v * np.sin(float(wrap(xi - line_xi))) * T
        off_line = abs(n_pred - n_line_ahead)
        near_edge = abs(n_pred) > R.GUARD_N or abs(n) > R.GUARD_N - 0.03
        if off_line > 0.2 or head_err > 0.35 or (near_edge and abs(n) > R.GUARD_N + 0.03):
            self.ev, self.cool, self.drift[:] = None, True, 0.0
            return 0.0, 0.0, True
        if near_edge:                                                    # near an edge, on its line: only pushes
            side = self.inward(s) or float(-np.sign(n))                  # that steer towards the centre
            if self.ev is None and t >= self.next_t and v >= 1.5:
                self.ev = dict(kind="steer", t0=t, dur=r.uniform(0.4, 1.0), amp=r.uniform(0.1, 0.25) * side)
            if self.ev is not None and self.ev["kind"] == "steer" and self.ev["amp"] * side > 0:
                ph = (t - self.ev["t0"]) / self.ev["dur"]
                if ph >= 1:
                    self.ev, self.next_t = None, t + self.gap()
                    return 0.0, 0.0, False
                return float(self.ev["amp"] * (1 - abs(2 * ph - 1))), 0.0, False
            self.ev = None
            return 0.0, 0.0, False
        if self.cool:                                                    # back near the line first
            if abs(n - q.at(L.n_off, s)) > 0.1:
                return 0.0, 0.0, True
            self.cool, self.next_t = False, t + self.gap()
        if v < 1.5:
            return 0.0, 0.0, False
        if self.braking_soon(s, v):                                      # before / while braking: only LESS braking
            self.drift[:] = 0.0                                          # (never more: braking in a corner slides;
            if self.ev is None and t >= self.next_t and MC.SCENE not in NO_LESSBRAKE:   # never steering)
                self.ev = dict(kind="lessbrake", t0=t, dur=r.uniform(0.3, 0.8), amp=r.uniform(0.2, 0.5))
            if self.ev is not None and self.ev["kind"] == "lessbrake":
                ph = (t - self.ev["t0"]) / self.ev["dur"]
                if ph >= 1:
                    self.ev, self.next_t = None, t + self.gap()
                    return 0.0, 0.0, False
                return 0.0, float(self.ev["amp"] * (1 - abs(2 * ph - 1))), False
            self.ev = None
            return 0.0, 0.0, False
        if self.ev is None and t >= self.next_t:
            kind = "steer" if r.random() < 0.5 else "pedal"
            if kind == "steer":
                sign = self.inward(s) or r.choice([-1.0, 1.0])
                amp = r.uniform(0.15, 0.35)
                if max(v, q.at(L.v, s)) ** 2 * max(abs(q.at(L.kappa, s + d)) for d in (0, v * 0.25, v * 0.5)) > 2.5:
                    amp = r.uniform(0.05, 0.10)                            # cornering: small pushes only (a push
                                                                           # that unwinds the steering at speed
                                                                           # sends the car straight to the outside)
            else:
                sign = r.choice([-1.0, 1.0]) if self.speed_ok(s) else -1.0
                amp = r.uniform(0.3, 0.7)
            self.ev = dict(kind=kind, t0=t, dur=r.uniform(0.5, 2.0), amp=amp * sign)
        push = np.zeros(2)
        if self.ev is not None:
            ph = (t - self.ev["t0"]) / self.ev["dur"]
            if ph >= 1:
                self.ev, self.next_t = None, t + self.gap()
            else:
                push[0 if self.ev["kind"] == "steer" else 1] = self.ev["amp"] * (1 - abs(2 * ph - 1))
        self.drift += -self.drift * dt + np.array([0.06, 0.10]) * np.sqrt(dt) * r.standard_normal(2)
        side = self.inward(s)
        if side and self.drift[0] * side < 0:                            # near an edge: never outwards
            self.drift[0] = 0.0
        if self.drift[1] > 0 and not self.speed_ok(s):                   # no extra speed before braking
            self.drift[1] = 0.0
        out = push + self.drift
        if side and out[0] * side < 0:
            out[0] = 0.0
        if out[1] > 0 and not self.speed_ok(s):
            out[1] = 0.0
        return float(out[0]), float(out[1]), False


# ----------------------------------------------------------------------------- helpers
def free_gb():
    return shutil.disk_usage(ROOT if os.path.exists(ROOT) else V.HERE).free / 1e9


def accept(path, strict):
    import pandas as pd
    f = os.path.join(path, "frames.csv")
    if not os.path.exists(f):
        return False, "no frames"
    d = pd.read_csv(f)
    why = []
    drops = int(((d.dropped == 1) & d.segment.diff().fillna(0).eq(0)).sum())
    if drops:
        why.append(f"{drops} dropped frames")
    if strict and d.wheels_out.max() >= 3:
        why.append(f"{int(d.wheels_out.max())} wheels out")
    if (d.hit != "none").any():
        why.append("hit " + ",".join(sorted(set(d.hit) - {"none"})))
    return not why, "; ".join(why)


def session_dir(expert, kind, k):
    return os.path.join(MC.RECORDINGS, f"{kind}_{k:03d}")


def done(expert, kind, k):
    p = os.path.join(session_dir(expert, kind, k), "session.json")
    return os.path.exists(p) and json.load(open(p)).get("complete")


def frames_of(expert, kind):
    n = 0
    base = MC.RECORDINGS
    if not os.path.isdir(base):
        return 0
    for d in os.listdir(base):
        if d.startswith(kind + "_"):
            p = os.path.join(base, d, "session.json")
            if os.path.exists(p):
                j = json.load(open(p))
                if j.get("complete"):
                    n += int(j.get("frames", 0))
    return n


def teleport(rec, link, p, heading, stop):  # noqa: D401
    """move the car (stopped first if `stop`); the simulator keeps the velocity (world frame) through a teleport"""
    if stop:
        R.hold_still(rec, link, until_stopped=True)
    link.set_position(p[0] * POS_SCALE, p[1] * POS_SCALE, 90.0 - np.degrees(heading), y=0.07 * POS_SCALE)
    rec.new_segment()


def drive_for(rec, seconds, noise=None):
    t0 = time.time()
    rows = []
    while time.time() - t0 < seconds:
        r = rec.step(noise)
        if r is not None:
            rows.append(r)
    return rows


def recovered(rec, mark, plan_seq):
    """the frames saved since `mark`: did the recovery succeed?"""
    rows = rec.rows[mark:]
    if len(rows) < 10:
        return False, "too short"
    if max(r["wheels_out"] for r in rows) >= 3:
        return False, "3 wheels out"
    if any(r["hit"] != "none" for r in rows) or any(r["stuck"] for r in rows):
        return False, "hit / stuck"
    end = rows[-5:]
    if max(abs(r["n"] - plan_seq.at(plan_seq.L.n_off, r["s"])) for r in end) > 0.15:
        return False, "not back on its line"
    if max(r["speed"] - plan_seq.at(plan_seq.L.v, r["s"]) for r in end) > 0.25:
        return False, "still too fast"
    return True, ""


# ----------------------------------------------------------------------------- sessions
def lap_session(rec, link, expert, kind, k, rng, laps, duty):
    rec.drive_seq, rec.safe = expert, expert is not rec.seq
    rec.saving = True
    rec.open(kind, k, dict(expert=expert.settings.get("expert", "best"), laps_target=laps, noise_duty=duty,
                           seed=int(rng.integers(1 << 31))))
    noise = Noise(expert, rng, duty) if duty else None
    R.start_line(rec, link)
    complete, limit = False, max(60.0, (laps + 2.5) * expert.lap_time + 20)
    try:
        t0 = time.time()
        while time.time() - t0 < limit:
            r = rec.step(noise)
            if r is not None and len(rec.timer.laps) >= laps:
                complete = True
                break
    finally:
        rec.last_send = None
        rec.close(complete)
    return complete


def event_session(rec, link, expert, kind, k, rng, quota, log):
    """edge / start / fast: drive (not saved), create the situation (not saved), save the recovery if it succeeds.
    Runs events until `quota` frames are saved or 120 s pass."""
    rec.drive_seq, rec.safe = expert, expert is not rec.seq
    rec.open(kind, k, dict(expert=expert.settings.get("expert", "best"), noise_duty=DUTY[kind],
                           seed=int(rng.integers(1 << 31))))
    tr, L = expert.tr, expert.L
    stats = dict(tried=0, kept=0, why={})
    R.start_line(rec, link)
    rec.saving = False
    t_end = time.time() + 120
    try:
        drive_for(rec, 2.0)                                              # get going (not saved)
        while time.time() < t_end and len(rec.rows) < quota:
            if stats["tried"] >= (12 if kind == "fast" else 40) and stats["kept"] == 0:   # nothing works: stop
                break
            stats["tried"] += 1
            rec.drive_seq, rec.safe = expert, expert is not rec.seq      # (method C hands the car back and forth)
            noise = Noise(expert, rng, DUTY[kind])
            if kind == "start":
                if rng.random() < 0.5:                                   # half from the start line
                    rec.saving = False
                    R.start_line(rec, link)
                    rec.new_segment()
                else:
                    i = int(rng.integers(tr.n))
                    n0 = float(np.clip(L.n_off[i] + rng.uniform(-0.2, 0.2), -tr.hw + 0.25, tr.hw - 0.25))
                    teleport(rec, link, tr.c[i] + n0 * tr.nrm[i], tr.th[i] + np.radians(rng.uniform(-10, 10)), True)
                    R.hold_still(rec, link, until_stopped=False)
                rec.saving = True
                mark = rec.mark()
                drive_for(rec, 3.0, noise)
                ok, why = recovered(rec, mark, expert) if len(rec.rows) - mark > 10 else (False, "too short")
                ok = ok or why in ("not back on its line", "still too fast")   # a start only has to get going
            elif kind == "edge":
                rec.saving = False
                drive_for(rec, rng.uniform(1.0, 2.5))
                x = R.Link.state(link.tel)
                s, n, _ = expert.locate(x, 0.05)
                i = int(np.argmin(np.abs(tr.s - s % tr.length)))
                if abs(expert.at(L.kappa, s)) > 0.5 or x[3] < 1.5:       # only on gentle stretches, moving
                    continue
                side = rng.choice([-1.0, 1.0])
                n1 = float(np.clip(L.n_off[i] + side * rng.uniform(0.2, 0.4), -tr.hw + 0.12, tr.hw - 0.12))
                teleport(rec, link, tr.c[i] + n1 * tr.nrm[i], x[2] + np.radians(rng.uniform(0, 8)) * side, False)
                rec.saving = True
                mark = rec.mark()
                drive_for(rec, 3.0, noise)
                ok, why = recovered(rec, mark, expert)
            else:                                                        # fast: (A) late brake, (B) teleport at speed
                rec.saving = False
                a_useless = stats["why"].get("A: no excess speed", 0) >= 3      # (power-limited tracks: A can't
                if expert is not rec.seq and rng.random() < 0.8:                  # make the car too fast)
                    how = "C"                                            # the best expert drives the approach
                else:
                    how = "A" if (rng.random() < 0.5 and not a_useless) else "B"
                target = rng.uniform(0.2, 0.6)                           # m/s over the plan (4.6 arrived 0.5-0.75 fast)
                if how == "C":
                    rec.drive_seq, rec.safe = rec.seq, False             # the faster (best) expert approaches...
                    t0 = time.time()
                    armed = False
                    while time.time() - t0 < 10:
                        r = rec.step()
                        if r is None:
                            continue
                        s, v = r["s"], r["speed"]
                        vp = expert.at(L.v, s)                           # ...until THIS expert's braking point, where
                        if any(expert.at(L.v, s + d) < vp - 0.3 for d in np.linspace(v * 0.2, v * 0.8, 6)) and \
                                v - expert.at(L.v, s + v * 0.3) >= 0.15 and abs(expert.at(L.kappa, s)) < 0.3:
                            armed = True                                 # its plan is already slower than the car
                            break
                    expert.i_last = rec.seq.i_last                       # (same track points: exact handover)
                    rec.drive_seq, rec.safe = expert, True               # the slower expert takes over (saved)
                    if not armed:
                        continue
                elif how == "A":
                    t0 = time.time()
                    armed = False
                    while time.time() - t0 < 8:                          # drive until just before a braking point
                        r = rec.step()
                        if r is None:
                            continue
                        s, v = r["s"], r["speed"]
                        vp = expert.at(L.v, s)                           # a braking point of THIS expert's plan
                        if any(expert.at(L.v, s + d) < vp - 0.3 for d in np.linspace(v * 0.3, v * 1.2, 6)) and \
                                expert.at(L.v, s + v * 0.15) >= vp - 0.05 and abs(expert.at(L.kappa, s)) < 0.3:
                            armed = True
                            break
                    if not armed:
                        continue
                    t0 = time.time()
                    while time.time() - t0 < 3.0:                        # throttle held open (not saved)
                        r = rec.step()
                        if r is None:
                            continue
                        x = R.Link.state(link.tel)
                        link.control(rec.sent_now[0], 1.0, 0.0)
                        rec.sent_now = (rec.sent_now[0], 1.0, 0.0)
                        if r["speed"] - expert.at(L.v, r["s"]) >= target or r["wheels_out"] >= 2:
                            break
                else:
                    x = R.Link.state(link.tel)
                    if x[3] < 2.5:
                        drive_for(rec, 1.0)
                        continue
                    # a fairly straight spot before a braking point whose plan is 0.3-1.0 m/s below the car's speed
                    k0, k1 = max(int(0.4 / tr.ds), 1), int(2.0 / tr.ds)
                    cand = [i for i in range(tr.n) if abs(L.kappa[i]) < 0.25           # nearly straight, before or IN a
                            and any(L.v[(i + j) % tr.n] < L.v[i] - 0.15 for j in range(k0, k1))   # braking zone
                            and 0.2 <= x[3] - L.v[i] <= 0.6 and abs(wrap(L.th[i] - x[2])) < np.radians(4)]
                    if not cand:
                        drive_for(rec, 0.5)
                        continue
                    i = int(rng.choice(cand))
                    teleport(rec, link, L.p[i], L.th[i], False)
                rec.saving = True
                mark = rec.mark()
                drive_for(rec, 2.5, noise)
                first = rec.rows[mark] if len(rec.rows) > mark else None
                if first is None or first["speed"] - expert.at(L.v, first["s"]) < 0.15:   # vs THIS expert's plan
                    ok, why = False, "no excess speed"
                else:
                    ok, why = recovered(rec, mark, expert)
                why = f"{how}: {why}"
            if ok:
                stats["kept"] += 1
            else:
                if kind == "fast" and len(rec.rows) > mark and len(stats.setdefault("fails", [])) < 6:
                    w = rec.rows[mark:]
                    i_out = max(range(len(w)), key=lambda i: w[i]["wheels_out"])
                    stats["fails"].append(dict(s0=round(float(w[0]["s"]), 1),
                                               over0=round(float(w[0]["speed"] - expert.at(L.v, w[0]["s"])), 2),
                                               e0=round(float(w[0]["e_line"]), 2), s_out=round(float(w[i_out]["s"]), 1),
                                               wheels=int(w[i_out]["wheels_out"]), n_out=round(float(w[i_out]["n"]), 2)))
                rec.rollback(mark)
                stats["why"][why] = stats["why"].get(why, 0) + 1
            rec.saving = False
    finally:
        rec.last_send = None
        rec.saving = True
        rec.info.update(events=stats)
        complete = len(rec.rows) > 0
        rec.close(complete)
    log(f"   {kind}_{k:03d}: {len(rec.rows)} frames kept, events {stats}")
    return complete


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--port", type=int, default=9091)
    ap.add_argument("--hybrid", action="store_true", help="record the hybrid expert (on top)")
    ap.add_argument("--only", default=None, help="comma list of experts")
    ap.add_argument("--kinds", default="clean,noise,edge,start,fast")
    ap.add_argument("--scale", type=float, default=1.0, help="x the per-kind quota (tests: 0.05)")
    args = ap.parse_args()
    MC.SCENE = args.scene
    base = os.path.join(ROOT, args.scene)
    os.makedirs(base, exist_ok=True)
    logf = open(os.path.join(base, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(time.strftime("%H:%M:%S ") + msg + "\n"); logf.flush()
    geo = S.geometry(args.scene)
    hw = geo.get("paint", geo["half_width"])
    R.PAINT = hw
    R.WHEEL_LINE, R.GUARD_N = hw - 0.01, 0.9 * hw
    Q.take_lock(args.port)
    S.SIM_CAR.update(geo.get("expert", {}))
    Car.configure(**S.SIM_CAR)
    best = Sequence(args.scene)
    best.settings = dict(expert="best", gap_pct=0.0)
    experts = [("best", best)]
    if args.hybrid:
        sys.path.insert(0, os.path.join(V.HERE, "expert"))
        from hybrid_expert import Hybrid
        experts.append(("hybrid", Hybrid(args.scene)))
    else:
        fam = json.load(open(os.path.join(S.DATA, f"family_{args.scene}.json")))
        for X in sorted(fam["smooth"], key=int):
            r = fam["smooth"][X]
            if r and r.get("ok") and not r.get("dropped"):
                q = F.FamilySeq(args.scene, os.path.join(S.DATA, f"family_{args.scene}_smooth{X}.npz"), f"smooth{X}",
                                r["gap_pct"])
                experts.append((f"smooth{X}", q))
    if args.only:
        experts = [e for e in experts if e[0] in args.only.split(",")]
    Car.configure(**S.SIM_CAR)
    lap_frames = best.lap_time * 20
    status_p = os.path.join(base, "experts.json")
    status = json.load(open(status_p)) if os.path.exists(status_p) else {}
    log(f"{args.scene}: candidates {[n for n, _ in experts]}; best plan {best.lap_time:.2f} s; free {free_gb():.0f} GB")
    S.high_priority()
    link = R.Link("127.0.0.1", port=args.port, keep_images=False)
    link.send({"msg_type": "exit_scene"}); time.sleep(3)
    link.load_scene(args.scene)
    link.send(MC.CAMERA)
    time.sleep(0.5)
    rec = Rec(link, best, best, show=False)
    seed = sum(map(ord, args.scene))
    kinds = args.kinds.split(",")
    try:
        # ---- phase 1: clean laps of every candidate = its live check (kept only if < 6% slower than best)
        drops_in_row = 0
        for name, q in experts:
            MC.RECORDINGS = os.path.join(base, name)
            if status.get(name, {}).get("state") == "dropped":
                drops_in_row += 1
                continue
            if drops_in_row >= 2 and name.startswith("smooth"):          # slower lines only get slower
                status[name] = dict(state="dropped", why="2 slower lines already over 6% live")
                continue
            n_clean = max(1, int(round(SHARE["clean"] * LAPS_PER_TRACK / max(len(experts), 1) / 3)))
            if "clean" in kinds:
                for k in range(max(1, int(round(n_clean * args.scale)))):
                    if done(name, "clean", k):
                        continue
                    for attempt in range(MAX_TRIES):
                        if free_gb() < MIN_FREE_GB:
                            raise SystemExit(f"disk: only {free_gb():.1f} GB free")
                        rng = np.random.default_rng([seed, len(name), k, attempt, 1])
                        complete = lap_session(rec, link, q, "clean", k, rng, 3, 0.0)
                        ok, why = accept(session_dir(name, "clean", k), strict=True) if complete else (False, "incomplete")
                        laps = rec.info.get("laps", [])
                        log(f"{name} clean_{k:03d}: try {attempt + 1} {'OK' if ok else 'REJECTED ' + why} laps {laps}")
                        if ok:
                            break
                        if not os.environ.get("V5_KEEP_REJECTED"):
                            shutil.rmtree(session_dir(name, "clean", k), ignore_errors=True)
                    if k == 0:
                        if not ok:
                            status[name] = dict(state="failed" if name == "best" else "dropped",
                                                why=f"no clean session: {why}")
                            if name == "best":
                                json.dump(status, open(status_p, "w"), indent=1)
                                log("best expert has no clean session: track SKIPPED (fix the expert first)")
                                return
                            break
                        live = float(np.mean(laps[1:]))
                        if name != "best" and status.get("best", {}).get("state") != "kept":
                            status[name] = dict(state="waiting", why="best has no clean session yet")
                            break
                        if name == "best":
                            status["best"] = dict(state="kept", live_lap=live, gap_pct=0.0)
                        else:
                            gap = 100 * (live / status["best"]["live_lap"] - 1)
                            keep = gap < MAX_LIVE
                            status[name] = dict(state="kept" if keep else "dropped", live_lap=live, gap_pct=round(gap, 2),
                                                planned_gap_pct=q.settings.get("gap_pct"))
                            log(f"{name}: live gap {gap:+.2f}% -> {'KEPT' if keep else 'DROPPED (> 7.1%)'}")
                            drops_in_row = 0 if keep else drops_in_row + 1
                            if not keep:
                                shutil.rmtree(MC.RECORDINGS, ignore_errors=True)
                                break
                        json.dump(status, open(status_p, "w"), indent=1)
            json.dump(status, open(status_p, "w"), indent=1)
        if status.get("best", {}).get("state") != "kept":
            log("best expert has no clean session: track SKIPPED (fix the expert first)")
            return
        kept = [(n, q) for n, q in experts if status.get(n, {}).get("state") == "kept"]
        n_kept = max(len([k for k, v in status.items() if v.get("state") == "kept"]), 1)
        per_expert = LAPS_PER_TRACK * lap_frames / n_kept                 # frames per expert
        log(f"kept {[n for n, _ in kept]} -> {per_expert:.0f} frames per expert")
        # ---- phase 2: the other kinds, expert by expert
        for name, q in kept:
            MC.RECORDINGS = os.path.join(base, name)
            for kind in [k for k in ("noise", "edge", "start", "fast") if k in kinds
                         and not (k == "fast" and args.scene in NO_FAST)]:
                quota = SHARE[kind] * per_expert * args.scale
                k, fails = 0, 0
                max_fails = 2 if kind == "fast" else 5                    # (too-fast often impossible: plans alike)
                n_ses = 0
                while frames_of(name, kind) < quota and fails < max_fails and not (kind == "fast" and n_ses >= 4):
                    n_ses += 1                                            # too-fast: at most 4 sessions (~8 min)
                    if free_gb() < MIN_FREE_GB:
                        raise SystemExit(f"disk: only {free_gb():.1f} GB free")
                    while done(name, kind, k):
                        k += 1
                    rng = np.random.default_rng([seed, len(name), k, 2, ord(kind[0])])
                    if kind == "noise":
                        complete = lap_session(rec, link, q, "noise", k, rng, 1, DUTY["noise"])
                        ok, why = accept(session_dir(name, kind, k), strict=False) if complete else (False, "incomplete")
                    else:
                        complete = event_session(rec, link, q, kind, k, rng, min(quota - frames_of(name, kind), 900), log)
                        ok, why = accept(session_dir(name, kind, k), strict=False) if complete else (False, "nothing kept")
                    if not ok:
                        log(f"{name} {kind}_{k:03d}: REJECTED {why}")
                        if os.environ.get("V5_KEEP_REJECTED"):                    # diagnosis: keep it aside
                            dst = os.path.join(base, "_rejected", name, f"{kind}_{k:03d}_{time.strftime('%H%M%S')}")
                            os.makedirs(os.path.dirname(dst), exist_ok=True)
                            shutil.move(session_dir(name, kind, k), dst)
                        else:
                            shutil.rmtree(session_dir(name, kind, k), ignore_errors=True)
                        fails += 1
                    else:
                        fails = 0
                    k += 1
                if fails >= max_fails:
                    log(f"{name} {kind}: SKIPPED after {max_fails} rejections in a row")
                log(f"{name} {kind}: {frames_of(name, kind)} / {quota:.0f} frames")
    except (KeyboardInterrupt, ConnectionError, TimeoutError) as e:
        log(f"stopped: {e or 'by user'}")
    finally:
        json.dump(status, open(status_p, "w"), indent=1)
        try:
            link.send({"msg_type": "exit_scene"}); time.sleep(2)
        except OSError:
            pass
        link.close()
        if Q.LOCK and os.path.exists(Q.LOCK):
            os.remove(Q.LOCK)
    log(f"frames recorded this run: {rec.total}; free {free_gb():.0f} GB")


if __name__ == "__main__":
    main()
