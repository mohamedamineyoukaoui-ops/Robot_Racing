"""v6 recording: record_v5.py (unchanged) on the v6 roads (project/v6). The only differences: a v6 road is
installed in the patched simulator (its points AND its look: loops.install) before generated_road is loaded, and the
output goes to project/recordings_v6/<road>/... (V6_REC_ROOT to change it). Same experts (best + the smooth family
of simdata/family_<road>.json, 1-8 %, + the safe expert), same kinds, quotas (--scale), guards and live expert check (experts.json).
    py -3.13 project/recording/record_v6.py --scene loop_v6_mix2
"""
import argparse
import json
import os
import shutil
import sys
import time
import zlib

import numpy as np

import record_384 as Q                                      # camera 384, crop 90, lock file, recorder imports
V, R, MC = Q.V, Q.R, Q.MC
import record_family as F                                   # FamilySeq (a solved family line + the follower)
from drive_sequence import Sequence                         # noqa: E402
from driver import Car, wrap                                # noqa: E402
from fetch_nodes import POS_SCALE                           # noqa: E402
import sim_drive as S                                       # noqa: E402

DRY = os.environ.get("V6_DRY") == "1"
ROOT = os.environ.get("V6_REC_ROOT", os.path.join(V.HERE, "recordings_v6"))
SHARE = dict(clean=0.30, noise=0.30, edge=0.15, start=0.10, fast=0.15)
EXTRA_SHARE = dict(clean=0.40, edge=0.35, start=0.10, fast=0.15)   # the +70 GB (the operator 2026-12-04: no noise kind:
                                                            # no noise design was safe in the car model with the margins)
DUTY = dict(noise=0.90, edge=0.70, start=0.35, fast=0.70)   # share of the ALLOWED time a push runs (the safety
                                                            # rules silence 35-75% of a lap; aim: ~1 frame in 3)
NZ_STEER_A = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)      # noise pushes: ONLY these sizes / durations (the grid
NZ_STEER_D = (0.5, 1.0, 1.5, 2.0)                           # v6/research/noise_limits_gpu.py tested at every point)
NZ_PEDAL_A = (0.1, 0.2, 0.3, 0.5, 0.7)
NZ_PEDAL_D = (0.5, 1.0, 2.0)
NZ_E0, NZ_H0, NZ_DV0 = 0.05, np.radians(2.0), 0.15          # a push starts only within the simulated worst start
NZ_DRIFT = np.array([0.03, 0.05])                           # drift caps (steering, pedal), as simulated
PRE_BRAKE = 0.3                                             # s of quiet before a braking zone (v4: 0.8)
CLEAN_LAPS = 2                                              # the operator 2026-12-03: at least 2 clean laps by EVERY expert on
                                                            # EVERY road + noise and recoveries at the SHARE split. The
                                                            # clean pictures = laps 2-3 of each expert's 3-lap live check
                                                            # (clean_000, lap 1 from the start line not saved); the road's
                                                            # total = its clean pictures / SHARE["clean"] (~1.26 M on 83
                                                            # roads, ~250 GB). Was 3,000 per road (2026-12-02).
VAL_CLEAN_LAPS, VAL_SCALE = 1, 0.5                          # --validation (2026-12-04): a teammate has ~10-15 GB left
                                                            # after the extra data; validation needs a stable loss, not
                                                            # training volume. Events keep the main split's proportions.
QUIET = {"mini_monaco": [(9.0, 15.0), (19.0, 24.0), (46.0, 53.0)]}   # no noise here (+1.5 m before): hairpin exits
                                                            # with cones right at the edge (noisy laps hit them 3 in 4)
NO_LESSBRAKE = {"mini_monaco"}                              # its hairpins follow its braking zones and the cones leave no
                                                            # room to run wide: a car left 0.8 m/s too fast hits them
NO_FAST = {"mini_monaco", "warren"}                                # every braking point leads into a hairpin with cones at
                                                            # its exit: even 0.04-0.25 m/s too fast ends in the cones
LIVE_SLACK = 1.15                                           # kept if its live gap to best is <= its PLANNED gap + 1.1 points
                                                            # (2026-12-01, option A; v5's slack: plan 6 %, limit 7.1 %)
MIN_FREE_GB = float(os.environ.get("V6_MIN_FREE_GB", "10"))     # (override: small scratch tests only)
MAX_TRIES = 3


# ----------------------------------------------------------------------------- the recorder, with "don't save"
class Rec(R.Recorder):
    """model/record.py's Recorder + `saving` (False: drive, but keep nothing) + mark / rollback of saved frames."""
    saving = True
    images = True                                                         # False: the live check (numbers only)

    def write_image(self, path, png):
        if self.saving and self.images and not DRY:                       # V6_DRY=1: tests, no picture is written
            super().write_image(path, png)

    t_freeze, n_freeze, _rx_last = -1e9, 0, None

    def open(self, kind, idx, extra):
        super().open(kind, idx, extra)
        self._n_freeze0 = self.n_freeze

    def close(self, complete):
        self.info["freezes_driven"] = self.n_freeze - getattr(self, "_n_freeze0", 0)   # saved or not
        super().close(complete)

    def _frame(self, tel, noise, hold, act, late, lost):
        row = super()._frame(tel, noise, hold, act, late, lost)
        # every frame DRIVEN, saved or not: a simulator freeze is remembered, so that no saved stretch starts within
        # FREEZE_CLEAR s after one (the car is still losing speed). A freeze = the picture comes > FREEZE_GAP late
        # while the simulator's own frame clock t moved ONE step (all 2,260 freezes of 2026-12-01: dt = 0.05 s); a
        # hold / teleport / start line (frames not recorded) moves t by much more and is no freeze
        last = self._rx_last
        if (last is not None and row["t_rx"] - last[0] > FREEZE_GAP and 0 < row["t"] - last[1] < FREEZE_DT):
            self.t_freeze, self.n_freeze = row["t_rx"], self.n_freeze + 1
        self._rx_last = (row["t_rx"], row["t"])
        if not self.saving:                                               # drove this frame, but it is not data
            self.rows.pop()
            self.total -= 1
        return row

    def freeze_recent(self):
        return self._rx_last is not None and self._rx_last[0] - self.t_freeze < FREEZE_CLEAR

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
    """RETIRED 2026-12-04 (used by no kind; kept for the record): no noise design passed the car model with the
    measured margins (open-loop pushes: chaotic in tight bends, a push safe from one start went out from nearby ones;
    displaced lines: ~2 cm of room on racing lines; slower speeds: a bend taken wider). The extra data has no noise.
    Pushes (triangular) on steering or pedal + slow drifts; the label stays the clean command.
    2026-12-03 (the 217 noise laps that went 3+ wheels out; the operator: "make sure it's perfect"): every push is now
    one the car model showed SAFE at this road point for this expert, like the edge / fast setups
    (v6/research/noise_limits_gpu.py -> v6/roads/recovery_limits_v2/<road>.npz, same car model, follower and
    margins as recovery_limits_gpu.py). The simulated start is the worst one allowed here, so a push only starts when
    the car is within NZ_E0 m and NZ_H0 rad of its line and at most NZ_DV0 m/s over its plan; its size and duration
    are drawn ONLY from the tested grid, at most the point's limit (smallest of the point and its neighbours); the
    drift is capped at the simulated NZ_DRIFT and switched off where even no push from that start is safe.
    Kept from v5: the guard (no noise when the car is predicted > 0.2 m off its line or points > 0.35 rad off it, then
    none until back within 0.1 m), pushes towards the centre only when the line is near an edge, no extra speed
    before braking (drift), the cone zones (QUIET). Duty: the share of the time a push runs."""

    def __init__(self, seq, rng, duty):
        super().__init__(seq, rng)
        self.duty = duty
        self.next_t = rng.uniform(0.3, 1.0)
        self.name = seq.settings.get("expert", "best")
        self.t_free = -1.0                                               # drift allowed until a push's end + 2 s

    def gap(self):
        return self.rng.uniform(0.5, 1.5) * 1.25 * (1 - self.duty) / self.duty   # mean push 1.25 s

    def point(self, s):
        tr = self.seq.tr
        return int(round((s % tr.length) / tr.ds)) % tr.n

    def ok_here(self, i):
        return noise_limit(MC.SCENE, self.name, "nbase", i) >= 1.0

    def in_start(self, s, n, xi, v):
        """the car is within the simulated worst start (noise_limits_gpu E0 / H0 / DV0)"""
        q, L = self.seq, self.L
        return (abs(n - q.at(L.n_off, s)) <= NZ_E0 and abs(float(wrap(xi - q.at(L.xi, s, angle=True)))) <= NZ_H0
                and v - q.at(L.v, s) <= NZ_DV0)

    def choose(self, t, s, n, xi, v):
        """a new push, or None: (kind, direction, duration, size) from the grid, within this point's limits"""
        q, L, r = self.seq, self.L, self.rng
        i = self.point(s)
        if not self.ok_here(i):
            return None
        if not self.in_start(s, n, xi, v):
            return None                                                  # outside the simulated start: wait
        for kind in (["steer", "pedal"] if r.random() < 0.5 else ["pedal", "steer"]):
            sign = r.choice([-1.0, 1.0])                                 # both directions were tested here
            durs, sizes, key = (NZ_STEER_D, NZ_STEER_A, "ns") if kind == "steer" else (NZ_PEDAL_D, NZ_PEDAL_A, "np")
            d = float(r.choice(durs))
            top = noise_limit(MC.SCENE, self.name, f"{key}{'+' if sign > 0 else '-'}{int(round(d * 10)):02d}", i)
            ok = [a for a in sizes if a <= top + 1e-6]
            if ok:
                ev = dict(kind=kind, t0=t, dur=d, amp=float(r.choice(ok)) * sign)
                return ev
        return None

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
        if self.ev is None and (off_line > 0.2 or head_err > 0.35 or (near_edge and abs(n) > R.GUARD_N + 0.03)):
            # (a running push is NOT cut: the tables proved the WHOLE push safe from its start; cutting it half way
            # is a manoeuvre never simulated - chain1 2026-12-03: guard cuts of 0.35 pushes in tight bends went
            # 3 wheels over the margin line, the full pushes do not)
            self.ev, self.cool, self.drift[:] = None, True, 0.0
            return 0.0, 0.0, True
        if self.cool:                                                    # back near the line first
            if abs(n - q.at(L.n_off, s)) > 0.1:
                return 0.0, 0.0, True
            self.cool, self.next_t = False, t + self.gap()
        if v < 1.5:
            self.ev, self.drift[:] = None, 0.0
            return 0.0, 0.0, False
        if self.ev is None and t >= self.next_t:
            self.ev = self.choose(t, s, n, xi, v)
            if self.ev is None:
                self.next_t = t + 0.1                                    # not here: try again shortly
        push = np.zeros(2)
        if self.ev is not None:
            ph = (t - self.ev["t0"]) / self.ev["dur"]
            if ph >= 1:
                self.ev, self.next_t = None, t + self.gap()
            else:
                push[0 if self.ev["kind"] == "steer" else 1] = self.ev["amp"] * (1 - abs(2 * ph - 1))
                self.t_free = self.ev["t0"] + self.ev["dur"] + 2.0       # the simulated window (push + 2 s)
        self.drift += -self.drift * dt + np.array([0.06, 0.10]) * np.sqrt(dt) * r.standard_normal(2)
        self.drift[:] = np.clip(self.drift, -NZ_DRIFT, NZ_DRIFT)         # the simulated caps
        if self.ev is None and t > self.t_free and not self.in_start(s, n, xi, v):
            self.drift[:] = 0.0                                          # a state never simulated with drift
                                                                         # (chain1: drift 0.1 m off its line went
                                                                         # 3 wheels over, 2026-12-03)
        if not self.ok_here(self.point(s)):                              # even no push is not safe from the worst
            self.drift[:] = 0.0                                          # allowed start here: no drift either
        side = self.inward(s)
        if side and self.drift[0] * side < 0:                            # near an edge: never outwards
            self.drift[0] = 0.0
        if self.drift[1] > 0 and not self.speed_ok(s):                   # no extra speed before braking
            self.drift[1] = 0.0
        out = push + self.drift
        return float(np.clip(out[0], -1, 1)), float(np.clip(out[1], -1, 1)), False


# ----------------------------------------------------------------------------- helpers
def free_gb():
    return shutil.disk_usage(ROOT if os.path.exists(ROOT) else V.HERE).free / 1e9


FREEZE_GAP = 0.25   # s between two RECEIVED pictures inside one stretch (normal 0.05): a simulator freeze (~0.55 s,
#   then -0.2..0.35 m/s that no command explains; the frame clock t does not jump, so 'dropped' misses it).
#   Found by the live check 2026-12-02 (docs/v6/v6_experts.md); gone with the sim on the NVIDIA GPU at high priority,
#   this guard stays as the safety net (the operator 2026-12-02, option C). Later the same day: the freezes come back
#   whenever the DISPLAY turns off (screen timeout): screen set to never turn off on AC; keep the lid open.
FREEZE_CLEAR = 1.0  # s: no saved stretch starts (or recovery window counts) within this after a freeze
FREEZE_DT = 0.125   # s of simulator frame clock: a freeze moves it one step (0.05); a hold / teleport much more


def freezes(rows):
    """number of simulator freezes in consecutive rows of ONE stretch (same segment)"""
    return sum(1 for a, b in zip(rows, rows[1:])
               if a["segment"] == b["segment"] and b["t_rx"] - a["t_rx"] > FREEZE_GAP
               and 0 < b["t"] - a["t"] < FREEZE_DT)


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
    frz = int(((d.t_rx.diff() > FREEZE_GAP) & d.t.diff().between(1e-9, FREEZE_DT) & d.segment.diff().fillna(0).eq(0)).sum())
    if frz:
        why.append(f"{frz} simulator freezes")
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
    if freezes(rows) or rec.t_freeze >= rows[0]["t_rx"] - FREEZE_CLEAR:   # in it, or just before it
        return False, "simulator freeze"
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
def lap_session(rec, link, expert, kind, k, rng, laps, duty, quota=None, save_from_lap=0):
    """`laps` laps from the start line (the live check: clean_000, pictures saved from lap `save_from_lap` + 1 on,
    i.e. laps 2-3 = the expert's clean laps; kind "check" = numbers only, tests), or with `quota`: drive from the
    start line WITHOUT saving for a random 2 s .. 2 s + 1 lap (a random place on the road), then save `quota` frames"""
    rec.drive_seq, rec.safe = expert, expert is not rec.seq
    rec.images = kind != "check"
    rec.open(kind, k, dict(expert=expert.settings.get("expert", "best"), laps_target=laps, noise_duty=duty,
                           seed=int(rng.integers(1 << 31)), quota=quota, numbers_only=not rec.images))
    noise = Noise(expert, rng, duty) if duty else None
    R.start_line(rec, link)
    rec.saving = quota is None and save_from_lap == 0
    wait = int(rng.uniform(2.0, 2.0 + expert.lap_time) * 20) if quota else 0    # frames driven before saving
    limit = (max(60.0, (laps + 2.5) * expert.lap_time + 20) if quota is None else
             wait / 20 + 1.5 * quota / 20 + 30)
    complete, n = False, 0
    try:
        t0 = time.time()
        while time.time() - t0 < limit:
            r = rec.step(noise)
            if r is None:
                continue
            n += 1
            if quota is None:
                if not rec.saving and len(rec.timer.laps) >= save_from_lap:   # lap 1 done: the clean laps start
                    rec.saving = True
                    rec.mark()
                if len(rec.timer.laps) >= laps:
                    complete = True
                    break
            elif not rec.saving and n >= wait and not rec.freeze_recent():   # never right after a freeze
                rec.saving = True
                rec.mark()                                               # the saved stretch: its own segment
            elif rec.saving and len(rec.rows) >= quota:
                complete = True
                break
    finally:
        rec.last_send = None
        rec.saving = True
        rec.close(complete)
        rec.images = True
    return complete


LIMITS_PATH = os.path.join(V.HERE, "v6", "roads", "recovery_limits.json")   # overview only; the recorder reads LIMITS_DIR
EDGE_KAPPA_MAX = 1.0                                        # edge pushes up to this line curvature (0.5 until 2026-12-03;
                                                            # 0.5-1.0: recovery_limits_v2, same tests)
SAFETY = 0.9                                                # setups drawn up to 90 % of the largest size the fitted car
EDGE_TRAVEL_MAX = 4.5                                       # deg: edge pushes only when the car TRAVELS within this of its
#   line (the teleport keeps the old travel; the limits assume up to it: recovery_limits_gpu.TRAVEL_DEV, p99 real)


def travel_heading(tel):
    """the direction the car TRAVELS (not where its nose points): the telemetry velocity is in the car's frame
    (vel_z forward, vel_x sideways; checked on the v5 recordings, 2026-12-01)"""
    nose = R.Link.state(tel)[2]
    return nose - np.arctan2(float(tel.get("vel_x", 0.0)), max(float(tel.get("vel_z", 0.0)), 1e-3))


EDGE_SIZES = (0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60)   # m: edge pushes ONLY
#   these sizes = exactly the ones the limits tested (recovery_limits_gpu.EDGE_D): safety is not monotone in size, a
#   size between two safe tested ones can be unsafe (acceptance test 2026-12-01)
EDGE_DV_MAX = 0.27                                          # edge pushes only when the car is at most this much over its
#   plan: the limits were computed for starts up to it (recovery_limits_gpu.DV_REAL, p99 of real driving, 2026-12-01)
_limits = {}                                                # model recovered from at EVERY tested point (the operator,
                                                            # 2026-11-30: only doable situations, up to the edge of doable)


LIMITS_DIR = os.path.join(V.HERE, "v6", "roads", "recovery_limits")    # per road: <expert>__edge0/4/8, __fast arrays


def limits_of(scene, expert_name, kind, angle=None):
    """this road / expert's safe setup size at EVERY road grid point (m sideways for edge at a nose angle, m/s for
    fast; 0 = no push there). Each point's size passed every start the recorder can make there (both sides, its
    real speed, heading and hand-over variants) in the car model with the measured margins (recovery_limits_gpu.py,
    2026-12-01). No file / no entry = zeros (never guess: "any expert going out is a strict NO")."""
    key = (scene, expert_name, kind, angle)
    if key not in _limits:
        f = os.path.join(LIMITS_DIR, f"{scene}.npz")
        name = f"{expert_name}__{kind}{int(angle) if kind == 'edge' else ''}"
        z = np.load(f) if os.path.exists(f) else None
        _limits[key] = np.asarray(z[name], float) if z is not None and name in z.files else None
    return _limits[key]


LIMITS_V2_DIR = os.path.join(V.HERE, "v6", "roads", "recovery_limits_v2")   # noise limits + tight-bend edge
_limits_v2 = {}                                             # (v6/research/noise_limits_gpu.py, 2026-12-03)


def limits_v2(scene, name):
    """one array of recovery_limits_v2/<scene>.npz (None if missing: then 0 = no push, never guess)"""
    key = (scene, name)
    if key not in _limits_v2:
        f = os.path.join(LIMITS_V2_DIR, f"{scene}.npz")
        z = np.load(f) if os.path.exists(f) else None
        _limits_v2[key] = np.asarray(z[name], float) if z is not None and name in z.files else None
    return _limits_v2[key]


def noise_limit(scene, expert_name, key, i):
    """the safe noise push size (key ns+05 .. / np-20 ..) or 'nbase' (1 = safe with no push) at grid point i: the
    smallest of i and its two neighbours (the car can sit between grid points)"""
    a = limits_v2(scene, f"{expert_name}__{key}")
    if a is None:
        return 0.0
    n = len(a)
    return float(min(a[(i - 1) % n], a[i % n], a[(i + 1) % n]))


def limit(scene, expert_name, kind, angle=None, i=None):
    """the safe size at road grid point i: the SMALLEST of i and its two neighbours (the car can sit between grid
    points); i None = the best spot of the road (only to know whether this setup exists at all here)"""
    a = limits_of(scene, expert_name, kind, angle)
    if kind == "edge":                                                   # + the tight-bend points (2026-12-03): the
        b = limits_v2(scene, f"{expert_name}__edge{int(angle)}")         # old file has 0 there, the new one 0 elsewhere
        a = b if a is None else (a if b is None else np.maximum(a, b))
    if a is None:
        return 0.0
    if i is None:
        return float(a.max())
    n = len(a)
    return float(min(a[(i - 1) % n], a[i % n], a[(i + 1) % n]))


FAST_MINUTES = float(os.environ.get("V6_FAST_MINUTES", 8))  # per expert and road (v5: 4 sessions, given up silently)
FAST_REACHABLE = os.environ.get("V6_FAST_OLD") != "1"       # (2026-12-03, the operator: changes 1 + 2; V6_FAST_OLD=1 = before,
                                                            # only for the before / after timing test)
FAST_LOOK = (0.3, 1.5)                                      # s: this expert's braking zone starts this far ahead


def fast_spots(best, expert, top):
    """road points where method C can hand over to `expert`: gentle, best's plan >= 0.12 m/s over this expert's plan
    within the safe size there (top(j)), and a braking zone of this expert ahead. Returns (mask, usable excess)."""
    tr, L = expert.tr, expert.L
    vb, ve = np.asarray(best.L.v), np.asarray(L.v)
    if len(vb) != len(ve):
        raise RuntimeError("best and this expert are not on the same track grid")
    cap = np.array([min(vb[j] - ve[j], top(j)) for j in range(tr.n)])
    ok = np.array([abs(L.kappa[j]) < 0.3 and cap[j] >= 0.12 and braking_ahead(expert, tr.s[j], vb[j])
                   for j in range(tr.n)])
    return ok, cap


CHUNK_LAPS = 2                                              # clean / noise: one stretch saves up to 2 laps (was 1): each
                                                            # stretch first drives 2 s .. 2 s + 1 lap unsaved to a random
                                                            # place, so fewer, longer stretches waste less (2026-12-03)
FAST_MIN_SPOTS = 3                                         # fewer usable points than this: no fast for this expert here
                                                            # (2026-12-03: it only wasted minutes; topped up elsewhere)


def braking_ahead(expert, s, v):
    """this expert's plan slows by >= 0.3 m/s within FAST_LOOK seconds ahead (a braking zone to recover through)"""
    L = expert.L
    vp = expert.at(L.v, s)
    return any(expert.at(L.v, s + d) < vp - 0.3 for d in np.linspace(v * FAST_LOOK[0], v * FAST_LOOK[1], 8))


def fast_setup(rec, link, expert, rng, target, stats, top):
    """`top(i)` = the largest excess allowed at road grid point i (SAFETY x its per-point limit)"""
    """put the car `target` m/s over THIS expert's plan, before one of its braking zones, nothing saved. Returns the
    method used, or None (no chance this time). v5's fast reached 0-36 % of its quota on 3 tracks: its hand-over (C)
    checked the plan AHEAD but judged the excess at the CURRENT point (315 of 448 tries on warehouse: "no excess
    speed"), and the teleport at speed (B) was hardly ever tried. v6:
      B  (first)  teleport at speed: a fairly straight point of this expert's line with a braking zone ahead, where
                  the car's own speed is plan + 0.15..0.7 m/s and its heading matches within 4 deg (the simulator keeps
                  the world velocity through a teleport): the excess is there by construction
      C  (no B point now, expert slower than best) the best expert drives until the excess over THIS expert's plan
                  is there NOW (>= target) with its braking zone ahead, then hands over
      (A, the throttle held open, was REMOVED 2026-11-30: it overshot and the car went out)
    The excess stays within [target, top]: top = SAFETY x the road / expert limit (recovery_limits.json)."""
    tr, L = expert.tr, expert.L
    x = R.Link.state(link.tel)
    if x[3] < 1.5:
        drive_for(rec, 1.0)
        return None
    trav = travel_heading(link.tel)                                      # the teleport keeps the TRAVEL direction
    cand = [i for i in range(tr.n) if abs(L.kappa[i]) < 0.3 and target <= x[3] - L.v[i] <= top(i)
            and abs(wrap(L.th[i] - trav)) < np.radians(4) and braking_ahead(expert, tr.s[i], x[3])]
    if cand:
        i = int(rng.choice(cand))
        teleport(rec, link, L.p[i], L.th[i], False)
        return "B"
    if expert is not rec.seq and not getattr(rec, "best_unsafe", False):   # (never when best itself is unsafe here)
        wait = 8.0
        if FAST_REACHABLE:
            # 2026-12-03 (the operator, changes 1 + 2): 69 of 75 C tries on warren / smooth1 failed "never fast enough":
            # the target was drawn up to the road's limit, but best is >= 0.3 m/s over smooth1's plan on only 4 % of
            # a lap (smooth8: 52 %). Now: (1) the target is drawn up to the excess best REALLY has over this expert at
            # (2) a hand-over point just ahead (<= FAST_AHEAD s), so the wait is short. Still within [0.1, top].
            if getattr(expert, "_fast_spots", None) is None:               # (once per expert and road)
                expert._fast_spots = fast_spots(rec.seq, expert, top)
            ok_j, cap_j = expert._fast_spots
            # tests 2026-12-03 (mix47): a target drawn up to a random / the best point 3 s ahead made the slower experts'
            # fast events milder (smooth8 0.17 / 0.42 m/s over its plan, before: 0.65). Now: the target is drawn as
            # before (0.1 .. the road's limit) but never above the largest excess best can give this expert anywhere on
            # the road; best drives to the NEAREST spot where that target is possible (<= 1 lap), so no try is lost.
            if not ok_j.any():
                stats["why"]["C: no spot on this road"] = stats["why"].get("C: no spot on this road", 0) + 1
                return None
            best_here = float(cap_j[ok_j].max()) - 0.02                  # >= 0.10 by fast_spots
            if target > best_here:                                       # not possible on this road: redraw within it
                target = rng.uniform(0.1, best_here)
            s_now = expert.locate(x, 0.05)[0] % tr.length
            dist = (tr.s - s_now - 1.0) % tr.length                      # >= 1 m ahead (else: next lap)
            cand = np.nonzero(ok_j & (cap_j >= target + 0.02))[0]
            j = int(cand[np.argmin(dist[cand])])
            wait = (dist[j] + 1.0) / max(float(x[3]), 2.0) + 1.5
        rec.drive_seq, rec.safe = rec.seq, False                         # the best expert approaches...
        t0 = time.time()
        while time.time() - t0 < wait:
            r = rec.step()
            if r is None:
                continue
            s, v = r["s"], r["speed"]
            i_here = int(np.argmin(np.abs(tr.s - s % tr.length)))
            if target <= v - expert.at(L.v, s) <= top(i_here) and abs(expert.at(L.kappa, s)) < 0.3                     and braking_ahead(expert, s, v):
                expert.i_last = rec.seq.i_last                           # (same track points: exact handover)
                rec.drive_seq, rec.safe = expert, True                   # ...the slower expert takes over (saved)
                return "C"
        rec.drive_seq, rec.safe = expert, True
        stats["why"]["C: never fast enough"] = stats["why"].get("C: never fast enough", 0) + 1
        return None
    stats["why"]["B: no matching point now"] = stats["why"].get("B: no matching point now", 0) + 1
    return None                                                          # best: no A (the held throttle sent the car
                                                                         # out 16 / 31 in the dry test, 2026-11-30)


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
            noise = None                                                 # (no noise in any event since 2026-12-04)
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
                drive_for(rec, 3.0, None)                                # no noise (2026-12-04: no proven-safe noise)
                ok, why = recovered(rec, mark, expert) if len(rec.rows) - mark > 10 else (False, "too short")
                ok = ok or why in ("not back on its line", "still too fast")   # a start only has to get going
            elif kind == "edge":
                rec.saving = False
                drive_for(rec, rng.uniform(1.0, 2.5))
                x = R.Link.state(link.tel)
                s, n, _ = expert.locate(x, 0.05)
                i = int(np.argmin(np.abs(tr.s - s % tr.length)))
                if abs(expert.at(L.kappa, s)) > EDGE_KAPPA_MAX or x[3] < 1.5:   # tested bends only, moving
                    continue
                if abs(np.degrees(wrap(travel_heading(link.tel) - expert.at(L.th, s, True)))) > EDGE_TRAVEL_MAX:
                    stats["why"]["edge: travelling off its line"] = stats["why"].get("edge: travelling off its line", 0) + 1
                    stats["tried"] -= 1                                  # (not a try: no push made)
                    continue
                if x[3] - expert.at(L.v, s) > EDGE_DV_MAX:              # the limits were computed for starts up to
                    stats["why"]["edge: too fast to push"] = stats["why"].get("edge: too fast to push", 0) + 1
                    stats["tried"] -= 1                                  # (not a try: no push made)
                    continue                                             # this much over the plan (never beyond)
                name = expert.settings.get("expert", "best")
                if all(SAFETY * limit(MC.SCENE, name, "edge", a) < 0.1 for a in (0, 4, 8)):   # nowhere on this road
                    stats["why"]["edge: no safe size"] = stats["why"].get("edge: no safe size", 0) + 1
                    break
                angs = [a for a in (0, 4, 8) if SAFETY * limit(MC.SCENE, name, "edge", a, i) >= 0.1]
                if not angs:                                             # not at THIS point: drive on, try elsewhere
                    stats["why"]["edge: no safe size here"] = stats["why"].get("edge: no safe size here", 0) + 1
                    stats["tried"] -= 1                                # (not a try: no push made)
                    continue
                ang = int(rng.choice(angs))
                side = rng.choice([-1.0, 1.0])
                top_d = SAFETY * limit(MC.SCENE, name, "edge", ang, i)
                d = float(rng.choice([q for q in EDGE_SIZES if q <= top_d + 1e-9]))   # easy .. near this point's limit
                n1 = float(np.clip(L.n_off[i] + side * d, -tr.hw + 0.12, tr.hw - 0.12))
                teleport(rec, link, tr.c[i] + n1 * tr.nrm[i], x[2] + np.radians(rng.uniform(0, ang)) * side, False)
                rec.saving = True
                mark = rec.mark()
                drive_for(rec, 3.0, None)                               # NO noise in a recovery: the limits were computed
                ok, why = recovered(rec, mark, expert)                   # without it (with it 0.84 % went out, 2026-12-03)
            else:                                                        # fast (v6, the operator 2026-11-30, option C)
                rec.saving = False
                fname = expert.settings.get("expert", "best")
                top = SAFETY * limit(MC.SCENE, fname, "fast")            # the best spot of the road
                if top < 0.15:                                           # no safe fast setup for this expert here:
                    stats["why"]["fast: no safe size"] = stats["why"].get("fast: no safe size", 0) + 1
                    break                                                # (its share is topped up elsewhere)
                target = rng.uniform(0.1, top - 0.05)                    # m/s over THIS expert's plan, easy .. limit
                how = fast_setup(rec, link, expert, rng, target, stats,
                                 lambda j, f=fname: SAFETY * limit(MC.SCENE, f, "fast", None, j))
                if how is None:
                    continue
                rec.saving = True
                mark = rec.mark()
                drive_for(rec, 2.5, None)                                # NO noise (as edge; with it 0.72 % went out)
                first = rec.rows[mark] if len(rec.rows) > mark else None
                if first is None or first["speed"] - expert.at(L.v, first["s"]) < 0.08:   # vs THIS expert's plan (targets from 0.1)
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


def write_shares(base, kept, per_expert, kinds, scene, log, topup=None, able=None):
    """the road's ledger, counted from the saved sessions (session.json "frames" of complete sessions only):
    <road>/shares.json = per expert and kind the pictures planned and recorded; every kind under 95 % of its plan
    is listed in "short" and logged loudly (v5: fast reached 0-36 % on 3 tracks and nobody saw it)"""
    out, tot, plans = dict(scene=scene, planned_per_expert=round(per_expert), experts={}, short=[]), {}, {}
    save = MC.RECORDINGS
    for name, _ in kept:
        MC.RECORDINGS = os.path.join(base, name)
        e = {}
        for kind in kinds:
            plan = SHARE[kind] * per_expert if not (kind == "fast" and scene in NO_FAST) else 0.0
            if able is not None:                                          # the road's share over the experts that can
                plan = (SHARE[kind] * per_expert * len(kept) / len(able[kind])
                        if name in able.get(kind, []) and plan else 0.0)
            if kind == "fast":
                plan += (topup or {}).get(name, 0)
            got = frames_of(name, kind)
            e[kind] = dict(planned=round(plan), recorded=got)
            tot[kind] = tot.get(kind, 0) + got
            plans[kind] = plans.get(kind, 0) + plan
        out["experts"][name] = e
    MC.RECORDINGS = save
    for kind in kinds:                                                    # short = per ROAD and kind (the experts even
        if plans.get(kind) and tot.get(kind, 0) < 0.95 * plans[kind]:     # each other out)
            out["short"].append(f"{kind}: {tot.get(kind, 0)} / {plans[kind]:.0f}")
    n = max(sum(tot.values()), 1)
    out["recorded"] = tot
    out["share_pct"] = {k: round(100 * v / n, 1) for k, v in tot.items()}
    out["planned_pct"] = {k: round(100 * SHARE[k], 1) for k in kinds}
    json.dump(out, open(os.path.join(base, "shares.json"), "w"), indent=1)
    log(f"SHARES {scene} ({n} pictures): " + ", ".join(f"{k} {out['share_pct'][k]} % (plan {out['planned_pct'][k]})"
                                                         for k in kinds))
    if out["short"]:
        log(f"SHORT {scene}: {len(out['short'])} kind(s) under 95 % of plan: " + "; ".join(out["short"]))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--port", type=int, default=9091)
    ap.add_argument("--hybrid", action="store_true", help="record the hybrid expert (on top)")
    ap.add_argument("--only", default=None, help="comma list of experts")
    ap.add_argument("--kinds", default="clean,noise,edge,start,fast")
    ap.add_argument("--scale", type=float, default=1.0, help="x the per-kind quota (tests: 0.05)")
    ap.add_argument("--topup", action="store_true", help="fast top-up: only fast, quotas + recordings_v6/topup.json")
    ap.add_argument("--extra", type=float, default=0.0,
                    help="extra data (the operator 2026-12-03, +70 GB): F x each expert's GOOD pictures of each kind in "
                         "recordings_v6 + new noise for its excluded sessions; set V6_REC_ROOT to another folder")
    ap.add_argument("--validation", action="store_true",
                    help="a VALIDATION road (2026-12-04, the 12 held-out roads): no noise kind (retired); 1 saved clean "
                         "lap per expert (VAL_CLEAN_LAPS) and the events at VAL_SCALE of the main split: ~0.25 x a "
                         "training road (clean 60 / edge 15 / start 10 / fast 15 %), to fit a teammate's Kaggle quota")
    args = ap.parse_args()
    if args.validation:
        if args.extra or args.topup or args.only:
            raise SystemExit("--validation is a whole road on its own")
        global CLEAN_LAPS
        CLEAN_LAPS = VAL_CLEAN_LAPS
        args.kinds, args.scale = "clean,edge,start,fast", VAL_SCALE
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
        sys.path.insert(0, os.path.join(V.HERE, "..", "expert"))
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
        r = fam.get("safe") or {}                                         # the safe expert (v6, the operator 2026-11-29:
        if r.get("ok"):                                                   # every expert drives every road): ~10 %
            q = F.FamilySeq(args.scene, os.path.join(S.DATA, f"family_{args.scene}_safe.npz"), "safe", r["gap_pct"])
            experts.append(("safe", q))                                   # slower, pulled to the middle; kept by the
                                                                          # same live rule (its plan + LIVE_SLACK)
    if args.only:
        experts = [e for e in experts if e[0] in args.only.split(",")]
    # NEVER drive an expert whose plain laps go 3+ wheels over the line in the car model (v6/research/
    # expert_laps_audit.py -> roads/unsafe_experts.json, 2026-12-01; the never-out rule). No file = refuse to run.
    unsafe_p = os.path.join(V.HERE, "v6", "roads", "unsafe_experts.json")
    if not os.path.exists(unsafe_p):
        raise SystemExit(f"missing {unsafe_p}: run v6/research/expert_laps_audit.py first (never guess)")
    unsafe = json.load(open(unsafe_p))["roads"].get(args.scene, {})
    best_unsafe = "best" in unsafe
    experts = [e for e in experts if e[0] not in unsafe]
    Car.configure(**S.SIM_CAR)
    lap_frames = best.lap_time * 20
    status_p = os.path.join(base, "experts.json")
    status = json.load(open(status_p)) if os.path.exists(status_p) else {}
    main_base = os.path.join(V.HERE, "recordings_v6", args.scene)
    if args.extra:                                                        # the experts were checked live in the main
        if os.path.abspath(ROOT) == os.path.abspath(os.path.join(V.HERE, "recordings_v6")):   # recording: same kept set
            raise SystemExit("--extra needs V6_REC_ROOT set to another folder (never mix with the uploaded set)")
        status = json.load(open(os.path.join(main_base, "experts.json")))
        excl = {}
        for x in json.load(open(os.path.join(V.HERE, "recordings_v6", "excluded_sessions.json")))["sessions"]:
            if x["road"] == args.scene:
                kd = x["session"].rsplit("_", 1)[0]
                excl[(x["expert"], kd)] = excl.get((x["expert"], kd), 0) + int(x["frames"])

        def main_frames(name, kind):                                      # complete sessions in the uploaded set
            d, n = os.path.join(main_base, name), 0
            for e in (os.listdir(d) if os.path.isdir(d) else []):
                p = os.path.join(d, e, "session.json")
                if e.startswith(kind + "_") and os.path.exists(p):
                    j = json.load(open(p))
                    n += int(j.get("frames", 0)) if j.get("complete") else 0
            return n
    log(f"{args.scene}: candidates {[n for n, _ in experts]}; refused (unsafe plain laps) {sorted(unsafe)}; "
        f"best plan {best.lap_time:.2f} s; free {free_gb():.0f} GB")
    S.high_priority()
    link = R.Link("127.0.0.1", port=args.port, keep_images=False)
    import loops
    loops.load_road(link, args.scene)                                    # the v6 road (points + look) -> generated_road,
                                                                         # under the road-files lock (several simulators)
    link.send(MC.CAMERA)
    time.sleep(0.5)
    rec = Rec(link, best, best, show=False)
    rec.best_unsafe = best_unsafe                                        # then no fast hand-over from best (method C)
    seed = zlib.crc32(args.scene.encode())                              # (2026-12-02: the old sum of letters gave mix12 = mix21)
    kinds = args.kinds.split(",")
    topup = {}
    if args.extra:                                                       # (the operator 2026-12-04: no noise kind)
        kinds = [k for k in kinds if k in EXTRA_SHARE]
    if "noise" in kinds and not args.topup:
        raise SystemExit("the noise kind is retired (2026-12-04, see Noise): use --kinds without noise or --extra")
    if args.topup:                                                       # the operator 2026-11-30 (option C): missing fast
        kinds = ["fast"]                                                 # pictures recorded on roads that can make them
        topup = json.load(open(os.path.join(ROOT, "topup.json"))).get(args.scene, {})
    try:
        # ---- phase 1: clean laps of every candidate = its live check (kept only if live gap <= planned gap + 1.1 points)
        for name, q in experts:
            MC.RECORDINGS = os.path.join(base, name)
            if status.get(name, {}).get("state") == "dropped":
                continue
            if "clean" in kinds and not args.extra:                       # clean_000 = the live check: 3 laps, laps 2-3
                for k in range(1):                                        # saved = this expert's clean pictures
                    if done(name, "clean", k):
                        continue
                    for attempt in range(MAX_TRIES):
                        if not DRY and free_gb() < MIN_FREE_GB:          # (a dry run writes no picture)
                            raise SystemExit(f"disk: only {free_gb():.1f} GB free")
                        rng = np.random.default_rng([seed, zlib.crc32(name.encode()), k, attempt, 1])
                        complete = lap_session(rec, link, q, "clean", k, rng, 1 + CLEAN_LAPS, 0.0, save_from_lap=1)
                        ok, why = accept(session_dir(name, "clean", k), strict=True) if complete else (False, "incomplete")
                        laps = rec.info.get("laps", [])
                        log(f"{name} clean_{k:03d} (live check): try {attempt + 1} {'OK' if ok else 'REJECTED ' + why} laps {laps}")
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
                            gap_max = float(q.settings.get("gap_pct", 0.0)) + LIVE_SLACK   # its own plan + slack
                            keep = gap <= gap_max
                            status[name] = dict(state="kept" if keep else "dropped", live_lap=live, gap_pct=round(gap, 2),
                                                planned_gap_pct=q.settings.get("gap_pct"))
                            log(f"{name}: live gap {gap:+.2f}% (plan {q.settings.get('gap_pct')}%) -> {'KEPT' if keep else f'DROPPED (> {gap_max - 0.05:.1f}%)'}")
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
        clean_road = 0                                                    # the road's clean pictures = laps 2-3 of the
        for name0, q0 in kept:                                            # kept experts' live checks (CLEAN_LAPS)
            MC.RECORDINGS = os.path.join(main_base if args.extra else base, name0)
            clean_road += frames_of(name0, "clean") or CLEAN_LAPS * q0.lap_time * 20   # (or the plan: tests w/o clean)
        road_total = clean_road / SHARE["clean"]                          # the other kinds follow the SHARE split
        per_expert = road_total / n_kept                                  # frames per expert (shares.json's plan)
        log(f"kept {[n for n, _ in kept]} -> {per_expert:.0f} frames per expert")
        if args.extra:                                                    # F x this road's GOOD pictures (all kinds,
            good = sum(main_frames(n0, k0) for n0, _ in kept for k0 in SHARE) - sum(excl.values())   # excluded off)
            road_extra = args.extra * good
            log(f"extra: {args.extra} x {good} good pictures = {road_extra:.0f}, split {EXTRA_SHARE}")
        # ---- phase 2: the other kinds, expert by expert
        def can(name, kind):                                              # the same tests event_session makes first
            if kind == "fast":
                if SAFETY * limit(MC.SCENE, name, "fast") < 0.15:
                    return False
                if name == "best" or not FAST_REACHABLE:                 # (best: method B only)
                    return True
                q0 = dict(kept)[name]                                     # usable hand-over points known offline
                q0._fast_spots = fast_spots(rec.seq, q0, lambda j, f=name: SAFETY * limit(MC.SCENE, f, "fast", None, j))
                return int(q0._fast_spots[0].sum()) >= FAST_MIN_SPOTS
            if kind == "edge":
                return any(SAFETY * limit(MC.SCENE, name, "edge", a) >= 0.1 for a in (0, 4, 8))
            return True

        def earlier(names, kind):                                         # pictures of `kind` already recorded by them
            n = 0
            for name0 in names:
                MC.RECORDINGS = os.path.join(base, name0)
                n += frames_of(name0, kind)
            return n

        # the ROAD's share of each kind is aimed at (2026-12-02), split over the experts that CAN make it: a recovery
        # window is ~60 frames (more than one expert's 30-45 edge/start part) and on some roads most experts have no
        # safe fast setup; what one expert over- or under-shoots, the next ones even out
        able = {kind: [n for n, _ in kept if can(n, kind)] for kind in ("clean", "noise", "edge", "start", "fast")}
        log("experts per kind: " + ", ".join(f"{k} {len(v)}" for k, v in able.items()))
        for name, q in kept:
            for kind in [k for k in (("clean",) if args.extra else ()) + ("noise", "edge", "start", "fast") if k in kinds   # (clean: phase 1 only; extra: here)
                         and not (k == "fast" and args.scene in NO_FAST) and name in able[k]]:
                ja = able[kind].index(name)
                road_plan = SHARE[kind] * road_total * args.scale
                before = earlier(able[kind][:ja], kind)
                if kind == "fast":                                        # the earlier experts' top-ups are theirs,
                    before -= sum(topup.get(n0, 0) for n0 in able[kind][:ja])   # not part of the road's base share
                quota = max(0.0, road_plan * (ja + 1) / len(able[kind]) - before)
                MC.RECORDINGS = os.path.join(base, name)
                if kind == "fast":                                        # + its top-up (v6_shares.py --plan-topup)
                    quota += topup.get(name, 0)
                if args.topup:                                            # top-up run: exactly its top-up on top of what
                    quota = frames_of(name, kind) + topup.get(name, 0)    # it has (2026-12-03: roads over their fast
                                                                         # plan absorbed the top-up in the line above)
                if args.extra:                                            # the road's extra x this kind's share,
                    quota = max(0.0, EXTRA_SHARE[kind] * road_extra * (ja + 1) / len(able[kind]) - before)   # split
                                                                          # over the experts that can make it
                k, fails = (500 if args.extra else 0), 0                  # (extra: names never clash with the main set)
                max_fails = 3 if kind == "fast" else 5
                t_kind = time.time()
                while frames_of(name, kind) < quota and fails < max_fails:
                    if kind == "fast" and time.time() - t_kind > FAST_MINUTES * 60:
                        log(f"{name} fast: TIME LIMIT {FAST_MINUTES} min reached")
                        break
                    if not DRY and free_gb() < MIN_FREE_GB:          # (a dry run writes no picture)
                        raise SystemExit(f"disk: only {free_gb():.1f} GB free")
                    while done(name, kind, k):
                        k += 1
                    rng = np.random.default_rng([seed, zlib.crc32(name.encode()), k, 2, ord(kind[0])])   # (was len(name): smooth1-8 drew the same)
                    chunk = int(np.ceil(min(quota - frames_of(name, kind), CHUNK_LAPS * lap_frames)))   # what is missing,
                    if kind == "clean":                                   # from a random place on the road
                        complete = lap_session(rec, link, q, "clean", k, rng, 1, 0.0, quota=chunk)
                        ok, why = accept(session_dir(name, kind, k), strict=True) if complete else (False, "incomplete")
                    elif kind == "noise":
                        complete = lap_session(rec, link, q, "noise", k, rng, 1, DUTY["noise"], quota=chunk)
                        ok, why = accept(session_dir(name, kind, k), strict=True) if complete else (False, "incomplete")
                    else:
                        complete = event_session(rec, link, q, kind, k, rng, min(quota - frames_of(name, kind), 900), log)
                        ok, why = accept(session_dir(name, kind, k), strict=True) if complete else (False, "nothing kept")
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
            if not args.extra:
                write_shares(base, kept, per_expert * args.scale, [k for k in SHARE if k in kinds], args.scene, log,
                             topup, able)                                 # every kind recorded (noise retired 12-04)
        if args.extra:
            json.dump(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), extra=args.extra, kept=[n for n, _ in kept]),
                      open(os.path.join(base, "complete.json"), "w"))
        elif args.validation or (not args.topup and not args.only and args.scale == 1.0
                                 and args.kinds in ("clean,noise,edge,start,fast", "clean,edge,start,fast")):
            # (2026-12-06: the track-look roads record every kind but the retired noise: that is a whole road too)
            json.dump(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), kept=[n for n, _ in kept],
                           **(dict(validation=True, clean_laps=CLEAN_LAPS, scale=VAL_SCALE) if args.validation else {})),
                      open(os.path.join(base, "complete.json"), "w"))     # the ROAD is finished (every expert, every
                                                                          # kind): night_v6 / record_all_v6 check this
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
