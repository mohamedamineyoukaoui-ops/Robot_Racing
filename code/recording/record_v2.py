"""v2 data recording (see v2_discussion.md, Part 1): multi-lap sessions and the "too fast" driver.
Reuses the v1 recorder (model/record.py): live window, watchdog, everything recorded per frame, labels ALWAYS
from the real expert. New sessions go to recordings_v2/ (v1 data untouched).

    py -3.13 recording/record_v2.py --test        # 2 "too fast" sessions into recordings_v2/_test_*
    py -3.13 recording/record_v2.py               # the v2 data set
    py -3.13 recording/record_v2.py --only fast   # one kind only (clean | fast)

Kinds:
  v2clean_NNN  the real expert drives 3 laps (flying laps: the first hairpin at full speed)
  v2fast_NNN   3 laps; the safer expert drives, but in random windows it makes the model's mistake: it keeps
               steering but holds full throttle and never brakes, until the car is 0.3-1.4 m/s over the plan
               (or the guard fires near the edge). Then the safer expert brakes back down: exactly the
               "too fast -> brake" situations v1 never saw. Labels: always the real expert.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (scripts in recording/)
ROOT = HERE                                                              # repo root
sys.path.insert(0, os.path.join(ROOT, "recorder"))
import record as R                                          # noqa: E402  (v1 recorder, model/record.py)
import settings as MC                                       # noqa: E402  (model/settings.py)
from drive_sequence import Sequence                         # noqa: E402
from driver import Car, wrap                                # noqa: E402
import sim_drive as S                                       # noqa: E402

MC.RECORDINGS = os.path.join(HERE, "recordings_v2")
PLAN = [("v2clean", 6), ("v2fast", 10), ("v2focus", 12)]
# where the model fails to copy the expert (imitation_map.py + where its failures start), in metres along the lap
FOCUS = [(0.5, 6.5), (15.0, 21.0), (24.0, 30.5), (41.0, 43.0), (45.0, 47.5)]
LAPS = 3
MAX_SESSION = 75.0


class FastDriver:
    """Drives with the safer expert, except in 'too fast' windows (real line, speeds x factor). Both experts
    localise the car every frame, so switching between them never confuses their track position."""

    def __init__(self, safe_seq, fast_seq, rng, plan_seq):
        self.safe, self.fast, self.rng, self.plan = safe_seq, fast_seq, rng, plan_seq   # plan: the real expert
        self.focus = False                                               # True: only in FOCUS zones, 2 mistakes
        self.v0, self.a0 = fast_seq.L.v.copy(), fast_seq.L.a.copy()
        self.lap_time = safe_seq.lap_time
        self.settings = {"safe": getattr(safe_seq, "settings", None),
                         "too_fast": "full throttle, safer expert's steering, until 0.3-1.4 m/s over the plan "
                                     "(or 1.5-3.5 s, or the guard), then the safer expert brakes"}
        self.reset_state()

    def reset_state(self):
        self.t, self.on, self.end, self.next = 0.0, False, 0.0, self.rng.uniform(2.0, 4.0)
        self.cool, self.factor, self.windows, self.target = False, 1.0, 0, 1.0
        self.reasons, self.overs = {}, []
        self.kind, self.k_steer = "late_brake", 1.0

    @property
    def i_last(self):
        return self.safe.i_last

    @i_last.setter
    def i_last(self, v):
        self.safe.i_last = self.fast.i_last = v

    def set_factor(self, f):
        self.factor = f
        self.fast.L.v[:] = self.v0 * f
        self.fast.L.a[:] = self.a0 * f * f                               # a = v dv/ds scales with v^2

    def command(self, x, dt):
        self.t += dt
        c_safe, s, n = self.safe.command(x, dt)
        c_fast, _, _ = self.fast.command(x, dt)
        L, tr = self.safe.L, self.safe.tr
        v = max(x[3], 0.0)
        xi = float(wrap(x[2] - self.safe.at(tr.th, s, angle=True)))
        head_err = abs(float(wrap(xi - self.safe.at(L.xi, s, angle=True))))
        n_pred = n + v * np.sin(xi) * R.GUARD_T                          # offset 0.3 s ahead
        off_line = abs(n_pred - self.safe.at(L.n_off, s + v * R.GUARD_T))     # vs the line 0.3 s ahead
        # the expert's own line reaches 0.52 m at corner entries, so guard on real danger: near the 3rd-wheel
        # limit (0.59 m), drifting off the line, or pointing away from it
        danger = abs(n_pred) > 0.55 or off_line > 0.3 or head_err > 0.35
        over = v - self.plan.at(self.plan.L.v, s)                        # too fast vs the REAL expert's plan
        if self.on and (danger or self.t > self.end or over >= self.target):   # hand back to the safer expert
            why = "target" if over >= self.target else ("offset" if abs(n_pred) > 0.55 else (
                "off line" if off_line > 0.3 else ("heading" if danger else "time")))
            self.reasons[why] = self.reasons.get(why, 0) + 1
            self.overs.append(round(float(over), 2))
            self.on, self.cool = False, True
            self.next = self.t + self.rng.uniform(1.0, 2.5)
        if self.cool and abs(n - self.safe.at(L.n_off, s)) < 0.1 and v <= self.safe.at(L.v, s) + 0.1:
            self.cool = False                                            # recovered: back on line and speed

        brake_ahead = any(self.safe.at(L.a, s + d) < -0.5 for d in np.linspace(v * 0.3, v * 1.2, 6))
        brake_now = self.safe.at(L.a, s) < -0.5
        if self.focus:                                                   # inside (or entering) a focus zone
            sl = s % self.safe.tr.length
            where = any(a - v * 0.5 <= sl <= b for a, b in FOCUS)
            start_ok = where and self.rng.random() < 0.3
        else:
            start_ok = brake_ahead and not brake_now and self.rng.random() < 0.15   # just before a braking zone
        if not self.on and not self.cool and self.t >= self.next and v > 1.5 and not danger and start_ok:
            self.on, self.end = True, self.t + self.rng.uniform(1.5, 3.5)
            self.target = self.rng.uniform(0.3, 1.4)                     # excess speed to reach
            self.kind = "late_brake" if (not self.focus or self.rng.random() < 0.6) else "steer"
            self.k_steer = self.rng.choice([self.rng.uniform(0.6, 0.85), self.rng.uniform(1.15, 1.4)])
            if self.kind == "steer":
                self.end = self.t + self.rng.uniform(0.5, 1.5)
            self.windows += 1
        if self.on and self.kind == "late_brake":                       # the model's mistake 1: steer, but
            return (c_safe[0], 1.0, 0.0), s, n                           # keep full throttle, never brake
        if self.on:                                                      # mistake 2: under- or over-steer
            return (float(np.clip(c_safe[0] * self.k_steer, -1, 1)), c_safe[1], c_safe[2]), s, n
        return c_safe, s, n


def session(rec, link, kind, idx, rng, fast_driver, name=None):
    fast = kind.endswith("v2fast") or kind.endswith("v2focus")
    if fast:
        fast_driver.reset_state()
        fast_driver.focus = kind.endswith("v2focus")
        rec.drive_seq, rec.safe = fast_driver, True
    else:
        rec.drive_seq, rec.safe = rec.seq, False
    rec.open(name or kind, idx, dict(laps_target=LAPS, seed=int(rng.integers(1 << 31))))
    R.start_line(rec, link)
    complete = False
    try:
        t0 = time.time()
        while time.time() - t0 < MAX_SESSION:
            r = rec.step()
            if r is not None and len(rec.timer.laps) >= LAPS:
                complete = True
                break
    finally:
        rec.last_send = None
        if fast:
            rec.info["fast_windows"] = fast_driver.windows
            rec.info["window_end_reasons"] = fast_driver.reasons
            rec.info["excess_at_handover"] = fast_driver.overs
        rec.close(complete)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--only", choices=["clean", "fast", "focus"])
    ap.add_argument("--test-kind", default="_test_v2fast")
    ap.add_argument("--seed", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(MC.RECORDINGS, exist_ok=True)
    real = Sequence(MC.SCENE)                                            # label expert (and clean driver)
    keep = dict(S.SIM_CAR)
    S.SIM_CAR.update(R.SAFE)
    safe = Sequence(MC.SCENE)
    safe.settings = dict(R.SAFE)
    S.SIM_CAR.clear(); S.SIM_CAR.update(keep)
    fast = Sequence(MC.SCENE)                                            # real line, speeds scaled per window
    Car.configure(**S.SIM_CAR)
    S.high_priority()
    link = R.Link("127.0.0.1", keep_images=False)
    link.load_scene(MC.SCENE)
    link.send(MC.CAMERA)
    time.sleep(0.5)
    rec = R.Recorder(link, real, safe, show=True)
    fd = FastDriver(safe, fast, np.random.default_rng(args.seed), real)
    try:
        if args.test:
            for k in range(2):
                session(rec, link, args.test_kind, k, np.random.default_rng([args.seed, k]), fd)
        else:
            for kind, count in PLAN:
                if args.only and kind != "v2" + args.only:
                    continue
                for k in range(count):
                    p = os.path.join(MC.RECORDINGS, f"{kind}_{k:03d}", "session.json")
                    if os.path.exists(p) and json.load(open(p)).get("complete"):
                        continue
                    print(f"{kind} {k + 1}/{count}", flush=True)
                    session(rec, link, kind, k, np.random.default_rng([args.seed, len(kind), k]), fd)
    except (KeyboardInterrupt, ConnectionError, TimeoutError) as e:
        print("stopped:", e or "by user")
    finally:
        link.close()
        if rec.window:
            rec.window.close()
    print(f"frames recorded this run: {rec.total}")


if __name__ == "__main__":
    main()
