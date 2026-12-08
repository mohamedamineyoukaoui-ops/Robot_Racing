"""Record the training data: the expert drives in the simulator, every frame is saved.

    py -3.13 model/record.py --test          # 3 noisy laps first: checks the noise never takes 3 wheels out
    py -3.13 model/record.py                 # the first dataset (~16k frames)
    py -3.13 model/record.py --only noise    # one kind only (clean | noise | bad_start)

Run from the driver folder, with the simulator open. Watch it live: the simulator window shows the car,
the "recording" window shows the camera image, the expert's command vs the one sent, noise and guard.
Press Esc in the recording window (or Ctrl+C) to stop; finished sessions are kept and skipped next time.

Output, one folder per session:  model/recordings/<kind>_<nnn>/
    images/000123.png    the image exactly as the simulator sent it
    frames.csv           one row per frame: telemetry, label (clean command), sent command, noise, targets, flags
    session.json         settings of the session
"""
import argparse
import base64
import queue
import threading
import collections
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "expert"))
import sim_drive as S
from drive_sequence import Sequence
from driver import Car, wrap
from fetch_nodes import POS_SCALE
from simlink import SimLink

import settings as C

# what to record: (kind, sessions, ...)  -- ~16k frames in total
PLAN = [("clean", 13), ("noise", 27), ("bad_start", 5)]
TELEPORTS = 13                    # per bad_start session (65 in total)
TELEPORT_DRIVE = 3.0              # s recorded after each teleport
MAX_SESSION = 45.0                # s, safety stop
PAINT = None                      # painted half-width when the planning width is cut (None = tr.hw)
WHEEL_LINE = 0.49                 # a wheel centre this far from the centreline is out (3rd wheel at ~0.59)
GUARD_N, GUARD_T = 0.45, 0.3      # noise is cut if the car is predicted past 0.45 m within 0.3 s
SAFE = dict(mu_g=6.3, brake_lat=1.1)   # safer driving expert for disturbed sessions (chosen by test)
HEAD_MAX = 0.3                    # ... or if it points more than 0.3 rad away from the line's direction
HORIZONS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)   # expert's plan sampled this far ahead (s)


def pedal_of(thr, brake):
    return -brake if brake > 0 else thr


def controls_of(pedal):
    """One pedal -> simulator throttle and brake (negative = brake + reverse throttle together)."""
    return (pedal, 0.0) if pedal >= 0 else (pedal, -pedal)


def wheels_out(n, xi):
    """Number of wheels whose centre is past the line (car 0.18 m wheelbase, 0.22 m wide)."""
    c, s = np.cos(xi), np.sin(xi)
    return sum(abs(n + dx * s + dy * c) > WHEEL_LINE for dx in (-0.09, 0.09) for dy in (-0.11, 0.11))


class Link(SimLink):
    """SimLink that keeps each image inside its own telemetry message (no image/telemetry mix-up), and keeps EVERY
    such message in order (self.buf), so a late recorder step catches up instead of losing frames."""

    def _on(self, j):
        if j.get("msg_type") == "telemetry" and "image" in j:
            j["_png"] = j.pop("image")
        super()._on(j)
        if j.get("msg_type") == "telemetry" and "_png" in j:
            with self.new_tel:
                if not hasattr(self, "buf"):
                    self.buf = collections.deque(maxlen=200)
                self.buf.append((self.n_tel, j))

    def pending(self, after):
        """All buffered messages with index > after, oldest first."""
        with self.new_tel:
            return [(n, j) for n, j in getattr(self, "buf", ()) if n > after]


class Noise:
    """Disturbances added to the expert's command while driving. The label stays the clean command.
    Triangular pushes (0.5-2 s) on steering or pedal + slow drifts, with the safety rules:
    guard (cut when predicted past 0.45 m or pointing > 0.3 rad off the line), pushes only inwards near
    the edges, and no noise at all from 0.8 s before a braking zone to its end: braking into a corner is
    where the car is at the grip limit, and a disturbed car slides there (found in the first recording)."""

    def __init__(self, seq, rng):
        self.seq, self.L, self.rng = seq, seq.L, rng
        self.ev, self.next_t, self.cool = None, 2.0, False
        self.drift = np.zeros(2)

    def inward(self, s):
        """Steering sign that moves the car towards the centre, if the line is near an edge (else 0)."""
        n_line = self.seq.at(self.L.n_off, s)
        return float(np.sign(n_line)) if abs(n_line) > 0.25 else 0.0   # + steering turns right (n down)

    def speed_ok(self, s):
        return self.seq.at(self.L.a, s) > 0 and self.seq.at(self.L.v, s + 1.5) >= self.seq.at(self.L.v, s) - 0.05

    def braking_soon(self, s, v):
        """In a braking zone, or reaching one within 0.8 s: the car must arrive there on its line."""
        return any(self.seq.at(self.L.a, s + d) < -0.5 for d in np.linspace(0, max(v, 1.0) * 0.8, 8))

    def __call__(self, t, s, n, xi, v, dt):
        """-> (steering noise, pedal noise, guard active)"""
        head_err = abs(float(wrap(xi - self.seq.at(self.L.xi, s, angle=True))))
        if abs(n + v * np.sin(xi) * GUARD_T) > GUARD_N or abs(n) > GUARD_N - 0.03 or head_err > HEAD_MAX:
            self.ev, self.cool, self.drift[:] = None, True, 0.0
            return 0.0, 0.0, True
        if self.cool:                                                    # back near the line first
            if abs(n - self.seq.at(self.L.n_off, s)) > 0.1:
                return 0.0, 0.0, True
            self.cool, self.next_t = False, t + self.rng.uniform(0.5, 1.5)
        if v < 1.5:
            return 0.0, 0.0, False
        if self.braking_soon(s, v):                                      # quiet before and while braking
            self.ev, self.drift[:] = None, 0.0
            self.next_t = max(self.next_t, t + 0.3)
            return 0.0, 0.0, False
        r = self.rng
        if self.ev is None and t >= self.next_t:
            kind = r.choice(["steer", "steer", "pedal"])
            if kind == "steer":
                sign = self.inward(s) or r.choice([-1.0, 1.0])
                amp = r.uniform(0.15, 0.35)
            else:
                sign = r.choice([-1.0, 1.0]) if self.speed_ok(s) else -1.0
                amp = r.uniform(0.3, 0.7)
            self.ev = dict(kind=kind, t0=t, dur=r.uniform(0.5, 2.0), amp=amp * sign)
        push = np.zeros(2)
        if self.ev is not None:
            ph = (t - self.ev["t0"]) / self.ev["dur"]
            if ph >= 1:
                self.ev, self.next_t = None, t + r.uniform(0.5, 2.0)
            else:
                push[0 if self.ev["kind"] == "steer" else 1] = self.ev["amp"] * (1 - abs(2 * ph - 1))
        # slow drifts (random walk pulled back to zero, ~1 s memory)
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


class Recorder:
    def __init__(self, link, seq, drive_seq=None, show=True):
        """seq: the real expert, it always gives the LABEL. drive_seq: a safer expert that drives the car
        in noise / bad-start sessions (so a disturbed car never spins out); its command is only executed."""
        self.link, self.seq, self.tr, self.L, self.show = link, seq, seq.tr, seq.L, show
        self.drive_seq, self.safe = drive_seq or seq, False
        tr, L = self.tr, self.L
        # expert plan lookup: time along the optimal lap <-> position
        T = np.array([r["t"] for r in seq.rows])
        self.T2 = np.r_[T, T + seq.lap_time, 2 * seq.lap_time]
        self.S2 = np.r_[tr.s, tr.s + tr.length, 2 * tr.length]
        self.plan_steer = np.array([r["steer"] for r in seq.rows])
        self.plan_pedal = np.array([pedal_of(r["throttle"], r["brake"]) for r in seq.rows])
        # distance to the next braking point
        brk = L.a < -0.5
        d = np.full(tr.n, tr.length)
        nxt = None
        for k in range(2 * tr.n - 1, -1, -1):
            i = k % tr.n
            if brk[i]:
                nxt = k
            if nxt is not None and k < tr.n:
                d[i] = (nxt - k) * tr.ds
        self.dist_brake = d
        self.total, self.last_n = 0, 0
        self.window = Window() if show else None
        self.last_send = None
        import threading
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _watchdog(self):
        """If the driving loop stalls (> 0.25 s without a command), brake instead of driving blind."""
        while self.link.alive:
            time.sleep(0.05)
            if self.last_send is not None and time.perf_counter() - self.last_send > 0.25:
                try:
                    self.link.control(0.0, -1.0, 1.0)
                except OSError:
                    return

    # ------------------------------------------------------------------ session
    def open(self, kind, idx, extra):
        self.kind = kind
        self.dir = os.path.join(C.RECORDINGS, f"{kind}_{idx:03d}")
        os.makedirs(os.path.join(self.dir, "images"), exist_ok=True)
        self.rows, self.frame, self.segment, self.t_seg, self.t_prev = [], 0, 0, None, None
        self.timer = S.LapTimer(self.tr)
        self.unstick = S.StuckRecovery()
        self.seq.i_last = self.drive_seq.i_last = None
        self.info = dict(kind=kind, session=os.path.basename(self.dir), scene=C.SCENE, camera=C.CAMERA,
                         crop_top=C.CROP_TOP, label_expert="drive_sequence (optimal lap + correction)",
                         optimal_lap=round(self.seq.lap_time, 3),
                         driving_expert="safer variant" if self.safe else "same as label",
                         driving_lap=round(self.drive_seq.lap_time if self.safe else self.seq.lap_time, 3),
                         safe_settings=getattr(self.drive_seq, "settings", None) if self.safe else None,
                         started=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)

    def _writer(self):
        while True:
            path, png = self.wq.get()
            with open(path, "wb") as f:
                f.write(png)
            self.wq.task_done()

    def write_image(self, path, png):
        """Images are written by a background thread: the 50 ms loop never waits on the disk."""
        if not hasattr(self, "wq"):
            self.wq = queue.Queue()
            threading.Thread(target=self._writer, daemon=True).start()
        self.wq.put((path, png))

    def close(self, complete):
        if hasattr(self, "wq"):
            self.wq.join()                                               # every image on disk before the CSV
        if not self.rows:
            return
        keys = list(dict.fromkeys(k for r in self.rows for k in r))
        with open(os.path.join(self.dir, "frames.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
        self.info.update(frames=len(self.rows), complete=complete, laps=[round(l, 3) for l in self.timer.laps],
                         max_wheels_out=int(max(r["wheels_out"] for r in self.rows)))
        with open(os.path.join(self.dir, "session.json"), "w") as f:
            json.dump(self.info, f, indent=2)
        print(f"  saved {self.info['session']}: {len(self.rows)} frames, laps {self.info['laps']}, "
              f"max wheels out {self.info['max_wheels_out']}", flush=True)

    def new_segment(self):
        self.segment += 1
        self.t_seg = None
        self.seq.i_last = self.drive_seq.i_last = None
        self.last_n = self.link.n_tel                                    # pre-teleport messages never enter it

    # ------------------------------------------------------------------ one frame
    def step(self, noise=None, hold=False):
        """Record every frame received since the last step, in order (lossless). Only the newest one acts: it sends
        the command. Older ones (the loop was late) record the command the car was really still running."""
        lk = self.link
        with lk.new_tel:
            lk.new_tel.wait_for(lambda: lk.n_tel > self.last_n, 1.0)
        if not lk.alive:
            raise ConnectionError("simulator connection lost")
        if os.environ.get("RECORD_STALL_TEST") and self.frame % 100 == 50:  # test only: freeze the loop 150 ms
            time.sleep(0.15)
        msgs = lk.pending(self.last_n)
        if not msgs:                                                     # no new frame: never save twice
            return None
        lost = msgs[0][0] - self.last_n - 1 if self.last_n else 0       # fell out of the buffer (never expected)
        row = None
        for k, (n_tel, tel) in enumerate(msgs):
            self.last_n = n_tel
            row = self._frame(tel, noise, hold, act=k == len(msgs) - 1, late=len(msgs) - 1 - k,
                              lost=lost if k == 0 else 0)
        return row

    def _frame(self, tel, noise, hold, act, late, lost):
        skipped = lost
        seq, L, tr = self.seq, self.L, self.tr
        t = float(tel["time"])
        dt = 0.05 if self.t_prev is None else max(t - self.t_prev, 1e-3)
        if self.t_seg is None:
            self.t_seg = t
        x = Link.state(tel)
        t0 = time.perf_counter()
        (steer, thr, brk), s, n = seq.command(x, dt)                    # LABEL: the real expert
        ms = (time.perf_counter() - t0) * 1e3
        pedal = pedal_of(thr, brk)
        if self.safe:                                                    # who drives: the safer expert
            if act or not getattr(self.drive_seq, "stateful", False):
                (d_steer, d_thr, d_brk), _, _ = self.drive_seq.command(x, dt)
                self._d_last = (d_steer, d_thr, d_brk)
            else:                                                        # a planner with memory (v5 hybrid) only
                d_steer, d_thr, d_brk = getattr(self, "_d_last", (steer, thr, brk))   # plans for the frame it acts on
            d_pedal = pedal_of(d_thr, d_brk)
        else:
            d_steer, d_pedal = steer, pedal
        xi = float(wrap(x[2] - seq.at(tr.th, s, angle=True)))
        ns, npd, guard = noise(t - self.t_seg, s, n, xi, x[3], dt) if noise else (0.0, 0.0, False)
        sent_steer = float(np.clip(d_steer + ns, -1, 1))
        sent_pedal = float(np.clip(d_pedal + npd, -1, 1))
        if hold:                                                         # waiting: hold the car still
            sent_steer, sent_pedal = 0.0, -1.0
        sent = (sent_steer, *controls_of(sent_pedal))
        if act:
            sent, recovered = self.unstick(x[3], sent)
            stuck = sent[1] == -0.6 and sent[2] == 0.0
            if recovered:
                seq.i_last = self.drive_seq.i_last = None
            self.link.control(*sent)
            self.last_send = time.perf_counter()
            self.sent_now, self.stuck_now = sent, stuck
        else:                                                            # late frame: the car was still running
            sent = getattr(self, "sent_now", sent)                       # the last command actually sent
            stuck = getattr(self, "stuck_now", False)
        latency = (time.perf_counter() - tel["t_rx"]) * 1e3              # frame received -> handled
        lap = self.timer.update(s, t)

        # save the image exactly as received
        name = f"{self.frame:06d}.png"
        png = base64.b64decode(tel["_png"])
        self.write_image(os.path.join(self.dir, "images", name), png)

        e_line = n - seq.at(L.n_off, s)
        wo = wheels_out(n, xi)
        row = dict(frame=self.frame, image=name, t=round(t, 4), t_rx=round(tel["t_rx"], 4),
                   segment=self.segment, t_segment=round(t - self.t_seg, 4), kind=self.kind,
                   label_steer=round(steer, 4), label_pedal=round(pedal, 4),
                   label_throttle=round(thr, 4), label_brake=round(brk, 4),
                   drive_steer=round(d_steer, 4), drive_pedal=round(d_pedal, 4),
                   sent_steer=round(sent[0], 4), sent_pedal=round(pedal_of(sent[1], sent[2]), 4),
                   sent_throttle=round(sent[1], 4), sent_brake=round(sent[2], 4),
                   noise_steer=round(ns, 4), noise_pedal=round(npd, 4),
                   noise_on=int(bool(noise) and (abs(ns) + abs(npd) > 1e-6)), guard=int(guard),
                   expert_ms=round(ms, 2), latency_ms=round(latency, 2),
                   s=round(s, 4), n=round(n, 4), e_line=round(e_line, 4), xi=round(xi, 4),
                   xi_line=round(float(wrap(x[2] - seq.at(L.th, s, angle=True))), 4),
                   dist_left=round((PAINT or tr.hw) - n, 4), dist_right=round((PAINT or tr.hw) + n, 4), wheels_out=wo,
                   speed=round(x[3], 4), plan_speed=round(seq.at(L.v, s), 4),
                   dist_brake=round(seq.at(self.dist_brake, s), 3))
        for d in (0.5, 1.0, 2.0):
            row[f"kappa_line_{d}"] = round(seq.at(L.kappa, s + d), 4)
            row[f"kappa_track_{d}"] = round(seq.at(tr.kappa, s + d), 4)
        t_lap = np.interp(s, self.S2, self.T2)                           # expert's plan for the next 1.5 s
        for h in HORIZONS:
            sh = np.interp(t_lap + h, self.T2, self.S2)
            row[f"plan_{h}_x"] = round(seq.at(L.p[:, 0], sh), 4)
            row[f"plan_{h}_y"] = round(seq.at(L.p[:, 1], sh), 4)
            row[f"plan_{h}_v"] = round(seq.at(L.v, sh), 4)
            row[f"plan_{h}_steer"] = round(seq.at(self.plan_steer, sh), 4)
            row[f"plan_{h}_pedal"] = round(seq.at(self.plan_pedal, sh), 4)
        row.update(hit=tel.get("hit", "none"), stuck=int(stuck), hold=int(hold),
                   dropped=int(self.t_prev is not None and dt > 0.075), skipped=int(skipped),
                   late=int(late), acted=int(act), lap=len(self.timer.laps))
        for k, v in tel.items():                                         # full raw telemetry
            if k not in ("msg_type", "_png", "t_rx") and not isinstance(v, (dict, list)):
                row[f"tel_{k}"] = v
        self.rows.append(row)
        self.frame += 1
        self.total += 1
        self.t_prev = t
        if self.show and act:
            self.panel(png, row, lap)
        return row

    # ------------------------------------------------------------------ live view
    def panel(self, png, r, lap):
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[C.CROP_TOP:]
        img = cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        h = img.shape[0]
        side = np.full((h, 380, 3), 30, np.uint8)
        y = [28]

        def text(s, col=(230, 230, 230)):
            cv2.putText(side, s, (12, y[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
            y[0] += 26

        def bar(label, a, b):
            text(label)
            for k, (v, col) in enumerate(((a, (90, 200, 90)), (b, (230, 160, 60)))):
                yy = y[0] - 14 + k * 12
                cv2.rectangle(side, (12, yy), (352, yy + 8), (70, 70, 70), -1)
                mid = 182
                cv2.rectangle(side, (min(mid, mid + int(v * 170)), yy), (max(mid, mid + int(v * 170)), yy + 8), col, -1)
            y[0] += 18

        text(f"session {os.path.basename(self.dir)}   lap {r['lap']}", (255, 255, 255))
        text(f"frames: session {self.frame}   total {self.total}")
        text(f"speed {r['speed']:.2f} m/s  (plan {r['plan_speed']:.2f})")
        text(f"offset {r['n']:+.2f} m   from line {r['e_line']:+.2f}")
        wo = r["wheels_out"]
        text(f"wheels out: {wo}", (80, 80, 255) if wo >= 3 else (80, 200, 255) if wo else (120, 220, 120))
        text("NOISE ON" if r["noise_on"] else "noise off", (60, 170, 255) if r["noise_on"] else (150, 150, 150))
        text("GUARD: expert alone" if r["guard"] else "guard: off", (80, 80, 255) if r["guard"] else (150, 150, 150))
        if r["hold"]:
            text("holding (waiting)", (200, 200, 80))
        y[0] += 6
        bar("steering   green = expert (label)   orange = sent", r["label_steer"], r["sent_steer"])
        bar("pedal      green = expert (label)   orange = sent", r["label_pedal"], r["sent_pedal"])
        if lap is not None:
            text(f"lap time {lap:.2f} s", (255, 255, 120))
        self.window.show(cv2.cvtColor(np.hstack([img, side]), cv2.COLOR_BGR2RGB))


class Window:
    """Live panel window (Tkinter, comes with Python). It runs in its own thread, so moving or clicking
    the window can never pause the driving loop. Esc or closing it stops the recording."""

    def __init__(self):
        import threading
        self.frame, self.stop, self.closed = None, False, False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        import tkinter as tk
        from PIL import Image, ImageTk
        root = tk.Tk()
        root.title("recording - Esc to stop")
        label = tk.Label(root)
        label.pack()
        root.bind("<Escape>", lambda e: setattr(self, "stop", True))
        root.protocol("WM_DELETE_WINDOW", lambda: setattr(self, "stop", True))

        def tick():
            if self.closed:
                root.destroy()
                return
            if self.frame is not None:
                img, self.frame = self.frame, None
                label.photo = ImageTk.PhotoImage(Image.fromarray(img))
                label.configure(image=label.photo)
            root.after(20, tick)
        tick()
        root.mainloop()

    def show(self, rgb):
        self.frame = rgb                                                 # the window thread picks it up
        if self.stop:
            raise KeyboardInterrupt

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------- sessions
def start_line(rec, link):
    """Car back on the start line, still; the history of the expert is reset."""
    rec.last_send = None                                                 # no watchdog while holding
    link.reset_car()
    for _ in range(20):                                                  # ~1 s holding still
        link.wait_tel()
        link.control(0, -1.0, 1.0)
    rec.last_n = link.n_tel                                              # recording starts at "go"


def lap_session(rec, link, kind, idx, rng, noisy):
    rec.safe = noisy                                                     # disturbed car: the safer expert drives
    rec.open(kind, idx, dict(noise=noisy, seed=int(rng.integers(1 << 31))))
    noise = Noise(rec.drive_seq if noisy else rec.seq, rng) if noisy else None
    start_line(rec, link)
    rec.seq.i_last = None
    complete = False
    try:
        t0 = time.time()
        while time.time() - t0 < MAX_SESSION:
            r = rec.step(noise)
            if r is not None and len(rec.timer.laps) >= 1:               # run-up + one full lap
                complete = True
                break
    finally:
        rec.last_send = None
        rec.close(complete)


def bad_start_session(rec, link, idx, rng, name="bad_start"):
    rec.safe = True
    rec.open(name, idx, dict(teleports=TELEPORTS, seed=int(rng.integers(1 << 31))))
    tr = rec.tr
    start_line(rec, link)
    complete = False
    try:
        for _ in range(TELEPORTS):
            i = int(rng.integers(tr.n))
            n0 = rng.uniform(-0.3, 0.3)
            xi0 = np.radians(rng.uniform(-20, 20))
            if n0 * xi0 > 0:                                             # pointing further out: keep it small
                xi0 = np.clip(xi0, -np.radians(8), np.radians(8))
            p = tr.c[i] + n0 * tr.nrm[i]
            yaw = 90.0 - np.degrees(tr.th[i] + xi0)
            # the simulator keeps the car's velocity through a teleport: stop it first, then teleport,
            # then let it settle (none of this is recorded)
            hold_still(rec, link, until_stopped=True)
            link.set_position(p[0] * POS_SCALE, p[1] * POS_SCALE, yaw, y=0.07 * POS_SCALE)
            hold_still(rec, link, until_stopped=False)
            rec.new_segment()
            t1 = time.time()
            while time.time() - t1 < TELEPORT_DRIVE:
                rec.step()
        complete = True
    finally:
        rec.last_send = None
        rec.close(complete)


def hold_still(rec, link, until_stopped, settle=0.4, max_t=4.0):
    """Brake (not recorded): until the car stands still, or for `settle` s after a teleport."""
    rec.last_send = None                                                 # no watchdog meanwhile
    t0 = time.time()
    while time.time() - t0 < max_t:
        tel = link.wait_tel()
        link.control(0.0, -1.0, 1.0)
        waited = time.time() - t0
        if until_stopped and tel is not None and float(tel["speed"]) < 0.05 and waited > 0.3:
            break
        if not until_stopped and waited > settle:
            break
    rec.last_n = link.n_tel                                              # recording resumes on the next frame


def done(kind, idx):
    p = os.path.join(C.RECORDINGS, f"{kind}_{idx:03d}", "session.json")
    return os.path.exists(p) and json.load(open(p)).get("complete")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--test", action="store_true", help="3 noisy laps into recordings/_test_noise_*")
    ap.add_argument("--only", choices=["clean", "noise", "bad_start"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--test-laps", type=int, default=3)
    ap.add_argument("--safe-mu", type=float, default=SAFE["mu_g"])
    ap.add_argument("--safe-brake-lat", type=float, default=SAFE["brake_lat"])
    args = ap.parse_args()

    seq = Sequence(C.SCENE)                                              # slow part before connecting
    real = dict(S.SIM_CAR)
    SAFE.update(mu_g=args.safe_mu, brake_lat=args.safe_brake_lat)
    S.SIM_CAR.update(SAFE)                                               # the safer driving expert
    drive_seq = Sequence(C.SCENE)
    drive_seq.settings = dict(SAFE)
    S.SIM_CAR.clear()
    S.SIM_CAR.update(real)
    Car.configure(**S.SIM_CAR)
    print(f"label expert: optimal lap {seq.lap_time:.2f} s | driving expert (noise, bad starts): "
          f"{drive_seq.lap_time:.2f} s {SAFE}")
    S.high_priority()
    link = Link(args.host, keep_images=False)
    link.load_scene(C.SCENE)
    link.send(C.CAMERA)
    time.sleep(0.5)
    rec = Recorder(link, seq, drive_seq, show=not args.no_window)
    rng = np.random.default_rng(args.seed)
    try:
        if args.test:
            for k in range(args.test_laps):
                lap_session(rec, link, "_test_noise", k, rng, noisy=True)
        else:
            for kind, count in PLAN:
                if args.only and kind != args.only:
                    continue
                for k in range(count):
                    if done(kind, k):
                        continue
                    print(f"{kind} {k + 1}/{count}", flush=True)
                    if kind == "bad_start":
                        bad_start_session(rec, link, k, np.random.default_rng([args.seed, 3, k]))
                    else:
                        lap_session(rec, link, kind, k, np.random.default_rng([args.seed, len(kind), k]),
                                    noisy=(kind == "noise"))
    except (KeyboardInterrupt, ConnectionError, TimeoutError) as e:
        print("stopped:", e or "by user")
    finally:
        link.close()
        if rec.window:
            rec.window.close()
    print(f"frames recorded this run: {rec.total}")


if __name__ == "__main__":
    main()
