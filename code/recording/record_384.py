"""Re-record every kind of session with the camera at 384x384 (several workers in parallel: one simulator INSTANCE
per worker, on its own port, so the cars never see each other) (same position, field of view and tilt), into
recordings_384/. Same recorders: v1 kinds from model/record.py, v2 kinds from record_v2.py.

    py -3.13 recording/record_384.py --port 9091 --worker 0 --workers 3   (one simulator per port)
"""
import argparse
import json
import os
import time

import numpy as np

import record_v2 as V                                       # also imports model/record.py as V.R
R, MC = V.R, V.MC
from drive_sequence import Sequence                         # noqa: E402
from driver import Car                                      # noqa: E402
import sim_drive as S                                       # noqa: E402

SIZE = 384
MC.RECORDINGS = os.path.join(V.HERE, "recordings_384")
MC.CAMERA = dict(MC.CAMERA, img_w=str(SIZE), img_h=str(SIZE))
MC.CROP_TOP = round(60 * SIZE / 255)                        # 90: the same share of the image as before
PLAN = [("clean", 13), ("noise", 27), ("bad_start", 5), ("v2clean", 6), ("v2fast", 10), ("v2focus", 12)]


def done(kind, k):
    p = os.path.join(MC.RECORDINGS, f"{kind}_{k:03d}", "session.json")
    return os.path.exists(p) and json.load(open(p)).get("complete")


LOCK = None


def take_lock(port):
    global LOCK
    LOCK = os.path.join(V.HERE, f"record_384_{port}.lock")
    """Only ONE recorder may run: two recorders = two cars on the track, seeing and hitting each other."""
    if os.path.exists(LOCK):
        pid = int(open(LOCK).read() or 0)
        if pid_alive(pid):
            raise SystemExit(f"another recorder is running (pid {pid}); stop it first")
    open(LOCK, "w").write(str(os.getpid()))


def pid_alive(pid):
    """Windows-safe check (os.kill(pid, 0) would TERMINATE the process on Windows)."""
    import ctypes
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)                                # query-limited-information
    if not h:
        return False
    code = ctypes.c_ulong()
    k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return code.value == 259                                             # STILL_ACTIVE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9091)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--extra", help="extra sessions instead of the plan, e.g. v2focus:12:24")
    args = ap.parse_args()
    take_lock(args.port)
    plan = PLAN
    if args.extra:                                                       # e.g. 12 more focus sessions: v2focus:12:24
        kind, a, b = args.extra.split(":")
        plan = [(kind, int(b))]
        jobs = [(kind, k) for k in range(int(a), int(b))]
    else:
        jobs = [(kind, k) for kind, count in PLAN for k in range(count)]
    mine = set(jobs[args.worker::args.workers])                          # each worker: its own sessions
    os.makedirs(MC.RECORDINGS, exist_ok=True)
    real = Sequence(MC.SCENE)
    keep = dict(S.SIM_CAR)
    S.SIM_CAR.update(R.SAFE)
    safe = Sequence(MC.SCENE)
    safe.settings = dict(R.SAFE)
    S.SIM_CAR.clear(); S.SIM_CAR.update(keep)
    fast = Sequence(MC.SCENE)
    Car.configure(**S.SIM_CAR)
    S.high_priority()
    link = R.Link("127.0.0.1", port=args.port, keep_images=False)
    link.load_scene(MC.SCENE)
    link.send(MC.CAMERA)
    time.sleep(0.5)
    rec = R.Recorder(link, real, safe, show=True)
    fd = V.FastDriver(safe, fast, np.random.default_rng(7), real)
    try:
        for kind, count in plan:
            for k in range(count):
                if (kind, k) not in mine or done(kind, k):
                    continue
                print(f"[port {args.port}] {kind} {k + 1}/{count}", flush=True)
                rng = np.random.default_rng([11, len(kind), k])
                if kind in ("clean", "noise"):
                    rec.drive_seq = safe
                    R.lap_session(rec, link, kind, k, rng, noisy=(kind == "noise"))
                elif kind == "bad_start":
                    rec.drive_seq = safe
                    R.bad_start_session(rec, link, k, rng)
                else:
                    V.session(rec, link, kind, k, rng, fd)
    except (KeyboardInterrupt, ConnectionError, TimeoutError) as e:
        print("stopped:", e or "by user")
    finally:
        link.close()
        if rec.window:
            rec.window.close()
        if LOCK and os.path.exists(LOCK):
            os.remove(LOCK)
    print(f"frames recorded this run: {rec.total}")


if __name__ == "__main__":
    main()
