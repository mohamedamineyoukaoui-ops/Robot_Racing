"""Check: which braking strategies make the car SLIDE? (the operator's to-do since 2026-11-03; run 2026-12-01)

checks/brake_check.py measured braking on a straight only (brake alone / reverse throttle alone ~3 m/s^2 at full,
both together 5.7). This one brakes while CORNERING, where the expert's plans brake and where cars have spun.

The best expert drives a wide v6 road (loop). At a chosen moment one braking strategy replaces its pedal for up to
0.6 s; the expert keeps steering (it follows its line, as a learned driver would). Then the expert drives alone again
until it is settled back on its line. Situations, from the expert's plan at that spot:
    straight   plan curvature < 0.08 1/m for the next metre, >= 3.3 m/s
    corner24   cornering 2-4 m/s^2 (speed^2 x plan curvature)
    corner46   cornering 4-6 m/s^2
and only where the outside of the turn has >= 0.3 m of road left (wheels well inside the paint).
Strategies (throttle, brake), held or ramped up over 0.3 s:
    expert (its own pedal: the control), coast, brake alone 0.3/0.6/1.0, reverse throttle 0.3/0.6/1.0, both 0.3/0.6/1.0
Measured per trial: deceleration, SLIDE (nose vs direction of travel, minus the normal slide the car always has in a
corner, -0.75 deg per m/s^2), yaw rate vs the plan's, how far it drifted off its line, most wheels over.
SAFETY ("any expert going out is a strict NO"): a trial stops at once (pedal released, the expert takes over) when the
extra slide passes 12 deg, a 3rd wheel crosses the line, or the car leaves its line by 0.25 m; the whole
test stops if any wheel count reaches 4. One car, local simulator, no recording of images.
    py -3.13 checks/braking_slide.py [--road loop_v6_mix3] [--reps 3]
-> checks/output/braking_slide_<road>.npz (every frame), braking_slide_<road>.csv (one row per trial), printed table
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "expert"))
import loops                                                             # noqa: E402
import sim_drive as S                                                    # noqa: E402
from drive_sequence import Sequence                                      # noqa: E402
from driver import wrap                                                  # noqa: E402
from simlink import SimLink, yaw_to_heading                              # noqa: E402

OUT = os.path.join(HERE, "output")
STRATS = {"expert": None, "coast": (0.0, 0.0)}
for b in (0.3, 0.6, 1.0):
    STRATS[f"brake {b}"] = (0.0, b)
    STRATS[f"reverse {b}"] = (-b, 0.0)
    STRATS[f"both {b}"] = (-b, b)
for name in ("brake 0.6", "brake 1.0", "reverse 0.6", "reverse 1.0", "both 0.6", "both 1.0"):
    STRATS[name + " ramp"] = STRATS[name]
WANT_56 = False
SITS = ("straight", "corner24", "corner46", "turnin", "corner56")
LADDER = ["coast", "brake 0.3", "reverse 0.3", "both 0.3", "brake 0.6 ramp", "brake 0.6", "reverse 0.6 ramp", "reverse 0.6",
          "both 0.6 ramp", "both 0.6", "brake 1.0 ramp", "brake 1.0", "reverse 1.0 ramp", "reverse 1.0", "both 1.0 ramp",
          "both 1.0"]                                                    # mildest first (--ladder)
HOLD, RAMP = 0.6, 0.3
SLIDE_STOP, LINE_STOP = 12.0, 0.25


def wheels_out(n, xi, line):
    c, s = np.cos(xi), np.sin(xi)
    return sum(abs(n + dx * s + dy * c) > line for dx in (-0.09, 0.09) for dy in (-0.11, 0.11))


def situation(seq, s, v, n, paint):
    """which test situation this spot is, or None (from the expert's plan here and 1 m ahead)"""
    L = seq.L
    ks = [seq.at(L.kappa, s + d) for d in (0.0, 0.25, 0.5, 0.75, 1.0)]
    k = ks[0]
    lat = v ** 2 * abs(k)
    if max(abs(q) for q in ks) < 0.08 and v >= 3.3 and paint - abs(n) >= 0.3 + 0.11:
        return "straight"
    k_in = max(ks[2:], key=abs)                                          # TURN-IN: the bend tightens ahead
    if abs(k_in) >= 1.5 * abs(k) + 0.05 and 2.0 <= v ** 2 * abs(k_in) < 6.0             and paint - (n * -np.sign(k_in)) >= 0.3 + 0.11:
        return "turnin"
    out_room = paint - (n * -np.sign(k)) if k != 0 else 0.0              # room on the OUTSIDE of the turn
    if out_room < 0.3 + 0.11 or max(abs(q) for q in ks) > 1.3 * abs(k) + 0.05:   # steady corner, enough room
        return None
    if 2.0 <= lat < 4.0:
        return "corner24"
    if 4.0 <= lat < 6.0:
        return "corner56" if lat >= 5.0 and WANT_56 else "corner46"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--road", default="loop_v6_mix3")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--port", type=int, default=9091)
    ap.add_argument("--max-minutes", type=float, default=40.0)
    ap.add_argument("--sits", default=",".join(SITS), help="situations to test on this road")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ladder", action="store_true", help="strategies mildest first, ONE trial each; the whole test stops "
                    "at the first trial whose extra slide passes --ladder-stop deg")
    ap.add_argument("--ladder-stop", type=float, default=6.0)
    ap.add_argument("--hold", type=float, default=HOLD, help="s the strategy is held at most")
    ap.add_argument("--camera384", action="store_true", help="the RECORDING camera on (384 px PNG pictures streamed, "
                    "as when recording: the v5 slides happened with it on)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    S.SIM_CAR.update(S.geometry(args.road).get("expert", {}))
    seq = Sequence(args.road)
    tr, L = seq.tr, seq.L
    g = S.geometry(args.road)
    paint = g.get("paint", g["half_width"])
    link = SimLink("127.0.0.1", port=args.port)
    loops.load_road(link, args.road)
    if args.camera384:                                                   # = recording/record_384 MC.CAMERA (384 px)
        sys.path.insert(0, os.path.join(ROOT, "project", "recording"))
        import record_384 as Q
        for _ in range(3):
            link.send(Q.MC.CAMERA); time.sleep(0.7)
    S.high_priority()
    global WANT_56
    WANT_56 = "corner56" in args.sits
    todo = [(st, sit) for _ in range(args.reps) for sit in args.sits.split(",") for st in STRATS]
    rng = np.random.default_rng(0)
    rng.shuffle(todo)
    if args.ladder:
        todo = [(st, sit) for st in LADDER for sit in args.sits.split(",")]
    slide_stop = args.ladder_stop if args.ladder else SLIDE_STOP
    frames, trials = [], []
    link.reset_car()
    for _ in range(20):
        link.wait_tel(); link.control(0, 0, 1.0)
    if args.camera384:                                                   # a reset can bring back the default camera
        link.send(Q.MC.CAMERA); time.sleep(0.7)
        tel = link.wait_tel(2.0)
        print("camera: pictures", "384 px" if tel is not None and "image" not in tel else "?", flush=True)
    seq.i_last = None
    phase, t_phase, cur, settle_since = "drive", None, None, None
    t0 = time.time()
    stop_all = None
    last_t = None
    def going():                                                         # a ladder stop: drive on until settled
        return stop_all is None or (args.ladder and stop_all.startswith("ladder"))
    while todo and time.time() - t0 < args.max_minutes * 60 and going():
        tel = link.wait_tel(1.0)
        if not link.alive:
            stop_all = "simulator closed"; break
        if tel is None:
            continue
        t = float(tel["time"])
        dt = 0.05 if last_t is None else max(t - last_t, 1e-3)
        last_t = t
        x = SimLink.state(tel)
        (st, thr, brk), s, n = seq.command(x, dt)
        s = float(s) % tr.length
        v = float(tel["speed"])
        nose = yaw_to_heading(tel["yaw"])
        # the telemetry velocity is in the CAR's frame (vel_z forward, vel_x sideways; checked on the v5 recordings:
        # ~0 deg on straights, +0.87 correlation with cornering): slide = nose - travel = atan2(vel_x, vel_z)
        slide = float(np.degrees(np.arctan2(float(tel.get("vel_x", 0.0)), max(float(tel.get("vel_z", 0.0)), 1e-3))))
        travel = nose - np.radians(slide)
        xi = float(wrap(travel - seq.at(tr.th, s, angle=True)))
        k_plan = seq.at(L.kappa, s)
        lat = v ** 2 * k_plan
        # normal slide: travel = nose + SLIP_B * lat  ->  nose - travel = -SLIP_B * lat; extra = beyond that
        extra = slide - float(np.degrees(-S.SLIP_B * lat))
        wo = wheels_out(n, xi, paint - 0.01)
        e_line = n - seq.at(L.n_off, s)
        if wo >= 4:
            stop_all = f"4 wheels over at s {s:.1f} (phase {phase}, {cur})"
        send = (st, thr, brk)
        if phase == "drive" and stop_all is not None and args.ladder:
            if t - t_phase > 3.0:                                        # let the expert settle, then end
                break
        if phase == "drive":
            if t_phase is None:
                t_phase = t
            settled = abs(e_line) < 0.08 and abs(v - seq.at(L.v, s)) < 0.25 and abs(extra) < 3
            settle_since = (settle_since or t) if settled else None
            if settle_since is not None and t - settle_since > 2.0 and t - t_phase > 4.0:
                sit = situation(seq, s, v, n, paint)
                want = [k for k, q in enumerate(todo) if q[1] == sit]
                if sit and want:
                    cur = todo.pop(want[0])
                    phase, t_phase = "test", t
                    trials.append(dict(strategy=cur[0], situation=cur[1], s0=s, v0=v, lat0=lat, n0=n, t0=t,
                                       stop=None))
        if phase == "test":
            name = cur[0]
            tt = t - t_phase
            p = STRATS[name]
            if p is not None:
                f = min(1.0, tt / RAMP) if name.endswith("ramp") else 1.0
                send = (st, p[0] * f, p[1] * f)
            why = None
            if abs(extra) > slide_stop:
                why = f"slide {extra:+.0f} deg"
            elif wo >= 3:
                why = f"{wo} wheels"
            elif abs(e_line) > LINE_STOP:                                # leaving ITS line (the racing line
                why = "off its line"                                     # itself may run near the paint)
            if why or tt >= args.hold:
                trials[-1]["stop"] = why or "held"
                if args.ladder and why and why.startswith("slide"):
                    stop_all = f"ladder: {cur[0]} slid ({why}): stronger strategies not tried"
                trials[-1]["t1"] = t
                phase, t_phase, settle_since = "drive", t, None
                send = (st, thr, brk)
        link.control(*send)
        frames.append((t, len(trials) if phase == "test" else -len(trials), s, n, e_line, v, slide, extra,
                       float(tel.get("gyro_y", 0.0)), v * k_plan, lat, wo, send[0], send[1], send[2]))
    # end: never a full brake at speed (braking in a corner is what slides): coast with the expert steering until slow
    for _ in range(200):
        tel = link.wait_tel(1.0)
        if tel is None or not link.alive or float(tel["speed"]) < 1.0:
            break
        (st, _, _), _, _ = seq.command(SimLink.state(tel), 0.05)
        link.control(st, 0.0, 0.0)
    if link.alive:
        link.control(0, 0, 1.0)
    time.sleep(0.5)
    link.close()
    F = np.array(frames)
    cols = ["t", "trial", "s", "n", "e_line", "speed", "slide", "extra_slide", "gyro_y", "yaw_plan", "lat_plan",
            "wheels", "steer", "throttle", "brake"]
    import pandas as pd
    d = pd.DataFrame(F, columns=cols)
    rows = []
    for k, tr_ in enumerate(trials, start=1):
        w = d[d.trial == k]
        after = d[(d.t > w.t.max()) & (d.t <= w.t.max() + 1.5)] if len(w) else w
        if len(w) < 3:
            continue
        dur = w.t.iloc[-1] - w.t.iloc[0]
        rows.append(dict(strategy=tr_["strategy"], situation=tr_["situation"], v0=round(tr_["v0"], 2),
                         lat0=round(abs(tr_["lat0"]), 2), stop=tr_["stop"],
                         decel=round(float((w.speed.iloc[0] - w.speed.iloc[-1]) / max(dur, 1e-3)), 2),
                         extra_slide_max=round(float(pd.concat([w, after]).extra_slide.abs().max()), 1),
                         off_line_max=round(float(pd.concat([w, after]).e_line.abs().max()), 3),
                         wheels_max=int(pd.concat([w, after]).wheels.max())))
    R = pd.DataFrame(rows)
    tag = args.road + args.tag
    np.savez(os.path.join(OUT, f"braking_slide_{tag}.npz"), frames=F, cols=np.array(cols))
    R.to_csv(os.path.join(OUT, f"braking_slide_{tag}.csv"), index=False)
    print(f"{len(R)} trials ({len(todo)} not done) | stopped early: {stop_all}")
    if len(R):
        pd.set_option("display.width", 200)
        print(R.groupby(["situation", "strategy"]).agg(n=("decel", "size"), decel=("decel", "mean"),
                                                       slide=("extra_slide_max", "max"),
                                                       off_line=("off_line_max", "max"), wheels=("wheels_max", "max"),
                                                       stopped=("stop", lambda q: int((q != "held").sum())))
              .round(2).to_string())


if __name__ == "__main__":
    main()
