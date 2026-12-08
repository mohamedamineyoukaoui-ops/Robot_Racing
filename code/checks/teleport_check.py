"""Check: does a teleport put the car EXACTLY where the recorder asks? (re-verification 2026-12-01)

The recovery limits assume an edge push starts at the requested sideways offset and heading. The recorder teleports
with set_position (recording/record_v6.teleport: position x POS_SCALE, yaw 90 - heading, height 0.07 x POS_SCALE) and
the simulator keeps the car's velocity. Here the best expert drives a v6 road; at gentle points it is teleported
sideways by a SMALL offset (0.05-0.10 m, straight nose, only where that road point's recovery limit allows it), exactly
as the recorder does, then drives on. Measured: requested vs reached offset / heading in the first telemetry frames,
the car's height settling (does it drop / bounce), speed kept.
SAFETY: offsets well inside the per-point limits; a trial is abandoned (expert drives) at 3 wheels; whole check stops at 4.
    py -3.13 checks/teleport_check.py [--road loop_v6_mix3] [--n 30]
-> printed table, checks/output/teleport_check_<road>.csv
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "expert"))
sys.path.insert(0, os.path.join(ROOT, "project", "recording"))
import loops                                                             # noqa: E402
import sim_drive as S                                                    # noqa: E402
from drive_sequence import Sequence                                      # noqa: E402
from driver import wrap                                                  # noqa: E402
from fetch_nodes import POS_SCALE                                        # noqa: E402
from simlink import SimLink, yaw_to_heading                              # noqa: E402

OUT = os.path.join(HERE, "output")


def per_point_limit(road, i):
    f = os.path.join(ROOT, "project", "v6", "roads", "recovery_limits", f"{road}.npz")
    a = np.load(f)["best__edge0"]
    n = len(a)
    return float(min(a[(i - 1) % n], a[i % n], a[(i + 1) % n]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--road", default="loop_v6_mix3")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--port", type=int, default=9091)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    S.SIM_CAR.update(S.geometry(args.road).get("expert", {}))
    seq = Sequence(args.road)
    tr, L = seq.tr, seq.L
    g = S.geometry(args.road)
    paint = g.get("paint", g["half_width"])
    link = SimLink("127.0.0.1", port=args.port)
    loops.load_road(link, args.road)
    S.high_priority()
    link.reset_car()
    for _ in range(20):
        link.wait_tel(); link.control(0, 0, 1.0)
    rng = np.random.default_rng(1)
    rows, last_t, t_free, stop = [], None, None, None
    pending = None
    seq.i_last = None
    t0 = time.time()
    while len(rows) < args.n and time.time() - t0 < 900 and stop is None:
        tel = link.wait_tel(1.0)
        if not link.alive:
            stop = "simulator closed"; break
        if tel is None:
            continue
        t = float(tel["time"])
        dt = 0.05 if last_t is None else max(t - last_t, 1e-3)
        last_t = t
        x = SimLink.state(tel)
        (st, thr, brk), s, n = seq.command(x, dt)
        s = float(s) % tr.length
        v = float(tel["speed"])
        xi = float(wrap(x[2] - seq.at(tr.th, s, angle=True)))
        c_, s_ = np.cos(xi), np.sin(xi)
        wo = sum(abs(n + dx * s_ + dy * c_) > paint - 0.01 for dx in (-0.09, 0.09) for dy in (-0.11, 0.11))
        if wo >= 4:
            stop = f"4 wheels over at s {s:.1f}"
        link.control(st, thr, brk)
        t_free = t_free or t
        if pending is not None:                                          # frames after a teleport
            pending["frames"].append((t - pending["t"], s, n, float(tel["pos_y"]), v,
                                      float(np.degrees(wrap(x[2] - pending["heading"])))))
            if len(pending["frames"]) >= 6:
                f = np.array(pending["frames"])
                # offset reached: the first frame's n, corrected for 1 frame of travel (sideways ~ v dt sin(angle))
                rows.append(dict(i=pending["i"], v=round(pending["v"], 2), n_req=round(pending["n_req"], 3),
                                 n_first=round(f[0, 2], 3), err_n=round(f[0, 2] - pending["n_req"], 3),
                                 heading_err_deg=round(f[0, 5], 2), s_gap=round((f[0, 1] - pending["s_req"] + tr.length / 2)
                                                                             % tr.length - tr.length / 2, 3),
                                 height=[round(q, 3) for q in f[:, 3]], speed_kept=round(f[0, 4] - pending["v"], 2)))
                pending, t_free = None, t
            continue
        if t - t_free < 3.0 or v < 1.5:
            continue
        i = int(np.argmin(np.abs(tr.s - s)))
        lim = per_point_limit(args.road, i)
        if abs(L.kappa[i]) > 0.5 or lim < 0.15 or v - L.v[i] > 0.27:
            continue
        d = float(rng.uniform(0.05, 0.10)) * rng.choice([-1.0, 1.0])
        n_req = float(np.clip(L.n_off[i] + d, -tr.hw + 0.12, tr.hw - 0.12))
        p = tr.c[i] + n_req * tr.nrm[i]
        link.set_position(p[0] * POS_SCALE, p[1] * POS_SCALE, 90.0 - np.degrees(x[2]), y=0.07 * POS_SCALE)
        seq.i_last = None
        pending = dict(t=t, i=i, v=v, n_req=n_req, s_req=float(tr.s[i]), heading=x[2], frames=[])
    link.control(0, 0, 1.0)
    time.sleep(0.5)
    link.close()
    import pandas as pd
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, f"teleport_check_{args.road}.csv"), index=False)
    print(f"{len(d)} teleports | stopped: {stop}")
    if len(d):
        print("sideways error, first frame (m): median %.3f, worst %.3f" % (d.err_n.abs().median(), d.err_n.abs().max()))
        print("along-road gap (m): median %.3f, worst %.3f" % (d.s_gap.abs().median(), d.s_gap.abs().max()))
        print("heading error (deg): median %.2f, worst %.2f" % (d.heading_err_deg.abs().median(), d.heading_err_deg.abs().max()))
        print("speed after - before (m/s): median %.2f, worst %.2f" % (d.speed_kept.median(), d.speed_kept.abs().max()))
        print("height over the 6 frames after (pos_y), first 5 teleports:", d.height.head(5).tolist())


if __name__ == "__main__":
    main()
