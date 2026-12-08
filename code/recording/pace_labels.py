"""Pace labels (docs/v4/v4_builder.md, topic 4): for every recorded frame, the labels of the expert at pace 1.0, 0.9 and
0.8, recomputed offline from the recorded car state (the expert has no hidden memory: replay_test.py). Written to
<session>/pace_labels.csv. Pace 1.0 is recomputed too and compared with the recorded labels: it must match exactly.

Pace-dependent targets (everything else is a fact about the moment and is the same for every pace):
  steer, pedal            the expert's command                     (label_steer, label_pedal)
  plan_speed, dist_brake  from that pace's racing line at s
  plan_{h}_{v,steer,pedal} that pace's plan 0.25 .. 1.5 s ahead   (as model/record.py computes them)

One track per process (expert settings are module globals):
    py -3.13 recording/pace_labels.py <track> [--missing]   (--missing: only sessions without labels)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CM, "recording"))
import pace as P                                                         # noqa: E402
S = P.S
from simlink import yaw_to_heading                                       # noqa: E402

REC = os.path.join(CM, "recordings_all")
PACES = (1.0, 0.9, 0.8)
HORIZONS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def pedal_of(thr, brk):
    return -brk if brk > 0 else thr


class Expert:
    """One pace's expert + the lookups model/record.py uses for the plan targets."""

    def __init__(self, scene, pace):
        self.seq = q = P.pace_sequence(scene, pace)
        tr, L = q.tr, q.L
        T = np.array([r["t"] for r in q.rows])
        self.T2 = np.r_[T, T + q.lap_time, 2 * q.lap_time]
        self.S2 = np.r_[tr.s, tr.s + tr.length, 2 * tr.length]
        self.plan_steer = np.array([r["steer"] for r in q.rows])
        self.plan_pedal = np.array([pedal_of(r["throttle"], r["brake"]) for r in q.rows])
        brk = L.a < -0.5
        d, nxt = np.full(tr.n, tr.length), None
        for k in range(2 * tr.n - 1, -1, -1):
            i = k % tr.n
            if brk[i]:
                nxt = k
            if nxt is not None and k < tr.n:
                d[i] = (nxt - k) * tr.ds
        self.dist_brake = d
        self.settings = getattr(q, "settings", {})

    def labels(self, d):
        q, L = self.seq, self.seq.L
        t = d.t.to_numpy()
        seg, stuck = d.segment.to_numpy(), d.stuck.to_numpy()
        X = np.column_stack([d.tel_pos_x, d.tel_pos_z, yaw_to_heading(d.tel_yaw.to_numpy()), d.tel_speed])
        out = []
        q.i_last = None
        for i in range(len(d)):
            if i > 0 and (seg[i] != seg[i - 1] or (stuck[i - 1] == 1 and stuck[i] == 0)):
                q.i_last = None
            dt = 0.05 if i == 0 else max(t[i] - t[i - 1], 1e-3)
            (st, thr, brk), s, n = q.command(X[i], dt)
            row = dict(steer=round(st, 4), pedal=round(pedal_of(thr, brk), 4), plan_speed=round(q.at(L.v, s), 4),
                       dist_brake=round(q.at(self.dist_brake, s), 3))
            t_lap = np.interp(s, self.S2, self.T2)
            for h in HORIZONS:
                sh = np.interp(t_lap + h, self.T2, self.S2)
                row[f"plan_{h}_v"] = round(q.at(L.v, sh), 4)
                row[f"plan_{h}_steer"] = round(q.at(self.plan_steer, sh), 4)
                row[f"plan_{h}_pedal"] = round(q.at(self.plan_pedal, sh), 4)
            out.append(row)
        return pd.DataFrame(out)


def main(scene, missing_only=False):
    S.SIM_CAR.update(S.geometry(scene).get("expert", {}))
    experts = {p: Expert(scene, p) for p in PACES}
    worst = 0.0
    for f in sorted(glob.glob(os.path.join(REC, scene, "*", "frames.csv"))):
        if missing_only and os.path.exists(os.path.join(os.path.dirname(f), "pace_labels.csv")):
            continue                                                     # --missing: new sessions only
        d = pd.read_csv(f)
        cols = {"frame": d.frame}
        for p, e in experts.items():
            lab = e.labels(d)
            for c in lab.columns:
                cols[f"p{int(round(p * 100)):03d}_{c}"] = lab[c].to_numpy()
        out = pd.DataFrame(cols)
        # pace 1.0 must reproduce what the recorder wrote
        chk = ["label_steer", "label_pedal", "plan_speed", "dist_brake"] + \
              [f"plan_{h}_{k}" for h in HORIZONS for k in ("v", "steer", "pedal")]
        mine = ["p100_steer", "p100_pedal", "p100_plan_speed", "p100_dist_brake"] + \
               [f"p100_plan_{h}_{k}" for h in HORIZONS for k in ("v", "steer", "pedal")]
        diff = max(float(np.abs(out[m].to_numpy() - d[c].to_numpy()).max()) for m, c in zip(mine, chk))
        worst = max(worst, diff)
        out.to_csv(os.path.join(os.path.dirname(f), "pace_labels.csv"), index=False)
        print(f"{scene}/{os.path.basename(os.path.dirname(f))}: {len(d)} frames, pace-1.0 max diff vs recorded "
              f"{diff:.4f}", flush=True)
    print(f"DONE {scene}: worst pace-1.0 diff {worst:.4f}  settings "
          f"{ {p: e.settings for p, e in experts.items()} }", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--missing" in sys.argv)
