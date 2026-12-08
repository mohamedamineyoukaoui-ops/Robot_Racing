"""v5 labels (docs/v5/2_targets.md, 4_model.md): for EVERY frame of recordings_v5/<track>/<expert>/<session>, the
command and plan targets of EVERY kept expert of that track (from its rule applied to the recorded car state, like
v4/pace_labels.py), and the geometry-only corner target. The training picks the experts within +-2% of the driver.
    py -3.13 project/recording/v5_labels.py <track> [--missing]
-> <session>/v5_labels.csv: frame, corner_dist, corner_sharp, and per expert <name>_{steer, pedal, plan_speed,
   plan_<h>_{v, steer, pedal}}.
Checks (exact): best's labels = the recorded label_steer / label_pedal; the driving expert's = drive_steer / drive_pedal.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(CM, "v4"))
import record_family as F                                                # noqa: E402  (FamilySeq)
import pace_labels as PL                                                 # noqa: E402
S = F.S
from simlink import yaw_to_heading                                       # noqa: E402
from drive_sequence import Sequence                                      # noqa: E402
from driver import Car                                                   # noqa: E402

REC = os.path.join(CM, "recordings_v5")
HORIZONS = PL.HORIZONS
CORNER_K, CORNER_CAP = 0.3, 10.0                                         # corner: |track curvature| > 0.3 1/m


class Exp(PL.Expert):
    """pace_labels.Expert's plan lookups, for any Sequence-like follower"""
    def __init__(self, seq):
        self.seq = q = seq
        tr = q.tr
        T = np.array([r["t"] for r in q.rows])
        self.T2 = np.r_[T, T + q.lap_time, 2 * q.lap_time]
        self.S2 = np.r_[tr.s, tr.s + tr.length, 2 * tr.length]
        self.plan_steer = np.array([r["steer"] for r in q.rows])
        self.plan_pedal = np.array([PL.pedal_of(r["throttle"], r["brake"]) for r in q.rows])
        self.dist_brake = np.zeros(tr.n)

    def labels(self, d):
        lab = super().labels(d)
        return lab.drop(columns=["dist_brake"])


def corner_target(tr):
    """per track point: distance along the track to the next corner start, and that corner's max |curvature|"""
    k = np.abs(tr.kappa)
    inside = k > CORNER_K
    n = tr.n
    dist, sharp = np.full(n, CORNER_CAP), np.zeros(n)
    starts = [i for i in range(n) if inside[i] and not inside[i - 1]]
    peak = {}
    for st in starts:
        j, m = st, 0.0
        while inside[j % n] and j - st < n:
            m = max(m, k[j % n]); j += 1
        peak[st] = m
    for i in range(n):
        if inside[i]:
            st = i                                                          # inside a corner: distance 0
            while inside[(st - 1) % n] and (i - st) < n:
                st -= 1
            dist[i], sharp[i] = 0.0, peak.get(st % n, k[i])
            continue
        for step in range(1, n):
            j = (i + step) % n
            if j in peak:
                dist[i], sharp[i] = min(step * tr.ds, CORNER_CAP), peak[j]
                break
    return dist, sharp


def main(scene, missing=False):
    S.SIM_CAR.update(S.geometry(scene).get("expert", {}))
    Car.configure(**S.SIM_CAR)
    status = json.load(open(os.path.join(REC, scene, "experts.json")))
    names = [n for n, r in status.items() if r.get("state") == "kept"]
    names = ["best"] + sorted([n for n in names if n != "best"], key=lambda n: int(n.replace("smooth", "")))
    fam = json.load(open(os.path.join(S.DATA, f"family_{scene}.json")))
    exps = {}
    for nm in names:
        if nm == "best":
            exps[nm] = Exp(Sequence(scene))
        else:
            X = nm.replace("smooth", "")
            exps[nm] = Exp(F.FamilySeq(scene, os.path.join(S.DATA, f"family_{scene}_{nm}.npz"), nm, fam["smooth"][X]["gap_pct"]))
    Car.configure(**S.SIM_CAR)
    tr = exps["best"].seq.tr
    cdist, csharp = corner_target(tr)
    worst = dict(best=0.0, driver=0.0)
    files = sorted(glob.glob(os.path.join(REC, scene, "*", "*", "frames.csv")))
    for f in files:
        outp = os.path.join(os.path.dirname(f), "v5_labels.csv")
        if missing and os.path.exists(outp):
            continue
        drv = f.split(os.sep)[-3]
        d = pd.read_csv(f)
        cols = {"frame": d.frame.to_numpy()}
        s = np.mod(d.s.to_numpy(), tr.length)
        cols["corner_dist"] = np.round(np.interp(s, np.r_[tr.s, tr.length], np.r_[cdist, cdist[0]]), 3)
        cols["corner_sharp"] = np.round(np.interp(s, np.r_[tr.s, tr.length], np.r_[csharp, csharp[0]]), 4)
        for nm, e in exps.items():
            lab = e.labels(d)
            for c in lab.columns:
                cols[f"{nm}_{c}"] = lab[c].to_numpy()
        out = pd.DataFrame(cols)
        db = max(float(np.abs(out["best_steer"] - d.label_steer).max()), float(np.abs(out["best_pedal"] - d.label_pedal).max()))
        dd = max(float(np.abs(out[f"{drv}_steer"] - d.drive_steer).max()), float(np.abs(out[f"{drv}_pedal"] - d.drive_pedal).max())) \
            if drv in exps else float("nan")
        worst["best"] = max(worst["best"], db)
        worst["driver"] = max(worst["driver"], dd if dd == dd else 0.0)
        out.to_csv(outp, index=False)
        print(f"{os.path.relpath(f, REC)}: {len(d)} frames, best vs recorded {db:.4f}, driver {drv} vs recorded {dd:.4f}", flush=True)
    print(f"DONE {scene}: {len(files)} sessions, experts {names}, worst diff best {worst['best']:.4f} driver {worst['driver']:.4f}", flush=True)


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    main(sys.argv[1], "--missing" in sys.argv)
