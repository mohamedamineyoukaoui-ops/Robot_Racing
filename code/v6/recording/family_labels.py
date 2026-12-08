"""v5 labels (docs/v5/1_data.md, Experts): for EVERY recorded frame (v4 recordings_all and v5 recordings_v5), the
command of every family expert of that track, recomputed offline from the recorded car state (like v4/pace_labels.py
for the paces). Experts: best (the recording expert), smooth<X> (and mincurv<X> where kept), hybrid (where kept).

    best, smooth*, mincurv*   drive_sequence follower on its line: steer, pedal, plan speed, braking distance, 1.5 s plan
    hybrid                    the MPC over the next 5 m (best lap path's point at their end): steer, pedal only; its
                              steering-lag estimate follows the commands really sent in the session
Checks: "best" must reproduce the recorder's own labels (label_steer / label_pedal) exactly.
    py -3.13 project/recording/family_labels.py <track> [--missing] [--hybrid]
-> <session>/family_labels.csv (frame + <expert>_<target> columns), and the % of each expert in family_experts.json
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
import record_family as F                                                # noqa: E402
import pace_labels as PL                                                 # noqa: E402
S = F.S
from simlink import yaw_to_heading                                       # noqa: E402
from drive_sequence import Sequence                                      # noqa: E402
from driver import Car                                                   # noqa: E402

ROOTS = [os.path.join(CM, "recordings_all"), os.path.join(CM, "recordings_v5")]


class SeqExpert(PL.Expert):
    """pace_labels.Expert's lookups, for any Sequence-like follower"""
    def __init__(self, seq):
        self.seq = q = seq
        tr, L = q.tr, q.L
        T = np.array([r["t"] for r in q.rows])
        self.T2 = np.r_[T, T + q.lap_time, 2 * q.lap_time]
        self.S2 = np.r_[tr.s, tr.s + tr.length, 2 * tr.length]
        self.plan_steer = np.array([r["steer"] for r in q.rows])
        self.plan_pedal = np.array([PL.pedal_of(r["throttle"], r["brake"]) for r in q.rows])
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


def hybrid_labels(h, d):
    """the hybrid's command at every frame; its lag estimate follows the session's sent commands"""
    mpc = h.mpc
    t, seg, stuck = d.t.to_numpy(), d.segment.to_numpy(), d.stuck.to_numpy()
    X = np.column_stack([d.tel_pos_x, d.tel_pos_z, yaw_to_heading(d.tel_yaw.to_numpy()), d.tel_speed])
    sent = d.sent_steer.to_numpy()
    out = []
    mpc.reset()
    for i in range(len(d)):
        if i > 0 and (seg[i] != seg[i - 1] or (stuck[i - 1] == 1 and stuck[i] == 0)):
            mpc.reset()
        delta0 = mpc.delta
        u = mpc.act(X[i])                                                # (act assumes its own command was sent)
        st, thr, brk = S.to_controls(u, X[i][3])
        out.append(dict(steer=round(st, 4), pedal=round(PL.pedal_of(thr, brk), 4)))
        d_sent = float(np.arctan(-S.steer_to_kappa(sent[i]) * Car.L))    # what the car really got (sim steer = -curvature)
        mpc.u_last = np.array([d_sent, u[1]])
        mpc.delta = mpc._lag(delta0, d_sent, mpc.dt)
    return pd.DataFrame(out)


def main(scene, missing_only=False, with_hybrid=False):
    S.SIM_CAR.update(S.geometry(scene).get("expert", {}))
    Car.configure(**S.SIM_CAR)
    best = SeqExpert(Sequence(scene))
    exps = {"best": best}
    meta = {"best": 0.0}
    for name, path, gap in F.experts(scene, None):
        exps[name] = SeqExpert(F.FamilySeq(scene, path, name, gap))
        meta[name] = gap
    hyb = None
    if with_hybrid:
        hyb = F.HybridSeq(scene, None)
        meta["hybrid"] = json.load(open(os.path.join(CM, "recordings_v5", scene, "hybrid_gap.json")))["gap_pct"]
    Car.configure(**S.SIM_CAR)
    os.makedirs(os.path.join(CM, "recordings_v5", scene), exist_ok=True)
    mg = os.path.join(CM, "recordings_v5", scene, "measured_gaps.json")
    measured = json.load(open(mg))["experts"] if os.path.exists(mg) else {}
    info = {k: dict(planned_gap_pct=v, measured_gap_pct=(0.0 if k == "best" else measured.get(k, {}).get("gap_pct")))
            for k, v in meta.items()}
    json.dump(info, open(os.path.join(CM, "recordings_v5", scene, "family_experts.json"), "w"), indent=1)
    worst = 0.0
    files = sorted(sum((glob.glob(os.path.join(r, scene, "*", "frames.csv")) for r in ROOTS), []))
    for f in files:
        outp = os.path.join(os.path.dirname(f), "family_labels.csv")
        if missing_only and os.path.exists(outp):
            continue
        d = pd.read_csv(f)
        cols = {"frame": d.frame}
        for name, e in exps.items():
            lab = e.labels(d)
            for c in lab.columns:
                cols[f"{name}_{c}"] = lab[c].to_numpy()
        if hyb is not None:
            lab = hybrid_labels(hyb, d)
            for c in lab.columns:
                cols[f"hybrid_{c}"] = lab[c].to_numpy()
        out = pd.DataFrame(cols)
        diff = max(float(np.abs(out["best_steer"] - d.label_steer).max()), float(np.abs(out["best_pedal"] - d.label_pedal).max()))
        worst = max(worst, diff)
        out.to_csv(outp, index=False)
        print(f"{os.path.relpath(f, CM)}: {len(d)} frames, best vs recorded max diff {diff:.4f}", flush=True)
    print(f"DONE {scene}: {len(files)} sessions, experts {meta}, worst best-vs-recorded diff {worst:.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--missing" in sys.argv, "--hybrid" in sys.argv)
