"""Re-verification of the follower's position search (expert/drive_sequence.Sequence.locate, fixed 2026-11-30): along
every expert line of every road (training + held-out) and the 5 tracks, a car moves at the line's speed, 20 frames a
second, on the line and pushed 0.3 m to either side. At each frame: the road point the search returns vs the TRUE
nearest road point among those within 1.5 m of road length of the car's real place (so another leg of a hairpin, close
in a straight line, is never taken as "true"). Reports the worst difference in road length and any jump.
No simulator. -> printed summary, locate_check.csv
    py -3.13 project/v6/research/locate_check.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
sys.path.insert(0, HERE)
os.environ.setdefault("RL_DEVICE", "cpu")
import recovery_limits_gpu as G                                          # noqa: E402

S = G.S
TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]


def check(scene, expert):
    from drive_sequence import Sequence
    tr, L, _ = G.load_combo(scene, expert)
    q = Sequence.__new__(Sequence)                                       # only the search: track + state
    q.tr, q.i_last = tr, None
    out = []
    for side in (0.0, -0.3, 0.3):
        q.i_last = None
        n = np.clip(L.n_off + side, -tr.hw + 0.05, tr.hw - 0.05)
        P = tr.c + n[:, None] * tr.nrm
        # car positions every 0.05 s along this path, 2 laps
        seg = np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T)
        t_cum = np.r_[0, np.cumsum(seg / np.maximum(L.v, 0.5))]
        T = t_cum[-1]
        tt = np.arange(0, 2 * T, 0.05)
        k = np.searchsorted(t_cum, tt % T, side="right") - 1
        k = np.clip(k, 0, tr.n - 1)
        w = ((tt % T) - t_cum[k]) / np.maximum(t_cum[k + 1] - t_cum[k], 1e-9)
        k1 = (k + 1) % tr.n
        X = P[k] + w[:, None] * (P[k1] - P[k])
        V = L.v[k]
        worst, jumps = 0.0, 0
        prev = None
        for j in range(len(tt)):
            x = np.array([X[j, 0], X[j, 1], 0.0, V[j]])
            s, nn, _ = q.locate(x, 0.05)
            true_i = (k[j] + np.arange(-int(1.5 / tr.ds), int(1.5 / tr.ds) + 1)) % tr.n
            d = np.hypot(*(tr.c[true_i] - X[j]).T)
            s_true = tr.s[true_i[np.argmin(d)]]
            err = abs((s - s_true + tr.length / 2) % tr.length - tr.length / 2)
            worst = max(worst, err) if j > 0 else worst
            if prev is not None:
                step = (s - prev + tr.length / 2) % tr.length - tr.length / 2
                if step < -0.05 or step > 3 * V[j] * 0.05 + 0.3:
                    jumps += 1
            prev = s
        out.append(dict(road=scene, expert=expert, side=side, worst_s_err=worst, jumps=jumps))
    return out


def main():
    G.Car.configure(**S.SIM_CAR)
    rr = json.load(open(os.path.join(DRIVER, "project", "v6", "roads", "training_roads.json")))
    rows = []
    for scene in rr["training"] + rr["heldout"]:
        for e in G.experts_of(scene):
            rows += check(scene, e)
    base = dict(S.SIM_CAR)
    for t in TRACKS:
        S.SIM_CAR.clear(); S.SIM_CAR.update(base); S.SIM_CAR.update(S.geometry(t).get("expert", {}))
        G.Car.configure(**S.SIM_CAR)
        S.MinTimeLine = type("NoSolve", (), {"load": staticmethod(S.MinTimeLine.load),
                                             "__init__": lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("no re-solve"))})
        rows += check(t, "best")
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(HERE, "locate_check.csv"), index=False)
    print(f"{len(d)} drives (road x expert x on-line / pushed 0.3 m each side)")
    print("worst difference from the true road point (m of road length): p50 %.3f p99 %.3f max %.3f"
          % tuple(np.percentile(d.worst_s_err, [50, 99, 100])))
    print("drives with a jump (backwards, or further than the car can go):", int((d.jumps > 0).sum()))
    print(d.sort_values("worst_s_err", ascending=False).head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
