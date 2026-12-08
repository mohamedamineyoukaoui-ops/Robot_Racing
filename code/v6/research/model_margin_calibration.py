"""The car model's safety margin, as close to neutral as possible while never optimistic (2026-11-30; the operator: "a bit
too pessimistic is better than the same amount of too optimistic ... iterate until you find the pessimistic that is
the most close to neutral").

128 real recoveries of the v5 recordings, driven LIVE by the best expert (97 edge, 31 fast), are replayed in the car
model (recovery_edge_favor.one: same start, same follower). For each car-model setting:
    diff    = how much WIDER the real car went than the model said (widest point, m)
    margin  = the largest diff: the line must be moved in by this much so the model is never optimistic
    caution = margin - diff, averaged: how pessimistic the corrected model is on average (0 = neutral)
    LOO     = margin fitted without one recovery, tested on it: is it still never optimistic on unseen ones?
Settings searched: the low-speed steering delay d = clip(SLOPE x (v - V0), 0, 0.125) and the grip limit.
The winner = least caution (edge + fast) among settings whose LOO is clean or nearly so.
No simulator. CPU, 6 workers, low priority.
    py -3.13 project/v6/research/model_margin_calibration.py
"""
import glob
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SLOPES = [0.04, 0.05, 0.06]
V0S = [1.5, 1.75, 2.0]
GRIPS = [6.5, 7.11, 7.7]
CONFIGS = list(itertools.product(SLOPES, V0S, GRIPS))
if os.environ.get("MM_CURRENT") == "1":                                  # only the car model in use
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "expert"))
    import sim_drive as _S
    CONFIGS = [(_S.D_STEER_SLOPE, _S.D_STEER_V0, 7.11)]


def one(job):
    import recovery_edge_favor as RF
    import sim_drive as S
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:                                                    # noqa: BLE001
        pass
    out = []
    for slope, v0, grip in CONFIGS:
        S.d_steer_at = lambda v, a=slope, b=v0: min(max(a * (v - b), 0.0), S.D_STEER)   # noqa: E731
        RF.GRID, RF.GRIP = [(0.0, 0.0)], grip
        rr = RF.one(job)
        for r in rr:
            if "skipped" in r:
                return []
            out.append(dict(r, slope=slope, v0=v0, grip=grip))
    return out


def margins(g):
    x = (g.n_real - g.n_max).to_numpy()
    m = x.max()
    loo = [x[i] > np.delete(x, i).max() + 1e-9 for i in range(len(x))]
    over = max((x[i] - np.delete(x, i).max() for i in range(len(x)) if loo[i]), default=0.0)
    return m, float((m - x).mean()), int(sum(loo)), float(over), float(np.median(x))


def main():
    import recovery_edge_favor as RF
    jobs = []
    for kind in ("edge", "fast"):
        for f in sorted(glob.glob(os.path.join(RF.REC, "*", "best", f"{kind}_*", "frames.csv"))):
            d = pd.read_csv(f, usecols=["segment"])
            for seg, g in d.groupby("segment"):
                if len(g) >= 30:
                    jobs.append((kind, f.split(os.sep)[-4], f, int(seg)))
    print(f"{len(jobs)} real recoveries x {len(CONFIGS)} car-model settings", flush=True)
    rows = []
    with ProcessPoolExecutor(int(os.environ.get("MM_WORKERS", "6"))) as ex:
        for k, rr in enumerate(ex.map(one, jobs, chunksize=1)):
            rows += rr
            if (k + 1) % 16 == 0:
                print(f"  {k + 1} / {len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    tag = "_current" if os.environ.get("MM_CURRENT") == "1" else ""
    df.to_csv(os.path.join(HERE, f"model_margin_calibration{tag}.csv"), index=False)
    res = []
    for (slope, v0, grip), g in df.groupby(["slope", "v0", "grip"]):
        r = dict(slope=slope, v0=v0, grip=grip)
        for kind, h in g.groupby("kind"):
            m, c, nl, ov, med = margins(h)
            r.update({f"{kind}_margin": m, f"{kind}_caution": c, f"{kind}_loo": nl, f"{kind}_loo_over": ov,
                      f"{kind}_median": med})
        r["caution"] = r["edge_caution"] + r["fast_caution"]
        res.append(r)
    res = pd.DataFrame(res).sort_values("caution")
    res.to_csv(os.path.join(HERE, f"model_margin_calibration{tag}_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print((res.round(3)).to_string(index=False))


if __name__ == "__main__":
    main()
