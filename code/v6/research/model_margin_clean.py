"""real CLEAN stretches (best expert, v5 recordings) replayed in the car model: how much wider the real car went than the model said, while following its line (docs/v6/v6_car_model.md section 6). Writes clean_trust.csv next to it."""
import os, sys, glob
sys.path.insert(0, r"c:\Users\user\DonkeySim\driver\project\v6\research")
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import recovery_edge_favor as RF

def job(a):
    f, seg, i0 = a
    import recovery_edge_favor as RF
    try:
        import psutil; psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception: pass
    # cut a 3 s stretch into a temporary file-like: reuse RF.one by writing a tiny csv
    w = pd.read_csv(f, usecols=RF.COLS)
    w = w[w.segment == seg].reset_index(drop=True).iloc[i0:i0 + 60].copy()
    tmp = os.path.join(os.environ["TEMP"], f"ct_{os.getpid()}.csv")
    w.to_csv(tmp, index=False)
    RF.GRID = [(0.0, 0.0)]
    r = RF.one(("clean", f.split(os.sep)[-4], tmp, int(seg)))
    return r

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    jobs = []
    for f in sorted(glob.glob(os.path.join(RF.REC, "*", "best", "clean_*", "frames.csv"))):
        d = pd.read_csv(f, usecols=["segment"])
        for seg, g in d.groupby("segment"):
            n = len(g)
            for i0 in rng.choice(max(n - 70, 1), min(4, max(n - 70, 1)), replace=False):
                jobs.append((f, int(seg), int(i0)))
    jobs = [jobs[k] for k in rng.permutation(len(jobs))[:160]]
    rows = []
    with ProcessPoolExecutor(int(os.environ.get("MM_WORKERS", "6"))) as ex:
        for r in ex.map(job, jobs):
            rows += r
    d = pd.DataFrame(rows)
    if "skipped" in d: d = d[d.skipped.isna()]
    x = d.n_real - d.n_max
    print(len(d), "clean 3 s stretches | real minus model widest: median", round(x.median(), 3), "p95", round(x.quantile(.95), 3), "max", round(x.max(), 3))
    print("real wheels over the line max:", d.wheels_real.value_counts().to_dict())
    d.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_margin_clean.csv"), index=False)
