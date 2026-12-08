"""Held-out test of refine.py on the downloaded recorded pictures (v6/data_check/mask_vs_pictures/pics):
fit the pose on ONE white line, measure the OTHER line's offset (px, mask_offset.py's measure) -> no self-agreement.
    py -3.13 project/v6/masks/eval_refine.py
"""
import os, sys, time
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "data_check")); sys.path.insert(0, os.path.dirname(HERE))
import refine as RF, lines_v6 as L, mask_vs_pictures as MV
S = 8


def offsets(grey, cls, c):
    out = []
    for y in range(40, cls.shape[0], 2):
        cols = np.flatnonzero(cls[y] == c)
        if len(cols) == 0 or cols.min() < S + 1 or cols.max() > grey.shape[1] - S - 2 or cols.max() - cols.min() + 1 != len(cols):
            continue
        w = len(cols); best, bs = -1e9, 0
        for s in range(-S, S + 1):
            l = grey[y, max(cols[0] + s - w - 2, 0):cols[0] + s - 1]; rr = grey[y, cols[-1] + s + 2:cols[-1] + s + w + 3]
            if not len(l) or not len(rr):
                continue
            v = grey[y, cols + s].mean() - 0.5 * (l.mean() + rr.mean())
            if v > best:
                best, bs = v, s
        if best >= 15:
            out.append((y, bs))
    return out


fr = pd.read_csv(os.path.join(CM, "v6", "data_check", "mask_vs_pictures.csv"))[["road", "session", "frame"]].drop_duplicates()
rows, t_fit = [], []
for _, r in fr.iterrows():
    d = pd.read_csv(os.path.join(CM, "recordings_v6", r.session, "frames.csv")); i = int(np.flatnonzero(d.frame == r.frame)[0])
    p = os.path.join(MV.OUT, "pics", r.session, "images", d.image.iloc[i])
    if not os.path.exists(p):
        continue
    grey = cv2.imread(p, cv2.IMREAD_GRAYSCALE)[L.CROP:].astype(np.float32)
    g = L.road(r.road); ps0 = MV.pose_at(d, i, 0.0)
    for fit_on, test_c in ((("left",), 3), (("right",), 2)):
        t0 = time.time(); ps_fit, info = RF.refine(grey, g, ps0, kinds=fit_on); t_fit.append(time.time() - t0)
        for method, ps in (("raw camera", ps0), ("global fix", RF.base_pose(ps0)), ("per-frame fit", ps_fit)):
            for y, s in offsets(grey, L.mask(g, ps), test_c):
                rows.append(dict(road=r.road, session=r.session, method=method, fitted=info["fitted"], row=y, shift=s))
o = pd.DataFrame(rows); o["abs"] = o["shift"].abs()
o.to_csv(os.path.join(HERE, "eval_refine.csv"), index=False)
o["band"] = pd.cut(o.row, [0, 100, 150, 220, 294], labels=["far (<100)", "100-150", "150-220", "near (>220)"])
print(f"fit time {np.mean(t_fit):.2f} s per fit; pictures {o.session.nunique()}")
print(o.groupby(["method"]).agg(rows=("abs", "size"), mean_px=("abs", "mean"), within1=("abs", lambda s: (s <= 1).mean()),
      within2=("abs", lambda s: (s <= 2).mean()), median=("shift", "median")).round(3).to_string())
print(o.groupby(["method", "band"], observed=True).agg(mean_px=("abs", "mean"), within1=("abs", lambda s: (s <= 1).mean())).round(3).unstack().to_string())
