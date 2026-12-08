"""Leftover line offset vs the car's turning rate, and the best picture-telemetry time offset (2026-12-04).
Camera corrected by camera_search.py's best (yaw +0.5 deg, lat -0.01 m); per picture the median near-row shift."""
import os, sys
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import lines_v6 as L, mask_vs_pictures as MV
L.CAM.update(yaw=L.CAM["yaw"] + 0.5, lat=L.CAM["lat"] - 0.01)
S = 8
fr = pd.read_csv(os.path.join(HERE, "mask_vs_pictures.csv"))[["road", "session", "frame"]].drop_duplicates()


def shifts(g, ps, grey):
    cls = L.mask(g, ps); sh = []
    for c in (2, 3):
        for y in range(60, cls.shape[0], 3):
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
                sh.append(bs)
    return np.array(sh)


rows = []
for _, r in fr.iterrows():
    d = pd.read_csv(os.path.join(CM, "recordings_v6", r.session, "frames.csv")); i = int(np.flatnonzero(d.frame == r.frame)[0])
    p = os.path.join(MV.OUT, "pics", r.session, "images", d.image.iloc[i])
    if not os.path.exists(p):
        continue
    grey = cv2.imread(p, cv2.IMREAD_GRAYSCALE)[L.CROP:].astype(np.float32); g = L.road(r.road)
    yaw_rate = ((d.tel_yaw.iloc[i + 1] - d.tel_yaw.iloc[i - 1] + 180) % 360 - 180) / (d.t.iloc[i + 1] - d.t.iloc[i - 1])
    res = dict(road=r.road, session=r.session, yaw_rate=yaw_rate, speed=float(d.speed.iloc[i]))
    for dt in (-0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04):
        ps = MV.pose_at(d, i, dt)
        if ps is None:
            continue
        s = shifts(g, ps, grey)
        if len(s) >= 10:
            res[f"abs_{dt:+.2f}"] = float(np.mean(np.abs(s))); res[f"med_{dt:+.2f}"] = float(np.median(s))
    rows.append(res)
o = pd.DataFrame(rows); o.to_csv(os.path.join(HERE, "timing_check.csv"), index=False)
o = o.dropna(subset=["med_+0.00"])
print(f"{len(o)} pictures; corr(median shift at dt 0, yaw rate) = {np.corrcoef(o['med_+0.00'], o.yaw_rate)[0, 1]:.2f}")
print("mean |px| by dt:", {c[4:]: round(o[c].mean(), 2) for c in o.columns if c.startswith("abs_")})
o["turning"] = pd.cut(o.yaw_rate.abs(), [-1, 20, 60, 1000], labels=["straight (<20 deg/s)", "20-60", "bend (>60)"])
print(o.groupby("turning", observed=True)[["abs_+0.00", "abs_-0.02", "abs_+0.02"]].mean().round(2).to_string())
