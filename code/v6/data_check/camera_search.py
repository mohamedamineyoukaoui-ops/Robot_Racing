"""Which small camera correction (yaw deg, lateral m) makes the geometry-only lines sit on the paint? (2026-12-04)
Re-measures mask_offset.py's per-row shift with lines_v6.CAM changed; 60 of the downloaded pictures."""
import os, sys, itertools
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import lines_v6 as L, mask_vs_pictures as MV
S = 8
fr = pd.read_csv(os.path.join(HERE, "mask_vs_pictures.csv"))[["road", "session", "frame"]].drop_duplicates()
fr = fr.sample(min(60, len(fr)), random_state=0)
data = []
for _, r in fr.iterrows():
    d = pd.read_csv(os.path.join(CM, "recordings_v6", r.session, "frames.csv")); i = int(np.flatnonzero(d.frame == r.frame)[0])
    p = os.path.join(MV.OUT, "pics", r.session, "images", d.image.iloc[i])
    if os.path.exists(p):
        data.append((L.road(r.road), MV.pose_at(d, i, 0.0), cv2.imread(p, cv2.IMREAD_GRAYSCALE)[L.CROP:].astype(np.float32)))


def measure():
    sh = []
    for g, ps, grey in data:
        cls = L.mask(g, ps)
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
                    sh.append((y, bs))
    a = np.array(sh)
    near = a[a[:, 0] >= 150, 1]; far = a[a[:, 0] < 150, 1]
    return np.mean(np.abs(a[:, 1]) <= 1), np.median(far), np.median(near), np.mean(np.abs(a[:, 1]))


base = dict(L.CAM)
print("current", {k: base[k] for k in ("yaw", "lat")}, "within1px %.3f far median %.1f near median %.1f mean|px| %.2f" % measure(), flush=True)
best = None
for dyaw, dlat in itertools.product([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5], [-0.02, -0.01, 0.0, 0.01, 0.02]):
    L.CAM.update(yaw=base["yaw"] + dyaw, lat=base["lat"] + dlat)
    w1, mf, mn, ma = measure()
    print(f"yaw {L.CAM['yaw']:+.3f} lat {L.CAM['lat']:+.4f}: within 1 px {w1:.3f}, median shift far {mf:+.1f} near {mn:+.1f}, mean |px| {ma:.2f}", flush=True)
    if best is None or ma < best[0]:
        best = (ma, dyaw, dlat, w1)
print("BEST", best)
