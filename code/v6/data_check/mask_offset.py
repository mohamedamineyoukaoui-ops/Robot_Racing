"""How many pixels off are the geometry-only white lines on the recorded pictures? (2026-12-04)
For every row of every predicted white line (lines_v6.mask, the frame's own telemetry), the line's pixels are slid
sideways by s = -8..+8 px; the best s is where the band is brightest compared with the road beside it. Rows where no
shift makes the band clearly brighter than its sides (contrast < 15 grey levels) are not counted (no visible paint).
Uses the pictures downloaded by mask_vs_pictures.py.
    py -3.13 project/v6/data_check/mask_offset.py   -> mask_offset.csv, printed summary
"""
import os, sys
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import lines_v6 as L, mask_vs_pictures as MV
CM = os.path.dirname(os.path.dirname(HERE))
S = 8
df = pd.read_csv(os.path.join(HERE, "mask_vs_pictures.csv"))
frames = df[["road", "session", "frame"]].drop_duplicates()
rows = []
for _, r in frames.iterrows():
    d = pd.read_csv(os.path.join(CM, "recordings_v6", r.session, "frames.csv")); i = int(np.flatnonzero(d.frame == r.frame)[0])
    p = os.path.join(MV.OUT, "pics", r.session, "images", d.image.iloc[i])
    if not os.path.exists(p):
        continue
    grey = cv2.imread(p, cv2.IMREAD_GRAYSCALE)[L.CROP:].astype(np.float32)
    cls = L.mask(L.road(r.road), MV.pose_at(d, i, 0.0))
    for c in (2, 3):
        for y in range(cls.shape[0]):
            cols = np.flatnonzero(cls[y] == c)
            if len(cols) == 0 or cols.min() < S + 1 or cols.max() > grey.shape[1] - S - 2:
                continue
            if cols.max() - cols.min() + 1 != len(cols):                  # one band per row
                continue
            w = len(cols)
            best, bs, prof = -1e9, 0, []
            for s in range(-S, S + 1):
                band = grey[y, cols + s].mean()
                side = 0.5 * (grey[y, max(cols[0] + s - w - 2, 0):cols[0] + s - 1].mean()
                              + grey[y, cols[-1] + s + 2:cols[-1] + s + w + 3].mean())
                prof.append(band - side)
                if band - side > best:
                    best, bs = band - side, s
            if best < 15:
                continue
            rows.append(dict(road=r.road, session=r.session, frame=r.frame, line=c, row=y, width=w, shift=bs,
                             contrast=best, speed=float(d.speed.iloc[i])))
o = pd.DataFrame(rows)
o.to_csv(os.path.join(HERE, "mask_offset.csv"), index=False)
o["band"] = pd.cut(o.row, [0, 60, 100, 150, 220, 294], labels=["rows 0-60 (far)", "60-100", "100-150", "150-220", "220-294 (near)"])
o["abs"] = o["shift"].abs()
print(f"{len(o)} line rows with visible paint, {o.session.nunique()} pictures, {o.road.nunique()} roads")
print(o.groupby("band", observed=True).agg(rows=("abs", "size"), width_px=("width", "median"), median_shift=("shift", "median"),
      within_1px=("abs", lambda s: (s <= 1).mean()), within_2px=("abs", lambda s: (s <= 2).mean()), mean_abs=("abs", "mean")).round(3).to_string())
print(o.groupby("road").agg(median_shift=("shift", "median"), within_1px=("abs", lambda s: (s <= 1).mean())).round(3).to_string())
