"""Investigation 3 (2026-11-28): what differs between the original tracks and our generated roads, in the PICTURE?
v5.1 drove unseen ORIGINAL looks (generated_road's own look, mountain_track) but not our v6 roads, in the same scene
and car physics, so the difference is in what we made. Per picture source, on what the model sees (cropped 294 x 384):
  - painted white line width (cm): on straight, aligned frames, the line's width in pixels at a row converted with the
    camera model (tracks: v5's line masks, which mark the visible paint a little wide; v6: the painted width known);
  - road width between the lines (m) and how much of the picture the road covers;
  - picture brightness, contrast (std), colour saturation; texture sharpness (mean |Laplacian|) on the road surface;
  - line contrast (near half, research/line_contrast.py).
    py -3.13 project/v6/research/track_vs_generated.py
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
CM = os.path.dirname(V6)
DRIVER = os.path.dirname(CM)
sys.path.insert(0, V6)
sys.path.insert(0, HERE)
import lines_v6 as L  # noqa: E402

TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]
ROWS = (200, 240)                                                      # cropped-picture rows used for the widths


def metres_per_px():
    """lateral metres per pixel at each cropped row, for ground points straight ahead (camera model)"""
    a = np.linspace(0.05, 30, 6000)
    pts = np.c_[a, np.zeros_like(a)]
    _, v = L.project(pts, (0.0, 0.0, 0.0, 0.0, 0.0), max_dist=1e4)
    _, v2 = L.project(pts + np.array([0.0, 0.01]), (0.0, 0.0, 0.0, 0.0, 0.0), max_dist=1e4)
    u1, _ = L.project(pts, (0.0, 0.0, 0.0, 0.0, 0.0), max_dist=1e4)
    u2, _ = L.project(pts + np.array([0.0, 0.01]), (0.0, 0.0, 0.0, 0.0, 0.0), max_dist=1e4)
    px_per_cm = np.abs(u2 - u1)                                          # pixels per cm sideways at that distance
    out = {}
    for r in ROWS:
        i = np.nanargmin(np.abs(v - (r + L.CROP)))
        out[r] = 0.01 / px_per_cm[i]                                     # metres per pixel
    return out


def runs(row):
    d = np.diff(np.r_[0, row.astype(np.int8), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def picture_stats(img, cls):
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    road = cls == 1
    lap = np.abs(cv2.Laplacian(grey, cv2.CV_32F))
    return dict(brightness=float(grey.mean()), contrast=float(grey.std()), saturation=float(hsv[..., 1].mean()),
                road_share=float((cls > 0).mean()),
                road_sharpness=float(lap[road].mean()) if road.sum() > 500 else np.nan)


def main():
    mpp = metres_per_px()
    rows = []
    for t in TRACKS:
        for s in sorted(glob.glob(os.path.join(CM, "recordings_v5", t, "*", "clean_00*")))[:6]:
            fr = pd.read_csv(os.path.join(s, "frames.csv"), usecols=["frame", "image", "xi", "kappa_track_0.5"])
            z = np.load(os.path.join(s, "masks5.npz"))
            idx = {int(f): k for k, f in enumerate(z["frame"])}
            ok = fr[(fr.xi.abs() < 0.04) & (fr["kappa_track_0.5"].abs() < 0.05) & fr.frame.isin(idx)]
            for _, r in ok.iloc[::15].iterrows():
                cls = z["cls"][idx[int(r.frame)]]
                img = cv2.imread(os.path.join(s, "images", r.image))[L.CROP:, :, ::-1]
                d = dict(source=t, **picture_stats(img, cls))
                for y in ROWS:
                    w = [x for x in runs((cls[y] == 2) | (cls[y] == 3)) if x >= 2]
                    d[f"line_cm_{y}"] = 100 * float(np.median(w)) * mpp[y] if w else np.nan
                rows.append(d)
    import loops
    for p in sorted(glob.glob(os.path.join(V6, "roads", "view_loop_v6_*.png"))):
        name = os.path.basename(p)[5:-4]
        pic = cv2.imread(p)
        if pic is None or pic.shape[1] < 3 * 384 or not os.path.exists(os.path.join(L.DATA, f"nodes_{name}.npz")):
            continue
        spec = json.load(open(os.path.join(DRIVER, "simdata", "loops", f"{name}.lines.json")))
        nodes = np.load(os.path.join(L.DATA, f"nodes_{name}.npz"))["nodes"]
        g = L.road(name)
        whites = [x for x in g["lines"] if x["kind"] in ("left", "right")]
        for j, frac in enumerate((0.0, 1 / 3, 2 / 3)):
            i = int(frac * len(nodes))
            dd = nodes[(i + 2) % len(nodes)] - nodes[i - 2]
            left = np.array([-dd[1], dd[0]]) / np.hypot(*dd)
            c = nodes[i] + loops.GEOMETRY["offset"] * left
            cls = L.mask(g, (c[0], c[1], np.arctan2(dd[1], dd[0]), 0.0, 0.0))
            img = pic[L.CROP:, 384 * j:384 * (j + 1), ::-1]
            d = dict(source="v6 roads", road=name, **picture_stats(img, cls),
                     road_w=spec.get("road_w", 1.0), painted_cm=100 * float(np.mean([x["w"] for x in whites])))
            rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "track_vs_generated.csv"), index=False)
    cols = ["brightness", "contrast", "saturation", "road_share", "road_sharpness", "line_cm_200", "line_cm_240",
            "painted_cm"]
    print(df.groupby("source")[[c for c in cols if c in df]].median().round(2).to_string())
    v6 = df[df.source == "v6 roads"]
    print("\nv6 painted line width (cm): min %.1f median %.1f max %.1f" % (v6.painted_cm.min(), v6.painted_cm.median(),
                                                                         v6.painted_cm.max()))
    print("v6 road width (m):", v6.groupby("road").road_w.first().value_counts().sort_index().to_dict())


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(DRIVER, "expert"))
    main()
