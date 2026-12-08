"""Where are the cones? Red blobs in the recorded images -> their base pixel -> ground point through the camera
model (camera.py) -> metres from the track centre, compared with the white lines.

    py -3.13 lines/cones.py [out_dir]
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import camera as K

PAINT = {"roboracingleague_1": 0.50, "generated_track": 0.50, "warren": 0.50, "warehouse": 0.87,
         "mini_monaco": 0.50}


def ground(u, v, ps, cam=None):
    """Full-image pixel -> world ground point (x, y), or None above the horizon."""
    c = cam or K.CAM
    x, y, hd, pitch, roll = ps
    hd = hd + np.radians(c.get("yaw", 0.0))
    f = (K.SIZE / 2) / np.tan(np.radians(c["fov"] / 2))
    th = np.radians(c["tilt"] - pitch)
    zc, upc = np.array([np.cos(th), 0, -np.sin(th)]), np.array([np.sin(th), 0, np.cos(th)])
    d = zc + (u - c["cx"]) / f * np.array([0, -1, 0]) - (v - c["cy"]) / f * upc
    if d[2] >= -1e-3:
        return None
    lam = c["h"] / -d[2]
    a, b = lam * d[0], lam * d[1]
    fwd = np.array([np.cos(hd), np.sin(hd)])
    left = np.array([-fwd[1], fwd[0]])
    return np.array([x, y]) + c["fwd"] * fwd + c.get("lat", 0) * left + a * fwd + b * left


def cone_bases(rgb):
    """Red blobs -> (u, v) of the lowest point of each (full-image coordinates)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h <= 8) | (h >= 172)) & (sat > 90) & (val > 70)            # true red only: yellow / orange lines are 15-30
    n, lab, st, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    out = []
    for k in range(1, n):
        x, y, w, h, area = st[k]
        if area < 25 or y + h >= rgb.shape[0] - 1 or x == 0 or x + w >= rgb.shape[1]:
            continue                                                    # tiny, or cut by the image border
        ys, xs = np.nonzero(lab == k)
        bottom = ys.max()
        out.append((float(np.median(xs[ys >= bottom - 2])), float(bottom) + 0.5))
    return out


if __name__ == "__main__":
    res = []
    for tr in PAINT:
        tk = K.track(tr)
        for ses in ["clean_000", "clean_001", "clean_002"]:
            p = os.path.join(K.REC, tr, ses)
            if not os.path.isdir(p):
                continue
            d = pd.read_csv(os.path.join(p, "frames.csv"))
            for i in range(0, len(d), 5):
                ps = K.pose_at(d, i)
                rgb = np.asarray(Image.open(os.path.join(p, "images", d.image[i])).convert("RGB"))
                for u, v in cone_bases(rgb):
                    g = ground(u, v, ps)
                    if g is None:
                        continue
                    car = np.array(ps[:2])
                    dist = np.hypot(*(g - car))
                    if dist > 2.5:                                       # far away: the base pixel is too uncertain
                        continue
                    _, j = tk.tree.query(g)
                    n = float((g - tk.c[j]) @ tk.nrm[j])
                    res.append(dict(track=tr, s=round(float(tk.s[j]), 1), n=round(n, 2), dist=round(dist, 2), img=os.path.join(p, "images", d.image[i]), u=u, v=v))
    r = pd.DataFrame(res)
    r.to_csv(os.path.join(K.HERE, "cones.csv"), index=False)
    for tr, g in r.groupby("track"):
        inside = g[g.n.abs() < PAINT[tr]]
        print(f"{tr:20s} cone sightings {len(g):4d}   inside the white lines (|n| < {PAINT[tr]}): {len(inside):3d}  "
              f"|n| median {g.n.abs().median():.2f}, min {g.n.abs().min():.2f}")
        if len(inside):
            print("      inside at s (m):", sorted(set(inside.s.round(0))), " n:", sorted(set(inside.n.round(1))))
