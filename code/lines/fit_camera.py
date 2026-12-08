"""Fit the camera so the projected white lines of roboracingleague_1 fall on the white pixels.
Free: height, forward offset, time offset image vs telemetry (lag), heading bias, lateral offset.
Fixed: tilt 30, fov 150, image centre (192, 192): the simulator's own settings (a free fit lands on them anyway).

    py -3.13 lines/fit_camera.py   -> lines/camera.json
"""
import json
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize

import camera as K

SCENE = "roboracingleague_1"
FREE = ["h", "fwd", "lag", "yaw", "lat"]


def whiteness(rgb):
    """Thin bright grey structures: min channel minus its local median (top-hat), smoothed for a smooth fit."""
    m = rgb.min(2).astype(np.float32)
    th = np.clip(m - cv2.medianBlur(m.astype(np.uint8), 31).astype(np.float32), 0, None)
    return cv2.GaussianBlur(th, (0, 0), 2.0)


def samples(scene=SCENE, n=100, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for ses in ["clean_000", "clean_001", "noise_000", "noise_003", "fast_000"]:
        d = pd.read_csv(os.path.join(K.REC, scene, ses, "frames.csv"))
        ok = np.flatnonzero((d.speed > 1.0).to_numpy())
        for i in rng.choice(ok, n // 5, replace=False):
            rgb = np.asarray(Image.open(os.path.join(K.REC, scene, ses, "images", d.image[i])).convert("RGB"))
            out.append((d, int(i), whiteness(rgb)))
    return out


def score(p, data, pls, base):
    cam = dict(base, **dict(zip(FREE, p)))
    tot, n = 0.0, 0
    for d, i, w in data:
        ps = K.pose_at(d, i, cam["lag"])
        for pl in pls:
            u, v, z = K.project(pl, ps, cam, max_dist=2.5)
            ok = np.isfinite(u) & (u >= 0) & (u < 383) & (v >= K.CROP) & (v < 383)
            if ok.sum() < 5:
                continue
            tot += cv2.remap(w, u[ok].astype(np.float32)[None], v[ok].astype(np.float32)[None],
                             cv2.INTER_LINEAR).mean()
            n += 1
    return -tot / max(n, 1)


def fit_width(data, cam, scene=SCENE):
    """Line width: the strip width whose mask best matches the bright pixels (IoU)."""
    best = None
    for wdt in np.arange(0.03, 0.11, 0.005):
        iou = []
        for d, i, w in data[:40]:
            m = K.line_mask(scene, K.pose_at(d, i, cam["lag"]), width=wdt, cam=cam)
            b = w[K.CROP:] > 25
            iou.append((m & b).sum() / max((m | b).sum(), 1))
        if best is None or np.mean(iou) > best[1]:
            best = (wdt, np.mean(iou))
    return best


if __name__ == "__main__":
    data = samples()
    pls = K.polylines(SCENE)
    base = dict(h=0.1973, fwd=0.2315, tilt=30.0, fov=150.0, cx=192.0, cy=192.0, lag=0.0, yaw=0.0, lat=0.0)
    print("start", -score([base[k] for k in FREE], data, pls, base))
    best = None
    for lag0 in (-0.05, 0.0, 0.05):
        for yaw0 in (-1.0, 1.0):
            r = minimize(score, [0.1973, 0.2315, lag0, yaw0, 0.0], args=(data, pls, base), method="Nelder-Mead",
                         options=dict(maxiter=1500, xatol=1e-4, fatol=1e-3))
            print(f"lag0 {lag0} yaw0 {yaw0}: {-r.fun:.2f}  {dict(zip(FREE, np.round(r.x, 4)))}", flush=True)
            if best is None or r.fun < best.fun:
                best = r
    cam = dict(base, **dict(zip(FREE, best.x)))
    cam["width"], iou = fit_width(data, cam)
    print("width", cam["width"], "IoU", round(iou, 3))
    json.dump({k: round(float(v), 4) for k, v in cam.items()}, open(os.path.join(K.HERE, "camera.json"), "w"),
              indent=1)
    print("fitted", {k: round(float(v), 4) for k, v in cam.items()})
