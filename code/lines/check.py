"""Check the colour detector against the geometry referee on every track.

  precision: share of detected pixels that lie near a real painted white line (projected band, +-TOL px)
  coverage:  share of the projected white lines (within 2.5 m of the camera) that have a detection nearby
Writes a visual sheet per track: detection in red, the referee band in cyan.

    py -3.13 lines/check.py <out_dir> [n_frames] [tracks...]
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import camera as K
import detect as D

TOL = 12
SESSIONS = ["clean_000", "clean_001", "noise_001", "noise_004", "noise_007", "fast_000", "fast_002", "start_000",
            "edge_001"]


def frames(scene, n, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    ses = [s for s in SESSIONS if os.path.isdir(os.path.join(K.REC, scene, s))]
    for k in range(n):
        s = ses[k % len(ses)]
        d = pd.read_csv(os.path.join(K.REC, scene, s, "frames.csv"))
        c = pd.read_csv(os.path.join(K.REC, scene, s, "clean.csv")).fillna("")
        ok = np.flatnonzero(((d.speed > 0.3) & (c.reason == "")).to_numpy())
        i = int(rng.choice(ok))
        rgb = np.asarray(Image.open(os.path.join(K.REC, scene, s, "images", d.image[i])).convert("RGB"))[K.CROP:]
        out.append((f"{s}/{d.image[i]}", rgb, K.pose_at(d, i)))
    return out


def referee(scene, ps):
    band = K.line_mask(scene, ps, "white", width=0.05)
    centre = K.line_mask(scene, ps, "white", width=0.01)
    near = cv2.dilate(band.astype(np.uint8), np.ones((2 * TOL + 1, 2 * TOL + 1), np.uint8)).astype(bool)
    return band, centre, near


def evaluate(scene, fr):
    tp = fp = cov = tot = 0
    for _, rgb, ps in fr:
        m = D.white(rgb, scene)
        band, centre, near = referee(scene, ps)
        centre[:D.params(scene)["horizon"]] = False
        tp += (m & near).sum()
        fp += (m & ~near).sum()
        if centre.any():
            dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
            cov += (dist[centre] <= TOL).sum()
            tot += centre.sum()
    return tp / max(tp + fp, 1), cov / max(tot, 1)


def sheet(scene, fr, path):
    tiles = []
    for name, rgb, ps in fr:
        m = D.white(rgb, scene)
        band, _, _ = referee(scene, ps)
        im = rgb.copy()
        im[m] = [255, 40, 40]
        cs, _ = cv2.findContours(band.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, (0, 255, 255), 1)
        cv2.line(im, (0, D.params(scene)["horizon"]), (383, D.params(scene)["horizon"]), (255, 255, 0), 1)
        both = np.hstack([rgb, im])
        cv2.putText(both, name, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(both)
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - 1, 2)]
    Image.fromarray(np.vstack(rows)).save(path)


if __name__ == "__main__":
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    tracks = sys.argv[3:] or list(K.LINES)
    for tr in tracks:
        fr = frames(tr, n)
        prec, cov = evaluate(tr, fr)
        print(f"{tr:20s} precision {prec * 100:5.1f} %   coverage {cov * 100:5.1f} %", flush=True)
        sheet(tr, fr[:8], os.path.join(out, f"detect_{tr}.png"))
