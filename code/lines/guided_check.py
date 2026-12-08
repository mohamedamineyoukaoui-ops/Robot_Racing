"""Sheets and numbers for the geometry-guided detector (detect.white_guided): red = found by the normal detector,
green = added inside the search band (cyan outline).

    py -3.13 lines/guided_check.py <out_dir>
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import camera as K
import check as Ch
import detect as D

EXTRA = {"generated_track": [("noise_001", 112), ("clean_001", 279), ("noise_004", 146)],
         "mini_monaco": [("noise_007", 428), ("start_000", 157), ("start_000", 14)],
         "warren": [], "warehouse": [("noise_001", 167)], "roboracingleague_1": []}


def frame(scene, ses, f):
    d = pd.read_csv(os.path.join(K.REC, scene, ses, "frames.csv"))
    i = int(np.flatnonzero(d.frame.to_numpy() == f)[0])
    rgb = np.asarray(Image.open(os.path.join(K.REC, scene, ses, "images", d.image[i])).convert("RGB"))[K.CROP:]
    return f"{ses}/{d.image[i]}", rgb, K.pose_at(d, i)


def tile(name, rgb, ps, scene):
    m, info = D.white_guided(rgb, scene, ps, debug=True)
    im = rgb.copy()
    im[info["base"]] = [255, 40, 40]
    im[info["added"]] = [40, 230, 60]
    cs, _ = cv2.findContours(info["band"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, cs, -1, (0, 255, 255), 1)
    both = np.hstack([rgb, im])
    cv2.putText(both, name, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return both, info


if __name__ == "__main__":
    out = sys.argv[1]
    for scene in K.LINES:
        fr = [frame(scene, s, f) for s, f in EXTRA[scene]]
        seen = {n for n, _, _ in fr}
        fr += [x for x in Ch.frames(scene, 60, seed=7) if x[0] not in seen]
        base = added = 0
        tiles = []
        for k, (name, rgb, ps) in enumerate(fr):
            t, info = tile(name, rgb, ps, scene)
            base += info["base"].sum()
            added += info["added"].sum()
            if k < 8:
                tiles.append(t)
        print(f"{scene:20s} line pixels: normal {base:7d}, added by the search band {added:6d} "
              f"(+{100 * added / max(base, 1):.0f} %)", flush=True)
        rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - 1, 2)]
        Image.fromarray(np.vstack(rows)).save(os.path.join(out, f"lines_guided_{scene}.png"))
