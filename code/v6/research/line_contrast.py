"""Investigation 1b: how visible are the painted lines? Per picture, using the truth masks of look_gap.py:
  contrast = median brightness of the white-line pixels - median brightness of the road pixels next to them
  (grey levels 0-255; road pixels = road class within 6 px of a white line), and the share of white-line pixels
  clearly brighter than that road (by >= 30 grey levels). Also how streaky the floor is: the ratio of the
  brightness change across the road (left-right) to along it (up-down) on road pixels (1 = no direction).
    py -3.13 project/v6/research/line_contrast.py -> line_contrast.csv, summary printed
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import look_gap as G  # noqa: E402


def measure(img, cls):
    grey = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    white = (cls == 2) | (cls == 3)
    road = cls == 1
    near = cv2.dilate(white.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    side = road & near
    if white.sum() < 30 or side.sum() < 30:
        return np.nan, np.nan, np.nan
    ref = np.median(grey[side])
    contrast = np.median(grey[white]) - ref
    clear = float((grey[white] >= ref + 30).mean())
    gx = np.abs(np.diff(grey, axis=1))[road[:, 1:] & road[:, :-1]].mean()
    gy = np.abs(np.diff(grey, axis=0))[road[1:] & road[:-1]].mean()
    return contrast, clear, gx / max(gy, 1e-3)


def main():
    sys.path.insert(0, os.path.join(G.DRIVER, "expert"))
    rows = []
    for t in G.TRACKS:
        rows += [r for r in G.known(t) if r["kind"] == "clean"]
    rows += G.new_roads()
    res = []
    for r in rows:
        c, cl, st = measure(r["img"], r["cls"])
        res.append(dict(group="v6 roads" if r["kind"] == "v6" else r["where"], where=r["where"], contrast=c,
                        clear_share=cl, streak=st))
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(HERE, "line_contrast.csv"), index=False)
    s = df.groupby("group")[["contrast", "clear_share", "streak"]].median()
    s["pictures"] = df.groupby("group").size()
    print(s.round(2).to_string())
    v6 = df[df.group == "v6 roads"].groupby("where")[["contrast", "clear_share"]].median()
    print("\nv6 roads: share with median contrast < 30:", round(float((v6.contrast < 30).mean()), 2),
          " < 15:", round(float((v6.contrast < 15).mean()), 2))
    print("lowest 12:\n", v6.sort_values("contrast").head(12).round(1).to_string())


if __name__ == "__main__":
    main()
