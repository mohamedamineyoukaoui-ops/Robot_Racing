"""Which v6 roads have a white / near-white ground (2026-11-28: "I don't want them")? Measured as the camera
saw it, BEFORE the ground darkening of 2026-11-28: the road pictures (project/v6/roads/view_<road>.png, 3 car
camera pictures each; for the 6 roads re-pictured after the darkening, the kept "before" copies), on the ground
pixels only (geometry mask class 0 = outside the road, below the horizon row), median grey level and saturation.
    py -3.13 project/v6/research/ground_whiteness.py [before_dir]  -> ground_whiteness.csv + summary
"""
import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
DRIVER = os.path.dirname(os.path.dirname(V6))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
sys.path.insert(0, V6)
import lines_v6 as L  # noqa: E402

HORIZON = 162                                                            # full-picture row (research/horizon_band.py)


def main():
    import loops
    before = sys.argv[1] if len(sys.argv) > 1 else None
    rows = []
    for p in sorted(glob.glob(os.path.join(V6, "roads", "view_loop_v6_*.png"))):
        name = os.path.basename(p)[5:-4]
        if before and os.path.exists(os.path.join(before, os.path.basename(p))):
            p = os.path.join(before, os.path.basename(p))
        pic = cv2.imread(p)
        if pic is None or pic.shape[1] < 3 * 384 or not os.path.exists(os.path.join(L.DATA, f"nodes_{name}.npz")):
            continue
        nodes = np.load(os.path.join(L.DATA, f"nodes_{name}.npz"))["nodes"]
        g = L.road(name)
        grey, sat = [], []
        for j, frac in enumerate((0.0, 1 / 3, 2 / 3)):
            i = int(frac * len(nodes))
            d = nodes[(i + 2) % len(nodes)] - nodes[i - 2]
            left = np.array([-d[1], d[0]]) / np.hypot(*d)
            c = nodes[i] + loops.GEOMETRY["offset"] * left
            cls = L.mask(g, (c[0], c[1], np.arctan2(d[1], d[0]), 0.0, 0.0), crop=False)
            img = pic[:, 384 * j:384 * (j + 1)]
            ground = cls == 0
            ground[:HORIZON + 3] = False
            if ground.sum() < 200:
                continue
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            grey.append(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[ground]))
            sat.append(np.median(hsv[..., 1][ground]))
        if grey:
            rows.append(dict(road=name, ground_grey=float(np.median(grey)), ground_sat=float(np.median(sat))))
    df = pd.DataFrame(rows).sort_values("ground_grey", ascending=False)
    df.to_csv(os.path.join(HERE, "ground_whiteness.csv"), index=False)
    print(df.head(20).round(0).to_string(index=False))
    for t in (170, 185, 200):
        m = (df.ground_grey >= t) & (df.ground_sat < 60)
        print(f"grey >= {t} and pale (saturation < 60): {int(m.sum())} roads")


if __name__ == "__main__":
    main()
