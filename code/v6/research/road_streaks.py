"""Road surfaces with LINE-LIKE streaks (2026-11-28: pale planks look like white lines and can harm the
model). In each road's texture (rows = across the road, columns = along it), averaging along the road keeps only the
stripes that run WITH the road (random grain averages out); between the white lines, away from every painted line,
the brightest stripe above the surface's median is compared with the white lines' own contrast:
    streak ratio = (99th percentile of the across-profile - its median) / (white line - median)
1 = a stripe as bright as the lines. Also the surface kind (from make_looks' log line, if found).
    py -3.13 project/v6/research/road_streaks.py  -> road_streaks.csv, worst roads printed
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LOOPS = os.path.join(DRIVER, "simdata", "loops")


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(LOOPS, "loop_v6_*.lines.json"))):
        name = os.path.basename(p)[:-len(".lines.json")]
        spec = json.load(open(p))
        st = dict(ln.split("=", 1) for ln in open(os.path.join(LOOPS, f"{name}.style.txt")).read().splitlines()
                  if ln.startswith("road_texture="))
        tex = np.asarray(Image.open(st["road_texture"]).convert("L")).astype(float)
        prof = tex.mean(1)                                               # along the road averaged: per texture row
        whites = [L for L in spec["lines"] if L["kind"] in ("left", "right")]
        lo = int(min(L["row"] for L in whites)) + 1
        hi = int(max(L["row"] for L in whites))
        keep = np.zeros(len(prof), bool)
        keep[lo:hi] = True
        for L in spec["lines"]:                                          # away from every painted line (+- 2 widths)
            w = max(L["width_px"], 2)
            keep[max(int(L["row"] - 2 * w), 0):int(L["row"] + 2 * w) + 1] = False
        surf = prof[keep]
        med = np.median(surf)
        line = np.mean([prof[int(L["row"] - L["width_px"] / 4):int(L["row"] + L["width_px"] / 4) + 1].mean()
                        for L in whites])
        ratio = (np.percentile(surf, 99) - med) / max(line - med, 1.0)
        rows.append(dict(road=name, streak_ratio=round(float(ratio), 2), surface_median=round(float(med)),
                         line=round(float(line))))
    df = pd.DataFrame(rows).sort_values("streak_ratio", ascending=False)
    df.to_csv(os.path.join(HERE, "road_streaks.csv"), index=False)
    print(df.head(25).to_string(index=False))
    for t in (0.3, 0.4, 0.5):
        print(f"streak ratio >= {t}: {int((df.streak_ratio >= t).sum())} roads")


if __name__ == "__main__":
    main()
