"""Investigation 1d: how thick do the white lines look in the camera, tracks vs v6 roads? Per picture, in the truth
mask, the width in pixels of each white-line run crossing picture rows 230 (near), 160 and 100 (far) of the cropped
picture. Track masks come from v5's detector (real paint), v6 from geometry (the painted width).
    py -3.13 project/v6/research/line_width.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import look_gap as G  # noqa: E402

ROWS = (230, 160, 100)


def runs(row):
    """lengths of the runs of True in a 1-D array"""
    d = np.diff(np.r_[0, row.astype(np.int8), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def main():
    sys.path.insert(0, os.path.join(G.DRIVER, "expert"))
    rows = []
    for t in G.TRACKS:
        rows += [r for r in G.known(t) if r["kind"] == "clean"]
    rows += G.new_roads()
    res = []
    for r in rows:
        white = (r["cls"] == 2) | (r["cls"] == 3)
        for y in ROWS:
            for w in runs(white[y]):
                if w >= 2:
                    res.append(dict(group="v6 roads" if r["kind"] == "v6" else r["where"], row=y, px=w))
    df = pd.DataFrame(res)
    print(df.pivot_table(index="group", columns="row", values="px", aggfunc="median").round(1).to_string())


if __name__ == "__main__":
    main()
