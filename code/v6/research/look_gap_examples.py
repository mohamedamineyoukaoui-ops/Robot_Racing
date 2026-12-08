"""Pictures for investigation 1: camera picture | truth (token grid) | v5.1's mask, for a few v6 roads and tracks.
    py -3.13 project/v6/research/look_gap_examples.py  -> docs/img/v6_look_gap_examples.png"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import look_gap as G  # noqa: E402

COL = np.array([[30, 30, 30], [90, 90, 90], [255, 80, 80], [80, 160, 255], [255, 220, 0]], np.uint8)  # RGB


def paint(img, t):
    """the picture darkened, each token's class colour on top (half transparent)"""
    big = cv2.resize(COL[t], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return (0.45 * img + 0.55 * big).astype(np.uint8)


def main():
    import pandas as pd
    sys.path.insert(0, os.path.join(G.DRIVER, "expert"))
    net, *_ = G.load_net()
    rows = G.new_roads()
    df = pd.read_csv(G.OUT.replace(".json", ".csv"))
    v6 = df[df.kind == "v6"].reset_index(drop=True)
    pick = [int(i) for i in np.linspace(0, len(rows) - 1, 5)]
    known = []
    for t in ("warren", "roboracingleague_1"):
        known += G.known(t)[:1]
    sel = [rows[i] for i in pick] + known
    imgs = np.stack([np.ascontiguousarray(r["img"]) for r in sel])
    pm, _ = G.run(net, imgs)
    truth = G.tok(np.stack([r["cls"] for r in sel]))
    out = []
    for r, p, t in zip(sel, pm, truth):
        row = np.concatenate([r["img"], paint(r["img"], t), paint(r["img"], p)], 1)
        row = np.ascontiguousarray(row[..., ::-1])
        cv2.putText(row, f"{r['where']}  |  truth  |  v5.1", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out.append(cv2.resize(row, None, fx=0.6, fy=0.6))
    dst = os.path.join(G.CM, "docs", "img", "v6_look_gap_examples.png")
    cv2.imwrite(dst, np.concatenate(out, 0))
    print(dst, "v6 rows used:", len(v6))


if __name__ == "__main__":
    main()
