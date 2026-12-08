"""Can the v5 "5-class" picture mask be made from geometry alone? (docs/v5/2_targets.md, line mask)
Classes per pixel: 0 outside the road, 1 road surface, 2 left edge line, 3 right edge line, 4 yellow centre line.
Built from the car's recorded pose + the track's measured lines + the fitted camera model (camera.py), then checked
against the real pictures: the colour detector's white pixels (detect.white) vs the geometry's edge-line strips.
    py -3.13 lines/mask5_demo.py   -> docs/img/v5_mask5_demo.png, printed agreement per track
"""
import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import camera as K                                                    # noqa: E402
import detect as D                                                    # noqa: E402

TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]
COL = np.array([[0, 0, 0], [90, 90, 90], [255, 60, 60], [60, 120, 255], [255, 220, 0]], np.uint8)


def strip(pl, half):
    d = np.diff(np.vstack([pl, pl[:1]]), axis=0)
    nrm = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    return pl + nrm * half, pl - nrm * half


def fill_band(m, A, B, ps, val):
    """fill the ground band between two parallel polylines A and B (world) with `val`"""
    uA, vA, _ = K.project(A, ps)
    uB, vB, _ = K.project(B, ps)
    for i in range(len(A) - 1):
        q = np.array([[uA[i], vA[i]], [uA[i + 1], vA[i + 1]], [uB[i + 1], vB[i + 1]], [uB[i], vB[i]]])
        if np.isfinite(q).all() and np.abs(q).max() < 5000:
            cv2.fillConvexPoly(m, np.round(q * 4).astype(np.int32), int(val), shift=2)


def mask5(scene, ps):
    tr = K.track(scene)
    m = np.zeros((K.SIZE, K.SIZE), np.uint8)
    wl, wr = max(K.LINES[scene]["white"]), min(K.LINES[scene]["white"])
    w = K.CAM.get("width", 0.105)
    L, R = tr.c + wl * tr.nrm, tr.c + wr * tr.nrm
    fill_band(m, L, R, ps, 1)                                          # road surface between the edge lines
    for pl, val in ((L, 2), (R, 3)):
        a, b = strip(pl, w / 2)
        fill_band(m, a, b, ps, val)
    for n in K.LINES[scene].get("yellow", []):
        a, b = strip(tr.c + n * tr.nrm, w / 2)
        fill_band(m, a, b, ps, 4)
    return m[K.CROP:]


def mask5_picture(rgb, scene, ps):
    """the v5 mask: line pixels from the PICTURE (v4's line target + the yellow detector inside its geometry band),
    each assigned to the nearest geometry line (left / right / yellow); road = between the detected left and right
    lines row by row, the geometry filling rows where the picture shows no line."""
    g = mask5(scene, ps)                                               # geometry layout
    white = D.line_target(rgb, scene, ps).astype(bool)                 # v4's accurate line pixels
    ybandg = cv2.dilate((g == 4).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    yel = D.yellow(rgb, scene).astype(bool) & ybandg if (g == 4).any() else np.zeros_like(white)
    dist = []
    for c in (2, 3):                                                   # distance of every pixel to each geometry line
        src = (g == c).astype(np.uint8)
        dist.append(cv2.distanceTransform(1 - src, cv2.DIST_L2, 3) if src.any() else np.full(g.shape, 1e9, np.float32))
    out = np.zeros_like(g)
    road_g = (g >= 1)
    H, W = g.shape
    side = np.where(dist[0] <= dist[1], 2, 3)
    Lb, Rb = np.full(H, np.nan), np.full(H, np.nan)                    # road edges per row: the detected lines first
    gl, gr = np.full(H, np.nan), np.full(H, np.nan)
    for y in range(H):
        lw = np.nonzero(white[y] & (side[y] == 2))[0]
        rw = np.nonzero(white[y] & (side[y] == 3))[0]
        if len(lw):
            Lb[y] = lw.min()
        if len(rw):
            Rb[y] = rw.max()
        cols = np.nonzero(road_g[y])[0]
        if len(cols):
            gl[y], gr[y] = cols.min(), cols.max()
    top = np.nonzero(np.isfinite(gl) | np.isfinite(Lb) | np.isfinite(Rb))[0]
    if not len(top):
        return out, white
    y0 = top.min()                                                      # the horizon of the road

    def complete(b, gb):
        """a road edge per row: detected where seen; elsewhere continued from the nearest detected rows (a straight
        fit of the closest 20, the lines are nearly straight in a picture row-wise), then the geometry far up"""
        ys = np.arange(H)
        known = np.isfinite(b)
        res = b.copy()
        if known.sum() >= 6:
            ky = ys[known]
            for y in ys[~known & (ys >= y0)]:
                near = ky[np.argsort(np.abs(ky - y))[:20]]
                a, c = np.polyfit(near, b[near], 1)
                res[y] = a * y + c
        elif known.any():
            res[~known] = np.nan
        miss = ~np.isfinite(res) & (ys >= y0)
        res[miss] = gb[miss]
        res = np.where(ys < y0, np.nan, res)
        ok = np.isfinite(res)                                           # smooth over 7 rows
        if ok.sum() > 7:
            k = np.ones(7) / 7
            sm = np.convolve(np.where(ok, res, 0), k, "same") / np.maximum(np.convolve(ok.astype(float), k, "same"), 1e-6)
            res = np.where(ok, sm, np.nan)
        return res
    L = complete(Lb, gl)
    R = complete(Rb, gr)
    for y in range(y0, H):
        lo = 0 if not np.isfinite(L[y]) else int(np.clip(round(L[y]), 0, W - 1))
        hi = W - 1 if not np.isfinite(R[y]) else int(np.clip(round(R[y]), 0, W - 1))
        if not np.isfinite(L[y]) and not np.isfinite(R[y]):
            continue
        if hi > lo:
            out[y, lo:hi + 1] = 1
    out[white & (side == 2)] = 2
    out[white & (side == 3)] = 3
    out[yel & ~white] = 4
    return out, white


def main():
    rows, stats = [], []
    rng = np.random.default_rng(3)
    for sc in TRACKS:
        fs = sorted(glob.glob(os.path.join(CM, "recordings_v5", sc, "best", "clean_000", "frames.csv")))
        if not fs:
            continue
        d = pd.read_csv(fs[0])
        idx = rng.choice(np.arange(20, len(d) - 5), 40, replace=False)
        prec, rec = [], []
        for k, i in enumerate(idx):
            r = d.iloc[i]
            img = cv2.imread(os.path.join(os.path.dirname(fs[0]), "images", r.image))
            if img is None:
                continue
            rgb = img[K.CROP:, :, ::-1]
            m = mask5(sc, K.pose_at(d, i))
            det = D.white(rgb, sc).astype(bool)                       # colour detector: white paint pixels
            geo = (m == 2) | (m == 3)
            near = cv2.dilate(geo.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            near_det = cv2.dilate(det.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            if det.sum() > 50 and geo.sum() > 50:
                prec.append((det & near).sum() / det.sum())           # detected paint that geometry explains
                rec.append((geo & near_det).sum() / geo.sum())        # geometry lines that the picture confirms
            if k < 3:
                m2, wt = mask5_picture(rgb, sc, K.pose_at(d, i))
                over = (0.55 * rgb + 0.45 * COL[m2]).astype(np.uint8)
                rows.append(np.hstack([rgb, np.repeat(wt[..., None] * 255, 3, 2).astype(np.uint8), COL[m2], over]))
        stats.append((sc, len(prec), np.mean(prec), np.mean(rec)))
        print(f"{sc:<20} {len(prec)} frames: detected white paint explained by the geometry {np.mean(prec) * 100:.0f}%, "
              f"geometry edge lines seen in the picture {np.mean(rec) * 100:.0f}%", flush=True)
    sheet = np.vstack(rows)
    out = os.path.join(CM, "docs", "img", "v5_mask5_picture.png")
    cv2.imwrite(out, cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2))[:, :, ::-1])
    print("->", out)


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00100000)
    main()
