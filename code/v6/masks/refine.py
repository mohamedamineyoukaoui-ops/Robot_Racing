"""v6 picture masks, geometry + picture (2026-12-04, the operator: "make the masks on the PC ... develop the approach on a
small portion until it is perfect"). v5 needed the picture because its track geometry was a few cm off; v6's
geometry is exact (our roads) and the remaining error (~2 px, docs/v6/v6_builder.md A) is the camera pose of each
frame. So: keep the geometry (line widths, dashes, which side, hidden parts) and let the PICTURE fine-tune the
camera pose of this frame (heading dpsi, sideways dlat, forward dfwd) until the predicted white lines sit on the
painted ones; then draw the mask at that pose (lines_v6.mask).

Score of a pose: the paint contrast (a ridge detector: darkest colour channel minus the brighter of its two sides at
the line's width there, as v5's detect.ridge) sampled at points along the predicted line centres, near and far.
Frames where too few line points show paint keep the global correction (CAM_FIX) instead of a per-frame fit.
"""
import os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lines_v6 as L                                                     # noqa: E402

CAM_FIX = dict(dyaw=0.5, dlat=-0.01)        # deg, m: global correction found by camera_search.py (2026-12-04)
D_PSI = np.radians(np.arange(-1.2, 1.21, 0.1))                           # per-frame search around CAM_FIX
D_LAT = np.arange(-0.02, 0.0201, 0.0025)
D_FWD = np.array([-0.02, 0.0, 0.02])
MIN_POINTS = 40                                                          # line points with visible paint needed
F = (L.SIZE / 2) / np.tan(np.radians(L.CAM["fov"] / 2))


def width_px():
    """per cropped row: a 4.6 cm line's width in px (the camera model, flat ground)"""
    c = L.CAM
    v = np.arange(L.CROP, L.SIZE) + 0.0
    k = (c["cy"] - v) / F
    th = np.radians(c["tilt"])
    den = np.sin(th) - k * np.cos(th)
    a = np.where(den > 1e-6, c["h"] * (np.cos(th) + k * np.sin(th)) / np.maximum(den, 1e-6), np.inf)
    z = a * np.cos(th) + c["h"] * np.sin(th)
    return np.where(np.isfinite(z), F * 0.046 / z, 0.0)


W_ROW = width_px()


def ridge(grey):
    """paint contrast per pixel: value minus the brighter of its two horizontal / diagonal side samples at the line's
    width (+2 px) at that row; > 0 on a bright stripe"""
    d = np.clip(np.round(W_ROW + 2), 3, 80).astype(int)
    h, w = grey.shape
    pad = int(d.max()) + 1
    p = cv2.copyMakeBorder(grey, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    rows = np.arange(h)[:, None] + pad
    cols = np.arange(w)[None, :] + pad
    best = np.full((h, w), -255.0, np.float32)
    for dy, dx in ((0, 1), (1, 1), (1, -1)):
        k = np.where(dy and dx, np.round(d / np.sqrt(2)).astype(int), d)[:, None]
        best = np.maximum(best, grey - np.maximum(p[rows + dy * k, cols + dx * k], p[rows - dy * k, cols - dx * k]))
    return best


def line_points(g, ps, kinds=("left", "right"), step=0.05, ahead=12.0):
    """ground points (m) along the centres of the road's white lines, within `ahead` m of the car"""
    c, lf, n = g["centre"], g["left"], g["n"]
    x, y = ps[0], ps[1]
    out = []
    for ln in g["lines"]:
        if ln["kind"] not in kinds:
            continue
        pts = c + ln["lat"] * lf
        seg = np.roll(pts, -1, 0) - pts
        m = np.maximum(np.ceil(np.hypot(*seg.T) / step).astype(int), 1)
        fine = np.concatenate([pts[i] + np.outer(np.arange(m[i]) / m[i], seg[i]) for i in range(n)])
        near = np.hypot(fine[:, 0] - x, fine[:, 1] - y) < ahead
        if ln["dash"] is not None:                                       # (white lines are solid on v6 roads)
            pass
        out.append(fine[near])
    return np.concatenate(out) if out else np.zeros((0, 2))


def shifted(ps, dpsi, dlat, dfwd):
    x, y, hd, pitch, roll = ps
    fwd = np.array([np.cos(hd), np.sin(hd)]); left = np.array([-fwd[1], fwd[0]])
    q = np.array([x, y]) + dlat * left + dfwd * fwd
    return (q[0], q[1], hd + dpsi, pitch, roll)


def base_pose(ps):
    return shifted(ps, np.radians(CAM_FIX["dyaw"]), CAM_FIX["dlat"], 0.0)


def score(R, pts, ps):
    """mean paint contrast at the projected points (pixels inside the picture's floor area only) and their count"""
    u, v = L.project(pts, ps, max_dist=12.0)
    v = v - L.CROP
    ok = np.isfinite(u) & (u >= 1) & (u < L.SIZE - 1) & (v >= 0) & (v < R.shape[0] - 1)
    if ok.sum() == 0:
        return -1e9, 0
    val = R[np.round(v[ok]).astype(int), np.round(u[ok]).astype(int)]
    return float(np.clip(val, -40, 80).mean()), int((val > 15).sum())


def refine(grey, g, ps0, kinds=("left", "right")):
    """-> (pose, info): the frame's camera pose fine-tuned so the predicted lines sit on the paint"""
    R = ridge(grey.astype(np.float32))
    ps_b = base_pose(ps0)
    pts = line_points(g, ps_b, kinds)
    s0, n0 = score(R, pts, ps_b)
    if n0 < MIN_POINTS:
        return ps_b, dict(fitted=False, points=n0, dpsi=0.0, dlat=0.0, dfwd=0.0, score=s0)
    best = (s0, 0.0, 0.0, 0.0)
    for dfwd in D_FWD:
        for dpsi in D_PSI:
            for dlat in D_LAT:
                s, _ = score(R, pts, shifted(ps_b, dpsi, dlat, dfwd))
                if s > best[0]:
                    best = (s, dpsi, dlat, dfwd)
    s, dpsi, dlat, dfwd = best
    return shifted(ps_b, dpsi, dlat, dfwd), dict(fitted=True, points=n0, dpsi=float(np.degrees(dpsi)), dlat=float(dlat),
                                                 dfwd=float(dfwd), score=s, score0=s0)
