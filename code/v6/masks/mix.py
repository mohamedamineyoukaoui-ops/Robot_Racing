"""v6 picture masks, MIXED: exact road geometry + the picture's own paint edges (2026-12-04).

1. Geometry: mesh_mask.mask (the simulator's road mesh, exact; lines_v6.mask with MIX_GEO=lines) at the frame's telemetry pose with the camera moved CAM_LAT m sideways (fitted on 126
   recorded pictures with the edge measure, v6/masks/edges.py: the lines' centres then have median error 0 far and
   +0.5 px near).
2. Picture: for every white line (and the yellow one), in every row where the geometry draws one band, the paint's
   own left / right edges are found near the band's edges (strongest rise / fall of brightness; for yellow, of the
   yellow-ness min(R, G) - B). Along the line, a smooth correction (centre shift, width change: a robust straight
   line in the row number) is fitted to those edges and applied to EVERY row of the line, also the rows where the
   paint is not clear. Held-out rows (fit on half the rows, test on the others): 0.56 px vs 1.78 px for geometry
   alone (docs/v6/v6_builder.md A).
3. A line with too few clear rows (MIN_ROWS) keeps the geometry. Road / outside follow the moved lines.
Classes (as v5): 0 outside, 1 road, 2 left line, 3 right line, 4 yellow. Cropped 294 x 384.
"""
import os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lines_v6 as L                                                     # noqa: E402
import mesh_mask as MM                                                   # noqa: E402

GEO = os.environ.get("MIX_GEO", "mesh")                                  # mesh (exact, mesh_mask) | lines (lines_v6)


def geo_mask(g, ps):
    return MM.mask(g, ps) if GEO == "mesh" else L.mask(g, ps)

CAM_LAT = -0.0075                       # m (+ = left): edge-measure fit, 2026-12-04
R_SEARCH, G_MIN = 6, 6.0                # px around each band edge; min |brightness step| of a clear edge
MIN_ROWS = 6
MAX_DC, MAX_DW = float(os.environ.get("MIX_MAX", 20)), float(os.environ.get("MIX_MAX", 20))              # px: a correction larger than this is not trusted (geometry kept)


def base_pose(ps):
    x, y, hd, pitch, roll = ps
    return (x - CAM_LAT * np.sin(hd), y + CAM_LAT * np.cos(hd), hd, pitch, roll)


def _grad(ch):
    s = cv2.GaussianBlur(ch, (0, 0), 0.8)
    gx = np.zeros_like(s)
    gx[:, 1:-1] = 0.5 * (s[:, 2:] - s[:, :-2])
    return gx


def _bands(row_mask):
    """[(a, b)] runs of True in one row"""
    idx = np.flatnonzero(row_mask)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[cut + 1]]
    ends = np.r_[idx[cut], idx[-1]]
    return list(zip(starts, ends))


def _runs(m):
    """all runs of True per row of a 2-D mask -> (rows, starts, ends) in row-major order"""
    d = np.diff(np.pad(m, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    ys, a = np.nonzero(d == 1)
    _, b = np.nonzero(d == -1)
    return ys, a, b - 1


def _edges(gx, cls, c):
    """rows where line c is ONE band with clear paint edges -> (row, centre error, width error)"""
    W = cls.shape[1]
    ys, a, b = _runs(cls == c)
    if not len(ys):
        return np.zeros((0, 3))
    cnt = np.bincount(ys, minlength=cls.shape[0])
    one = cnt[ys] == 1
    ys, a, b = ys[one], a[one], b[one]
    R = np.maximum(R_SEARCH, np.round(0.35 * (b - a + 1))).astype(int)  # wider near the car (34 px lines)
    ok = (b - a >= 1) & (a - R >= 1) & (b + R <= W - 2)
    ys, a, b, R = ys[ok], a[ok], b[ok], R[ok]
    if not len(ys):
        return np.zeros((0, 3))
    K = np.arange(2 * int(R.max()) + 1)[None, :]
    lo = (a - R)[:, None] + K                                            # left window a-R .. min(a+R, b)
    lo_ok = lo <= np.minimum(a + R, b)[:, None]
    hi = np.maximum(b - R, a)[:, None] + K                               # right window max(b-R, a) .. b+R
    hi_ok = hi <= (b + R)[:, None]
    lo_c, hi_c = np.clip(lo, 0, W - 1), np.clip(hi, 0, W - 1)
    gl = np.where(lo_ok, gx[ys[:, None], lo_c], -np.inf)
    gr = np.where(hi_ok, gx[ys[:, None], hi_c], np.inf)
    il, ir = gl.argmax(1), gr.argmin(1)
    el, er = lo[np.arange(len(ys)), il], hi[np.arange(len(ys)), ir]
    good = (gx[ys, el] >= G_MIN) & (-gx[ys, er] >= G_MIN) & (er > el)
    ys, a, b, el, er = ys[good], a[good], b[good], el[good], er[good]
    return np.c_[ys, 0.5 * (el + er) - 0.5 * (a + b), (er - el) - (b - a)].astype(float)


def _robust_line(x, y):
    w = np.ones_like(x)
    c = np.array([np.median(y), 0.0])
    for _ in range(6):
        A = np.c_[np.ones_like(x), x] * w[:, None]
        c, *_ = np.linalg.lstsq(A, y * w, rcond=None)
        r = y - (c[0] + c[1] * x)
        sc = 1.4826 * np.median(np.abs(r)) + 0.3
        w = 1.0 / np.maximum(1.0, np.abs(r) / (1.5 * sc))
    return c


HALF_WIN = int(os.environ.get('MIX_HW', 12))                                                           # rows: running-median half window


SMOOTH = os.environ.get("MIX_SMOOTH", "quad")                         # (test switch) median | quad


def _robust_poly(x, y, n_rows, deg=2):
    """robust (IRLS) polynomial in the row number; held constant beyond the measured rows"""
    xs = (x - 147.0) / 147.0
    w = np.ones_like(xs)
    for _ in range(8):
        c = np.polyfit(xs, y, deg, w=w)
        r = y - np.polyval(c, xs)
        sc = 1.4826 * np.median(np.abs(r)) + 0.3
        w = np.sqrt(1.0 / np.maximum(1.0, np.abs(r) / (1.5 * sc)))
    rows = np.clip(np.arange(n_rows), x.min(), x.max())
    return np.polyval(c, (rows - 147.0) / 147.0)


def _smooth_rows(x, y, n_rows):
    if SMOOTH == "quad":
        return _robust_poly(x.astype(float), y, n_rows)
    if SMOOTH == "cubic":
        return _robust_poly(x.astype(float), y, n_rows, 3)
    return _smooth_median(x, y, n_rows)


def _smooth_median(x, y, n_rows):
    """a correction for EVERY row from the measured rows x (values y): running median over +-HALF_WIN measured-row
    window (robust to bad edges), then a 9-row mean; held constant beyond the first / last measured row"""
    x = x.astype(int)
    order = np.argsort(x); x, y = x[order], y[order]
    med = np.array([np.median(y[(x >= xi - HALF_WIN) & (x <= xi + HALF_WIN)]) for xi in x])
    rows = np.arange(n_rows)
    full = np.interp(rows, x, med)                                       # (np.interp holds the ends)
    k = np.ones(9) / 9
    pad = np.r_[np.full(4, full[0]), full, np.full(4, full[-1])]
    return np.convolve(pad, k, "valid")


def mixed(rgb, g, ps0, width=True, fit_rows=None):
    """rgb: cropped (294, 384, 3) uint8 picture; g = lines_v6.road(name); ps0 = lines_v6.pose_from_tel(telemetry)
    -> (cls uint8 (294, 384), info per line)"""
    ps = base_pose(ps0)
    geo = geo_mask(g, ps)
    out = geo.copy()
    a = rgb.astype(np.float32)
    grey_gx = _grad(a.min(2))                                            # white paint: bright in every channel
    yel_gx = _grad(np.clip(np.minimum(a[..., 0], a[..., 1]) - a[..., 2], 0, 255))
    info = {}
    for c in (2, 3, 4):
        if not (geo == c).any():
            continue
        e = _edges(yel_gx if c == 4 else grey_gx, geo, c)
        if fit_rows is not None and len(e):
            e = e[fit_rows[e[:, 0].astype(int)]]                         # (held-out test: fit on some rows only)
        if len(e) < MIN_ROWS:
            info[c] = dict(rows=len(e), applied=False)
            continue
        dc = _smooth_rows(e[:, 0], e[:, 1], geo.shape[0])
        dw = _smooth_rows(e[:, 0], e[:, 2], geo.shape[0]) if width else np.zeros(geo.shape[0])
        if np.abs(dc).max() > MAX_DC or np.abs(dw).max() > MAX_DW:
            info[c] = dict(rows=len(e), applied=False, why="too large")
            continue
        info[c] = dict(rows=len(e), applied=True, dc_med=float(np.median(dc)), dw_med=float(np.median(dw)))
        for y, a0, b0 in zip(*_runs(geo == c)):
            # free the old band: each pixel takes the class beside the band on its side
            lc = out[y, a0 - 1] if a0 > 0 else 0
            rc = out[y, b0 + 1] if b0 + 1 < out.shape[1] else 0
            lc = 0 if lc >= 2 and lc == c else lc
            rc = 0 if rc >= 2 and rc == c else rc
            mid = 0.5 * (a0 + b0)
            seg = np.arange(a0, b0 + 1)
            out[y, seg] = np.where(seg < mid, lc if lc < 2 else 1, rc if rc < 2 else 1)
            na = int(round(a0 + dc[y] - 0.5 * dw[y]))
            nb = int(round(b0 + dc[y] + 0.5 * dw[y]))
            if a0 == 0:
                na = 0                                                   # band cut by the picture's side: the paint
            if b0 == out.shape[1] - 1:                                   # goes on beyond it
                nb = out.shape[1] - 1
            na, nb = max(na, 0), min(nb, out.shape[1] - 1)
            if nb >= na:
                out[y, na:nb + 1] = c
    return out, info
