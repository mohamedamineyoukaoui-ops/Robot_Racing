"""Road parts hidden behind walls (the track-look roads, sim_style/track_looks.py, 2026-12-06): mini_monaco's barriers
stand on the ground right beside the road and hide the road beyond them (as on the real track). A wall is upright on
the flat ground and the camera is above the ground, so every pixel a wall covers shows the wall, never the ground
behind it: the mask is set to 0 (outside) over each projected wall quad (exact, no depth test needed). The fence
(see-through mesh) is not counted; posts are thin and not counted either.
    import walls as WL;  cls = WL.occlude(cls, WL.walls(road), ps)     (cls cropped as mix.mixed returns it)
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lines_v6 as L  # noqa: E402

_cache = {}


def walls(road):
    """[(pts (n, 2) m, height m)] of the road's opaque walls ([] if none)"""
    if road not in _cache:
        p = os.path.join(L.LOOPS, f"{road}.walls.json")
        w = json.load(open(p))["walls"] if os.path.exists(p) else []
        _cache[road] = [(np.asarray(x["pts"], float), float(x["h"])) for x in w if x["kind"] in ("barrier", "hall")]
    return _cache[road]


def cam3(pts, hgt, ps):
    """points (N, 2) m at heights hgt (N,) m -> camera (b, up, z) as lines_v6.cam_coords (which is hgt = 0)"""
    c = L.CAM
    x, y, hd, pitch, roll = ps
    hd = hd + np.radians(c.get("yaw", 0.0))
    fwd = np.array([np.cos(hd), np.sin(hd)])
    left = np.array([-fwd[1], fwd[0]])
    rel = pts - (np.array([x, y]) + c["fwd"] * fwd + c.get("lat", 0.0) * left)
    a, b = rel @ fwd, rel @ left
    th = np.radians(c["tilt"] - pitch)
    dh = c["h"] - hgt
    return np.stack([b, a * np.sin(th) - dh * np.cos(th), a * np.cos(th) + dh * np.sin(th)], 1), np.hypot(a, b)


def occlude(cls, ws, ps, max_dist=25.0, crop=True):
    if not ws:
        return cls
    full = np.zeros((L.SIZE, L.SIZE), np.uint8)
    for pts, h in ws:
        n = len(pts)
        quads = np.stack([pts[:-1], pts[1:], pts[1:], pts[:-1]], 1).reshape(-1, 2)
        hs = np.tile([0.0, 0.0, h, h], n - 1)
        C, dist = cam3(quads, hs, ps)
        C, dist = C.reshape(n - 1, 4, 3), dist.reshape(n - 1, 4)
        for q, dq in zip(C, dist):
            if dq.min() > max_dist or (q[:, 2] < L.Z_NEAR).all():
                continue
            if (q[:, 2] < L.Z_NEAR).any():
                q = L.clip_near(q)
                if len(q) < 3:
                    continue
            u, v = L.to_pixels(q[:, 0], q[:, 1], q[:, 2], ps[4])
            uv = np.stack([u, v], 1)
            if not np.isfinite(uv).all() or np.abs(uv).max() > 2e6:
                continue
            cv2.fillConvexPoly(full, np.round(uv * 4).astype(np.int64).astype(np.int32), 1, shift=2)
    hide = full[L.CROP:] if crop else full
    out = cls.copy()
    out[hide > 0] = 0
    return out
