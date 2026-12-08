"""v6 line masks, from GEOMETRY only (independent of v5's colour / ridge detector in project/lines/detect.py):
every road is ours, so where its lines are is known exactly; they are projected into the picture with the car's
pose (telemetry) and the fitted camera model (a copy of project/lines/camera.json, v5's fit).

Where the lines are (the simulator's own road builder, RoadBuilder.InitRoad, read in its code):
  - the strip is built point by point along the path (simdata/nodes_<road>.npz, the right-lane points), its centre
    OFFSET_W = 2.2 world units (0.275 m) to the LEFT of each point (left = cross(next - this, up)), half-width
    road_width world units (5 = 0.625 m);
  - the texture spans the strip across (v = 1 at its left edge, 0 at its right) and repeats every 5 points along
    (u = 0.2 x the point's index); a texture row r is at lateral position road_width x (2 r / 1024 - 1) units;
  - so a line painted at row r, w px wide, is a ground strip at that lateral offset, that wide; a dashed line exists
    where the fraction of u is inside the dash.
Per road: simdata/loops/<road>.lines.json (written with its texture by make_looks.py); roads made before it: the
default (white rows 105 / 921, yellow 511 if the style has one, widths unknown: 3.2 cm).

Classes (as v5's mask head): 0 outside the road, 1 road (between the white lines), 2 left white line, 3 right white
line, 4 yellow line. Left / right = of the road's direction (the car drives that way). On the CROPPED 294 x 384
picture. Not handled: a prop standing between the camera and a farther road part (the mask shows the hidden line).

    import lines_v6 as L
    g = L.road("loop_v6_mix19")
    cls = L.mask(g, L.pose_from_tel(tel))
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(DRIVER, "simdata")
LOOPS = os.path.join(DATA, "loops")
CAM = json.load(open(os.path.join(HERE, "camera_v6.json")))
SIZE, CROP = 384, 90
SCALE = 8.0                                     # world units per metre
OFFSET_W = 2.2                                  # RoadBuilder.roadOffsetW in generated_road (world units)
ROAD_W = 5.0                                    # RoadBuilder.roadWidth default (half-width of the strip, world units)
TEX = 1024


def default_spec(name):
    st = os.path.join(LOOPS, f"{name}.style.txt")
    rw = ROAD_W
    centre = "solid"
    if os.path.exists(st):
        for ln in open(st).read().splitlines():
            if ln.startswith("road_width="):
                rw = float(ln.split("=")[1])
    lines = [dict(kind="left", row=921, width_px=26), dict(kind="right", row=105, width_px=26)]
    if centre:
        lines.append(dict(kind="yellow", row=511, width_px=26, dash=None))
    return dict(road_width=rw, lines=lines, note="default (made before lines.json): yellow assumed solid")


def road(name):
    """the road's geometry: per path point its strip centre and left direction (m), and its lines"""
    n = np.load(os.path.join(DATA, f"nodes_{name}.npz"))["nodes"]             # m (= world / 8)
    p = os.path.join(LOOPS, f"{name}.lines.json")
    spec = json.load(open(p)) if os.path.exists(p) else default_spec(name)
    d = np.roll(n, -1, 0) - n                                                 # next - this (the builder's vector)
    d /= np.hypot(*d.T)[:, None]
    left = np.c_[-d[:, 1], d[:, 0]]
    centre = n + (OFFSET_W / SCALE) * left
    rw = spec["road_width"] / SCALE                                           # strip half-width (m)
    lines = []
    for L in spec["lines"]:
        lat = rw * (2 * L["row"] / TEX - 1)
        w = rw * 2 * L["width_px"] / TEX
        lines.append(dict(kind=L["kind"], lat=lat, w=w, dash=L.get("dash")))
    return dict(name=name, centre=centre, left=left, lines=lines, n=len(n), rw=rw)


def pose_from_tel(tel):
    """telemetry -> (x, y, heading rad, pitch deg, roll deg), as project/lines/camera.pose"""
    hd = np.radians(90.0 - float(tel["yaw"]))
    pitch = (float(tel.get("pitch", 0.0)) + 180) % 360 - 180
    roll = (float(tel.get("roll", 0.0)) + 180) % 360 - 180
    return float(tel["pos_x"]), float(tel["pos_z"]), hd, pitch, roll


Z_NEAR = 0.05                                  # m: the camera's near limit along its axis


def cam_coords(pts, ps):
    """ground points (N, 2) m -> camera coordinates: b (left, m), up (m), z (along the optical axis, m), distance"""
    c = CAM
    x, y, hd, pitch, roll = ps
    hd = hd + np.radians(c.get("yaw", 0.0))
    fwd = np.array([np.cos(hd), np.sin(hd)])
    left = np.array([-fwd[1], fwd[0]])
    rel = pts - (np.array([x, y]) + c["fwd"] * fwd + c.get("lat", 0.0) * left)
    a, b = rel @ fwd, rel @ left
    th = np.radians(c["tilt"] - pitch)
    z = a * np.cos(th) + c["h"] * np.sin(th)
    up = a * np.sin(th) - c["h"] * np.cos(th)
    return b, up, z, np.hypot(a, b)


def to_pixels(b, up, z, roll):
    c = CAM
    f = (SIZE / 2) / np.tan(np.radians(c["fov"] / 2))
    u = c["cx"] - f * b / z
    v = c["cy"] - f * up / z
    r = np.radians(roll)
    du, dv = u - c["cx"], v - c["cy"]
    return c["cx"] + du * np.cos(r) - dv * np.sin(r), c["cy"] + du * np.sin(r) + dv * np.cos(r)


def clip_near(poly):
    """Sutherland-Hodgman: the part of a camera-space polygon (k, 3: b, up, z) in front of z = Z_NEAR"""
    out = []
    k = len(poly)
    for i in range(k):
        P, Q = poly[i], poly[(i + 1) % k]
        pin, qin = P[2] >= Z_NEAR, Q[2] >= Z_NEAR
        if pin:
            out.append(P)
        if pin != qin:
            t = (Z_NEAR - P[2]) / (Q[2] - P[2])
            out.append(P + t * (Q - P))
    return np.array(out)


def project(pts, ps, max_dist=25.0):
    """ground points (N, 2) m -> pixel (u, v) of the FULL 384 picture; NaN behind / beyond max_dist
    (the camera model of project/lines/camera.py, same formulas)"""
    c = CAM
    x, y, hd, pitch, roll = ps
    hd = hd + np.radians(c.get("yaw", 0.0))
    fwd = np.array([np.cos(hd), np.sin(hd)])
    left = np.array([-fwd[1], fwd[0]])
    rel = pts - (np.array([x, y]) + c["fwd"] * fwd + c.get("lat", 0.0) * left)
    a, b = rel @ fwd, rel @ left
    th = np.radians(c["tilt"] - pitch)
    z = a * np.cos(th) + c["h"] * np.sin(th)
    up = a * np.sin(th) - c["h"] * np.cos(th)
    f = (SIZE / 2) / np.tan(np.radians(c["fov"] / 2))
    u = c["cx"] - f * b / np.maximum(z, 1e-6)
    v = c["cy"] - f * up / np.maximum(z, 1e-6)
    r = np.radians(roll)
    du, dv = u - c["cx"], v - c["cy"]
    u, v = c["cx"] + du * np.cos(r) - dv * np.sin(r), c["cy"] + du * np.sin(r) + dv * np.cos(r)
    bad = (z < 0.05) | (np.hypot(a, b) > max_dist)
    u[bad] = np.nan
    v[bad] = np.nan
    return u, v


def _strips(g, lat_a, lat_b, sub=4, dash=None):
    """quads (k, 4, 2) m of the ground strip between lateral offsets lat_a..lat_b, each path step cut in `sub`; with
    `dash` (u0, u1), only where the texture coordinate's fraction is inside it"""
    c, lf, n = g["centre"], g["left"], g["n"]
    i = np.arange(n * sub) / sub                                              # fractional path index
    i0 = np.floor(i).astype(int) % n
    t = (i - np.floor(i))[:, None]
    i1 = (i0 + 1) % n
    cc = c[i0] * (1 - t) + c[i1] * t
    ll = lf[i0] * (1 - t) + lf[i1] * t
    A, B = cc + lat_a * ll, cc + lat_b * ll
    q = np.stack([A, np.roll(A, -1, 0), np.roll(B, -1, 0), B], 1)
    if dash is not None:
        u = (0.2 * (i + 0.5 / sub)) % 1.0
        q = q[(u >= dash[0]) & (u <= dash[1])]
    return q


def mask(g, ps, max_dist=25.0, crop=True):
    """class picture (uint8): 0 outside, 1 road, 2 left line, 3 right line, 4 yellow"""
    import cv2
    out = np.zeros((SIZE, SIZE), np.uint8)
    whites = [L for L in g["lines"] if L["kind"] in ("left", "right")]
    lo, hi = min(L["lat"] for L in whites), max(L["lat"] for L in whites)

    def draw(quads, value):
        """each ground quad -> camera space -> clipped at the near plane (pieces right in front of the car are partly
        behind it and fill the bottom of the picture) -> pixels -> filled (a plane seen through a pinhole: a convex
        polygon, however big)"""
        if not len(quads):
            return
        b, up, z, dist = cam_coords(quads.reshape(-1, 2), ps)
        C = np.stack([b, up, z], 1).reshape(-1, 4, 3)
        far = dist.reshape(-1, 4).min(1) > max_dist
        allin = (C[..., 2] >= Z_NEAR).all(1)
        anyin = (C[..., 2] >= Z_NEAR).any(1)
        for k in np.flatnonzero(anyin & ~far):
            poly = C[k] if allin[k] else clip_near(C[k])
            if len(poly) < 3:
                continue
            u, v = to_pixels(poly[:, 0], poly[:, 1], poly[:, 2], ps[4])
            q = np.stack([u, v], 1)
            if not np.isfinite(q).all() or np.abs(q).max() > 2e6:
                continue
            cv2.fillConvexPoly(out, np.round(q * 4).astype(np.int64).astype(np.int32), int(value), shift=2)

    draw(_strips(g, lo, hi), 1)
    cls = {"left": 2, "right": 3, "yellow": 4}
    for L in sorted(g["lines"], key=lambda L: L["kind"] != "yellow"):          # white drawn last (on top)
        draw(_strips(g, L["lat"] - L["w"] / 2, L["lat"] + L["w"] / 2, dash=L["dash"]), cls[L["kind"]])
    return out[CROP:] if crop else out
