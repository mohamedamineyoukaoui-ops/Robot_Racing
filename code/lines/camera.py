"""Where the painted lines are in each recorded image, from geometry alone: the track's measured lines (track centre
+ offsets from simdata/geometry.json / edges_<track>.npy) projected through a pinhole model of the simulator camera
at the car's recorded position. Independent of colours: the referee for the colour detector (detect.py).

Camera: fov 150 (square image), offset up 1 / forward 2 (Unity units), tilted 30 deg down. The metric height,
forward offset, tilt and focal length are fitted once on roboracingleague_1 (fit_camera) and stored in CAM.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
ROOT = PROJECT                                                            # repo root
sys.path.insert(0, os.path.join(ROOT, "expert"))
import sim_drive as S                                                  # noqa: E402
from simlink import yaw_to_heading                                     # noqa: E402

REC = os.path.join(PROJECT, "recordings_all")
SIZE, CROP = 384, 90
# painted lines per track, metres from the track centre (load_track: nodes + offset). + = left.
LINES = {
    "roboracingleague_1": {"white": [0.504, -0.492]},
    "mini_monaco": {"white": [0.50, -0.49], "yellow": [0.0]},
    "generated_track": {"white": [0.49, -0.50], "yellow": [-0.01]},
    "warren": {"white": [0.49, -0.50], "yellow": [-0.01]},
    "warehouse": {"white": [0.89, -0.85], "yellow": [-0.07]},
}
if os.path.exists(os.path.join(HERE, "lines.json")):                    # fit_lines.py: refined on the images
    for _sc, _l in __import__("json").load(open(os.path.join(HERE, "lines.json"))).items():
        LINES[_sc].update({k: v for k, v in _l.items() if k == "white"})
CAM = __import__("json").load(open(os.path.join(HERE, "camera.json")))  # fit_camera.py: h 0.197 m, fwd 0.23 m, tilt 30, fov 150
_tracks = {}


def track(scene):
    if scene not in _tracks:
        _tracks[scene] = S.load_track(scene)
    return _tracks[scene]


def polylines(scene, colour="white", step=0.02):
    """Closed world polylines (N, 2) of every painted line of that colour, densified to `step` metres."""
    tr = track(scene)
    out = []
    for n in LINES[scene].get(colour, []):
        p = tr.c + n * tr.nrm
        p = np.vstack([p, p[:1]])
        seg = np.hypot(*np.diff(p, axis=0).T)
        s = np.r_[0, np.cumsum(seg)]
        si = np.arange(0, s[-1], step)
        out.append(np.column_stack([np.interp(si, s, p[:, 0]), np.interp(si, s, p[:, 1])]))
    return out


def pose(row):
    """Car pose from a frames.csv row: x, y, heading (rad), pitch, roll (deg, small)."""
    pitch = (row["tel_pitch"] + 180) % 360 - 180
    roll = (row["tel_roll"] + 180) % 360 - 180
    return row["tel_pos_x"], row["tel_pos_z"], float(yaw_to_heading(row["tel_yaw"])), pitch, roll


def pose_at(d, i, lag=None):
    """Pose of row i of a session table, moved `lag` seconds along the car's own recorded path (the image is
    rendered slightly before / after the telemetry position). Interpolates between neighbouring rows of the
    same segment."""
    lag = CAM.get("lag", 0.0) if lag is None else lag
    x, y, hd, pitch, roll = pose(d.iloc[i])
    if lag == 0:
        return x, y, hd, pitch, roll
    j = i + (1 if lag > 0 else -1)
    if not 0 <= j < len(d) or d.segment.iloc[j] != d.segment.iloc[i]:
        return x, y, hd, pitch, roll
    x2, y2, h2, _, _ = pose(d.iloc[j])
    f = lag / max(abs(d.t.iloc[j] - d.t.iloc[i]), 1e-3)
    dh = (h2 - hd + np.pi) % (2 * np.pi) - np.pi
    return x + f * (x2 - x), y + f * (y2 - y), hd + f * dh, pitch, roll


def project(pts, ps, cam=None, max_dist=8.0):
    """World ground points (N, 2) -> pixel (u, v) in the FULL 384 image, plus depth; NaN when behind / too far."""
    c = cam or CAM
    x, y, hd, pitch, roll = ps
    hd = hd + np.radians(c.get("yaw", 0.0))
    fwd = np.array([np.cos(hd), np.sin(hd)])
    left = np.array([-fwd[1], fwd[0]])
    rel = pts - (np.array([x, y]) + c["fwd"] * fwd + c.get("lat", 0.0) * left)
    a, b = rel @ fwd, rel @ left                                        # forward, left (m)
    th = np.radians(c["tilt"] - pitch)                                 # pitch: + = nose up (Unity: nose down +)
    z = a * np.cos(th) + c["h"] * np.sin(th)
    up = a * np.sin(th) - c["h"] * np.cos(th)
    f = (SIZE / 2) / np.tan(np.radians(c["fov"] / 2))
    u = c["cx"] - f * b / np.maximum(z, 1e-6)
    v = c["cy"] - f * up / np.maximum(z, 1e-6)
    r = np.radians(roll)                                                # roll: rotate around the image centre
    du, dv = u - c["cx"], v - c["cy"]
    u, v = c["cx"] + du * np.cos(r) - dv * np.sin(r), c["cy"] + du * np.sin(r) + dv * np.cos(r)
    bad = (z < 0.05) | (np.hypot(a, b) > max_dist)
    u[bad] = np.nan
    v[bad] = np.nan
    return u, v, z


def line_mask(scene, ps, colour="white", width=None, cam=None, crop=True):
    """Boolean mask (cropped image) of where the painted lines of `colour` are: each line drawn as a ground strip
    `width` metres wide."""
    import cv2
    width = (cam or CAM).get("width", 0.05) if width is None else width
    m = np.zeros((SIZE, SIZE), np.uint8)
    for pl in polylines(scene, colour):
        d = np.diff(np.vstack([pl, pl[:1]]), axis=0)
        nrm = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        L, R = pl + nrm * width / 2, pl - nrm * width / 2
        uL, vL, _ = project(L, ps, cam)
        uR, vR, _ = project(R, ps, cam)
        for i in range(len(pl) - 1):
            q = np.array([[uL[i], vL[i]], [uL[i + 1], vL[i + 1]], [uR[i + 1], vR[i + 1]], [uR[i], vR[i]]])
            if np.isfinite(q).all() and np.abs(q).max() < 5000:
                cv2.fillConvexPoly(m, np.round(q * 4).astype(np.int32), 1, shift=2)
    m = m.astype(bool)
    return m[CROP:] if crop else m
