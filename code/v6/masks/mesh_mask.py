"""Exact v6 masks from the simulator's road MESH (2026-12-04). The simulator (RoadBuilder.InitRoad, tools/ilspy/src/
RoadBuilder.cs) builds the road as one quad per path step, 2 vertices per path point (the strip's two edges, texture
v = 0 / 1, u = 0.2 x point index), each quad cut into two triangles: (A_i, A_i+1, B_i) and (A_i+1, B_i+1, B_i), A = the
v = 0 edge. The texture is spread affinely over each TRIANGLE, so in a bend a painted line is not the straight
interpolation between path points that lines_v6 draws: the centre (yellow) line bends at the diagonal and the dash
ends move. Here every painted area (a rectangle in texture space: a line's v range x its dash's u ranges) is cut out
of each triangle in texture space and mapped back to the ground with that triangle's own affine map: exact.
    import mesh_mask as MM;  cls = MM.mask(g, ps)        (g = lines_v6.road(name), same classes / crop as lines_v6)
SIDE: which ground edge is v = 0 ("left" or "right" of the road's direction); set by the dash test (dash_check).
"""
import os, sys
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lines_v6 as L                                                     # noqa: E402

SIDE = os.environ.get("MESH_SIDE", "left")                         # dash_check on gtrack3: left (recall 0.91 vs 0.86)


def _clip(poly, k, val, keep_ge):
    """Sutherland-Hodgman on one axis-aligned half-plane in texture space: poly = [(u, v), ...] (plain floats)"""
    out = []
    m = len(poly)
    for a in range(m):
        P, Q = poly[a], poly[(a + 1) % m]
        pin = P[k] >= val if keep_ge else P[k] <= val
        qin = Q[k] >= val if keep_ge else Q[k] <= val
        if pin:
            out.append(P)
        if pin != qin:
            t = (val - P[k]) / (Q[k] - P[k])
            out.append((P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])))
    return out


def _rect_in_tri(tri_uv, u0, u1, v0, v1):
    p = tri_uv
    for k, val, ge in ((0, u0, True), (0, u1, False), (1, v0, True), (1, v1, False)):
        p = _clip(p, k, val, ge)
        if len(p) < 3:
            return None
    return p


def _tris(g, ps, max_dist):
    """per triangle near the car: ground corners (3, 2) and texture corners (3, 2) (u in path-point units: index)"""
    c, lf, n, rw = g["centre"], g["left"], g["n"], g["rw"]
    sgn = -1.0 if SIDE == "right" else 1.0                               # v = 0 edge: lat = sgn * rw
    A = c + sgn * rw * lf
    B = c - sgn * rw * lf
    _, _, zA, dA = L.cam_coords(A, ps)
    _, _, zB, dB = L.cam_coords(B, ps)
    front = (zA >= L.Z_NEAR) | (zB >= L.Z_NEAR)                          # a quad with no corner in front of the
    close = (np.minimum(dA, dB) < max_dist)                              # camera is not seen (flat ground, convex)
    near = np.flatnonzero((front | np.roll(front, -1)) & (close | np.roll(close, -1)))
    out = []
    for i in near:
        j = (i + 1) % n
        ui, uj = float(i), float(i + 1)
        # triangle 1 (A_i, A_j, B_i): xy = A_i + (u - ui) (A_j - A_i) + v (B_i - A_i)
        out.append((A[i] - ui * (A[j] - A[i]), A[j] - A[i], B[i] - A[i], [(ui, 0.0), (uj, 0.0), (ui, 1.0)], ui))
        # triangle 2 (A_j, B_j, B_i): xy = B_j + (u - uj) (B_j - B_i) + (v - 1) (B_j - A_j)
        du, dv = B[j] - B[i], B[j] - A[j]
        out.append((B[j] - uj * du - dv, du, dv, [(uj, 0.0), (uj, 1.0), (ui, 1.0)], ui))
    return out


def _v_of(g, lat):
    """our lateral offset (m, + left) -> texture v"""
    w = (lat / g["rw"] + 1) / 2                                          # 0 at lat -rw, 1 at +rw
    return w if SIDE == "right" else 1 - w


def mask(g, ps, max_dist=25.0, crop=True):
    out = np.zeros((L.SIZE, L.SIZE), np.uint8)
    tris = _tris(g, ps, max_dist)
    whites = [l for l in g["lines"] if l["kind"] in ("left", "right")]
    lo, hi = min(l["lat"] for l in whites), max(l["lat"] for l in whites)
    areas = [(1, lo, hi, None)]
    cls = {"left": 2, "right": 3, "yellow": 4}
    for l in sorted(g["lines"], key=lambda l: l["kind"] != "yellow"):    # white drawn last (on top)
        areas.append((cls[l["kind"]], l["lat"] - l["w"] / 2, l["lat"] + l["w"] / 2, l["dash"]))
    polys, vals = [], []
    for value, la, lb, dash in areas:
        va, vb = sorted((_v_of(g, la), _v_of(g, lb)))
        for o0, du, dv, tuv, i0 in tris:
            if dash is None:
                spans = [(i0, i0 + 1)]
            else:                                                        # dash in u = 0.2 x index: per 5 points
                spans = []
                for k in range(int(np.floor(0.2 * i0)) - 1, int(np.floor(0.2 * (i0 + 1))) + 2):
                    a, b = (k + dash[0]) / 0.2, (k + dash[1]) / 0.2
                    if b > i0 and a < i0 + 1:
                        spans.append((max(a, i0), min(b, i0 + 1)))
            for a, b in spans:
                p = _rect_in_tri(tuv, a, b, va, vb)
                if p is None:
                    continue
                p = np.asarray(p)
                polys.append(o0 + p[:, :1] * du + p[:, 1:] * dv)
                vals.append(value)
    if polys:
        _fill_all(out, polys, vals, ps, max_dist)
    return out[L.CROP:] if crop else out


def _fill_all(out, polys, vals, ps, max_dist):
    """project every ground polygon at once, then fill them in order"""
    lens = np.array([len(p) for p in polys])
    b, up, z, dist = L.cam_coords(np.concatenate(polys), ps)
    C_all = np.stack([b, up, z], 1)
    ends = np.cumsum(lens)
    starts = ends - lens
    fin = z >= L.Z_NEAR
    u_all, v_all = L.to_pixels(b, up, np.where(fin, z, 1.0), ps[4])
    for s0, e0, value in zip(starts, ends, vals):
        if dist[s0:e0].min() > max_dist or not fin[s0:e0].any():
            continue
        if fin[s0:e0].all():
            q = np.stack([u_all[s0:e0], v_all[s0:e0]], 1)
        else:
            C = L.clip_near(C_all[s0:e0])
            if len(C) < 3:
                continue
            u, v = L.to_pixels(C[:, 0], C[:, 1], C[:, 2], ps[4])
            q = np.stack([u, v], 1)
        if not np.isfinite(q).all() or np.abs(q).max() > 2e6:
            continue
        cv2.fillConvexPoly(out, np.round(q * 4).astype(np.int64).astype(np.int32), int(value), shift=2)
