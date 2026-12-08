"""Looks of the TEST TRACKS on other roads (the operator 2026-12-06: the models fail on mini_monaco's walls and on the
grounds / backgrounds of generated_track, warren and warehouse; "the goal was to not remember, not to make it choked
with completely new styles"). Each look copies what the car's camera sees on that track (project/v6/research/
track_views/<track>_sheet.png), never its road shape: the roads are other training roads (research/clone_road.py).

  mm  mini_monaco      beige worn asphalt, solid yellow centre; a low dark concrete barrier along BOTH edges with a
                       chain-link fence on posts above it (one mesh per road following its edges), grass, trees behind
  gt  generated_track  the same beige asphalt, solid yellow centre, open grass to a flat horizon, big cones beside
  wr  warren           the road IS the grass (turf), thin white edges, dashed yellow centre; inside the UCSD tent:
                       its wall picture all around, a dark roof
  wh  warehouse        the warehouse floor (its own picture, a part without paint) as road and ground, cream edges,
                       dashed yellow centre; the warehouse's wall picture all around, red-brown steel pillars, a roof

Wall geometry (barriers, fence, posts, tent / hall walls) is also written to simdata/loops/<name>.walls.json so the
picture masks can hide road parts behind them (a later step).
    py -3.13 project/v6/sim_style/track_looks.py loop_v6_lk_mm1:mm loop_v6_lk_gt1:gt ...
"""
import json
import os
import sys
import zlib

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_looks as ML  # noqa: E402
import make_styles as MS  # noqa: E402

W = ML.W
LOOPS, TEX, GROUND_M = ML.LOOPS, ML.TEX, ML.GROUND_M
P = ML.P
OFFSET = 0.275                                   # strip centre, m left of the nodes (make_looks.save_road)
BEIGE = np.array([157.0, 152.0, 113.0])          # measured road colour on mini_monaco / generated_track (camera)


def centre(name):
    n = np.load(os.path.join(MS.DRIVER, "simdata", f"nodes_{name}.npz"))["nodes"]
    d = np.roll(n, -1, 0) - np.roll(n, 1, 0)
    d /= np.hypot(*d.T)[:, None]
    left = np.c_[-d[:, 1], d[:, 0]]
    return n + OFFSET * left, left


# ---------------------------------------------------------------- road surfaces
def beige_asphalt(rng, lay, road_w):
    """generated_road's asphalt, made grey then the measured beige; worn bands"""
    base = MS.clean_asphalt(np.asarray(Image.open(MS.BASE).convert("RGB")).astype(float))
    core = base[122:902]
    g = core.mean(2, keepdims=True)
    core = g / g.mean() * BEIGE * rng.uniform(0.9, 1.05) * (1 + rng.normal(0, 0.02, 3))
    sh = base.mean(2, keepdims=True) / base.mean() * BEIGE * 0.85                 # gravel shoulders
    a = ML.bands(core, sh, lay, road_w)
    return np.clip(a, 0, 255)


def floor_crop(rng, lay, img, metres, box=None):
    im = Image.open(P(img)).convert("RGB")
    if box:
        im = im.crop(box)
    return ML.tile_crop(im, metres, 1.25, 2 * lay["half"], rng)


# ---------------------------------------------------------------- 3D meshes (one prop folder per road)
class Obj:
    def __init__(self):
        self.v, self.vt, self.vn, self.groups = [], [], [], []

    def group(self):
        self.groups.append([])

    def quad(self, p, uv, n):
        """p: 4 corners (m, world x, height, z), uv: 4, n: normal; both faces"""
        i0 = len(self.v)
        self.v += [tuple(q) for q in p]
        self.vt += [tuple(t) for t in uv]
        self.vn += [tuple(n), tuple(-np.asarray(n))]
        k = len(self.vn) - 1                                             # 1-based: front = k, back = k + 1
        f = [f"{i0 + j + 1}/{i0 + j + 1}/{k}" for j in range(4)]
        b = [f"{i0 + j + 1}/{i0 + j + 1}/{k + 1}" for j in (3, 2, 1, 0)]
        self.groups[-1] += [f, b]

    def save(self, folder, mats):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "unity.obj"), "w", newline="\n") as f:
            for x, y, z in self.v:
                f.write(f"v {x * W:.4f} {y * W:.4f} {z * W:.4f}\n")
            for u, v in self.vt:
                f.write(f"vt {u:.4f} {v:.4f}\n")
            for x, y, z in self.vn:
                f.write(f"vn {x:.4f} {y:.4f} {z:.4f}\n")
            for gi, g in enumerate(self.groups):
                f.write(f"g sub{gi}\n")
                for face in g:
                    f.write("f " + " ".join(face) + "\n")
        open(os.path.join(folder, "mats.txt"), "w", newline="\n").write("\n".join(mats) + "\n")
        return f"prop={folder},0,0,0,0,0,0,1"


def edge_path(c, left, lat, keep_from):
    """points `lat` m beside the centre (+ left), only where every centre point is >= keep_from m away (inner hairpins,
    other road parts); -> list of runs [(points, along-metres)]"""
    p = c + lat * left
    d = np.sqrt(((p[:, None] - c[None]) ** 2).sum(-1)).min(1)
    ok = d >= keep_from
    runs, cur = [], []
    for i in range(len(p) + 1):
        j = i % len(p)
        if ok[j] and i < len(p) + 1:
            cur.append(p[j])
            if i == len(p):
                pass
        else:
            if len(cur) > 2:
                runs.append(np.array(cur))
            cur = []
    if len(cur) > 2:
        runs.append(np.array(cur))
    out = []
    for r in runs:
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(r, axis=0).T))])
        cut = np.where(np.diff(s) > 0.5)[0]                              # a jump = two runs
        for seg in np.split(np.arange(len(r)), cut + 1):
            if len(seg) > 2:
                out.append((r[seg], s[seg] - s[seg][0]))
    return out


def wall_rings(c, lat, step=0.1, min_len=1.0):
    """CONTINUOUS walls `lat` m from the road everywhere (2026-12-06: edge_path cut holes in the fences of sharp
    turns, where the offset line folds over itself -> open ground where the real track has a wall = false signal).
    The walls are the outline of the road widened by lat (shapely buffer of the closed centre line): inside a tight
    turn the wall runs tighter / meets in a corner, as on a real circuit; where two road parts are closer than 2 lat
    there is no room for a wall (the outline merges). -> list of (closed points, along-metres, outward unit normals)"""
    from shapely.geometry import LineString, Point
    road = LineString(np.vstack([c, c[:1]]))
    area = road.buffer(lat, resolution=32)
    polys = list(getattr(area, "geoms", [area]))
    rings = [r for p in polys for r in [p.exterior, *p.interiors] if r.length >= min_len]
    out = []
    for r in rings:
        n = max(int(np.ceil(r.length / step)), 8)
        pts = np.array([r.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n + 1)])
        pts[-1] = pts[0]                                                 # closed
        t = np.roll(pts[:-1], -1, 0) - np.roll(pts[:-1], 1, 0)
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        nrm = np.c_[t[:, 1], -t[:, 0]]
        probe = pts[:-1] + 0.05 * nrm
        flip = np.array([area.contains(Point(q)) for q in probe])        # pointing into the road area -> flip
        nrm[flip] *= -1
        nrm = np.vstack([nrm, nrm[:1]])
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        out.append((pts, s, nrm))
    return out


def ribbon(obj, pts, s, h0, h1, u_per_m, v_per_m=None):
    """a vertical band over the path pts from height h0 to h1 (m)"""
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        t = b - a
        n = np.array([-t[1], 0.0, t[0]]) / max(np.hypot(*t), 1e-9)
        u0, u1 = s[i] * u_per_m, s[i + 1] * u_per_m
        v0, v1 = (h0 * v_per_m, h1 * v_per_m) if v_per_m else (0.0, 1.0)
        obj.quad([(a[0], h0, a[1]), (b[0], h0, b[1]), (b[0], h1, b[1]), (a[0], h1, a[1])],
                 [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], n)


def box(obj, p, d, w, h0, h1, lean=None):
    """a thin upright box at ground point p, facing direction d (unit, ground), w m square; lean: (dx, dz) offset of
    its top"""
    lx = np.array([d[0], d[1]]) * w / 2
    ly = np.array([-d[1], d[0]]) * w / 2
    top = np.zeros(2) if lean is None else np.asarray(lean)
    cs = [p - lx - ly, p + lx - ly, p + lx + ly, p - lx + ly]
    for k in range(4):
        a, b = cs[k], cs[(k + 1) % 4]
        t = b - a
        n = np.array([-t[1], 0.0, t[0]]) / max(np.hypot(*t), 1e-9)
        obj.quad([(a[0], h0, a[1]), (b[0], h0, b[1]), (b[0] + top[0], h1, b[1] + top[1]),
                  (a[0] + top[0], h1, a[1] + top[1])], [(0, 0), (1, 0), (1, 1), (0, 1)], n)


def fence_png():
    out = os.path.join(MS.PROPS, "fence_rgba.png")
    if not os.path.exists(out):
        g = np.asarray(Image.open(P("fencemesh.png")).convert("RGB")).astype(float)
        alpha = (g.mean(2) >= 80).astype(np.uint8) * 255
        import cv2
        alpha = cv2.dilate(alpha, np.ones((3, 3), np.uint8))
        rgb = np.full(g.shape, 70.0)
        Image.fromarray(np.dstack([rgb.astype(np.uint8), alpha])).save(out)
    return out


def monaco_walls(name, rng, road_w):
    """barrier (0.25 m, dark concrete) 0.30 m beyond each white line, fence 0.25-1.35 m on it, double posts every
    ~1.6 m leaning over the road at the top (as mini_monaco). Continuous all round (wall_rings), no holes."""
    c, _ = centre(name)
    obj = Obj()
    gap = rng.uniform(0.28, 0.36)
    lat = road_w / 2 + gap
    walls = []
    rings = wall_rings(c, lat)
    obj.group()                                                          # sub0: barrier faces
    for pts, s, out_dir in rings:
        ribbon(obj, pts, s, 0.0, 0.25, 1.0)
        walls.append(dict(kind="barrier", h=0.25, pts=np.round(pts, 3).tolist()))
        back = pts + 0.12 * out_dir                                      # the barrier's top and back, 0.12 m out
        ribbon(obj, back, s, 0.0, 0.25, 1.0)
        for i in range(len(pts) - 1):
            a0, a1, b0, b1 = pts[i], pts[i + 1], back[i], back[i + 1]
            obj.quad([(a0[0], 0.25, a0[1]), (a1[0], 0.25, a1[1]), (b1[0], 0.25, b1[1]), (b0[0], 0.25, b0[1])],
                     [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 1, 0))
    obj.group()                                                          # sub1: fence (cutout)
    for pts, s, _ in rings:
        ribbon(obj, pts, s, 0.25, 1.35, 1 / 0.21, 1 / 0.21)
        walls.append(dict(kind="fence", h=1.35, pts=np.round(pts, 3).tolist()))
    obj.group()                                                          # sub2: posts
    step = rng.uniform(1.4, 1.8)
    for pts, s, out_dir in rings:
        for x in np.arange(0.3, s[-1] - 0.3, step):
            i = int(np.searchsorted(s, x))
            i = min(max(i, 1), len(pts) - 1)
            d = pts[i] - pts[i - 1]
            d = d / max(np.hypot(*d), 1e-9)
            for k in (-0.03, 0.03):
                q = pts[i] + d * k
                box(obj, q, d, 0.03, 0.0, 1.35)
                box(obj, q, d, 0.025, 1.35, 1.55, lean=-out_dir[i] * 0.07)
    gray = rng.uniform(0.32, 0.40)
    folder = os.path.join(MS.PROPS, f"walls2_{name}")                    # new folder: running sims cache meshes by name
    mats = [f"-,0,{gray * 0.92:.3f},{gray * 0.97:.3f},{gray * 1.18:.3f}",
            f"{fence_png()},1,0.75,0.75,0.8",
            "-,0,0.16,0.18,0.24"]
    return [obj.save(folder, mats)], walls


def hall_box(name, rng, road_w, picture, H, roof_rgb, roof_png="", margin=(1.5, 3.5)):
    """a rectangle of wall pictures around the whole road (>= margin m beyond its edges) and a flat roof"""
    c, _ = centre(name)
    lo, hi = c.min(0), c.max(0)
    m = road_w / 2 + rng.uniform(*margin)
    x0, y0, x1, y1 = lo[0] - m, lo[1] - m, hi[0] + m, hi[1] + m
    out, walls = [], []
    iw, ih = Image.open(P(picture)).size
    panel = H * iw / ih                                                  # one copy of the picture, not stretched
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        L = np.hypot(bx - ax, by - ay)
        n = max(1, int(round(L / panel)))
        yaw = float(np.degrees(np.arctan2(bx - ax, by - ay))) - 90.0
        for i in range(n):
            t = (i + 0.5) / n
            px, py = ax + t * (bx - ax), ay + t * (by - ay)
            out.append(ML.prim("quad", px, H / 2, py, (0, yaw, 0), (L / n, H, 1), (1, 1, 1), P(picture)))
        walls.append(dict(kind="hall", h=H, pts=[[ax, ay], [bx, by]]))
    out.append(ML.prim("cube", (x0 + x1) / 2, H + 0.05, (y0 + y1) / 2, (0, 0, 0), (x1 - x0, 0.1, y1 - y0),
                       roof_rgb, P(roof_png) if roof_png else ""))
    return out, walls


def ground_lines(gp_img, metres, tint, name, crop=None):
    gim = Image.open(P(gp_img)).convert("RGB")
    if crop:
        gim = gim.crop(crop)
    gim.thumbnail((1024, 1024))
    gp = os.path.join(TEX, f"{name}_ground.png")
    gim.save(gp)
    return [f"ground_texture={gp}", f"ground_tiling={GROUND_M / metres:.1f}",
            "ground_tint=" + ",".join(f"{v:.3f}" for v in tint), ML.GROUND_GLOSS]


def day_light(rng):
    return [f"sun_intensity={rng.uniform(0.95, 1.2):.2f}", f"sun_rotation={rng.uniform(45, 75):.0f},{rng.uniform(0, 360):.0f}",
            f"shadow_strength={rng.uniform(0.6, 0.85):.2f}", f"sky_exposure={rng.uniform(1.0, 1.2):.2f}",
            "sun_color=1,0.97,0.92"]


def red_cones(name, rng, scale):
    """the test tracks' cones: red-orange, big (props/cone_red = the cone mesh, plain red-orange); >= 4 of them"""
    r2 = np.random.default_rng(rng.integers(1 << 30))
    cones = []
    while len(cones) < 4:
        cones = MS.scatter(name, r2, kinds=("cone",))
    out = []
    for line in cones:
        p = line.split(",")
        p[0] = "prop=" + os.path.join(MS.PROPS, "cone_red")
        p[-1] = f"{float(p[-1]) * rng.uniform(*scale):.2f}"
        out.append(",".join(p))
    return out


WH_FLOOR_BOX = (0, 0, 1100, 340)                 # TrackFloor1.png: its top band has no painted track
WH_FLOOR_M = 1100 / 75.0                         # ~75 px per metre (its painted road: 1.6 m wide)


def track_look(name, kind):
    rng = np.random.default_rng(zlib.crc32(f"track_look:{kind}:{name}".encode()))
    os.makedirs(TEX, exist_ok=True)
    road_w, sh = ML.road_spec(name)
    lay = ML.layout(road_w, sh)
    walls = []
    if kind in ("mm", "gt"):
        a = beige_asphalt(rng, lay, road_w)
        img, lines = ML.paint_lines(a, rng, lay, road_w, "solid", white_w=rng.uniform(0.04, 0.055),
                                    white_rgb=(238, 238, 232))
        g = ground_lines("GrassHillAlbedo.png", rng.uniform(2, 4), rng.uniform(0.85, 1.0, 3) * [0.95, 1.0, 0.85],
                         name)
        out = day_light(rng)
        if kind == "mm":
            props, walls = monaco_walls(name, rng, road_w)
            MS.MIN_FROM_CENTRE = road_w / 2 + 1.6
            out += props + MS.scatter(name, rng, kinds=("tree",))
        else:
            MS.MIN_FROM_CENTRE = road_w / 2 + 0.8
            big = []
            out += red_cones(name, rng, (2.5, 4.0))
    elif kind == "wr":
        a = ML.tile_crop(Image.open(P("GrassHillAlbedo.png")), rng.uniform(2, 3), 1.25, 2 * lay["half"], rng)
        a = a * rng.uniform(0.85, 1.0)
        img, lines = ML.paint_lines(a, rng, lay, road_w, "dashed", white_w=rng.uniform(0.025, 0.035),
                                    white_rgb=(240, 240, 236))
        g = ground_lines("GrassHillAlbedo.png", rng.uniform(2, 3), rng.uniform(0.85, 1.0, 3), name)
        H = rng.uniform(2.5, 3.5)
        hall, walls = hall_box(name, rng, road_w, "WarrenWalll.png", H, (0.18, 0.2, 0.24), margin=(1.5, 4.0))
        MS.MIN_FROM_CENTRE = road_w / 2 + 0.8
        out = hall + red_cones(name, rng, (1.5, 2.5)) + [
            f"sun_intensity={rng.uniform(0.5, 0.75):.2f}", f"sun_rotation={rng.uniform(55, 85):.0f},{rng.uniform(0, 360):.0f}",
            "shadow_strength=0.2", "ambient=0.75,0.78,0.75", f"sky_exposure={rng.uniform(0.8, 1.0):.2f}"]
    elif kind == "wh":
        a = floor_crop(rng, lay, "TrackFloor1.png", WH_FLOOR_M, WH_FLOOR_BOX) * rng.uniform(0.95, 1.1)
        img, lines = ML.paint_lines(a, rng, lay, road_w, "dashed", white_w=rng.uniform(0.045, 0.06),
                                    white_rgb=(236, 228, 196))
        g = ground_lines("TrackFloor1.png", WH_FLOOR_M, rng.uniform(0.95, 1.05, 3), name, crop=WH_FLOOR_BOX)
        H = rng.uniform(4.0, 6.0)
        hall, walls = hall_box(name, rng, road_w, "WarehouseDarkWallSmall1.png", H, (0.85, 0.85, 0.85),
                               roof_png="ceiling.png", margin=(2.0, 5.0))
        c, _ = centre(name)
        pil = []
        for _ in range(int(rng.integers(6, 16))):                        # red-brown steel pillars
            p = ML.free_spot(rng, c, pil, road_w / 2 + 1.0, road_w / 2 + 5.0, 0.2)
            if p is None:
                continue
            pil.append((p, 0.2))
            hall.append(ML.prim("cube", p[0], H / 2, p[1], (0, rng.uniform(0, 90), 0), (0.2, H, 0.2),
                                (0.42, 0.2, 0.15)))
        MS.MIN_FROM_CENTRE = road_w / 2 + 0.8
        out = hall + red_cones(name, rng, (1.5, 2.5)) + [
            f"sun_intensity={rng.uniform(0.35, 0.55):.2f}", f"sun_rotation={rng.uniform(60, 85):.0f},{rng.uniform(0, 360):.0f}",
            "shadow_strength=0.15", "ambient=0.85,0.8,0.7", f"sky_exposure={rng.uniform(0.7, 0.9):.2f}"]
    else:
        raise SystemExit(f"unknown look {kind}")
    road = ML.save_road(name, img, dict(road_width=round(lay["half"] * 8, 4), road_w=road_w, shoulder=sh, lines=lines))
    style = [f"road_texture={road}", f"road_width={lay['half'] * 8:.4f}"] + g + out
    open(os.path.join(LOOPS, f"{name}.style.txt"), "w", newline="\n").write("\n".join(style) + "\n")
    json.dump(dict(look=kind, walls=walls), open(os.path.join(LOOPS, f"{name}.walls.json"), "w"))
    print(f"{name}: look {kind}, {road_w:.1f} m, {len(style)} style lines, {len(walls)} wall pieces", flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        n, _, k = arg.partition(":")
        track_look(n, k)
