"""v6 looks: one random look per road (seeded by the road's name), written as
    sim/v6_textures/<name>_road.png        the road texture (from generated_road's own asphalt, lines repainted)
    simdata/loops/<name>.style.txt         the style file V6Style.cs reads (loops.install copies it into the simulator)
The road texture keeps the GEOMETRY of generated_road's: 1024 px across = the road strip (1.25 m), white edge lines
centred at +-0.5 m (rows 105 / 921), a centre line (if any) at the middle; it repeats every 1.25 m along. What varies:
    asphalt     darkness (x0.45 .. x1.35), contrast, a slight colour cast, mild wear (darker / lighter blotches)
    edge lines  always white, brightness 0.78..1.0, width 2.6..3.6 cm (original 3.2)
    centre      none / solid yellow / dashed yellow (no white in the middle: the masks' classes stay left, right, yellow)
    ground      tint of the sand texture (sand, grey, greenish, reddish, dark, pale) and its tiling
    light       sun brightness, colour, elevation, direction, shadow strength; flat ambient or the scene's; sky tint and
                brightness
    props       trees (2 kinds), chairs, cones from the simulator's other scenes, at random places BESIDE the road:
                never nearer than 1.2 m to its centre (0.7 m beyond the line), trees kept clear by their crown;
                no collider (scatter())
Nothing is placed on the road.

    py -3.13 project/v6/sim_style/make_styles.py loop_v6_rrl:none loop_v6_gtrack ...   (":none" forces no yellow,
                                                                ":rrl" = roboracingleague_1's floor, see rrl_style)
"""
import os
import sys
import zlib

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LOOPS = os.path.join(DRIVER, "simdata", "loops")
TEX = r"C:\DonkeySim\sim\v6_textures"
BASE = os.path.join(HERE, "base", "road_material0.png")
EDGE_ROWS = (105, 921)       # white line centres (px of 1024 across), as in the original texture
MID_ROW = 511
PX_PER_M = 1024 / 1.25


def clean_asphalt(a):
    """the original texture with its 3 painted lines replaced by nearby asphalt rows"""
    a = a.copy()
    for lo, hi, src in ((88, 122, 126), (902, 940, 864), (493, 529, 455)):
        a[lo:hi] = a[src:src + (hi - lo)]
    return a


def paint(a, rows, width_px, rgb, dashed=False, rng=None):
    h, w, _ = a.shape
    y = np.arange(h)[:, None]
    soft = np.clip(1.0 - np.abs(y - rows) / (width_px / 2), 0, 1) ** 0.35        # slightly soft edges
    m = np.broadcast_to(soft, (h, w)).copy()
    if dashed:
        x = np.arange(w)[None]
        m *= ((x > 0.28 * w) & (x < 0.72 * w)).astype(float)                    # one dash per 1.25 m (as material 1)
    tex = a.mean(2, keepdims=True) / 255.0                                       # keep the asphalt's grain in the paint
    col = np.asarray(rgb, float)[None, None] * (0.88 + 0.24 * tex)
    return a * (1 - m[..., None]) + col * m[..., None]


def road_texture(rng, centre):
    a = clean_asphalt(np.asarray(Image.open(BASE).convert("RGB")).astype(float))
    road = slice(122, 902)
    dark = rng.uniform(0.45, 1.35)
    contrast = rng.uniform(0.8, 1.2)
    cast = 1 + rng.uniform(-0.06, 0.06, 3)
    m = a[road].mean()
    a[road] = ((a[road] - m) * contrast + m) * dark * cast
    # wear: big soft blotches, darker or lighter
    noise = rng.normal(size=(8, 8))
    blot = np.asarray(Image.fromarray(((noise - noise.min()) / np.ptp(noise) * 255).astype(np.uint8)).resize(
        (1024, 1024), Image.BICUBIC)).astype(float) / 255 - 0.5
    a[road] *= (1 + rng.uniform(0.0, 0.25) * blot[road])[..., None]
    a[:122] *= rng.uniform(0.7, 1.15)                                            # the dirt shoulders
    a[902:] *= rng.uniform(0.7, 1.15)
    wb = rng.uniform(0.78, 1.0) * 255
    width = rng.uniform(0.026, 0.036) * PX_PER_M
    for r in EDGE_ROWS:
        a = paint(a, r, width, (wb, wb, wb * rng.uniform(0.95, 1.0)))
    if centre != "none":
        yel = (rng.uniform(220, 250), rng.uniform(165, 200), rng.uniform(20, 60))
        a = paint(a, MID_ROW, rng.uniform(0.026, 0.036) * PX_PER_M, yel, dashed=(centre == "dashed"))
    return np.clip(a, 0, 255).astype(np.uint8), dict(asphalt=round(dark, 2), centre=centre)


GROUNDS = {"sand": (1.0, 1.0, 1.0), "grey": (0.72, 0.72, 0.76), "greenish": (0.62, 0.78, 0.5),
           "reddish": (1.0, 0.74, 0.6), "dark": (0.45, 0.42, 0.40), "pale": (1.0, 1.0, 0.95)}


PROPS = os.path.join(HERE, "props")
#        prop folder         count range  distance from the road centre (m)  scale     keep-out radius (m, x scale)
PROP_KINDS = {"tree": (["Broadleaf_Mobile", "oak-01"], (0, 40), (2.5, 14.0), (0.7, 1.3), 1.0),
              "chair": (["chair"], (0, 6), (1.3, 5.0), (0.9, 1.1), 0.35),
              "cone": (["cone"], (0, 14), (1.2, 4.0), (0.9, 1.2), 0.15)}
MIN_FROM_CENTRE = 1.2        # m: nothing nearer the road centre than this (the line is at 0.5, the strip edge 0.625)


def centre_line(name):
    """the road centre (m) from the loop's nodes (right lane, 0.26 m right of the centre: loops.GEOMETRY)"""
    n = np.load(os.path.join(DRIVER, "simdata", f"nodes_{name}.npz"))["nodes"]
    d = np.roll(n, -1, 0) - np.roll(n, 1, 0)
    d /= np.hypot(*d.T)[:, None]
    return n + 0.26 * np.c_[-d[:, 1], d[:, 0]]


def scatter(name, rng, kinds=("tree", "chair", "cone")):
    """prop= lines: trees, chairs, cones at random places beside the road, never on it (keep-out radius + margin
    from every centre point), never on each other"""
    c = centre_line(name)
    placed, lines = [], []
    for kind in kinds:
        folders, (lo, hi), (dmin, dmax), (smin, smax), keep = PROP_KINDS[kind]
        n = int(rng.integers(lo, hi + 1)) if rng.random() > 0.2 else 0      # 1 road in 5 without this kind
        for _ in range(n):
            for _try in range(50):
                i = rng.integers(len(c))
                t = c[(i + 1) % len(c)] - c[i - 1]
                left = np.array([-t[1], t[0]]) / np.hypot(*t)
                s = rng.uniform(smin, smax)
                p = c[i] + rng.choice([-1, 1]) * rng.uniform(dmin, dmax) * left
                need = max(MIN_FROM_CENTRE, dmin) + keep * s if kind == "tree" else max(MIN_FROM_CENTRE, dmin)
                if np.hypot(*(c - p).T).min() < need:
                    continue
                if placed and min(np.hypot(*(q - p)) - r - keep * s for q, r in placed) < 0.3:
                    continue
                placed.append((p, keep * s))
                f = os.path.join(PROPS, folders[int(rng.integers(len(folders)))])
                lines.append(f"prop={f},{p[0] * 8:.2f},{p[1] * 8:.2f},{rng.uniform(0, 360):.0f},{s:.2f}")
                break
    return lines


def style(name, force_centre=None):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    centre = force_centre or rng.choice(["solid", "dashed"])
    img, info = road_texture(rng, centre)
    os.makedirs(TEX, exist_ok=True)
    tex_path = os.path.join(TEX, f"{name}_road.png")
    Image.fromarray(img).save(tex_path)
    g = rng.choice(list(GROUNDS))
    tint = np.clip(np.array(GROUNDS[g]) * rng.uniform(0.9, 1.1, 3), 0, 1)
    warm = rng.uniform(-1, 1)                                                    # -1 cool .. +1 warm
    sun_col = np.clip([1.0, 0.95 - 0.05 * warm, 0.9 - 0.2 * warm], 0, 1) if warm > 0 else \
        np.clip([0.9 + 0.1 * (1 + warm), 0.93, 1.0], 0, 1)
    lines = [f"road_texture={tex_path}",
             f"ground_tiling={rng.uniform(400, 2000):.0f}",
             "ground_tint=" + ",".join(f"{v:.3f}" for v in tint),
             f"sun_intensity={rng.uniform(0.55, 1.4):.2f}",
             "sun_color=" + ",".join(f"{v:.3f}" for v in sun_col),
             f"sun_rotation={rng.uniform(25, 85):.0f},{rng.uniform(0, 360):.0f}",
             f"shadow_strength={rng.uniform(0.3, 1.0):.2f}",
             "sky_tint=" + ",".join(f"{v:.3f}" for v in np.clip(0.5 + rng.uniform(-0.15, 0.15, 3), 0, 1)),
             f"sky_exposure={rng.uniform(0.8, 1.6):.2f}"]
    if rng.random() < 0.5:
        amb = rng.uniform(0.25, 0.55)
        lines.append("ambient=" + ",".join(f"{amb * c:.3f}" for c in rng.uniform(0.9, 1.1, 3)))
    lines += scatter(name, rng)
    os.makedirs(LOOPS, exist_ok=True)
    open(os.path.join(LOOPS, f"{name}.style.txt"), "w", newline="\n").write("\n".join(lines) + "\n")
    print(f"{name}: asphalt x{info['asphalt']}, centre {centre}, ground {g}", flush=True)


RRL_FLOOR = os.path.join(HERE, "base", "rrl", "floor3.png")   # roboracingleague_1's floor (its lines painted in)
RRL_PX_M = (185.0, 257.0)    # px per metre across (x) and down (y) the floor picture: the two lines of its top straight
#                              are 255 px apart = 0.99 m; its plane is stretched 2.2 x 0.8, so x and y differ
RRL_CLEAN = (0, 1500, 60, 1620)   # x0, x1, y0, y1 of a part of the floor without lines (left of the track)
GROUND_M = 1250.0            # generated_road's ground plane: 10 units x scale 1000 = 10,000 world units = 1250 m


def tileable(img, axis, frac=0.12):
    """cross-fade the two ends of `img` along `axis` so it repeats without a seam"""
    n = img.shape[axis]
    k = int(n * frac)
    a = np.moveaxis(img, axis, 0).astype(float)
    w = np.linspace(0, 1, k)[:, None, None]
    head = a[:k].copy()
    a[:k] = head * w + a[n - k:] * (1 - w)
    return np.moveaxis(a[:n - k], 0, axis)


def rrl_crop(rng, metres_x, metres_y, out_px):
    """a random piece of the clean floor, metres_x x metres_y, resampled to out_px (isotropic in metres)"""
    f = Image.open(RRL_FLOOR).convert("RGB")
    wx, wy = int(metres_x * RRL_PX_M[0]), int(metres_y * RRL_PX_M[1])
    x0 = int(rng.uniform(RRL_CLEAN[0], RRL_CLEAN[1] - wx))
    y0 = int(rng.uniform(RRL_CLEAN[2], RRL_CLEAN[3] - wy))
    return np.asarray(f.crop((x0, y0, x0 + wx, y0 + wy)).resize(out_px, Image.LANCZOS)).astype(float)


def rrl_style(name):
    """roboracingleague_1's floor as road AND ground, its white lines (4.7 cm, no yellow); the light still varies"""
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    # road: 1.25 m along (repeats) x 1.25 m across; the strip's v runs down the picture
    a = rrl_crop(rng, 1.25 * 1.15, 1.25, (int(1024 * 1.15), 1024))
    a = tileable(a, axis=1)
    a = np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS)).astype(float)
    for r in EDGE_ROWS:
        a = paint(a, r, 0.047 * PX_PER_M, (243, 249, 247))
    os.makedirs(TEX, exist_ok=True)
    road = os.path.join(TEX, f"{name}_road.png")
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(road)
    # ground: a 4 m piece, tileable both ways
    g = rrl_crop(rng, 4.0 * 1.15, 4.0 * 1.15, (1178, 1178))
    g = tileable(tileable(g, 0), 1)
    ground = os.path.join(TEX, f"{name}_ground.png")
    Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS).save(ground)
    lines = [f"road_texture={road}", f"ground_texture={ground}", f"ground_tiling={GROUND_M / 4.0:.1f}",
             "ground_tint=1,1,1",
             f"sun_intensity={rng.uniform(0.6, 1.2):.2f}",
             f"sun_rotation={rng.uniform(40, 85):.0f},{rng.uniform(0, 360):.0f}",
             f"shadow_strength={rng.uniform(0.3, 0.8):.2f}",
             f"sky_exposure={rng.uniform(0.9, 1.4):.2f}"]
    if rng.random() < 0.5:
        amb = rng.uniform(0.3, 0.55)
        lines.append(f"ambient={amb:.3f},{amb:.3f},{amb:.3f}")
    lines += scatter(name, rng, kinds=("chair", "cone"))                 # a hall: chairs and cones, no trees
    open(os.path.join(LOOPS, f"{name}.style.txt"), "w", newline="\n").write("\n".join(lines) + "\n")
    print(f"{name}: roboracingleague_1 floor (road and ground), white lines 4.7 cm, no yellow", flush=True)


def main():
    for arg in sys.argv[1:]:
        name, _, force = arg.partition(":")
        if force == "rrl":
            rrl_style(name)
        else:
            style(name, force or None)


if __name__ == "__main__":
    main()
