"""v6 looks, second generation: everything random per road (seeded by its name), much wider than make_styles.style.
Writes sim/v6_textures/<name>_road.png, <name>_ground.png and simdata/loops/<name>.style.txt (read by V6Style.cs).

ROAD surface (1024 px = the 1.25 m strip; white edge lines always at +-0.5 m, rows 105 / 921):
    asphalt (generated_road's, darkness x0.45..1.35) | race asphalt tinted red / blue / green | cracked asphalt |
    concrete | wood floor | dark wood | roboracingleague_1's floor | carpet (fine noise)
    centre line: none (~1 road in 3) / solid yellow / dashed yellow - never white (the masks' classes)
GROUND (generated_road's 1250 m plane, tiled):
    natural (sand, grass, rocky grass, hay, ice) | built (concrete, cracked asphalt, wood, rrl floor) |
    fun (checkerboard, emoji sheet, red-white swirl, number grids, aerial photo, graffiti, Places365 photos, polka
    dots, camouflage, coloured tiles)
BESIDE THE ROAD (never nearer than 1.2 m to the centre, i.e. 0.7 m beyond the line, by their footprint; no collider):
    trees, chairs, cones (props/), barrels, boxes / pillars / balls, picture boards on posts facing the road, graffiti
    wall pieces, far giant landmarks
LIGHT: day | dusk (low orange sun) | overcast | dim (night-like, still lit), sometimes fog

    py -3.13 project/v6/sim_style/make_looks.py loop_v6_mix6 loop_v6_mix7 ...
    py -3.13 project/v6/sim_style/make_looks.py loop_v6_chain1:rrl     (road and ground = rrl floor, no trees)
    ... loop_v6_mix4:skyeye  (the eye replaces the sun)   ... loop_v6_mix1:eyes  (eyes beside the road, not trees)
"""
import glob
import os
import sys
import zlib

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_styles as MS  # noqa: E402  (asphalt texture, paint, tileable, rrl floor, props, centre line)

IMG = os.path.join(HERE, "images", "sim")
PLACES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "v5", "assets", "places365", "images")
TEX, LOOPS, PX_PER_M, GROUND_M = MS.TEX, MS.LOOPS, MS.PX_PER_M, MS.GROUND_M
W = 8.0                                                                  # world units per metre


def P(name):
    return os.path.join(IMG, name)


SURFACE_IMG = {"cracked": ("AsphaltCracked.png", 2.0), "concrete": ("Concrete.png", 1.5),
               "wood": ("Wooden_Floor4_4K_Albedo.png", 2.0), "darkwood": ("T_mat_intDoor4_dark_weathered_AT.png", 1.5),
               "planks": ("PXL_20210521_210331421.png", 3.0)}               # image, metres it covers
GROUND_IMG = {  # image, metres one copy covers (range)
    "sand": ("SandAlbedo.png", (2, 8)), "grass": ("GrassHillAlbedo.png", (2, 6)),
    "rocky": ("GrassRockyAlbedo.png", (2, 6)), "hay": ("hay.png", (2, 6)), "ice": ("ice.png", (2, 8)),
    "concrete": ("Concrete.png", (1.5, 4)), "cracked": ("AsphaltCracked.png", (2, 5)),
    "wood": ("Wooden_Floor4_4K_Albedo.png", (2, 4)), "darkwood": ("T_mat_intDoor4_dark_weathered_AT.png", (1.5, 3)),
    "emoji": ("EmojiOne.png", (3, 12)), "swirl": ("spinning.png", (4, 20)), "numbers": ("NumberUEA.png", (2, 8)),
    "aerial": ("thunderhill.png", (10, 40)), "graffiti": ("wall3.png", (3, 8)), "blue": ("blue_ramp.png", (2, 6)),
    "ramp": ("shattner_ramp.png", (2, 6)), "grid": ("GridBox_Default.png", (1, 4)),
    "greengrid": ("GridBox_Collider.png", (1, 4)), "chevy": ("Chevrolet-Suburban.png", (3, 10)),
}
POSTERS = ["alpine-gt4-interceptor.png", "Renault_Digital_Block.png", "logo-epita.png", "websites.png",
           "donkey-car-graphic_orig.png", "dude_walking.png", "hipster_coffee.png", "stop_sign.png",
           "roundabout-sign.png", "Chevrolet-Suburban.png", "Raspberry-Pi-3-Flat-Top.png", "EmojiOne.png",
           "plusone.png", "minusone.png", "wall0.png", "wall2.png", "wall4.png", "side1.png", "side3.png",
           "IMG_0501.png", "PXL_20210521_205016480_cropped.png"]


# ---------------------------------------------------------------- road surface
SHOULDER = 0.128      # m from a white line's centre to the strip's edge (generated_road's own: 0.625 - 0.497)
TEXN = 1024
# 8 existing roads given a wider road (room between their own parts >= width + shoulders + 0.3 m); the others keep
# 1.0 m, new roads read theirs from simdata/loops/<name>.road.json (road_gen_gpu.py)
WIDEN = {"loop_v6_mix15": 1.8, "loop_v6_mix3": 1.8, "loop_v6_mix21": 1.6, "loop_v6_mix26": 1.6, "loop_v6_mix12": 1.6,
         "loop_v6_mix19": 1.4, "loop_v6_mix17": 1.4, "loop_v6_mix2": 1.2}


def road_spec(name):
    """(road width between the white lines' centres, shoulder) of a road (m)"""
    p = os.path.join(LOOPS, f"{name}.road.json")
    if os.path.exists(p):
        r = __import__("json").load(open(p))
        return float(r.get("road_w", 1.0)), float(r.get("shoulder", SHOULDER))
    return WIDEN.get(name, 1.0), SHOULDER


def layout(road_w, shoulder):
    """the strip and its texture: half-width (m), pixels per metre across, PNG row of a lateral offset (+ left)"""
    half = road_w / 2 + shoulder
    return dict(half=half, ppm=TEXN / (2 * half), row=lambda lat: TEXN * (lat / half + 1) / 2)


def tile_crop(img, metres, along_m, across_m, rng):
    """a random piece of a tiled picture (one copy = `metres` wide) covering along_m x across_m, as 1024 x 1024
    (along = columns, the texture's u; repeats seamlessly along)"""
    a = np.asarray(img.convert("RGB")).astype(float)
    ppm = a.shape[1] / metres
    na, nc = int(along_m * 1.15 * ppm), int(across_m * ppm)
    reps = int(np.ceil(max(na, nc) * 1.3 / min(a.shape[:2]))) + 1
    big = np.tile(a, (reps, reps, 1))
    y0, x0 = rng.integers(0, big.shape[0] - nc), rng.integers(0, big.shape[1] - na)
    piece = MS.tileable(big[y0:y0 + nc, x0:x0 + na], axis=1)
    return np.asarray(Image.fromarray(np.clip(piece, 0, 255).astype(np.uint8)).resize((TEXN, TEXN),
                                                                                         Image.LANCZOS)).astype(float)


def bands(core, shoulder, lay, road_w):
    """generated_road's texture re-laid for this width: its asphalt core between the lines, its dirt shoulders outside"""
    r_lo, r_hi = int(round(lay["row"](-road_w / 2))), int(round(lay["row"](road_w / 2)))
    out = np.zeros((TEXN, TEXN, 3))
    rs = lambda a, h: np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((TEXN, max(h, 1)),  # noqa
                                                                                              Image.LANCZOS)).astype(float)
    out[r_lo:r_hi] = rs(core, r_hi - r_lo)
    out[:r_lo] = rs(shoulder[:92], r_lo)
    out[r_hi:] = rs(shoulder[936:], TEXN - r_hi)
    return out


def road_surface(rng, lay, road_w):
    kind = rng.choice(["asphalt", "asphalt", "race", "cracked", "concrete", "wood", "darkwood", "planks", "rrl",
                       "carpet"])
    if kind in ("asphalt", "race"):
        base = MS.clean_asphalt(np.asarray(Image.open(MS.BASE).convert("RGB")).astype(float))
        core = base[122:902].copy()
        if kind == "race":
            tint = {"red": (1.35, 0.75, 0.7), "blue": (0.75, 0.9, 1.35), "green": (0.8, 1.25, 0.8)}[
                rng.choice(["red", "blue", "green"])]
            core *= np.array(tint) * rng.uniform(0.8, 1.1)
        else:
            core *= rng.uniform(0.45, 1.35)
        a = bands(core, base, lay, road_w)
    elif kind == "rrl":
        a = rrl_surface(rng, lay)
    elif kind == "carpet":
        base = np.array(rng.uniform(40, 170, 3))
        a = base + rng.normal(0, 18, (TEXN, TEXN, 1)) * rng.uniform(0.6, 1.2, 3)
    else:
        f, m = SURFACE_IMG[kind]
        a = tile_crop(Image.open(P(f)), m, 1.25, 2 * lay["half"], rng) * rng.uniform(0.75, 1.2)
    return np.clip(a, 0, 255), kind


def rrl_surface(rng, lay):
    a = MS.rrl_crop(rng, 1.25 * 1.15, 2 * lay["half"], (int(TEXN * 1.15), TEXN))
    a = MS.tileable(a, axis=1)
    return np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((TEXN, TEXN))).astype(float)


def paint_lines(a, rng, lay, road_w, centre, white_w=None, white_rgb=None):
    """white edge lines (real width 2.5-5 cm, whatever the road's width) and the centre line; -> picture, spec"""
    ww = white_w if white_w is not None else rng.uniform(0.025, 0.05)
    wb = rng.uniform(0.82, 1.0) * 255
    rgb = white_rgb or (wb, wb, wb * rng.uniform(0.95, 1.0))
    lines = []
    for kind, lat in (("left", road_w / 2), ("right", -road_w / 2)):
        r = lay["row"](lat)
        a = MS.paint(a, r, ww * lay["ppm"], rgb)
        lines.append(dict(kind=kind, row=round(float(r), 2), width_px=round(float(ww * lay["ppm"]), 2)))
    if centre != "none":
        yw = rng.uniform(0.025, 0.04)
        yel = (rng.uniform(220, 250), rng.uniform(165, 200), rng.uniform(20, 60))
        r = lay["row"](0.0)
        a = MS.paint(a, r, yw * lay["ppm"], yel, dashed=(centre == "dashed"))
        lines.append(dict(kind="yellow", row=round(float(r), 2), width_px=round(float(yw * lay["ppm"]), 2),
                          dash=[0.28, 0.72] if centre == "dashed" else None))
    return np.clip(a, 0, 255).astype(np.uint8), lines


def visibility(name):
    """the road's line-visibility setting (simdata/loops/<name>.visibility.json, written by
    project/v6/research/fix_line_contrast.py from the line contrast MEASURED in the simulator; none = as drawn):
    surface_gain darkens the road surface (never its lines), light_boost brightens the light. No random draws: every
    other part of the look stays exactly as it was."""
    p = os.path.join(LOOPS, f"{name}.visibility.json")
    v = __import__("json").load(open(p)) if os.path.exists(p) else {}
    return float(v.get("surface_gain", 1.0)), float(v.get("light_boost", 1.0))


def light_setting(name):
    """simdata/loops/<name>.light.json {"boost": b}: the whole light x b so the picture's brightness falls in the test
    tracks' range (2026-11-28: over 80 %% of roads in it, some darker kept); written by
    project/v6/research/fix_brightness.py from the brightness MEASURED in the simulator"""
    p = os.path.join(LOOPS, f"{name}.light.json")
    return float(__import__("json").load(open(p)).get("boost", 1.0)) if os.path.exists(p) else 1.0


def boost_light(lines, b):
    """the light x b: sky exposure, ambient light and the sun (the sky exposure counts most for the lines' contrast,
    research/v6; the sun too, or a dim / low-sun road's lines stay grey however dark the road is)"""
    if b == 1.0:
        return lines
    out = []
    for ln in lines:
        k, _, v = ln.partition("=")
        if k == "sky_exposure":
            ln = f"sky_exposure={float(v) * b:.2f}"
        elif k == "ambient":
            ln = "ambient=" + ",".join(f"{min(float(x) * b, 1.2):.2f}" for x in v.split(","))
        elif k == "sun_intensity":
            ln = f"sun_intensity={min(float(v) * b, 1.6):.2f}"
        out.append(ln)
    return out


def surface_redraw(name):
    """simdata/loops/<name>.surface.json {"redraw": n}: the road surface had stripes along the road nearly as bright
    as the white lines (2026-11-28: they can harm the model), so it is drawn again (the n-th time) with its own
    random draws; the painted lines and the rest of the look are unchanged. Written by research/fix_surfaces.py"""
    p = os.path.join(LOOPS, f"{name}.surface.json")
    return int(__import__("json").load(open(p)).get("redraw", 0)) if os.path.exists(p) else 0


def road_texture(rng, name):
    road_w, sh = road_spec(name)
    lay = layout(road_w, sh)
    a, kind = road_surface(rng, lay, road_w)
    redraw = surface_redraw(name)
    if redraw:                                                           # line-like streaks: another surface, own draws
        a, kind = road_surface(np.random.default_rng(zlib.crc32(f"surface{redraw}:{name}".encode())), lay, road_w)
        kind += f" (redrawn #{redraw}: the first had line-like streaks)"
    a = a * visibility(name)[0]                                          # the surface only: the lines come after
    centre = rng.choice(["none", "solid", "dashed"], p=[0.35, 0.35, 0.3])
    img, lines = paint_lines(a, rng, lay, road_w, centre)
    spec = dict(road_width=round(lay["half"] * 8, 4), road_w=road_w, shoulder=sh, lines=lines)
    return img, kind, centre, spec


def save_road(name, img, spec):
    """the texture, the line layout (lines_v6.py) and the road's half-width for the expert (geometry.json)"""
    import json
    road = os.path.join(TEX, f"{name}_road.png")
    Image.fromarray(img).save(road)
    json.dump(spec, open(os.path.join(LOOPS, f"{name}.lines.json"), "w"), indent=1)
    gp = os.path.join(MS.DRIVER, "simdata", "geometry.json")
    g = json.load(open(gp))
    e = g.get(name, {})
    # the exact strip centre (RoadBuilder: 2.2 world units left of the nodes) for every v6 road: the experts are all
    # re-solved in v6 mode, so experts and the line masks (lines_v6.py) use the same geometry
    e.update(offset=0.275, half_width=spec["road_w"] / 2)
    e["note"] = "v6 road (make_looks.py): strip centre 0.275 m left of the nodes, lines at +-half_width"
    g[name] = e
    json.dump(g, open(gp, "w"), indent=1)
    return road


# ---------------------------------------------------------------- ground
def ground_texture(rng, name, force=None, exclude=()):
    kinds = ["tinted sand"] * 3 + list(GROUND_IMG) + ["places", "places", "rrl", "dots", "camo", "tiles", "checker"]
    kind = force or rng.choice([k for k in kinds if k not in exclude])
    if kind == "tinted sand":
        return None, GROUND_M / rng.uniform(0.8, 3.0), kind
    if kind in GROUND_IMG:
        f, (lo, hi) = GROUND_IMG[kind]
        im = Image.open(P(f)).convert("RGB")
        im.thumbnail((1024, 1024))
        return im, GROUND_M / rng.uniform(lo, hi), kind
    if kind == "places":
        fs = sorted(glob.glob(os.path.join(PLACES, "*.jpg")))
        k = int(rng.integers(2, 5))                                      # a k x k mosaic of photos
        tiles = [Image.open(fs[int(rng.integers(len(fs)))]).convert("RGB").resize((256, 256)) for _ in range(k * k)]
        im = Image.new("RGB", (256 * k, 256 * k))
        for i, t in enumerate(tiles):
            im.paste(t, ((i % k) * 256, (i // k) * 256))
        return im, GROUND_M / (k * rng.uniform(1.5, 5.0)), f"places365 x{k * k}"
    if kind == "rrl":
        g = MS.rrl_crop(rng, 4.6, 4.6, (1178, 1178))
        g = MS.tileable(MS.tileable(g, 0), 1)
        return Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)), GROUND_M / 4.0, kind
    n = 512
    y, x = np.mgrid[0:n, 0:n] / n
    c1, c2 = rng.uniform(0, 255, 3), rng.uniform(0, 255, 3)
    if kind == "dots":
        m = (((x * 4) % 1 - 0.5) ** 2 + ((y * 4) % 1 - 0.5) ** 2) < rng.uniform(0.04, 0.12)
    elif kind == "checker":
        m = ((np.floor(x * 2) + np.floor(y * 2)) % 2) == 1
    elif kind == "tiles":
        cols = rng.uniform(0, 255, (16, 3))
        idx = (np.floor(x * 4) + 4 * np.floor(y * 4)).astype(int)
        a = cols[idx] * (1 - 0.15 * ((x * 4 % 1 < 0.03) | (y * 4 % 1 < 0.03)))[..., None]
        return Image.fromarray(a.astype(np.uint8)), GROUND_M / rng.uniform(1, 4), kind
    else:                                                                # camo: blurred noise, 3 colours
        nz = np.asarray(Image.fromarray((rng.random((16, 16)) * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC))
        c3 = rng.uniform(0, 255, 3)
        a = np.where((nz < 85)[..., None], c1, np.where((nz < 170)[..., None], c2, c3))
        return Image.fromarray(a.astype(np.uint8)), GROUND_M / rng.uniform(2, 8), kind
    a = np.where(m[..., None], c1, c2)
    return Image.fromarray(a.astype(np.uint8)), GROUND_M / rng.uniform(1, 6), kind


# ---------------------------------------------------------------- beside the road
def free_spot(rng, c, placed, dmin, dmax, radius):
    """a point dmin..dmax m from a random centre point, >= max(1.2, dmin) + radius from EVERY centre point and clear of
    the other objects; None if 50 tries fail"""
    for _ in range(50):
        i = rng.integers(len(c))
        t = c[(i + 1) % len(c)] - c[i - 1]
        left = np.array([-t[1], t[0]]) / np.hypot(*t)
        p = c[i] + rng.choice([-1, 1]) * rng.uniform(dmin, dmax) * left
        if np.hypot(*(c - p).T).min() < max(MS.MIN_FROM_CENTRE, dmin) + radius:
            continue
        if placed and min(np.hypot(*(q - p)) - r - radius for q, r in placed) < 0.3:
            continue
        placed.append((p, radius))
        return p
    return None


def facing(c, p):
    """yaw (deg) turning a board's face toward the nearest road point"""
    q = c[np.argmin(np.hypot(*(c - p).T))]
    d = q - p
    return float(np.degrees(np.arctan2(-d[0], -d[1])))


def prim(kind, x, y, z, r, s, col, png=""):
    return (f"prim={kind},{x * W:.2f},{y * W:.2f},{z * W:.2f},{r[0]:.0f},{r[1]:.0f},{r[2]:.0f},"
            f"{s[0] * W:.3f},{s[1] * W:.3f},{s[2] * W:.3f},{col[0]:.2f},{col[1]:.2f},{col[2]:.2f},{png}")


def beside(name, rng, trees=True):
    c = MS.centre_line(name)
    placed, out, info = [], [], []
    out += MS.scatter(name, rng, kinds=("tree", "chair", "cone") if trees else ("chair", "cone"))
    for line in out:                                                     # the props already placed keep their room
        p = line.split("=", 1)[1].split(",")
        placed.append((np.array([float(p[1]), float(p[2])]) / W, 0.5))
    # barrels
    for _ in range(int(rng.integers(0, 10)) if rng.random() < 0.5 else 0):
        p = free_spot(rng, c, placed, 1.3, 6.0, 0.15)
        if p is not None:
            h = rng.uniform(0.25, 0.4)
            out.append(prim("cylinder", p[0], h / 2, p[1], (0, rng.uniform(0, 360), 0), (0.22, h / 2, 0.22),
                            (1, 1, 1), P("Barrel_D.png")))
    # boxes, pillars, balls
    for _ in range(int(rng.integers(0, 25)) if rng.random() < 0.6 else 0):
        kind = rng.choice(["cube", "cube", "cylinder", "sphere", "capsule"])
        size = rng.uniform(0.15, 1.2)
        p = free_spot(rng, c, placed, 1.4, 12.0, size * 0.75)
        if p is None:
            continue
        col = rng.uniform(0, 1, 3)
        if kind == "cube":
            sx, sy, sz = size * rng.uniform(0.5, 1.5, 3)
            out.append(prim("cube", p[0], sy / 2, p[1], (0, rng.uniform(0, 360), 0), (sx, sy, sz), col))
        elif kind == "cylinder":
            h = size * rng.uniform(1, 4)
            out.append(prim("cylinder", p[0], h / 2, p[1], (0, 0, 0), (size * 0.5, h / 2, size * 0.5), col))
        elif kind == "sphere":
            out.append(prim("sphere", p[0], size / 2, p[1], (0, 0, 0), (size, size, size), col))
        else:
            out.append(prim("capsule", p[0], size, p[1], (0, 0, 0), (size * 0.5, size, size * 0.5), col))
    # picture boards on posts, facing the road
    n_board = int(rng.integers(0, 12)) if rng.random() < 0.6 else 0
    fs = sorted(glob.glob(os.path.join(PLACES, "*.jpg")))
    for _ in range(n_board):
        w = rng.uniform(0.5, 2.0)
        h = w * rng.uniform(0.5, 1.0)
        p = free_spot(rng, c, placed, 1.5, 8.0, w / 2)
        if p is None:
            continue
        png = P(POSTERS[int(rng.integers(len(POSTERS)))]) if rng.random() < 0.6 else fs[int(rng.integers(len(fs)))]
        post = rng.uniform(0.1, 1.0)
        yaw = facing(c, p)
        out.append(prim("quad", p[0], post + h / 2, p[1], (0, yaw, 0), (w, h, 1), (1, 1, 1), png))
        out.append(prim("cylinder", p[0], (post + h / 2) / 2, p[1], (0, 0, 0), (0.04, (post + h / 2) / 2, 0.04),
                        (0.3, 0.3, 0.3)))
    # graffiti wall pieces, parallel to the road
    for _ in range(int(rng.integers(0, 6)) if rng.random() < 0.35 else 0):
        L = rng.uniform(1.5, 5.0)
        p = free_spot(rng, c, placed, 2.0, 6.0, L / 2)
        if p is None:
            continue
        h = rng.uniform(0.4, 1.4)
        out.append(prim("quad", p[0], h / 2, p[1], (0, facing(c, p), 0), (L, h, 1), (1, 1, 1),
                        P(f"wall{int(rng.integers(6))}.png")))
    # far giant landmarks
    for _ in range(int(rng.integers(0, 6)) if rng.random() < 0.4 else 0):
        s = rng.uniform(3, 15)
        p = free_spot(rng, c, placed, 15.0, 60.0, s / 2)
        if p is None:
            continue
        kind = rng.choice(["cube", "sphere", "cylinder"])
        h = s * rng.uniform(0.5, 2.5)
        out.append(prim(kind, p[0], h / 2, p[1], (0, rng.uniform(0, 360), 0), (s, h, s), rng.uniform(0, 1, 3)))
    info.append(f"{len(out)} objects")
    return out, info


# ---------------------------------------------------------------- light
def light(rng):
    mood = rng.choice(["day", "day", "dusk", "overcast", "dim"])
    if mood == "day":
        L = [f"sun_intensity={rng.uniform(0.8, 1.4):.2f}", f"sun_rotation={rng.uniform(35, 85):.0f},{rng.uniform(0, 360):.0f}",
             f"shadow_strength={rng.uniform(0.5, 1.0):.2f}", f"sky_exposure={rng.uniform(1.0, 1.6):.2f}",
             "sun_color=1,0.97,0.92"]
    elif mood == "dusk":
        L = [f"sun_intensity={rng.uniform(0.6, 1.0):.2f}", f"sun_rotation={rng.uniform(6, 20):.0f},{rng.uniform(0, 360):.0f}",
             f"sun_color=1,{rng.uniform(0.55, 0.75):.2f},{rng.uniform(0.3, 0.5):.2f}", "shadow_strength=0.9",
             f"sky_exposure={rng.uniform(0.6, 1.0):.2f}", f"sky_tint={rng.uniform(0.5, 0.7):.2f},0.4,0.35"]
    elif mood == "overcast":
        a = rng.uniform(0.45, 0.65)
        L = [f"sun_intensity={rng.uniform(0.3, 0.55):.2f}", f"sun_rotation={rng.uniform(40, 85):.0f},{rng.uniform(0, 360):.0f}",
             "shadow_strength=0.2", f"ambient={a:.2f},{a:.2f},{a * 1.03:.2f}", f"sky_exposure={rng.uniform(0.7, 1.0):.2f}",
             "sky_tint=0.45,0.45,0.45"]
    else:
        a = rng.uniform(0.18, 0.3)
        L = [f"sun_intensity={rng.uniform(0.25, 0.45):.2f}", f"sun_rotation={rng.uniform(20, 60):.0f},{rng.uniform(0, 360):.0f}",
             "sun_color=0.7,0.8,1", "shadow_strength=0.6", f"ambient={a * 0.8:.2f},{a * 0.9:.2f},{a * 1.2:.2f}",
             f"sky_exposure={rng.uniform(0.25, 0.45):.2f}"]
    if rng.random() < 0.25:                                              # fog: road still visible ~3-10 m
        f = rng.uniform(0.002, 0.007)
        g = rng.uniform(0.5, 0.85)
        L.append(f"fog={f:.4f},{g:.2f},{g:.2f},{g * 1.02:.2f}")
        mood += " + fog"
    return L, mood


EYE, EYE_SKY = os.path.join(MS.PROPS, "eye"), os.path.join(MS.PROPS, "eye_sky")


def sky_eye(name, lines, rng):
    """the sun replaced by the eye: sun disc hidden; the eye where the sun is (25 deg up, 75 m from the road's middle,
    ~19 m across), looking down along the sunlight at the road (150 units: ~15 deg across); no fog (it would hide it)"""
    c = MS.centre_line(name)
    mid = (c.max(0) + c.min(0)) / 2
    elev, azim = 25.0, float(rng.uniform(0, 360))
    lines = [ln for ln in lines if not ln.startswith(("sun_rotation=", "fog=", "sun_size="))]
    lines += [f"sun_rotation={elev:.0f},{azim:.0f}", "sun_size=0"]
    e, a = np.radians(elev), np.radians(azim)
    fwd = np.array([np.sin(a) * np.cos(e), -np.sin(e), np.cos(a) * np.cos(e)])   # the sunlight's direction
    D = 600.0                                                            # world units (the camera sees 800)
    pos = np.array([mid[0] * W, 0.0, mid[1] * W]) - fwd * D
    lines.append(f"prop={EYE_SKY},{pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f},{elev:.1f},{azim:.1f},0,150")
    return lines


def ground_eyes(name, lines, rng):
    """the trees replaced by eyes lying beside the road (0.4-2.5 m across), each looking at the nearest road point"""
    c = MS.centre_line(name)
    lines = [ln for ln in lines if not (ln.startswith("prop=") and ("oak" in ln or "Broadleaf" in ln))]
    placed = []
    for ln in lines:
        if ln.startswith(("prop=", "prim=")):
            p = ln.split("=", 1)[1].split(",")
            xz = (float(p[1]), float(p[2])) if ln.startswith("prop=") else (float(p[1]), float(p[3]))
            placed.append((np.array(xz) / W, 0.5))
    n = 0
    for _ in range(int(rng.integers(8, 26))):
        size = rng.uniform(0.4, 2.5)
        p = free_spot(rng, c, placed, 1.6, 12.0, size * 1.2)              # the optic nerve trails behind
        if p is None:
            continue
        q = c[np.argmin(np.hypot(*(c - p).T))]
        yaw = np.degrees(np.arctan2(q[0] - p[0], q[1] - p[1])) + rng.uniform(-20, 20)
        pitch = rng.uniform(-15, 5)
        lines.append(f"prop={EYE},{p[0] * W:.2f},{size / 2 * W:.2f},{p[1] * W:.2f},{pitch:.1f},{yaw:.1f},"
                     f"{rng.uniform(-20, 20):.1f},{size * W:.2f}")
        n += 1
    return lines, n


HALL_WALLS = ["side1.png", "side2.png", "side3.png", "side4.png", "wall0.png", "wall1.png", "wall2.png", "wall3.png",
              "wall4.png", "wall5.png", "WarehouseDarkWallSmall1.png", "WarrenWalll.png", "websites.png",
              "Renault_Digital_Block.png", "logo-epita.png"]
HALL_FLOORS = ["concrete", "cracked", "wood", "darkwood", "rrl", "tiles", "checker", "grid"]


def hall(name, rng, road_w):
    """an indoor hall around the road: wall panels on a rectangle >= 1 m beyond the road's edge (pictures of the
    simulator's halls, warehouse, graffiti, posters), pillars beside the road, sometimes a ceiling (no sky); indoor
    light. Returns (style lines, the floor kind to use)."""
    c = MS.centre_line(name)
    lo, hi = c.min(0), c.max(0)
    edge = road_w / 2 + 0.2
    out = []
    m = rng.uniform(1.0, 3.5) + edge
    x0, y0, x1, y1 = lo[0] - m, lo[1] - m, hi[0] + m, hi[1] + m
    H = rng.uniform(1.5, 4.0)
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        L = np.hypot(bx - ax, by - ay)
        n = max(1, int(L / rng.uniform(2.0, 4.0)))
        yaw = float(np.degrees(np.arctan2(bx - ax, by - ay))) - 90.0     # the panel's width along the side
        for i in range(n):
            t = (i + 0.5) / n
            px, py = ax + t * (bx - ax), ay + t * (by - ay)
            out.append(prim("quad", px, H / 2, py, (0, yaw, 0), (L / n, H, 1), (1, 1, 1),
                            P(HALL_WALLS[int(rng.integers(len(HALL_WALLS)))])))
    placed = []
    for _ in range(int(rng.integers(0, 12))):                            # pillars
        s = rng.uniform(0.15, 0.45)
        p = free_spot(rng, c, placed, edge + 0.6, edge + 5.0, s)
        if p is None:
            continue
        g = rng.uniform(0.3, 0.8)
        out.append(prim(rng.choice(["cube", "cylinder"]), p[0], H / 2, p[1], (0, 0, 0),
                        (s, H if rng.random() < 0.5 else H / 2, s), (g, g, g * rng.uniform(0.9, 1.1))))
    ceiling = rng.random() < 0.5
    if ceiling:                                                          # a slab over the whole hall
        out.append(prim("cube", (x0 + x1) / 2, H + 0.05, (y0 + y1) / 2, (0, 0, 0), (x1 - x0, 0.1, y1 - y0),
                        (1, 1, 1), P("ceiling.png")))
    a = rng.uniform(0.5, 0.85)
    light = [f"sun_intensity={rng.uniform(0.2, 0.5) if ceiling else rng.uniform(0.5, 1.0):.2f}",
             f"sun_rotation={rng.uniform(50, 85):.0f},{rng.uniform(0, 360):.0f}",
             f"shadow_strength={0.15 if ceiling else rng.uniform(0.3, 0.7):.2f}",
             f"ambient={a:.2f},{a * rng.uniform(0.95, 1.02):.2f},{a * rng.uniform(0.95, 1.08):.2f}",
             f"sky_exposure={rng.uniform(0.6, 1.0):.2f}"]
    return out + light, rng.choice(HALL_FLOORS), ceiling


GROUND_GLOSS = "ground_gloss=0"          # generated_road's ground is glossy (0.5): it mirrored the sky into a pale band at
#                                          the horizon that no test track has (docs/research/v6_research.md 1c)
FAR_SHARE = 0.0                          # open roads that get distant scenery (buildings, walls, tree lines)


def far_scenery(name, rng):
    """distant scenery all around, 12-52 m beyond the farthest road part (never near the road): building blocks with
    wall / poster pictures, long walls, tree lines, facing the road; like the test tracks' halls, stands and trees"""
    c = MS.centre_line(name)
    mid = (c.max(0) + c.min(0)) / 2
    r0 = np.hypot(*(c - mid).T).max() + 12.0
    out = []
    for a in np.linspace(0, 2 * np.pi, int(rng.integers(14, 24)), endpoint=False) + rng.uniform(0, 0.3):
        a += rng.uniform(-0.1, 0.1)
        r = r0 + rng.uniform(0, 40)
        x, y = mid + r * np.array([np.cos(a), np.sin(a)])
        yaw = float(np.degrees(np.arctan2(mid[0] - x, mid[1] - y)))
        kind = rng.choice(["building", "wall", "trees"])
        if kind == "building":
            w, h, d = rng.uniform(4, 14), rng.uniform(3, 15), rng.uniform(3, 10)
            g = rng.uniform(0.4, 0.9)
            out.append(prim("cube", x, h / 2, y, (0, yaw, 0), (w, h, d), (g, g, g * rng.uniform(0.9, 1.1)),
                            P(HALL_WALLS[int(rng.integers(len(HALL_WALLS)))])))
        elif kind == "wall":
            w, h = rng.uniform(8, 25), rng.uniform(2, 6)
            out.append(prim("quad", x, h / 2, y, (0, yaw + 180, 0), (w, h, 1), (1, 1, 1),
                            P(HALL_WALLS[int(rng.integers(len(HALL_WALLS)))])))
        else:
            side = np.array([np.cos(a + np.pi / 2), np.sin(a + np.pi / 2)])
            for k in range(int(rng.integers(4, 10))):
                p = np.array([x, y]) + side * (k - 4) * rng.uniform(2, 4)
                tree = os.path.join(MS.PROPS, rng.choice(["oak-01", "Broadleaf_Mobile"]))
                out.append(f"prop={tree},{p[0] * W:.2f},{p[1] * W:.2f},{rng.uniform(0, 360):.0f},"
                           f"{rng.uniform(1.5, 3.0):.2f}")
    return out


GROUND_TARGET, GROUND_K = 110.0, (0.4, 0.85)   # the operator (2026-11-28): grounds darker, not black, bright ones most
_tex_mean = {}


def ground_darken(lines):
    """every ground's tint x k: k = 110 / its brightness (texture mean grey x tint), kept within 0.4..0.85: every
    ground at least 15 % darker, white / bright ones down to ~110 (generated_track's grass level), never black"""
    tex = next((ln.split("=", 1)[1] for ln in lines if ln.startswith("ground_texture=")),
               os.path.join(HERE, "base", "ground_sand.png"))              # no texture: the scene's own sand
    if tex not in _tex_mean:
        _tex_mean[tex] = float(np.asarray(Image.open(tex).convert("L")).mean())
    out = []
    for ln in lines:
        if ln.startswith("ground_tint="):
            t = np.array([float(x) for x in ln.split("=", 1)[1].split(",")])
            k = float(np.clip(GROUND_TARGET / max(_tex_mean[tex] * t.mean(), 1.0), *GROUND_K))
            ln = "ground_tint=" + ",".join(f"{v * k:.3f}" for v in t)
        out.append(ln)
    if not any(ln.startswith("ground_tint=") for ln in lines):
        k = float(np.clip(GROUND_TARGET / max(_tex_mean[tex], 1.0), *GROUND_K))
        out.append(f"ground_tint={k:.3f},{k:.3f},{k:.3f}")
    return out


def horizon(name, lines, indoor):
    """the ground never mirrors the sky and is darker (bright grounds most); half the open roads could get distant
    scenery (FAR_SHARE). Own random draws (seeded by the name), so the rest of the look is unchanged."""
    lines = lines + ([GROUND_GLOSS] if GROUND_GLOSS else [])
    rng = np.random.default_rng(zlib.crc32(("far1:" + name).encode()))
    if not indoor and rng.random() < FAR_SHARE:
        return lines + far_scenery(name, rng), ", far scenery"
    return lines, ""


PALE_GROUNDS = ("ice", "grid", "numbers", "pale")   # always white / near-white grounds, and the pale sand tint


def ground_redraw(name):
    """simdata/loops/<name>.ground.json {"redraw": n}: the road's ground looked white in the simulator (the operator,
    2026-11-28: no white / near-white grounds), so it is drawn again (the n-th time) from the non-pale kinds, with its
    own random draws; written by project/v6/research/fix_grounds.py"""
    p = os.path.join(LOOPS, f"{name}.ground.json")
    return int(__import__("json").load(open(p)).get("redraw", 0)) if os.path.exists(p) else 0


def look(name, rrl=False, eyes=None):
    rng = np.random.default_rng(zlib.crc32(("look3:" + name).encode()))
    os.makedirs(TEX, exist_ok=True)
    road_w, sh = road_spec(name)
    MS.MIN_FROM_CENTRE = max(1.2, road_w / 2 + 0.7)                      # nothing nearer than 0.7 m beyond the line
    if rrl:                                                              # roboracingleague_1's floor: road and ground,
        lay = layout(road_w, sh)                                         # its white lines (4.7 cm), no yellow
        img, lns = paint_lines(rrl_surface(rng, lay) * visibility(name)[0], rng, lay, road_w, "none", white_w=0.047,
                               white_rgb=(243, 249, 247))
        road = save_road(name, img, dict(road_width=round(lay["half"] * 8, 4), road_w=road_w, shoulder=sh, lines=lns))
        g = MS.rrl_crop(rng, 4.6, 4.6, (1178, 1178))
        g = MS.tileable(MS.tileable(g, 0), 1)
        gp = os.path.join(TEX, f"{name}_ground.png")
        Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS).save(gp)
        lines = [f"road_texture={road}", f"road_width={lay['half'] * 8:.4f}", f"ground_texture={gp}",
                 f"ground_tiling={GROUND_M / 4.0:.1f}", "ground_tint=1,1,1"]
        H, _, ceiling = hall(name, rng, road_w)
        objs, _ = beside(name, rng, trees=False)
        lines += H + objs
        lines = boost_light(lines, visibility(name)[1] * light_setting(name))
        lines, _ = horizon(name, lines, indoor=True)
        mood = "hall" + (" with ceiling" if ceiling else "")
        open(os.path.join(LOOPS, f"{name}.style.txt"), "w", newline="\n").write("\n".join(lines) + "\n")
        print(f"{name}: {road_w:.1f} m, rrl floor (road + ground), light {mood}, {len(objs)} objects", flush=True)
        return
    img, rkind, centre, spec = road_texture(rng, name)
    road = save_road(name, img, spec)
    lines = [f"road_texture={road}", f"road_width={spec['road_width']:.4f}"]
    indoor = rng.random() < 0.25 and eyes is None                        # 1 road in 4: an indoor hall
    if indoor:
        H, floor, ceiling = hall(name, rng, road_w)
    gim, tiling, gkind = ground_texture(rng, name, force=floor if indoor else None)
    if gim is None:
        tint = np.clip(np.array(MS.GROUNDS[rng.choice(list(MS.GROUNDS))]) * rng.uniform(0.9, 1.1, 3), 0, 1)
        lines += [f"ground_tiling={tiling:.1f}", "ground_tint=" + ",".join(f"{v:.3f}" for v in tint)]
    else:
        gp = os.path.join(TEX, f"{name}_ground.png")
        gim.save(gp)
        lines += [f"ground_texture={gp}", f"ground_tiling={tiling:.1f}",
                  "ground_tint=" + ",".join(f"{v:.3f}" for v in np.clip(rng.uniform(0.85, 1.05, 3), 0, 1))]
    redraw = ground_redraw(name)
    if redraw:                                                           # its ground looked white in the simulator
        lines = [ln for ln in lines if not ln.startswith(("ground_texture=", "ground_tiling=", "ground_tint="))]
        rng2 = np.random.default_rng(zlib.crc32(f"ground{redraw}:{name}".encode()))   # own draws: the rest unchanged
        force = rng2.choice([f for f in HALL_FLOORS if f not in PALE_GROUNDS]) if indoor else None
        gim, tiling, gkind = ground_texture(rng2, name, force=force, exclude=PALE_GROUNDS)
        if gim is None:
            tint = np.clip(np.array(MS.GROUNDS[rng2.choice([g for g in MS.GROUNDS if g not in PALE_GROUNDS])])
                           * rng2.uniform(0.9, 1.1, 3), 0, 1)
            lines += [f"ground_tiling={tiling:.1f}", "ground_tint=" + ",".join(f"{v:.3f}" for v in tint)]
        else:
            gp = os.path.join(TEX, f"{name}_ground.png")
            gim.save(gp)
            lines += [f"ground_texture={gp}", f"ground_tiling={tiling:.1f}",
                      "ground_tint=" + ",".join(f"{v:.3f}" for v in np.clip(rng2.uniform(0.85, 1.05, 3), 0, 1))]
        gkind += f" (redrawn #{redraw}: the first ground looked white)"
    if indoor:
        objs, _ = beside(name, rng, trees=False)
        lines += H + objs
        mood = "hall" + (" with ceiling" if ceiling else "")
    else:
        L, mood = light(rng)
        lines += L
        objs, _ = beside(name, rng)
        lines += objs
    extra = ""
    if eyes == "skyeye":
        lines = sky_eye(name, lines, rng)
        extra = ", THE EYE in the sun's place"
    elif eyes == "eyes":
        lines, n = ground_eyes(name, lines, rng)
        extra = f", {n} EYES beside the road instead of trees"
    gain, boost = visibility(name)
    lines = boost_light(lines, boost)
    lines, far = horizon(name, lines, indoor)
    extra += far
    if gain != 1.0 or boost != 1.0:
        extra += f", line visibility: surface x{gain:.2f}, light x{boost:.2f}"
    open(os.path.join(LOOPS, f"{name}.style.txt"), "w", newline="\n").write("\n".join(lines) + "\n")
    print(f"{name}: {road_w:.1f} m, road {rkind}, centre {centre}, ground {gkind}, light {mood}, {len(objs)} objects"
          f"{extra}", flush=True)


# ---------------------------------------------------------------- generation 4: real roads (2026-11-28)
# Every road: ASPHALT only (some variety, not too much; ~1 in 5 mildly coloured), darker wheel-worn bands, bright
# white edge lines, a yellow centre line (dashed / solid / sometimes none); natural grounds, trees, sometimes a guard
# rail, distant buildings / walls / tree lines; day / overcast / golden hour (never dim); ~1 road in 5 an indoor hall
# (as roboracingleague_1 / warehouse) with an asphalt road. Shapes, widths and line positions unchanged.
REAL_GROUNDS = ["grass", "grass", "grass", "rocky", "rocky", "sand", "hay", "concrete", "cracked"]
ASPHALT_TINTS = {"red": (1.18, 0.88, 0.84), "blue": (0.88, 0.95, 1.16), "green": (0.9, 1.12, 0.9)}


def asphalt(rng, lay, road_w):
    """the road surface: the simulator's own asphalt (70 %) or cracked asphalt, darkness x0.65-1.0, 1 in 5 tinted"""
    if rng.random() < 0.7:
        base = MS.clean_asphalt(np.asarray(Image.open(MS.BASE).convert("RGB")).astype(float))
        a = bands(base[122:902] * rng.uniform(0.7, 1.0), base, lay, road_w)
        kind = "asphalt"
    else:
        a = tile_crop(Image.open(P("AsphaltCracked.png")), 2.0, 1.25, 2 * lay["half"], rng) * rng.uniform(0.65, 0.9)
        kind = "cracked asphalt"
    if rng.random() < 0.2:
        t = rng.choice(list(ASPHALT_TINTS))
        a = a * np.array(ASPHALT_TINTS[t])
        kind = f"{t} {kind}"
    rows = np.arange(TEXN)[:, None]                                      # wheel-worn bands
    f = np.ones((TEXN, 1))
    for lat in (-road_w / 4, road_w / 4):
        f -= rng.uniform(0.05, 0.11) * np.exp(-0.5 * ((rows - lay["row"](lat)) / (0.075 * lay["ppm"])) ** 2)
    return np.clip(a * f[..., None], 0, 255), kind


def real_light(rng):
    mood = rng.choice(["day", "day", "day", "overcast", "golden hour"])
    if mood == "day":
        L = [f"sun_intensity={rng.uniform(0.9, 1.25):.2f}", f"sun_rotation={rng.uniform(35, 75):.0f},{rng.uniform(0, 360):.0f}",
             f"shadow_strength={rng.uniform(0.6, 0.9):.2f}", f"sky_exposure={rng.uniform(1.0, 1.3):.2f}",
             "sun_color=1,0.97,0.92"]
    elif mood == "overcast":
        a = rng.uniform(0.6, 0.8)
        L = [f"sun_intensity={rng.uniform(0.5, 0.75):.2f}", f"sun_rotation={rng.uniform(45, 85):.0f},{rng.uniform(0, 360):.0f}",
             "shadow_strength=0.25", f"ambient={a:.2f},{a:.2f},{a * 1.03:.2f}", f"sky_exposure={rng.uniform(0.9, 1.1):.2f}",
             "sky_tint=0.45,0.45,0.45"]
    else:
        L = [f"sun_intensity={rng.uniform(0.85, 1.1):.2f}", f"sun_rotation={rng.uniform(15, 28):.0f},{rng.uniform(0, 360):.0f}",
             f"sun_color=1,{rng.uniform(0.8, 0.9):.2f},{rng.uniform(0.6, 0.75):.2f}", "shadow_strength=0.8",
             f"sky_exposure={rng.uniform(0.95, 1.2):.2f}"]
    return L, mood


def guard_rail(name, rng, road_w):
    c = MS.centre_line(name)
    out, i0 = [], int(rng.integers(len(c)))
    side = rng.choice([-1.0, 1.0])
    for k in range(i0, i0 + min(len(c) // 4, 40), 4):
        p, q = c[k % len(c)], c[(k + 4) % len(c)]
        d = q - p
        left = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-6)
        m = (p + q) / 2 + side * left * (road_w / 2 + 0.9)
        yaw = float(np.degrees(np.arctan2(d[0], d[1]))) - 90.0
        out.append(prim("quad", m[0], 0.12, m[1], (0, yaw, 0), (np.hypot(*d), 0.25, 1), (1, 1, 1), P("railing.png")))
    return out


def real_look(name, indoor_force=False, eyes=None):
    rng = np.random.default_rng(zlib.crc32(("look4:" + name).encode()))
    os.makedirs(TEX, exist_ok=True)
    road_w, sh = road_spec(name)
    lay = layout(road_w, sh)
    MS.MIN_FROM_CENTRE = max(1.2, road_w / 2 + 0.7)
    a, rkind = asphalt(rng, lay, road_w)
    a = a * visibility(name)[0]                                          # the measured line-visibility setting
    r = rng.random()
    centre = "dashed" if r < 0.5 else ("solid" if r < 0.85 else "none")
    img, lines = paint_lines(a, rng, lay, road_w, centre, white_rgb=(245, 245, 240))
    road = save_road(name, img, dict(road_width=round(lay["half"] * 8, 4), road_w=road_w, shoulder=sh, lines=lines))
    out = [f"road_texture={road}", f"road_width={lay['half'] * 8:.4f}"]
    indoor = indoor_force or (rng.random() < 0.2 and eyes is None)
    gkind = rng.choice(REAL_GROUNDS)
    if indoor:
        H, floor, ceiling = hall(name, rng, road_w)
        gkind = rng.choice(["concrete", "cracked", "wood", "darkwood"])
    f, (lo, hi) = GROUND_IMG[gkind]
    gim = Image.open(P(f)).convert("RGB")
    gim.thumbnail((1024, 1024))
    gp = os.path.join(TEX, f"{name}_ground.png")
    gim.save(gp)
    out += [f"ground_texture={gp}", f"ground_tiling={GROUND_M / rng.uniform(lo, hi):.1f}",
            "ground_tint=" + ",".join(f"{v:.3f}" for v in rng.uniform(0.8, 0.95, 3)), GROUND_GLOSS]
    if indoor:
        out += H + MS.scatter(name, rng, kinds=("chair", "cone"))
        mood = "hall" + (" with ceiling" if ceiling else "")
    else:
        L, mood = real_light(rng)
        out += L + MS.scatter(name, rng, kinds=("tree",))
        if rng.random() < 0.4:
            out += guard_rail(name, rng, road_w)
        out += far_scenery(name, rng)
    extra = ""
    if eyes == "skyeye":
        out = sky_eye(name, out, rng)
        extra = ", THE EYE in the sun's place"
    elif eyes == "eyes":
        out, n = ground_eyes(name, out, rng)
        extra = f", {n} EYES beside the road"
    out = boost_light(out, visibility(name)[1] * light_setting(name))
    open(os.path.join(LOOPS, f"{name}.style.txt"), "w", newline="\n").write("\n".join(out) + "\n")
    print(f"{name}: {road_w:.1f} m, road {rkind}, centre {centre}, ground {gkind}, light {mood}{extra}", flush=True)


GENERATION = 4                                                           # 3 = the looks before 2026-11-28 (look())


def main():
    for arg in sys.argv[1:]:
        name, _, opt = arg.partition(":")
        if GENERATION == 4 and opt == "rrl":                             # the chain / tight roads keep roboracingleague_1's
            look(name, rrl=True)                                         # own floor as road and ground, in a hall (the operator)
        elif GENERATION == 4:
            real_look(name, eyes=opt if opt in ("skyeye", "eyes") else None)
        else:
            look(name, rrl=(opt == "rrl"), eyes=opt if opt in ("skyeye", "eyes") else None)


if __name__ == "__main__":
    main()
