"""The 10 synthetic floor backgrounds (floor step, 10 % of samples): multi-scale noise in varied palettes, never a flat
colour and never thin bright streaks (anything line-like would confuse the line target). The lines of the real frame
(final line target + the yellow lines, grown a little for their soft edges) are pasted on top.

    py -3.13 lines/backgrounds.py <out_dir>   -> lines/backgrounds/bg_00..09.png + preview sheets
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

import camera as K
import detect as D
import guided_check as G

H, W = K.SIZE - K.CROP, K.SIZE
OUT = os.path.join(K.HERE, "backgrounds")
# (name, scales px and weights, palette: list of RGB stops from dark to light, fine grain strength)
SPECS = [
    ("dark grey, coarse", [(64, 1.0), (16, 0.5), (4, 0.25)], [(30, 30, 34), (95, 95, 100)], 12),
    ("warm sand, medium", [(32, 1.0), (8, 0.6), (2, 0.2)], [(120, 95, 60), (200, 170, 120)], 10),
    ("cool blue-green", [(48, 1.0), (12, 0.5), (3, 0.3)], [(20, 60, 70), (70, 140, 130)], 14),
    ("bright beige, soft", [(96, 1.0), (24, 0.4)], [(170, 160, 140), (215, 205, 185)], 6),
    ("red-brown blotches", [(40, 1.0), (10, 0.7), (3, 0.3)], [(60, 20, 15), (150, 70, 50), (190, 120, 90)], 12),
    ("green grass-like grain", [(16, 0.6), (6, 1.0), (2, 0.6)], [(30, 60, 20), (90, 140, 50)], 18),
    ("purple-orange", [(80, 1.0), (20, 0.6), (5, 0.3)], [(60, 30, 90), (200, 110, 50)], 10),
    ("mid grey, fine grain", [(8, 1.0), (3, 0.8), (1, 0.5)], [(80, 80, 80), (150, 150, 150)], 20),
    ("dark navy, coarse", [(120, 1.0), (30, 0.5), (6, 0.2)], [(10, 15, 40), (60, 70, 120)], 8),
    ("multicolour patches", [(56, 1.0), (14, 0.5), (4, 0.3)], [(40, 90, 160), (160, 60, 120), (200, 180, 60),
                                                               (60, 150, 80)], 12),
]


def fractal(scales, rng):
    acc = np.zeros((H, W), np.float32)
    for s, w in scales:
        g = rng.random((H // s + 2, W // s + 2)).astype(np.float32)
        acc += w * cv2.resize(g, (W + 2 * s, H + 2 * s), interpolation=cv2.INTER_CUBIC)[s:s + H, s:s + W]
    acc -= acc.min()
    return acc / max(acc.max(), 1e-6)


def make(spec, seed):
    _, scales, pal, grain = spec
    rng = np.random.default_rng(seed)
    t = fractal(scales, rng)
    stops = np.linspace(0, 1, len(pal))
    img = np.stack([np.interp(t, stops, [c[k] for c in pal]) for k in range(3)], -1)
    img += rng.normal(0, grain, img.shape)
    return np.clip(img, 0, 235).astype(np.uint8)


def paste_mask(rgb, scene, ps):
    """Lines to keep from the real frame: the final white target + yellow lines, grown only ~1/10 of the line width
    (max 3 px): enough for their soft edges, not enough to carry a halo of the real floor along with them."""
    white = D.line_target(rgb, scene, ps)
    yel = D.yellow(rgb, scene)
    grow = np.clip(D.side_distance(D.params(scene)["line_w"]) // 10, 1, 3)
    w = np.zeros_like(white, np.uint8)
    for g in np.unique(grow):
        rows = grow == g
        w[rows] = cv2.dilate(white.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                               (2 * g + 1, 2 * g + 1)))[rows]
    white = w.astype(bool)
    y = np.zeros_like(yel, np.uint8)
    for g in np.unique(grow):
        rows = grow == g
        y[rows] = cv2.dilate(yel.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                             (2 * g + 1, 2 * g + 1)))[rows]
    return white | y.astype(bool)


def composite(rgb, bg, mask):
    """Soft paste: the mask edge is feathered 1 px so the lines don't get a cut-out border."""
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)[..., None]
    return (a * rgb + (1 - a) * bg).astype(np.uint8)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    bgs = []
    for k, spec in enumerate(SPECS):
        b = make(spec, 100 + k)
        Image.fromarray(b).save(os.path.join(OUT, f"bg_{k:02d}.png"))
        bgs.append(b)
    # sheet 1: the 10 backgrounds
    th = 22
    tiles = []
    for (name, *_), b in zip(SPECS, bgs):
        t = np.full((th + H // 2, W // 2, 3), 255, np.uint8)
        t[th:] = cv2.resize(b, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        cv2.putText(t, name, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(t)
    rows = [np.hstack(tiles[i:i + 5]) for i in (0, 5)]
    Image.fromarray(np.vstack(rows)).save(os.path.join(out, "lines_backgrounds.png"))
    # sheet 2: one real frame per track, pasted on 4 different backgrounds
    import aug_options as A
    rows = []
    for k, scene in enumerate(A.FRAMES):
        _, rgb, ps = G.frame(scene, *A.FRAMES[scene])
        m = paste_mask(rgb, scene, ps)
        row = [rgb] + [composite(rgb, bgs[(k * 2 + j * 3) % 10], m) for j in range(4)]
        rows.append(np.hstack([cv2.resize(x, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for x in row]))
    Image.fromarray(np.vstack(rows)).save(os.path.join(out, "lines_backgrounds_pasted.png"))
    print("ok")
