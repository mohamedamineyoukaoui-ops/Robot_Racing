"""Visual comparison of the options for two augmentation steps, on one frame of every track.
  floor step:      what to do to everything that is NOT a white line (today: noise, protected by a 2 px border
                   around a colour rule that misses lines in shade)
  background step: what to do to the top of the image (today: the top 53 rows replaced by noise)
White lines come from detect.py, grown by a few px (more near the car) so their soft edges are protected too.

    py -3.13 lines/aug_options.py <out_dir>
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import camera as K
import detect as D

FRAMES = {"roboracingleague_1": ("noise_004", 60), "generated_track": ("clean_001", 284),
          "warren": ("noise_007", 85), "warehouse": ("noise_007", 73), "mini_monaco": ("start_000", 14)}
HALL_OLD = 53


def load(scene):
    import guided_check as G
    _, rgb, ps = G.frame(scene, *FRAMES[scene])
    POSE[scene] = ps
    return rgb


POSE = {}


def protect(rgb, scene):
    """White lines + a margin of ~1/3 of the line width at that row (soft, blurred edges)."""
    m = D.line_target(rgb, scene, POSE[scene]).astype(np.uint8)          # the final target (training: pose known)
    grow = np.clip(D.side_distance(D.params(scene)["line_w"]) // 3, 1, 12)
    out = np.zeros_like(m)
    for g in np.unique(grow):
        rows = grow == g
        out[rows] = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))[rows]
    return out.astype(bool)


def old_protect(rgb):
    lo, hi = rgb.min(2).astype(int), rgb.max(2).astype(int)
    w = ((lo > 190) & (hi - lo < 40)).astype(np.uint8)
    return cv2.dilate(w, np.ones((5, 5), np.uint8)).astype(bool)


def keep_lines(new, rgb, mask):
    out = new.copy()
    out[mask] = rgb[mask]
    return out


def noise(rgb, strength, rng):
    return np.clip(rgb + rng.normal(0, strength, rgb.shape), 0, 255).astype(np.uint8)


def floor_options(rgb, scene, rng):
    pm = protect(rgb, scene)
    return [
        ("today: noise 40,\nold line rule", keep_lines(noise(rgb, 40, rng), rgb, old_protect(rgb))),
        ("noise 40,\nnew line detector", keep_lines(noise(rgb, 40, rng), rgb, pm)),
        ("blur sigma 3\n(lines sharp)", keep_lines(cv2.GaussianBlur(rgb, (0, 0), 3), rgb, pm)),
        ("blur sigma 8\n(lines sharp)", keep_lines(cv2.GaussianBlur(rgb, (0, 0), 8), rgb, pm)),
        ("blur sigma 8 + noise 25", keep_lines(noise(cv2.GaussianBlur(rgb, (0, 0), 8), 25, rng), rgb, pm)),
        ("random floor colour\n(hue / brightness)", keep_lines(recolour(rgb, rng), rgb, pm)),
        ("lines only", np.where(pm[..., None], rgb, 0).astype(np.uint8)),
    ]


def recolour(rgb, rng):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + rng.integers(20, 160)) % 180
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.6, 0.9), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def background_options(rgb, scene, other, rng):
    hz = D.params(scene)["horizon"]
    out = []

    def band(rows, fill):
        im = rgb.copy()
        im[:rows] = fill[:rows]
        return im
    out.append(("today: noise,\ntop 53 rows", band(HALL_OLD, rng.integers(0, 256, rgb.shape).astype(np.uint8))))
    out.append((f"noise, down to\nthe horizon ({hz})", band(hz, rng.integers(0, 256, rgb.shape).astype(np.uint8))))
    out.append(("blur sigma 8,\nto the horizon", band(hz, cv2.GaussianBlur(rgb, (0, 0), 8))))
    out.append(("blur sigma 25,\nto the horizon", band(hz, cv2.GaussianBlur(rgb, (0, 0), 25))))
    flat = np.broadcast_to(rgb[:hz].reshape(-1, 3).mean(0), rgb.shape).astype(np.uint8)
    out.append(("flat average colour,\nto the horizon", band(hz, flat)))
    out.append(("another track's\nbackground", band(hz, other)))
    return out


def sheet(rows, path, label_w=150):
    """rows: list of (track, [(title, image)]) -> one big image with titles."""
    th, h, w = 34, int(rows[0][1][0][1].shape[0] * 0.6), int(rows[0][1][0][1].shape[1] * 0.6)
    n = len(rows[0][1])
    big = np.full((th + len(rows) * (h + 4), label_w + n * (w + 4), 3), 255, np.uint8)
    for j, (title, _) in enumerate(rows[0][1]):
        for k, t in enumerate(title.split("\n")):
            cv2.putText(big, t, (label_w + j * (w + 4) + 4, 13 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20),
                        1, cv2.LINE_AA)
    for i, (track, tiles) in enumerate(rows):
        y = th + i * (h + 4)
        cv2.putText(big, track, (4, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
        for j, (_, im) in enumerate(tiles):
            big[y:y + h, label_w + j * (w + 4):label_w + j * (w + 4) + w] = cv2.resize(im, (w, h),
                                                                                       interpolation=cv2.INTER_NEAREST)
    Image.fromarray(big).save(path)


if __name__ == "__main__":
    out = sys.argv[1]
    rng = np.random.default_rng(0)
    tracks = list(FRAMES)
    imgs = {t: load(t) for t in tracks}
    fl, bg = [], []
    for k, t in enumerate(tracks):
        fl.append((t, [("original", imgs[t])] + floor_options(imgs[t], t, rng)))
        bg.append((t, [("original", imgs[t])] + background_options(imgs[t], t, imgs[tracks[(k + 2) % 5]], rng)))
    sheet(fl, os.path.join(out, "options_floor.png"))
    sheet(bg, os.path.join(out, "options_background.png"))
    print("ok")
