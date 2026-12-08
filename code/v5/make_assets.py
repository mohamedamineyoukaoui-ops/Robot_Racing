"""v5's own assets (made once on the PC; training then needs no other folder). -> v5/assets/
    line_grow.npy      (tracks, H) per track and cropped row: how far the line target is grown before the
                       augmentation keeps the lines real (1/10 of the painted line's width in px there, 1..3 px;
                       computed with lines/detect.py's camera model + per-track line widths, as v4's augment did)
    backgrounds/       the generated backgrounds (bg_*.png)
    cars/              the opponent-car cut-outs (+ cars.json: the row each was captured at)
    places365/images/  a fixed random sample of 3,000 Places365 photos (the augmentation draws 2,000 per run)
    py -3.13 v5/make_assets.py
"""
import glob
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as C                                                     # noqa: E402

LINES = os.path.join(C.PROJECT, "lines")
OUT = os.path.join(HERE, "assets")
N_PHOTOS = 3000


def main():
    sys.path.insert(0, LINES)
    import detect as Dt
    os.makedirs(OUT, exist_ok=True)
    grow = np.stack([np.clip(Dt.side_distance(Dt.params(t)["line_w"]) // 10, 1, 3) for t in C.TRACKS]).astype(np.int8)
    assert grow.shape == (len(C.TRACKS), C.H), grow.shape
    np.save(os.path.join(OUT, "line_grow.npy"), grow)
    for sub, pat in (("backgrounds", "bg_*.png"), ("cars", "*")):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
        for p in sorted(glob.glob(os.path.join(LINES, sub, pat))):
            if os.path.isfile(p):                                        # (cars/ also holds a folder of pairs)
                shutil.copy2(p, os.path.join(OUT, sub, os.path.basename(p)))
    src = os.path.join(LINES, "places365", "images")
    names = sorted(os.listdir(src))
    pick = np.random.default_rng(0).choice(len(names), N_PHOTOS, replace=False)
    dst = os.path.join(OUT, "places365", "images")
    os.makedirs(dst, exist_ok=True)
    for i in sorted(pick):
        shutil.copy2(os.path.join(src, names[i]), os.path.join(dst, names[i]))
    print(f"line_grow {grow.shape}, backgrounds {len(os.listdir(os.path.join(OUT, 'backgrounds')))}, "
          f"cars {len(os.listdir(os.path.join(OUT, 'cars')))}, photos {len(os.listdir(dst))}", flush=True)


if __name__ == "__main__":
    main()
