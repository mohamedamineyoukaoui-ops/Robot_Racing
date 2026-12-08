"""v5 5-class picture masks (docs/v5/2_targets.md, line mask) for every frame of recordings_v5: 0 outside, 1 road,
2 left edge line, 3 right edge line, 4 yellow line. Built exactly as confirmed (lines/mask5_demo.py, mask5_picture):
line pixels = v4's line target (picture pixels inside the geometry band), side from the nearest geometry line, yellow =
the yellow detector inside the geometry band, road = between the detected lines (continued from nearby rows).
    py -3.13 recording/v5_masks.py [--workers 8] [tracks...]
-> <session>/masks5.npz: cls (frames, 294, 384) uint8, frame (frames,)
"""
import glob
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
REC = os.environ.get("V5_REC", os.path.join(CM, "recordings_v5"))
TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]


def low_priority():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def one(f):
    import cv2
    import pandas as pd
    sys.path.insert(0, os.path.join(CM, "lines"))
    import camera as K
    import mask5_demo as M5
    out = os.path.join(os.path.dirname(f), "masks5.npz")
    if os.path.exists(out):
        return f, 0, 0.0
    scene = f.split(os.sep)[-4]
    d = pd.read_csv(f)
    t0 = time.time()
    cls = np.zeros((len(d), K.SIZE - K.CROP, K.SIZE), np.uint8)
    for i in range(len(d)):
        img = cv2.imread(os.path.join(os.path.dirname(f), "images", d.image.iloc[i]))
        if img is None:
            continue
        m, _ = M5.mask5_picture(img[K.CROP:, :, ::-1], scene, K.pose_at(d, i))
        cls[i] = m
    np.savez_compressed(out + ".tmp.npz", cls=cls, frame=d.frame.to_numpy())
    os.replace(out + ".tmp.npz", out)
    return f, len(d), time.time() - t0


def main():
    args = sys.argv[1:]
    workers = 8
    if "--workers" in args:
        workers = int(args[args.index("--workers") + 1]); args = [a for a in args if a not in ("--workers", str(workers))]
    tracks = args or TRACKS
    files = sorted(sum((glob.glob(os.path.join(REC, t, "*", "*", "frames.csv")) for t in tracks), []))
    todo = [f for f in files if not os.path.exists(os.path.join(os.path.dirname(f), "masks5.npz"))]
    print(f"{len(todo)} sessions to mask ({len(files)} in all), {workers} workers", flush=True)
    t0, n = time.time(), 0
    with Pool(workers, initializer=low_priority) as p:
        for k, (f, fr, dt) in enumerate(p.imap_unordered(one, todo), 1):
            n += fr
            if k % 20 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} sessions, {n} frames, {n / max(time.time() - t0, 1):.0f} frames/s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
