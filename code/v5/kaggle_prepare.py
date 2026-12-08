"""Kaggle session start for v5: decode every frame ONCE into raw pixels on the local disk (4 CPUs can't decode PNGs
fast enough for 2 T4s while training). That is the only CPU work left in the GPU session: the masks are made on
the PC (data.make_masks) and attached ready (V5_MASKFILES); the yellow line is never removed.

    python kaggle_prepare.py --images /kaggle/input --out /tmp/v5raw
Writes frames.u8 (frames, 294, 384, 3) in frames.pkl order, done.json (the training checks it exists).
Progress (time, RAM, disk) also in V5_PROGRESS (a file in /kaggle/working: kept even if the session dies).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE in sys.path:
    sys.path.remove(HERE)
sys.path.insert(0, HERE)

import argparse                                                          # noqa: E402
import glob                                                              # noqa: E402
import json                                                              # noqa: E402
import time                                                              # noqa: E402
from concurrent.futures import ThreadPoolExecutor                        # noqa: E402

import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402

import build                                                             # noqa: E402
import data as Dt                                                        # noqa: E402
import settings as C                                                     # noqa: E402

PROGRESS = os.environ.get("V5_PROGRESS", "")
T_START = time.time()


def log(msg):
    try:
        import psutil
        vm, du = psutil.virtual_memory(), psutil.disk_usage("/tmp" if os.path.exists("/tmp") else HERE)
        extra = f" | RAM used {vm.used / 1e9:.1f} GB, available {vm.available / 1e9:.1f} GB | disk used {du.used / 1e9:.0f} GB"
    except Exception:
        extra = ""
    line = f"{(time.time() - T_START) / 60:6.1f} min  {msg}{extra}"
    print(line, flush=True)
    if PROGRESS:
        with open(PROGRESS, "a") as f:
            print(line, file=f)


def find_images(root):
    """'track/expert/session' -> its images folder, over the attached data parts"""
    out = {}
    for d in glob.glob(os.path.join(root, "**", "recordings_v5", "*", "*", "*", "images"), recursive=True):
        p = d.replace("\\", "/").split("/")
        out[f"{p[-4]}/{p[-3]}/{p[-2]}"] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="/kaggle/input")
    ap.add_argument("--out", default="/tmp/v5raw")
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log("start")
    fr = pd.read_pickle(build.TABLE)
    where = find_images(args.images)
    missing = sorted(set(fr.session) - set(where))
    if missing:
        raise SystemExit(f"{len(missing)} sessions not found in the attached datasets, e.g. {missing[:3]}")
    m = Dt.Masks(Dt.mask_folder())                                       # attached ready: checked, not built
    assert len(m.line) == len(fr), (len(m.line), len(fr))
    log(f"{len(where)} sessions found, masks attached ({len(m.line)} frames)")
    paths = np.array([os.path.join(where[s], i) for s, i in zip(fr.session, fr.image)])
    n = len(fr)
    raw = np.memmap(os.path.join(args.out, "frames.u8"), np.uint8, "w+", shape=(n, C.H, C.W, 3))

    def one(row):
        raw[row] = Dt.decode(paths[row])                                 # OpenCV decoding frees the lock: threads
        return 1
    done = 0
    with ThreadPoolExecutor(args.threads) as ex:
        for k in ex.map(one, range(n), chunksize=64):
            done += k
            if done % 10000 == 0:
                raw.flush()                                              # written pages clean: RAM stays free
                log(f"{done}/{n} frames decoded")
    raw.flush()
    rng = np.random.default_rng(0)
    bad = sum(not np.array_equal(raw[r], Dt.decode(paths[r])) for r in rng.choice(n, 30, replace=False))
    if bad:
        raise SystemExit(f"self-check FAILED: {bad} of 30 frames differ from a fresh decode")
    info = dict(frames=n, minutes=round((time.time() - T_START) / 60, 1), self_check="30/30")
    json.dump(info, open(os.path.join(args.out, "done.json"), "w"))
    log(f"PREPARED {info}")


if __name__ == "__main__":
    main()
