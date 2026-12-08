"""Masks of the track-look roads (recordings_v6_looks, pictures kept on the PC): the same mix.mixed and file format as
run_all.py / local_masks.py, then the road hidden behind walls set to outside (walls.py). Resumable (a session whose
file exists is skipped); only complete roads (complete.json).
    py -3.13 project/v6/masks/looks_masks.py [workers] [--watch]   -> masks_v6/looks/<road>/<expert>/<session>.npz
    --watch: keep going until every road of v6/roads/look_roads.json (+ new_roads) is done
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
REC = os.path.join(CM, "recordings_v6_looks")
OUT = os.path.join(CM, "masks_v6", "looks")


def task(rel):
    import cv2
    import lines_v6 as L
    import mix as MX
    import walls as WL
    cv2.setNumThreads(1)
    t0 = time.time()
    road = rel.split("/")[0]
    ses = os.path.join(REC, *rel.split("/"))
    d = pd.read_csv(os.path.join(ses, "frames.csv"))
    g, ws = L.road(road), WL.walls(road)
    masks = np.zeros((len(d), 294, 384), np.uint8)
    lines = np.full((len(d), 3), -1, np.int8)
    for k, r in enumerate(d.itertuples(index=False)):
        bgr = cv2.imread(os.path.join(ses, "images", r.image), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape[:2] == (384, 384), (rel, r.image)
        ps0 = L.pose_from_tel(dict(pos_x=r.tel_pos_x, pos_z=r.tel_pos_z, yaw=r.tel_yaw, pitch=r.tel_pitch,
                                   roll=r.tel_roll))
        cls, info = MX.mixed(bgr[L.CROP:, :, ::-1].copy(), g, ps0)
        masks[k] = WL.occlude(cls, ws, ps0)
        for j, c in enumerate((2, 3, 4)):
            if c in info:
                lines[k, j] = 1 if info[c].get("applied") else 0
    out = os.path.join(OUT, *rel.split("/")) + ".npz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, masks=masks, frame=d.frame.to_numpy(np.int32), lines=lines)
    os.replace(tmp, out)
    return rel, len(d), round(time.time() - t0, 1)


def todo():
    out = []
    for road in sorted(os.listdir(REC)):
        if not os.path.exists(os.path.join(REC, road, "complete.json")):
            continue
        for f in glob.glob(os.path.join(REC, road, "*", "*", "frames.csv")):
            ses = os.path.dirname(f)
            rel = os.path.relpath(ses, REC).replace("\\", "/")
            sj = os.path.join(ses, "session.json")
            if not (os.path.exists(sj) and json.load(open(sj)).get("complete")):
                continue                                                 # incomplete sessions are not used
            if not os.path.exists(os.path.join(OUT, *rel.split("/")) + ".npz"):
                out.append(rel)
    return out


def main():
    from multiprocessing import Pool
    nw = int(next((a for a in sys.argv[1:] if a.isdigit()), "4"))
    watch = "--watch" in sys.argv
    lst = json.load(open(os.path.join(os.path.dirname(HERE), "roads", "look_roads.json")))
    want = lst["roads"] + lst.get("new_roads", [])
    with Pool(nw) as pool:
        while True:
            t = todo()
            if t:
                for rel, n, s in pool.imap_unordered(task, t):
                    print(time.strftime("%H:%M:%S"), rel, n, "frames", s, "s", flush=True)
                continue
            done = all(os.path.exists(os.path.join(REC, r, "complete.json")) for r in want)
            if not watch or done:
                break
            time.sleep(120)


if __name__ == "__main__":
    main()
