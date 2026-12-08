"""Masks for sessions whose pictures are on the PC (the 58 top-up sessions of donkey-v6-topup2, 2026-12-04): the same
mix.mixed and file format as run_all.py / the Kaggle kernels.
    py -3.13 project/v6/masks/local_masks.py <sessions.json> [workers]   -> masks_v6/main/<road>/<expert>/<session>.npz
"""
import json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE)]


def task(rel):
    import cv2, mix as MX, lines_v6 as L
    cv2.setNumThreads(1)
    ses = os.path.join(CM, "recordings_v6", *rel.split("/"))
    d = pd.read_csv(os.path.join(ses, "frames.csv")); g = L.road(rel.split("/")[0])
    masks = np.zeros((len(d), 294, 384), np.uint8); lines = np.full((len(d), 3), -1, np.int8)
    for k, r in enumerate(d.itertuples(index=False)):
        bgr = cv2.imread(os.path.join(ses, "images", r.image), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape[:2] == (384, 384), (rel, r.image)
        ps0 = L.pose_from_tel(dict(pos_x=r.tel_pos_x, pos_z=r.tel_pos_z, yaw=r.tel_yaw, pitch=r.tel_pitch, roll=r.tel_roll))
        masks[k], info = MX.mixed(bgr[L.CROP:, :, ::-1].copy(), g, ps0)
        for j, c in enumerate((2, 3, 4)):
            if c in info:
                lines[k, j] = 1 if info[c].get("applied") else 0
    out = os.path.join(CM, "masks_v6", "main", *rel.split("/")) + ".npz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, masks=masks, frame=d.frame.to_numpy(np.int32), lines=lines)
    return rel, len(d)


if __name__ == "__main__":
    from multiprocessing import Pool
    rels = json.load(open(sys.argv[1])); w = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    t0 = time.time()
    with Pool(w) as p:
        res = list(p.imap_unordered(task, rels))
    print(f"{len(res)} sessions, {sum(n for _, n in res)} frames in {time.time() - t0:.0f} s")
