"""Yellow line check of the mask makers on one road's recorded pictures (zip): recall = clearly yellow picture pixels
(yellowness > 30, near the predicted line) inside the predicted yellow; precision = predicted yellow pixels that are
yellowish (> 12). Makers: lines_v6 (straight between path points), mesh_mask with v = 0 on the right / left edge.
    py -3.13 project/v6/masks/dash_check.py <zip> <road> [frames]"""
import os, sys, zipfile, importlib
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import lines_v6 as L, mix as MX, mesh_mask as MM  # noqa

zpath, road = sys.argv[1], sys.argv[2]; nf = int(sys.argv[3]) if len(sys.argv) > 3 else 150
g = L.road(road); rng = np.random.default_rng(1)
acc = {k: np.zeros(4) for k in ("lines_v6", "mesh_right", "mesh_left")}
with zipfile.ZipFile(zpath) as z:
    names = set(z.namelist())
    rels = sorted({m.rsplit("/", 1)[0] for m in names if m.endswith("/frames.csv")})
    for rel in rng.choice(rels, nf):
        d = pd.read_csv(os.path.join(CM, "recordings_v6", *rel.split("/"), "frames.csv"))
        if not len(d): continue
        r = d.iloc[int(rng.integers(len(d)))]; m = f"{rel}/images/{r.image}"
        if m not in names: continue
        bgr = cv2.imdecode(np.frombuffer(z.read(m), np.uint8), 1)[L.CROP:].astype(np.float32)
        yel = np.clip(np.minimum(bgr[..., 2], bgr[..., 1]) - bgr[..., 0], 0, 255)
        ps = MX.base_pose(L.pose_from_tel(dict(pos_x=r.tel_pos_x, pos_z=r.tel_pos_z, yaw=r.tel_yaw, pitch=r.tel_pitch, roll=r.tel_roll)))
        ms = {"lines_v6": L.mask(g, ps)}
        for side in ("right", "left"):
            MM.SIDE = side; ms["mesh_" + side] = MM.mask(g, ps)
        # region of interest: near any maker's yellow, without dashes (full line, dilated)
        roi = np.zeros(yel.shape, bool)
        for k in ms: roi |= ms[k] == 4
        roi = cv2.dilate(roi.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
        strong = (yel > 30) & roi
        for k, mm in ms.items():
            py_ = mm == 4
            acc[k] += [(strong & py_).sum(), strong.sum(), (py_ & (yel > 12)).sum(), py_.sum()]
for k, (a, b, c, e) in acc.items():
    print(f"{road} {k:10s} recall {a / max(b, 1):.3f}  precision {c / max(e, 1):.3f}  (yellow px {int(b)})")
