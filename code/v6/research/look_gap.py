"""Investigation 1 (docs/research/v6_research.md): does v5.1 still SEE the road on a new look?

v5.1 (split model) reads its road outputs (line mask, position on the road, heading) from the CURRENT picture only, so
single pictures are enough; no simulator, nothing recorded.
  - known looks: the 5 tracks, pictures from recordings_v5 DAgger sessions (driven by v5.1 itself; v5.1 never trained
    on them) and clean sessions (trained on); truth = the session's masks5.npz and frames.csv;
  - new looks: the v6 roads, the 3 car-camera pictures per road of project/v6/roads/view_<road>.png (car placed
    on the road centre, facing along it: true position 0, heading 0); truth mask = lines_v6 geometry.
Scores per picture (on the 25 x 32 token grid the mask head predicts):
  road IoU (road + lines vs outside), white-line recall and precision, |position error| (% of the half-width),
  |heading error| (deg).
    py -3.13 project/v6/research/look_gap.py
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
CM = os.path.dirname(V6)
DRIVER = os.path.dirname(CM)
sys.path.insert(0, os.path.join(CM, "v5"))
sys.path.insert(0, V6)
import settings as C  # noqa: E402
import model as M  # noqa: E402
import lines_v6 as L  # noqa: E402

CKPT = os.path.join(CM, "v5", "kaggle_out", "v51", "runs", "v51", "best_val_e033.pt")
TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]
REC = os.path.join(CM, "recordings_v5")
OUT = os.path.join(HERE, "look_gap.json")
GEO = json.load(open(os.path.join(DRIVER, "simdata", "geometry.json"), encoding="utf-8-sig"))
PER_TRACK = 300
dev = torch.device("cuda")


def tok(cls):
    """(N, 294, 384) class pictures -> (N, 25, 32) majority class per token (as v5's training targets)"""
    g = F.adaptive_avg_pool2d(F.one_hot(torch.from_numpy(cls).long(), C.N_CLASSES).permute(0, 3, 1, 2).float(), C.GRID)
    return g.argmax(1).numpy()


def scores(pred, true, near=False):
    """per picture: road IoU, white-line recall, precision (near=True: only the token rows of the near half of the
    picture, rows 150-293, where the tracks' detector masks and the v6 geometry masks are both reliable)"""
    out = []
    r0 = int(round(150 / C.H * C.GRID[0])) if near else 0
    for p, t in zip(pred[:, r0:], true[:, r0:]):
        pr, tr = p > 0, t > 0
        pl, tl = (p == 2) | (p == 3), (t == 2) | (t == 3)
        iou = (pr & tr).sum() / max((pr | tr).sum(), 1)
        rec = (pl & tl).sum() / max(tl.sum(), 1) if tl.sum() else np.nan
        prec = (pl & tl).sum() / max(pl.sum(), 1) if pl.sum() else np.nan
        out.append((iou, rec, prec))
    return np.array(out, float)


def load_net():
    ck = torch.load(CKPT, map_location=dev, weights_only=False)
    net = M.Net(split=True).to(dev).eval()
    net.load_state_dict(ck["model"])
    s_mean, s_std, cols = ck["stats"]["shared"]
    return net, np.array(s_mean), np.array(s_std), cols


def run(net, imgs):
    """imgs (N, 294, 384, 3) RGB uint8 -> mask tokens (N, 25, 32), shared outputs (N, 11) normalised"""
    masks, shared = [], []
    for i in range(0, len(imgs), 32):
        x = torch.from_numpy(imgs[i:i + 32]).to(dev).permute(0, 3, 1, 2)
        x = x.repeat(1, C.N_FRAMES, 1, 1)                              # the road part reads channels 0-2 only
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            _, s, m = net(x, torch.zeros(len(x), 1, device=dev))
        masks.append(m.float().argmax(-1).reshape(-1, *C.GRID).cpu().numpy())
        shared.append(s.float().cpu().numpy())
    return np.concatenate(masks), np.concatenate(shared)


def known(track):
    """pictures + truth from recordings_v5 sessions of one track: DAgger (unseen by v5.1) and clean (trained)"""
    rows = []
    for kind in ("dagger", "clean"):
        sess = sorted(glob.glob(os.path.join(REC, track, "*", f"{kind}_*")))
        rng = np.random.default_rng(0)
        picks = []
        for s in sess:
            z = np.load(os.path.join(s, "masks5.npz"))
            for k in range(0, len(z["frame"]), 5):
                picks.append((s, k, int(z["frame"][k])))
        if not picks:
            continue
        chosen = sorted(picks[j] for j in rng.choice(len(picks), min(PER_TRACK, len(picks)), replace=False))
        paint = GEO[track].get("paint") or GEO[track]["half_width"]
        for s in sorted({c[0] for c in chosen}):                         # each session's files read once
            fr = pd.read_csv(os.path.join(s, "frames.csv"), usecols=["frame", "image", "n", "xi"]).set_index("frame")
            cls_all = np.load(os.path.join(s, "masks5.npz"))["cls"]
            for _, k, f in (c for c in chosen if c[0] == s):
                if f not in fr.index:
                    continue
                r = fr.loc[f]
                img = cv2.imread(os.path.join(s, "images", r["image"]))[C.CROP_TOP:, :, ::-1].copy()
                rows.append(dict(img=img, cls=cls_all[k].copy(), pos=100 * r["n"] / paint, xi=r["xi"], kind=kind,
                                 where=track))
            del cls_all
    return rows


def new_roads():
    """the 3 car-camera pictures of every v6 road's view picture; the car on the centre, facing along the road"""
    import loops
    rows = []
    for p in sorted(glob.glob(os.path.join(V6, "roads", "view_loop_v6_*.png"))):
        name = os.path.basename(p)[5:-4]
        if not os.path.exists(os.path.join(L.DATA, f"nodes_{name}.npz")):
            continue
        pic = cv2.imread(p)
        nodes = np.load(os.path.join(L.DATA, f"nodes_{name}.npz"))["nodes"]
        g = L.road(name)
        for j, frac in enumerate((0.0, 1 / 3, 2 / 3)):
            i = int(frac * len(nodes))
            d = nodes[(i + 2) % len(nodes)] - nodes[i - 2]
            left = np.array([-d[1], d[0]]) / np.hypot(*d)
            c = nodes[i] + loops.GEOMETRY["offset"] * left
            ps = (c[0], c[1], np.arctan2(d[1], d[0]), 0.0, 0.0)
            img = pic[C.CROP_TOP:, 384 * j:384 * (j + 1), ::-1]
            rows.append(dict(img=img, cls=L.mask(g, ps), pos=0.0, xi=0.0, kind="v6", where=name))
    return rows


def main():
    sys.path.insert(0, os.path.join(DRIVER, "expert"))
    net, s_mean, s_std, cols = load_net()
    ip, ix = cols.index("position_pct"), cols.index("xi")
    rows = []
    for t in TRACKS:
        rows += known(t)
        print(t, len(rows), flush=True)
    rows += new_roads()
    print("all", len(rows), flush=True)
    imgs = np.stack([np.ascontiguousarray(r["img"]) for r in rows])
    pm, sh = run(net, imgs)
    sh = sh * s_std + s_mean
    tt = tok(np.stack([r["cls"] for r in rows]))
    sc = scores(pm, tt)
    scn = scores(pm, tt, near=True)
    res = []
    for r, s, s2, h in zip(rows, sc, scn, sh):
        res.append(dict(kind=r["kind"], where=r["where"], road_iou=s[0], line_recall=s[1], line_precision=s[2],
                        near_recall=s2[1], near_precision=s2[2],
                        pos_err=abs(h[ip] - r["pos"]), xi_err_deg=abs(np.degrees(h[ix] - r["xi"]))))
    df = pd.DataFrame(res)
    df.to_csv(OUT.replace(".json", ".csv"), index=False)
    grp = df.assign(group=np.where(df.kind == "v6", "v6 roads", df["where"] + " (" + df.kind + ")"))
    summ = grp.groupby("group")[["road_iou", "line_recall", "line_precision", "near_recall", "near_precision",
                                  "pos_err", "xi_err_deg"]].median()
    summ["pictures"] = grp.groupby("group").size()
    print(summ.round(3).to_string())
    json.dump(dict(summary=summ.round(4).reset_index().to_dict("records")), open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
