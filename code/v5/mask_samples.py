"""Samples of the 5-class mask the network predicts (outside / road / left line / right line / yellow line, per image
patch) against the real mask, on VALIDATION frames (never trained on), with the best, the worst and a typical frame per
track, plus averages. Scored per patch (25 x 32 = 800 patches), as the mask head is trained: the true class of a patch =
its majority class in the real mask (docs/07_line_masks.md).
    accuracy     share of the 800 patches whose predicted class is the true one
    mean IoU     intersection over union per class, averaged over the classes present in the frame (or predicted)
    line prec.   of the patches predicted as a line (left / right / yellow), how many really are that line
    line recall  of the real line patches, how many were found

    py -3.13 v5/mask_samples.py --ckpt v5/checkpoints/v51.pt --name v51
-> v5/videos/<name>_mask_best.png, _mask_worst.png, _mask_typical.png, _mask_stats.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
OUT = os.path.join(HERE, "videos")
NAMES = ["outside", "road", "left line", "right line", "yellow line"]
COLOURS = np.array([[0, 0, 0], [110, 110, 110], [235, 60, 60], [70, 120, 240], [245, 210, 40]], np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", default="v51")
    ap.add_argument("--label", default="v5.1")
    ap.add_argument("--per-track", type=int, default=150)
    args = ap.parse_args()
    sys.path.insert(0, HERE)
    import cv2
    import pandas as pd
    import torch
    import torch.nn.functional as F
    import settings as C
    import model as M
    dev = torch.device("cuda")
    ck = torch.load(os.path.join(CM, args.ckpt), map_location=dev, weights_only=False)
    net = M.Net(split=ck["cfg"]["split"]).to(dev).eval()
    net.load_state_dict(ck["model"])
    fr = pd.read_pickle(os.path.join(C.CACHE, "frames.pkl"))
    sm = np.load(os.path.join(C.CACHE, "samples.npz"))
    rows, split, track = sm["rows"], sm["split"], sm["track"]
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(np.where((split == "val") & (track == k))[0], args.per_track, replace=False)
                           for k in range(len(C.TRACKS))])
    pct = torch.tensor([[3.0 / C.PCT_SCALE]], device=dev)
    masks = {}
    res = []
    for i in pick:
        r = rows[i]
        imgs = []
        for j in r:                                                      # the 8-picture history, current first
            f = fr.iloc[j]
            im = cv2.imread(os.path.join(C.REC, *f.session.split("/"), "images", f.image), cv2.IMREAD_COLOR)
            imgs.append(np.ascontiguousarray(im[C.CROP_TOP:, :, ::-1]))
        x = torch.from_numpy(np.concatenate([a.transpose(2, 0, 1) for a in imgs], 0))[None].to(dev)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            _, _, mlog = net(x, pct)
        prob = mlog[0].float().softmax(-1).cpu().numpy().reshape(*C.GRID, C.N_CLASSES)
        f0 = fr.iloc[r[0]]
        if f0.session not in masks:
            masks[f0.session] = np.load(os.path.join(C.REC, *f0.session.split("/"), "masks5.npz"))["cls"]
        cls = masks[f0.session][f0.mask_row]
        share = F.adaptive_avg_pool2d(F.one_hot(torch.from_numpy(cls).long(), C.N_CLASSES).permute(2, 0, 1)[None].float(),
                                      C.GRID)[0].permute(1, 2, 0).numpy()
        t, p = share.argmax(-1), prob.argmax(-1)
        acc = float((t == p).mean())
        ious = []
        for c in range(C.N_CLASSES):
            a, b = t == c, p == c
            if a.any() or b.any():
                ious.append((a & b).sum() / (a | b).sum())
        tl, pl = t >= 2, p >= 2
        prec = float(((p == t) & pl).sum() / max(pl.sum(), 1))
        rec = float(((p == t) & tl).sum() / max(tl.sum(), 1))
        res.append(dict(i=int(i), track=C.TRACKS[track[i]], session=f0.session, image=f0.image, kind=f0.kind,
                        acc=acc, miou=float(np.mean(ious)), line_prec=prec, line_rec=rec, img=imgs[0], cls=cls,
                        prob=prob, t=t, p=p))
    # ---- averages
    stats = {}
    for tname in C.TRACKS + ["all"]:
        sel = [q for q in res if tname in ("all", q["track"])]
        stats[tname] = {k: round(float(np.mean([q[k] for q in sel])), 3) for k in ("acc", "miou", "line_prec", "line_rec")}
        stats[tname]["frames"] = len(sel)
    json.dump(stats, open(os.path.join(OUT, f"{args.name}_mask_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1), flush=True)

    def paint(c):
        return COLOURS[c]

    def sheet(items, title, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(items)
        fig, axs = plt.subplots(n, 4, figsize=(17, 3.35 * n), facecolor="black")
        axs = np.atleast_2d(axs)
        for k, q in enumerate(items):
            H, W = q["cls"].shape
            pred = cv2.resize(paint(q["p"]), (W, H), interpolation=cv2.INTER_NEAREST)
            soft = cv2.resize((q["prob"][..., :, None] * COLOURS[None, None].astype(np.float32)).sum(2), (W, H),
                              interpolation=cv2.INTER_LINEAR).clip(0, 255).astype(np.uint8)
            wrong = cv2.resize((q["t"] != q["p"]).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            err = (q["img"] * 0.45).astype(np.uint8)
            err[wrong] = (0.35 * err[wrong] + 0.65 * np.array([255, 40, 200])).astype(np.uint8)
            panels = [(q["img"], f"{q['track']} · {q['kind']} session\n{q['session'].split('/')[-1]}/{q['image']}"),
                      (paint(q["cls"]), "real mask\n(pixels, the training target)"),
                      (soft, "predicted by the model\n(per patch, probability-weighted colours)"),
                      (err, f"wrong patches (magenta)\nacc {q['acc']:.0%} · mIoU {q['miou']:.2f} · "
                            f"line precision {q['line_prec']:.0%} · recall {q['line_rec']:.0%}")]
            for a, (im, tt) in zip(axs[k], panels):
                a.imshow(im); a.set_xticks([]); a.set_yticks([])
                a.set_title(tt, color="white", fontsize=9)
                for sp in a.spines.values():
                    sp.set_color("#444444")
        fig.suptitle(title, color="white", fontsize=13)
        handles = [matplotlib.patches.Patch(color=COLOURS[c] / 255, label=NAMES[c]) for c in range(C.N_CLASSES)]
        fig.legend(handles=handles, loc="lower center", ncol=5, facecolor="black", labelcolor="white", frameon=False)
        fig.tight_layout(rect=(0, 0.025, 1, 0.975))
        fig.savefig(path, dpi=90, facecolor="black")
        plt.close(fig)
        print("->", path, flush=True)

    order = sorted(res, key=lambda q: q["miou"])
    sheet(order[::-1][:6], f"{args.label}: mask predictions, the 6 best of {len(res)} validation frames (by mean IoU)",
          os.path.join(OUT, f"{args.name}_mask_best.png"))
    sheet(order[:6], f"{args.label}: mask predictions, the 6 worst of {len(res)} validation frames (by mean IoU)",
          os.path.join(OUT, f"{args.name}_mask_worst.png"))
    typ = []
    for tname in C.TRACKS:                                               # the frame at the median of each track
        sel = sorted([q for q in res if q["track"] == tname], key=lambda q: q["miou"])
        typ.append(sel[len(sel) // 2])
    sheet(typ, f"{args.label}: a typical frame per track (the median mean IoU of its 150)",
          os.path.join(OUT, f"{args.name}_mask_typical.png"))


if __name__ == "__main__":
    main()
