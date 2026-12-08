"""What v5.1's image CNN produces, layer by layer (donkey-v5/docs/17_explainability.md, section 17.6).
The backbone (7 conv layers, current picture only in the split models) on the same kinds of frames from the trained
tracks (recordings_v5) and from v6 roads (their car-camera pictures, real-road looks), with their masks:
  1. layers.png   - per frame and layer, the 3 main patterns of all channels as one colour picture (PCA fitted on
                    all frames together, so a colour means the same in every frame);
  2. channels.png - the 6 most varying channels of layers 2, 4 and 7 on a track frame and a v6 frame;
  3. response.csv/png - per layer, how strongly it responds on white-line pixels, road pixels and outside pixels
                    (mean activation), and how well the layer's pooled features alone tell "track" from "v6 road"
                    (cross-validated logistic regression): where the new roads start to look different.
    py -3.13 v5/explain_cnn.py   (GPU, a few seconds; no simulator)
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(CM, "v6", "research"))
import settings as C  # noqa: E402
import model as M  # noqa: E402

OUT = os.path.join(CM, "docs", "img")
CKPT = os.path.join(HERE, "checkpoints", "v51.pt")
dev = torch.device("cuda")


def load():
    ck = torch.load(CKPT, map_location=dev, weights_only=False)
    net = M.Net(split=True).to(dev).eval()
    net.load_state_dict(ck["model"])
    return net


def backbone_layers(net, imgs):
    """imgs (N, 294, 384, 3) RGB uint8 -> list of 7 arrays (N, C, h, w): each conv layer's output (after its
    normalisation, residual and Leaky ReLU), exactly as Backbone.forward computes it"""
    outs = [[] for _ in net.backbone.convs]
    with torch.no_grad():
        for i in range(0, len(imgs), 16):
            x = torch.from_numpy(imgs[i:i + 16]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - net.pix_mean[:, :3]) / net.pix_std[:, :3]
            b = net.backbone
            for k, (conv, norm, res) in enumerate(zip(b.convs, b.norms, b.res)):
                y = norm(conv(x))
                x = b.act(x + y if res else y)
                outs[k].append(x.half().cpu())
    return [torch.cat(o).float().numpy() for o in outs]


def pca_rgb(layer, sample=20000, seed=0):
    """(N, C, h, w) -> (N, h, w, 3) uint8: the 3 main components over all frames' pixels, scaled to 0-255"""
    n, c, h, w = layer.shape
    X = layer.transpose(0, 2, 3, 1).reshape(-1, c)
    rng = np.random.default_rng(seed)
    S = X[rng.choice(len(X), min(sample, len(X)), replace=False)]
    mu = S.mean(0)
    _, _, vt = np.linalg.svd(S - mu, full_matrices=False)
    P = (X - mu) @ vt[:3].T
    lo, hi = np.percentile(P, 1, 0), np.percentile(P, 99, 0)
    P = np.clip((P - lo) / (hi - lo + 1e-6), 0, 1)
    return (P.reshape(n, h, w, 3) * 255).astype(np.uint8)


def region_response(layer, cls):
    """mean activation of a layer on white-line, road and outside pixels (cls resized to the layer's grid)"""
    n, c, h, w = layer.shape
    small = np.stack([cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) for m in cls])
    a = np.abs(layer).mean(1)                                            # (N, h, w) mean over channels
    line = (small == 2) | (small == 3)
    return {k: float(a[m].mean()) if m.any() else np.nan
            for k, m in (("line", line), ("road", small == 1), ("outside", small == 0))}


def label(img, text):
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return img


def main():
    import look_gap as G
    sys.path.insert(0, os.path.join(CM, "expert"))
    net = load()
    track_rows = []
    for t in G.TRACKS:
        track_rows += [r for r in G.known(t) if r["kind"] == "dagger"][:60]
    v6_rows = G.new_roads()
    rows = track_rows + v6_rows
    imgs = np.stack([np.ascontiguousarray(r["img"]) for r in rows])
    cls = np.stack([r["cls"] for r in rows])
    is_v6 = np.array([r["kind"] == "v6" for r in rows])
    layers = backbone_layers(net, imgs)
    print("layers:", [l.shape[1:] for l in layers], flush=True)

    # 1. the layers as colour pictures, for 3 track frames and 3 v6 frames
    pick = [i for t in ("warren", "roboracingleague_1", "mini_monaco")
            for i, r in enumerate(rows) if r["where"] == t][::60][:3]
    for n in ("loop_v6_mix13", "loop_v6_gtrack", "loop_v6_mix1"):
        pick += [i for i, r in enumerate(rows) if r["where"] == n][:1]
    pcs = [pca_rgb(l) for l in layers]
    sheet = []
    for i in pick:
        cells = [label(cv2.resize(imgs[i], (192, 147)), rows[i]["where"].replace("loop_v6_", "v6 "))]
        for k, p in enumerate(pcs):
            cells.append(label(cv2.resize(p[i], (192, 147), interpolation=cv2.INTER_NEAREST), f"layer {k + 1}"))
        sheet.append(np.concatenate(cells, 1))
    cv2.imwrite(os.path.join(OUT, "v51_cnn_layers.png"), np.concatenate(sheet, 0)[..., ::-1])

    # 2. the most varying channels of layers 2, 4, 7 on one track frame and one v6 frame
    tr, v6 = pick[0], pick[3]
    blocks = []
    for k in (1, 3, 6):
        L = layers[k]
        var = L.reshape(len(L), L.shape[1], -1).var(-1).mean(0)
        top = np.argsort(var)[::-1][:6]
        for i in (tr, v6):
            cells = [label(cv2.resize(imgs[i], (160, 122)), f"L{k + 1} " + rows[i]["where"].replace("loop_v6_", "v6 "))]
            for ch in top:
                m = L[i, ch]
                m = (np.clip((m - m.min()) / (np.percentile(L[:, ch], 99.5) - m.min() + 1e-6), 0, 1) * 255).astype(np.uint8)
                cells.append(label(cv2.applyColorMap(cv2.resize(m, (160, 122), interpolation=cv2.INTER_NEAREST),
                                                     cv2.COLORMAP_INFERNO)[..., ::-1], f"ch {ch}"))
            blocks.append(np.concatenate(cells, 1))
    cv2.imwrite(os.path.join(OUT, "v51_cnn_channels.png"), np.concatenate(blocks, 0)[..., ::-1])

    # 3. responses per region, and how separable track vs v6 is from each layer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    res = []
    for k, L in enumerate(layers):
        r_t = region_response(L[~is_v6], cls[~is_v6])
        r_v = region_response(L[is_v6], cls[is_v6])
        pooled = L.mean((2, 3))
        acc = cross_val_score(LogisticRegression(max_iter=2000, C=0.5), pooled, is_v6, cv=5).mean()
        res.append(dict(layer=k + 1, channels=L.shape[1], grid=f"{L.shape[2]}x{L.shape[3]}",
                        track_line=r_t["line"], track_road=r_t["road"], track_outside=r_t["outside"],
                        v6_line=r_v["line"], v6_road=r_v["road"], v6_outside=r_v["outside"],
                        line_over_road_track=r_t["line"] / r_t["road"], line_over_road_v6=r_v["line"] / r_v["road"],
                        track_vs_v6_accuracy=acc))
    import pandas as pd
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(HERE, "explain_cnn_response.csv"), index=False)
    print(df.round(3).to_string(index=False))

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), dpi=130)
    x = df.layer
    ax[0].plot(x, df.line_over_road_track, "o-", color="#2a6fb0", label="trained tracks")
    ax[0].plot(x, df.line_over_road_v6, "o-", color="#d9822b", label="v6 roads")
    ax[0].axhline(1, color="#999", lw=0.8)
    ax[0].set_xlabel("backbone layer"); ax[0].set_ylabel("activation on lines / on road")
    ax[0].set_title("How much more a layer responds to the lines", fontsize=9); ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(x, 100 * df.track_vs_v6_accuracy, "o-", color="#555")
    ax[1].axhline(50, color="#999", lw=0.8, ls="--")
    ax[1].set_xlabel("backbone layer"); ax[1].set_ylabel("% right")
    ax[1].set_ylim(40, 101)
    ax[1].set_title("Can the layer's features tell track from v6 road?", fontsize=9)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "v51_cnn_response.png"))
    print("written:", OUT)


if __name__ == "__main__":
    main()
