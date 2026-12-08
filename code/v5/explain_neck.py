"""v5.1's attention neck (donkey-v5/docs/17_explainability.md, 17.4d): why are its position and heading ~3 times less
accurate on the v6 roads although its CNN sees the lines (17.4b)?
Frames with their true position and heading:
  - trained tracks: recordings_v5 DAgger sessions (v5.1's own drives; n, xi from frames.csv);
  - v6 roads: v5.1 test drives with the camera kept (v6/roads/traces_motion; n, xi from the drive's trace).
The neck is run by hand to get its attention (2 layers x 4 heads, pre-norm, as nn.TransformerEncoderLayer):
  1. attention rollout of the summary token (Abnar & Zuidema 2020: (A + I)/2 per layer, multiplied): mean maps;
  2. per head and layer: mean maps, tracks vs v6;
  3. where the attention goes (rows: top border row / above the horizon / horizon band / road below) and whether the
     share above the horizon goes with a worse position error, per frame;
  4. linear read-outs of position (% of the half-width) and heading, trained on track frames only, tested on held-out
     track frames and on v6 frames, from: the CNN's tokens (mean), the summary after layer 1, after layer 2, and the
     shared layer the heads read. Where the v6 error jumps is where the position stops being read right.
    py -3.13 v5/explain_neck.py
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import settings as C  # noqa: E402
import model as M  # noqa: E402

OUT = os.path.join(CM, "docs", "img")
CKPT = os.path.join(HERE, "checkpoints", "v51.pt")
TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]
GEO = json.load(open(os.path.join(CM, "simdata", "geometry.json"), encoding="utf-8-sig"))
V6_GEO = json.load(open(os.path.join(CM, "v6", "simdata", "geometry.json")))
GH, GW = C.GRID
dev = torch.device("cuda")


def frames_tracks(per_track=3, step=6, max_rows=500):
    out = []
    for t in TRACKS:
        paint = GEO[t].get("paint") or GEO[t]["half_width"]
        for s in sorted(glob.glob(os.path.join(C.REC, t, "*", "dagger_*")))[:per_track]:
            fr = pd.read_csv(os.path.join(s, "frames.csv"), usecols=["image", "n", "xi", "speed"]).iloc[:max_rows:step]
            for _, r in fr.iterrows():
                if r.speed < 1.0:
                    continue
                img = cv2.imread(os.path.join(s, "images", r.image))[C.CROP_TOP:, :, ::-1]
                out.append(dict(source="tracks", where=t, img=img, pos=100 * r.n / paint, xi=float(r.xi)))
    return out


def frames_v6(step=2):
    out = []
    for p in sorted(glob.glob(os.path.join(CM, "v6", "roads", "traces_motion", "v51_*_frames1.npz"))):
        road = "loop_v6_" + os.path.basename(p)[4:-12]
        z, tr = np.load(p), np.load(p.replace("_frames1", ""))
        a, cols = tr["run1"], list(tr["cols"])
        tt = a[:, cols.index("t")]
        t = z["t"] - z["t"][0]
        n = np.interp(t, tt, a[:, cols.index("n")])
        xi = np.interp(t, tt, a[:, cols.index("xi")])
        sp = np.interp(t, tt, a[:, cols.index("speed")])
        hw = float(V6_GEO[road]["half_width"])
        frames = z["frames"]                                              # read once (each z[...] re-reads the file)
        for i in range(0, len(t), step):
            if sp[i] < 1.0 or abs(n[i]) > hw + 0.3:                       # moving, still on / near the road
                continue
            out.append(dict(source="v6 roads", where=road, img=frames[i].copy(), pos=100 * n[i] / hw, xi=float(xi[i])))
    return out


def run_neck(net, imgs, s_mean, s_std, cols):
    """per frame: rollout (800,), attention per layer/head to the image tokens (2, 4, 800), features at 4 stages,
    the model's own position % and heading outputs"""
    ip, ix = cols.index("position_pct"), cols.index("xi")
    R, A, feats, outs = [], [], {k: [] for k in ("cnn", "layer1", "layer2", "shared")}, []
    with torch.no_grad():
        for i in range(0, len(imgs), 4):
            x = torch.from_numpy(imgs[i:i + 4]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - net.pix_mean[:, :3]) / net.pix_std[:, :3]
            tok = net.backbone(x).flatten(2).transpose(1, 2)
            feats["cnn"].append(tok.mean(1).cpu())
            pos = torch.cat([net.pos_row.expand(GH, GW, -1), net.pos_col.expand(GH, GW, -1)], -1)
            tok = tok + pos.reshape(1, GH * GW, C.D)
            first = (net.summary + net.pos_summary).expand(len(tok), -1, -1)
            h = torch.cat([first, tok], 1)
            att, mats = [], []
            for k, layer in enumerate(net.neck.layers):
                y = layer.norm1(h)
                o, w = layer.self_attn(y, y, y, need_weights=True, average_attn_weights=False)
                h = h + layer.dropout1(o)
                h = h + layer._ff_block(layer.norm2(h))
                att.append(w[:, :, 0, 1:])                               # summary token -> image tokens
                Am = w.mean(1)
                Am = 0.5 * (Am + torch.eye(Am.shape[-1], device=dev))
                mats.append(Am / Am.sum(-1, keepdim=True))
                feats[f"layer{k + 1}"].append(h[:, 0].cpu())
            hfin = net.norm(h)
            sh = net.shared(hfin[:, 0])
            feats["shared"].append(sh.cpu())
            s = net.road_shared_head(sh)                                  # shared targets without the speed
            pos_out = s[:, ip - 1] * s_std[ip] + s_mean[ip]
            xi_out = s[:, ix - 1] * s_std[ix] + s_mean[ix]
            outs.append(torch.stack([pos_out, xi_out], 1).cpu())
            row = mats[-1][:, 0:1, :]                                    # summary row of the last layer
            for Am in reversed(mats[:-1]):
                row = row @ Am                                           # rollout, row only
            R.append(row[:, 0, 1:].cpu())
            A.append(torch.stack(att, 1).cpu())
    return (torch.cat(R).numpy(), torch.cat(A).numpy(), {k: torch.cat(v).numpy() for k, v in feats.items()},
            torch.cat(outs).numpy())


def overlay(img, m, peak):
    heat = cv2.resize(m.reshape(GH, GW), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    heat = cv2.applyColorMap((np.clip(heat / peak, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    return (0.35 * img + 0.65 * heat).astype(np.uint8)


def label(img, text):
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return img


def main():
    ck = torch.load(CKPT, map_location=dev, weights_only=False)
    net = M.Net(split=True).to(dev).eval()
    net.load_state_dict(ck["model"])
    s_mean, s_std, cols = ck["stats"]["shared"]
    s_mean, s_std = np.array(s_mean), np.array(s_std)
    rows = frames_tracks() + frames_v6()
    imgs = np.stack([np.ascontiguousarray(r["img"]) for r in rows])
    src = np.array([r["source"] for r in rows])
    truth = np.array([[r["pos"], r["xi"]] for r in rows])
    R, A, feats, outs = run_neck(net, imgs, torch.tensor(s_mean, device=dev), torch.tensor(s_std, device=dev), cols)
    print({s: int((src == s).sum()) for s in np.unique(src)}, flush=True)
    err_pos = np.abs(outs[:, 0] - truth[:, 0])
    err_xi = np.degrees(np.abs(outs[:, 1] - truth[:, 1]))

    # rows of the 25 x 32 grid: top border row 0, above the horizon 1-5, horizon band 6-9, road 10-24
    band_rows = {"top border row": [0], "above the horizon": list(range(1, 6)), "horizon band": list(range(6, 10)),
                 "road below": list(range(10, GH))}

    def shares(m):
        m = m.reshape(-1, GH, GW)
        return {b: m[:, r].sum((1, 2)) for b, r in band_rows.items()}

    res = []
    for s in np.unique(src):
        k = src == s
        sh_roll = shares(R[k] / R[k].sum(1, keepdims=True))
        d = dict(source=s, frames=int(k.sum()), position_error=float(np.median(err_pos[k])),
                 heading_error_deg=float(np.median(err_xi[k])))
        d.update({f"rollout {b}": float(100 * v.mean()) for b, v in sh_roll.items()})
        for L in range(2):
            sl = shares(A[k, L].mean(1))
            d.update({f"layer{L + 1} {b}": float(100 * v.mean()) for b, v in sl.items()})
        res.append(d)
    tab = pd.DataFrame(res).set_index("source").T
    print(tab.round(2).to_string())
    tab.to_csv(os.path.join(HERE, "explain_neck_shares.csv"))
    v6 = src == "v6 roads"
    above = shares(R)["above the horizon"] + shares(R)["top border row"]
    corr = np.corrcoef(above[v6], err_pos[v6])[0, 1]
    print(f"\nv6 frames: correlation of rollout share above the horizon with the position error: {corr:.2f}")

    # 4. linear read-outs trained on tracks only
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(0)
    tr_idx = np.flatnonzero(~v6)
    rng.shuffle(tr_idx)
    fit, held = tr_idx[: int(0.8 * len(tr_idx))], tr_idx[int(0.8 * len(tr_idx)):]
    probe = []
    for stage, Fm in feats.items():
        for j, name in ((0, "position %"), (1, "heading deg")):
            y = truth[:, j] * (1 if j == 0 else 57.2958)
            m = Ridge(alpha=10.0).fit(Fm[fit], y[fit])
            probe.append(dict(stage=stage, target=name,
                              tracks_held_out=float(np.median(np.abs(m.predict(Fm[held]) - y[held]))),
                              v6_roads=float(np.median(np.abs(m.predict(Fm[v6]) - y[v6])))))
    P = pd.DataFrame(probe)
    print("\nlinear read-out error (median |error|), trained on track frames only:\n", P.round(2).to_string(index=False))
    P.to_csv(os.path.join(HERE, "explain_neck_probes.csv"), index=False)

    # figures: mean rollout and per-head maps on a typical frame background
    bg_t = imgs[np.flatnonzero(src == "tracks")[0]]
    bg_v = imgs[np.flatnonzero(v6)[0]]
    cells = []
    for s, bg in (("tracks", bg_t), ("v6 roads", bg_v)):
        k = src == s
        mr = R[k].mean(0)
        line = [label(overlay(bg, mr, mr.max()), f"{s}: rollout")]
        for L in range(2):
            for hh in range(A.shape[2]):
                mh = A[k, L, hh].mean(0)
                line.append(label(overlay(bg, mh, mh.max()), f"L{L + 1} head {hh + 1}"))
        cells.append(np.concatenate([cv2.resize(c, (192, 147)) for c in line], 1))
    cv2.imwrite(os.path.join(OUT, "v51_neck_heads.png"), np.concatenate(cells, 0)[..., ::-1])
    # example frames: rollout on single frames, 3 tracks + 3 v6 (worst position errors among v6)
    ex = list(np.flatnonzero(~v6)[[0, len(tr_idx) // 2, len(tr_idx) - 1]])
    vi = np.flatnonzero(v6)
    ex += list(vi[np.argsort(err_pos[vi])[::-1][:3]])
    tiles = []
    for i in ex:
        tiles.append(label(cv2.resize(overlay(imgs[i], R[i], R[i].max()), (256, 196)),
                           f"{rows[i]['where'].replace('loop_v6_', 'v6 ')}  pos err {err_pos[i]:.0f}%"))
    cv2.imwrite(os.path.join(OUT, "v51_neck_examples.png"),
                np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)[..., ::-1])
    print("written", OUT)


if __name__ == "__main__":
    main()
