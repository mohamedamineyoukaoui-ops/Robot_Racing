"""What v5.1's MOTION CNN does (donkey-v5/docs/17_explainability.md, 17.4c): the speed path (4 strided convs over all
8 pictures at half resolution -> the speed and pedal heads). On new roads v5.1 reads its speed 28 % too slow
(v6/research/speed_vs_plan.py); why?
Sequences: the trained tracks (recordings_v5 DAgger sessions: v5.1's own drives) and v6 roads (v5.1 test drives with
the camera pictures kept: v6/roads/traces_motion/v51_<road>_frames1.npz). The 8 pictures are picked as
in the drive loop (0, 1, 2, 3, 4, 6, 8, 10 frames back at 20 per second, nearest by time).
  1. the speed estimate against the real speed (telemetry);
  2. which of the 8 pictures the speed estimate depends on (|gradient x input| per picture);
  3. which part of the picture it depends on (the same, per image band: near road / mid road / horizon / top);
  4. how much the picture changes from one frame to the next at a given real speed (mean |difference| of the road
     part between consecutive frames, per m/s): less visible motion would read as slower.
    py -3.13 v5/explain_motion.py
"""
import glob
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
BANDS = {"top (0-60)": (0, 60), "horizon (60-120)": (60, 120), "mid road (120-200)": (120, 200),
         "near road (200-294)": (200, 294)}
dev = torch.device("cuda")


def stacks(ts, frames, every=4, t0=1.0):
    """8-picture inputs as in the drive loop; returns (idx, x uint8 (n, 24, H, W))"""
    idx, xs = [], []
    for i in range(10, len(ts), every):
        if ts[i] - ts[0] < t0:
            continue
        pick = [int(np.argmin(np.abs(ts[:i + 1] - (ts[i] - g * 0.05)))) for g in C.FRAME_GAPS]
        xs.append(np.concatenate([frames[k].transpose(2, 0, 1) for k in pick], 0))
        idx.append(i)
    return idx, np.stack(xs)


def track_sequences(per_track=2, max_frames=400):
    out = []
    for t in TRACKS:
        for s in sorted(glob.glob(os.path.join(C.REC, t, "*", "dagger_*")))[:per_track]:
            fr = pd.read_csv(os.path.join(s, "frames.csv"), usecols=["frame", "image", "t", "speed"]).iloc[:max_frames]
            imgs = np.stack([cv2.imread(os.path.join(s, "images", f))[C.CROP_TOP:, :, ::-1] for f in fr.image])
            out.append(dict(source="tracks", where=t, t=fr.t.to_numpy(), frames=imgs, speed=fr.speed.to_numpy()))
    return out


def v6_sequences():
    out = []
    for p in sorted(glob.glob(os.path.join(CM, "v6", "roads", "traces_motion", "v51_*_frames1.npz"))):
        z = np.load(p)
        tr = np.load(p.replace("_frames1", ""))
        a, cols = tr["run1"], list(tr["cols"])
        t_tr = a[:, cols.index("t")]
        t = z["t"] - z["t"][0]
        sp = np.interp(t, t_tr, a[:, cols.index("speed")])
        out.append(dict(source="v6 roads", where=os.path.basename(p)[4:-12], t=t, frames=z["frames"], speed=sp))
    return out


def main():
    ck = torch.load(CKPT, map_location=dev, weights_only=False)
    net = M.Net(split=True).to(dev).eval()
    net.load_state_dict(ck["model"])
    s_mean, s_std = ck["stats"]["shared"][0][0], ck["stats"]["shared"][1][0]
    pct = torch.zeros(1, 1, device=dev)
    rows, temporal, spatial = [], [], []
    for seq in track_sequences() + v6_sequences():
        idx, X = stacks(seq["t"], seq["frames"])
        for j in range(0, len(X), 8):
            x = torch.from_numpy(X[j:j + 8]).to(dev).float().requires_grad_(True)
            _, s, _ = net(x, pct.expand(len(x), 1))
            v = s[:, 0] * s_std + s_mean
            v.sum().backward()
            gx = (x.grad * (x - x.mean())).abs().detach()                         # |gradient x input|
            per_frame = gx.reshape(len(x), 8, 3, *gx.shape[-2:]).sum((2, 3, 4)).cpu().numpy()
            per_band = np.stack([gx[..., a:b, :].sum((1, 2, 3)).cpu().numpy() for a, b in BANDS.values()], 1)
            for k in range(len(x)):
                i = idx[j + k]
                road = seq["frames"][i][120:, 60:324].astype(np.float32)
                prev = seq["frames"][i - 1][120:, 60:324].astype(np.float32)
                rows.append(dict(source=seq["source"], where=seq["where"], speed=float(seq["speed"][i]),
                                 estimate=float(v[k].detach()), frame_change=float(np.abs(road - prev).mean())))
                temporal.append([seq["source"]] + list(per_frame[k] / per_frame[k].sum()))
                spatial.append([seq["source"]] + list(per_band[k] / per_band[k].sum()))
        print(seq["source"], seq["where"], len(idx), flush=True)
    df = pd.DataFrame(rows)
    df = df[df.speed > 1.0]
    df["change_per_mps"] = df.frame_change / df.speed
    df.to_csv(os.path.join(HERE, "explain_motion.csv"), index=False)
    s = df.groupby("source").agg(frames=("speed", "size"), real=("speed", "mean"), estimate=("estimate", "mean"),
                                 change_per_mps=("change_per_mps", "median"))
    s["estimate / real"] = s.estimate / s.real
    print(s.round(3).to_string())
    T = pd.DataFrame(temporal, columns=["source"] + [f"-{g}" for g in C.FRAME_GAPS]).groupby("source").mean()
    B = pd.DataFrame(spatial, columns=["source"] + list(BANDS)).groupby("source").mean()
    print("\nshare of the speed estimate's dependence per picture (frames back):\n", (100 * T).round(1).to_string())
    print("\nper image band:\n", (100 * B).round(1).to_string())
    T.to_csv(os.path.join(HERE, "explain_motion_frames.csv"))
    B.to_csv(os.path.join(HERE, "explain_motion_bands.csv"))

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), dpi=130)
    col = {"tracks": "#2a6fb0", "v6 roads": "#d9822b"}
    for src, d in df.groupby("source"):
        ax[0].scatter(d.speed, d.estimate, s=5, alpha=0.4, color=col[src], label=src)
    m = df.speed.max()
    ax[0].plot([0, m], [0, m], color="#999", lw=0.8)
    ax[0].set_xlabel("real speed (m/s)"); ax[0].set_ylabel("v5.1's speed estimate (m/s)")
    ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("Speed read from the pictures", fontsize=9)
    w = 0.38
    xs = np.arange(len(C.FRAME_GAPS))
    for k, src in enumerate(T.index):
        ax[1].bar(xs + (k - 0.5) * w, 100 * T.loc[src].to_numpy(), w, color=col[src], label=src)
    ax[1].set_xticks(xs, [str(g) for g in C.FRAME_GAPS]); ax[1].set_xlabel("picture (frames back)")
    ax[1].set_ylabel("% of the dependence"); ax[1].set_title("Which pictures the speed reading uses", fontsize=9)
    xb = np.arange(len(BANDS))
    for k, src in enumerate(B.index):
        ax[2].bar(xb + (k - 0.5) * w, 100 * B.loc[src].to_numpy(), w, color=col[src], label=src)
    ax[2].set_xticks(xb, [b.split(" (")[0] for b in BANDS]); ax[2].set_ylabel("% of the dependence")
    ax[2].set_title("Which part of the picture", fontsize=9)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "v51_motion_speed.png"))
    print("written", OUT)


if __name__ == "__main__":
    main()
