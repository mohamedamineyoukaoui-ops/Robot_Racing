"""Study 7 (2026-11-29): a residual connection from attention layer 1, and the MLP after layer 2 retrained with
BOTH layers as input. EVERY other weight of v5.1 stays frozen (CNN, both attention layers, motion CNN, the motion + road
layer, all heads).

    v5.1:       summary after layer 2 -> [norm] -> shared MLP (128 -> 128) -> heads
    "1 + 2":    summary after layer 2 -> [norm] \\
                summary after layer 1 -> [norm] -> new MLP (256 -> 128) -> the same frozen heads
    "2 only":   the control: a new MLP (128 -> 128) on layer 2 alone, trained exactly the same way. Only the difference
                between "1 + 2" and "2 only" is due to the residual connection; the difference to "v5.1 as is" also
                contains the effect of retraining.
(The norm is v5.1's own final LayerNorm, frozen, used for both inputs.)

Training: v5.1's own training data (cache/: the 5 tracks), its own augmentation and its own loss (loss.py, model v51).
The frozen parts are run once over one augmented epoch and their outputs kept, then each MLP is trained on them
(fresh weights, 3 seeds, the epoch with the best validation loss on unseen track sessions).
Test: those validation sessions, and the v6 roads (saved drives with an unchanged look).

    py -3.13 v5/explain_residual.py [--workers 8] [--limit BATCHES]       (GPU, no simulator)
"""
import argparse
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import explain_common as E
import loss as Lo
import settings as C

ARMS = {"2 only": 1, "1 + 2": 2}                                          # arm -> number of summary tokens read
SEEDS = 3
CFG = dict(split=True, cures=False, safety=None)                          # trainer.MODELS["v51"]
KEEP = ["drive", "near", "w", "change", "shared", "state", "kprof", "line", "pct"]


@torch.no_grad()
def frozen(net, x):
    """everything before the shared MLP -> (norm(layer 1), norm(layer 2), motion vector); x (B, 24, H, W) 0..255"""
    x = (x.float() / 255.0 - net.pix_mean) / net.pix_std
    tok = net.backbone(x[:, :3]).flatten(2).transpose(1, 2)
    gh, gw = C.GRID
    pos = torch.cat([net.pos_row.expand(gh, gw, -1), net.pos_col.expand(gh, gw, -1)], -1)
    h = torch.cat([(net.summary + net.pos_summary).expand(len(tok), -1, -1), tok + pos.reshape(1, gh * gw, C.D)], 1)
    outs = []
    for layer in net.neck.layers:
        h = layer(h)
        outs.append(h[:, 0])
    return net.norm(outs[0]), net.norm(outs[1]), net.motion(x)


def after(net, sh, mv, pct):
    """the frozen rest, from the shared MLP's output on (as Net.forward) -> (drive, shared); gradients pass through"""
    hm = net.shared_motion(torch.cat([sh, mv], 1))
    d = torch.cat([net.road_head(sh, pct), net.motion_head(hm, pct)], -1)[..., net.order]
    s = torch.cat([net.speed_head(hm), net.road_shared_head(sh)], 1)
    d = torch.cat([1.7159 * torch.tanh(d[..., :2] * (2.0 / 3.0)), d[..., 2:]], -1)
    return d, s


def shared_out(net, mlp, n_in, h1, h2):
    if mlp is None:                                                      # v5.1 as is
        return net.shared(h2)
    return mlp(h2 if n_in == 1 else torch.cat([h2, h1], 1))


def amp():
    return torch.autocast("cuda", torch.bfloat16)


def track_features(net, data, split, augment, aug, limit):
    keep = {k: [] for k in ["h1", "h2", "mv"] + KEEP}
    for n, (frames, lines, m) in enumerate(data.stream(split, augment=augment, seed=1, limit=limit)):
        b = data.get(frames, lines, m, aug if augment else None, train=augment)
        with amp():
            h1, h2, mv = frozen(net, b["x"])
        for k, v in zip(("h1", "h2", "mv"), (h1, h2, mv)):
            keep[k].append(v.float())
        for k in KEEP:
            keep[k].append(b[k])
        if n % 200 == 0:
            print(f"  {split}: batch {n}", flush=True)
    return {k: torch.cat(v) for k, v in keep.items()}


def batch_loss(net, mlp, n_in, F, i, dstats):
    b = {k: F[k][i] for k in KEEP}
    b["grid"] = torch.zeros(len(i), 1, C.N_CLASSES, device=E.dev)        # the mask head doesn't read the shared MLP
    d, s = after(net, shared_out(net, mlp, n_in, F["h1"][i], F["h2"][i]), F["mv"][i], b["pct"])
    m = torch.zeros(len(i), 1, C.N_CLASSES, device=E.dev)
    return Lo.compute((d, s, m), b, CFG, dstats)


@torch.no_grad()
def track_metrics(net, mlp, n_in, F, dstats, s_mean, s_std):
    tot = dict.fromkeys(["loss", "steer", "pedal", "brake", "speed", "position", "heading"], 0.0)
    cnt = dict.fromkeys(tot, 0.0)
    for i in torch.arange(len(F["h1"]), device=E.dev).split(1024):
        t, _, _ = batch_loss(net, mlp, n_in, F, i, dstats)
        tot["loss"] += float(t) * len(i); cnt["loss"] += len(i)
        d, s = after(net, shared_out(net, mlp, n_in, F["h1"][i], F["h2"][i]), F["mv"][i], F["pct"][i])
        near = F["near"][i].float()
        lab = F["drive"][i]
        e = (d[..., :2].clamp(-1, 1) - lab[..., :2]).abs()
        brk = near * (lab[..., 1] < 0).float()
        for k, v, w in (("steer", e[..., 0], near), ("pedal", e[..., 1], near), ("brake", e[..., 1], brk)):
            tot[k] += float((v * w).sum()); cnt[k] += float(w.sum())
        se = (s - F["shared"][i]).abs() * s_std                           # raw units
        for k, col in (("speed", "speed"), ("position", "position_pct"), ("heading", "xi")):
            v = se[:, C.SHARED_COLS.index(col)] * (57.2958 if col == "xi" else 1.0)
            tot[k] += float(v.sum()); cnt[k] += len(i)
    return {k: tot[k] / max(cnt[k], 1) for k in tot}


def train_mlp(net, n_in, seed, train, val, dstats, s_mean, s_std, epochs):
    torch.manual_seed(seed)
    mlp = nn.Sequential(nn.Linear(n_in * C.D, C.D), nn.GELU(), nn.Dropout(C.DROP_HEAD)).to(E.dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=C.WEIGHT_DECAY, fused=True)
    n, bs = len(train["h1"]), min(1024, len(train["h1"]))
    total, step = epochs * (n // bs), 0
    best, best_state, best_ep = math.inf, None, 0
    for ep in range(1, epochs + 1):
        mlp.train()
        order = torch.randperm(n, device=E.dev)
        for j in range(n // bs):
            for g in opt.param_groups:
                g["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * step / max(total, 1)))
            t, _, _ = batch_loss(net, mlp, n_in, train, order[j * bs:(j + 1) * bs], dstats)
            opt.zero_grad(set_to_none=True)
            t.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), C.CLIP)
            opt.step()
            step += 1
        mlp.eval()
        v = track_metrics(net, mlp, n_in, val, dstats, s_mean, s_std)["loss"]
        if v < best:
            best, best_ep = v, ep
            best_state = {k: p.detach().clone() for k, p in mlp.state_dict().items()}
        if ep % 5 == 0:
            print(f"    epoch {ep}: validation loss {v:.4f} (best {best:.4f} at {best_ep})", flush=True)
    mlp.load_state_dict(best_state)
    return mlp.eval(), best_ep


@torch.no_grad()
def v6_features(m):
    """frozen features + truth of every saved v6 drive with an unchanged look (every 2nd frame)"""
    keep = {k: [] for k in ("h1", "h2", "mv", "speed", "position", "heading", "ref_steer", "ref_pedal")}
    runs = [p for p in E.run_paths() if os.path.basename(os.path.dirname(p)) != "scene"
            or p.endswith(("__base.npz", "__repeat.npz"))]
    for r in E.iter_runs(runs):
        d = r["d"]
        idx = np.flatnonzero(E.on_road(r) & (np.arange(len(r["t"])) >= 15))[::2]
        for j in range(0, len(idx), 32):
            ii = idx[j:j + 32]
            X = np.stack([E.stack([r["frames"][k] for k in E.history(r["t"], i)]) for i in ii])
            with amp():
                h1, h2, mv = frozen(m.net, torch.from_numpy(X).to(E.dev))
            for k, v in zip(("h1", "h2", "mv"), (h1, h2, mv)):
                keep[k].append(v.float())
        keep["speed"].append(d["speed"][idx])
        keep["position"].append(100 * d["n"][idx] / r["hw"])
        keep["heading"].append(np.degrees(d["xi"][idx]))
        for k in ("ref_steer", "ref_pedal"):
            keep[k].append(d[k][idx] if k in d else np.full(len(idx), np.nan))
    return {k: (torch.cat(v) if torch.is_tensor(v[0]) else np.concatenate(v)) for k, v in keep.items()}


@torch.no_grad()
def v6_metrics(m, mlp, n_in, F):
    net = m.net
    pct = torch.full((len(F["h1"]), 1), E.PCT / C.PCT_SCALE, device=E.dev)
    d, s = after(net, shared_out(net, mlp, n_in, F["h1"], F["h2"]), F["mv"], pct)
    s = (s * m.s_std + m.s_mean).cpu().numpy()
    a = d[:, 0, :2].clamp(-1, 1).cpu().numpy()
    ok = np.isfinite(F["ref_pedal"])
    brake = ok & (F["ref_pedal"] < -0.2)
    return dict(steer=float(np.mean(np.abs(a[ok, 0] - F["ref_steer"][ok]))),
                pedal=float(np.mean(np.abs(a[ok, 1] - F["ref_pedal"][ok]))),
                brake=float(np.mean(np.abs(a[brake, 1] - F["ref_pedal"][brake]))),
                brakes_when_expert_brakes_pct=float(100 * np.mean(a[brake, 1] < 0)),
                speed=float(np.mean(np.abs(s[:, m.cols.index("speed")] - F["speed"]))),
                position=float(np.mean(np.abs(s[:, m.cols.index("position_pct")] - F["position"]))),
                heading=float(np.mean(np.abs(np.degrees(s[:, m.cols.index("xi")]) - F["heading"]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="batches per split (quick check only)")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    from augment import Augment
    from data import Data
    from trainer import load_cars
    torch.manual_seed(C.SEED)
    m = E.Model()
    net = m.net
    for p in net.parameters():
        p.requires_grad_(False)
    cars = load_cars(E.dev)
    data = Data(E.dev, "png", None, 0, 1, cars, args.workers, hide=False)
    ck = torch.load(E.CKPT, map_location="cpu", weights_only=False)["stats"]
    for name, mine, theirs in (("drive", data.d_mean, ck["drive"][0]), ("shared", data.s_mean, ck["shared"][0])):
        assert np.allclose(mine, theirs, rtol=1e-3, atol=1e-3), f"cache/ is not v5.1's training data ({name} stats)"
    dstats = (torch.tensor(data.d_mean, device=E.dev), torch.tensor(data.d_std, device=E.dev))
    s_mean, s_std = m.s_mean, m.s_std
    train = track_features(net, data, "train", True, Augment(E.dev, seed=C.SEED), args.limit)
    val = track_features(net, data, "val", False, None, args.limit)
    v6 = v6_features(m)
    print(f"features: train {len(train['h1'])}, track validation {len(val['h1'])}, v6 {len(v6['h1'])}", flush=True)
    rows = []

    def score(arm, seed, mlp, n_in, epoch):
        for where, res in (("tracks (unseen sessions)", track_metrics(net, mlp, n_in, val, dstats, s_mean, s_std)),
                           ("v6 roads", v6_metrics(m, mlp, n_in, v6))):
            rows.append(dict(arm=arm, seed=seed, tested_on=where, best_epoch=epoch, **res))

    score("v5.1 as is", 0, None, 1, 0)
    os.makedirs(E.OUT, exist_ok=True)
    for arm, n_in in ARMS.items():
        for seed in range(SEEDS):
            print(f"training '{arm}', seed {seed}", flush=True)
            mlp, ep = train_mlp(net, n_in, seed, train, val, dstats, s_mean, s_std, args.epochs)
            torch.save(mlp.state_dict(), os.path.join(E.OUT, f"residual_mlp_{n_in}inputs_seed{seed}.pt"))
            score(arm, seed, mlp, n_in, ep)
    df = pd.DataFrame(rows)
    E.save_table(df, "residual.csv")
    keys = [k for k in df.columns if k not in ("arm", "seed", "tested_on", "best_epoch")]
    for where, g in df.groupby("tested_on"):
        order = ["v5.1 as is", "2 only", "1 + 2"]
        print(f"\n{where}: mean errors (3 seeds)\n",
              g.groupby("arm")[keys].mean().reindex(order).dropna(axis=1, how="all").T.round(4).to_string())
        print("spread over seeds (std):\n",
              g.groupby("arm")[keys].std().reindex(order[1:]).dropna(axis=1, how="all").T.round(4).to_string())


if __name__ == "__main__":
    main()
