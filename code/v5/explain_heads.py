"""Study 5: is the SECOND attention layer really where v5.1 stops transferring to new roads (17.4d, a lead from 345
frames)? The network is frozen; identical new heads are trained from scratch on each stage's features, on the trained
tracks only, and tested on unseen track sessions and on v6 roads:
    cnn_grid   the CNN's output, pooled to 5 x 8 cells (no attention at all)
    layer1     the summary token after attention layer 1
    layer2     the summary token after attention layer 2
    shared     the shared layer the real heads read
Targets: position (% of the half-width), heading, track curvature 0.5 / 1 / 2 m ahead, the best expert's steering.
Each stage: 3 seeds, early stopping on its own track sessions. If layer 2 is the problem, heads on layer1 (or on the
CNN) transfer better than heads on layer2 / shared: a smaller v6 / tracks error ratio AND a smaller v6 error.
Limits: the new heads see clean pictures only (the real training augmented them); cnn_grid has 40x more inputs than a
summary token, so compare it with care.
v6 frames: every saved drive with an unchanged look (studies 1, 3 and the older ones). Curvature needs drives from
2026-11-29 on.
    py -3.13 v5/explain_heads.py [--per-session 150]          (GPU, minutes, no simulator)
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import explain_common as E
import sim_drive as S

STAGES = ["cnn_grid", "layer1", "layer2", "shared"]
AHEAD = (0.5, 1.0, 2.0)
TARGETS = ["position %", "heading deg"] + [f"curvature {a} m" for a in AHEAD] + ["expert steer"]
SEEDS = 3


def features(m, pictures):
    """current pictures only (these stages never see the past ones) -> {stage: (N, D)}, the real net's position/heading"""
    feats, own = {k: [] for k in STAGES}, []
    for i in range(0, len(pictures), 64):
        p = np.stack([E.stack([f] * 8) for f in pictures[i:i + 64]])
        x = torch.from_numpy(p).to(E.dev)
        out, f = m.stages(x)
        for k in STAGES:
            feats[k].append(f[k].float().cpu())
        own.append(torch.stack([out["position"], torch.rad2deg(out["xi"])], 1).float().cpu())
    return {k: torch.cat(v) for k, v in feats.items()}, torch.cat(own).numpy()


def track_data(m, per_session):
    cols = ["image", "speed", "n", "xi", "wheels_out", "label_steer"] + [f"kappa_track_{a}" for a in AHEAD]
    rng = np.random.default_rng(0)
    parts = []
    for t in E.TRACKS:
        ses = E.track_sessions(t)
        order = rng.permutation(len(ses))
        for rank, j in enumerate(order):                                  # whole sessions: 60 / 20 / 20 %
            s = ses[j]
            split = ("fit", "fit", "fit", "stop", "test")[rank % 5]
            fr = pd.read_csv(os.path.join(s, "frames.csv"), usecols=cols)
            ok = np.flatnonzero((fr.speed > 0.5) & (fr.wheels_out < 3))
            if not len(ok):
                continue
            idx = ok[np.linspace(0, len(ok) - 1, min(per_session, len(ok))).astype(int)]
            y = np.column_stack([100 * fr.n.to_numpy()[idx] / E.paint(t), np.degrees(fr.xi.to_numpy()[idx])] +
                                [fr[f"kappa_track_{a}"].to_numpy()[idx] for a in AHEAD] +
                                [fr.label_steer.to_numpy()[idx]])
            f, own = features(m, E.read_pictures(s, [fr.image[i] for i in idx]))
            parts.append((split, f, y, own))
        print(f"{t}: {len(ses)} sessions", flush=True)
    return parts


def v6_data(m):
    parts = []
    runs = [p for p in E.run_paths() if os.path.basename(os.path.dirname(p)) != "scene"
            or p.endswith(("__base.npz", "__repeat.npz"))]
    for r in E.iter_runs(runs):
        d = r["d"]
        idx = np.flatnonzero(E.on_road(r))[::2]
        if not len(idx):
            continue
        y = np.full((len(idx), len(TARGETS)), np.nan)
        y[:, 0] = 100 * d["n"][idx] / r["hw"]
        y[:, 1] = np.degrees(d["xi"][idx])
        if "s_abs" in d:
            tr = S.load_track(f"loop_v6_{r['road']}")
            for k, a in enumerate(AHEAD):
                y[:, 2 + k] = np.interp(np.mod(d["s_abs"][idx] + a, tr.length), np.r_[tr.s, tr.length],
                                        np.r_[tr.kappa, tr.kappa[0]])
        y[:, -1] = d["expert_steer"][idx]                                 # the best expert, as the tracks' label
        f, own = features(m, [r["frames"][i] for i in idx])
        parts.append(("v6", f, y, own))
    print(f"v6: {len(parts)} drives", flush=True)
    return parts


def join(parts, split, stage):
    sel = [p for p in parts if p[0] == split]
    return (torch.cat([p[1][stage] for p in sel]).to(E.dev),
            torch.tensor(np.concatenate([p[2] for p in sel]), dtype=torch.float32, device=E.dev))


def train_head(fit, stop, seed):
    torch.manual_seed(seed)
    X, Y = fit
    mu, sd = X.mean(0), X.std(0) + 1e-5
    ok = torch.isfinite(Y)
    y0 = torch.where(ok, Y, torch.zeros_like(Y))
    ym = y0.sum(0) / ok.sum(0).clamp(min=1)
    ys = (((y0 - ym) ** 2 * ok).sum(0) / ok.sum(0).clamp(min=1)).sqrt() + 1e-6

    def loss(net, X_, Y_):
        t = torch.nan_to_num((Y_ - ym) / ys)
        w = torch.isfinite(Y_).float()
        return (F.huber_loss(net((X_ - mu) / sd), t, delta=1.0, reduction="none") * w).sum() / w.sum()
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.GELU(),
                        nn.Linear(64, len(TARGETS))).to(E.dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    best, best_state, wait = float("inf"), None, 0
    for _ in range(300):
        net.train()
        order = torch.randperm(len(X), device=E.dev)
        for i in range(0, len(X), 256):
            b = order[i:i + 256]
            opt.zero_grad()
            loss(net, X[b], Y[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss(net, *stop))
        if v < best - 1e-4:
            best, wait = v, 0
            best_state = {k: p.clone() for k, p in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 25:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(X_):
        with torch.no_grad():
            return net((X_ - mu) / sd) * ys + ym
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-session", type=int, default=150)
    args = ap.parse_args()
    m = E.Model()
    parts = track_data(m, args.per_session) + v6_data(m)
    rows = []
    for stage in STAGES:
        fit, stop = join(parts, "fit", stage), join(parts, "stop", stage)
        tests = {s: join(parts, s, stage) for s in ("test", "v6")}
        for seed in range(SEEDS):
            predict = train_head(fit, stop, seed)
            for s, (X, Y) in tests.items():
                err = (predict(X) - Y).abs().cpu().numpy()
                for j, name in enumerate(TARGETS):
                    e = err[:, j][np.isfinite(err[:, j])]
                    if len(e):
                        rows.append(dict(stage=stage, seed=seed, tested_on="tracks" if s == "test" else "v6 roads",
                                         target=name, frames=len(e), median_error=float(np.median(e))))
        print("trained:", stage, "| fit frames", len(fit[0]), flush=True)
    for s, label in (("test", "tracks"), ("v6", "v6 roads")):             # the real network's own outputs, to compare
        sel = [p for p in parts if p[0] == s]
        y, own = np.concatenate([p[2] for p in sel]), np.concatenate([p[3] for p in sel])
        for j, name in enumerate(TARGETS[:2]):
            rows.append(dict(stage="v5.1 itself", seed=0, tested_on=label, target=name, frames=len(y),
                             median_error=float(np.median(np.abs(own[:, j] - y[:, j])))))
    df = pd.DataFrame(rows)
    E.save_table(df, "heads.csv")
    g = df.groupby(["target", "stage", "tested_on"]).median_error.mean().unstack("tested_on")
    g["v6 / tracks"] = g["v6 roads"] / g["tracks"]
    spread = df.groupby(["target", "stage", "tested_on"]).median_error.std().unstack("tested_on")
    g["v6 spread over seeds"] = spread["v6 roads"]
    print("\nmedian |error| of heads trained on the tracks only:\n", g.round(4).to_string())
    E.save_table(g.reset_index(), "heads_summary.csv")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.5), dpi=130)
    for a, name in zip(ax.ravel(), TARGETS):
        t = g.loc[name].reindex(STAGES)
        x = np.arange(len(STAGES))
        a.bar(x - 0.2, t["tracks"], 0.4, color="#2a6fb0", label="unseen track sessions")
        a.bar(x + 0.2, t["v6 roads"], 0.4, color="#d9822b", label="v6 roads")
        a.set_xticks(x, STAGES, fontsize=8)
        a.set_title(f"{name}: median error", fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
    ax[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(E.IMG, "v51_heads.png"))
    print("figure:", os.path.join(E.IMG, "v51_heads.png"))


if __name__ == "__main__":
    main()
