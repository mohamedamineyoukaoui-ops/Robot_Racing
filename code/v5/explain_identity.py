"""Study 6: "which place is this?" at every stage of v5.1: how easily can the track / road be named from each stage's
features? A linear classifier per stage, fitted on some sessions of every place and tested on OTHER sessions (never on
neighbouring frames of the same drive).
    task A   which of the 5 trained tracks (recordings_v5)
    task B   which v6 road (roads with at least 2 saved drives with an unchanged look: studies 1 and 3, older drives)
Stages: the raw picture shrunk to 12 x 16 (baseline), CNN layers 1-7 (pooled to 3 x 4 cells), attention layers 1 and 2,
the shared layer, the motion CNN, the motion + road layer.
Reading it: naming the place from pixels is expected. What matters is the way DOWN the network: a stage that serves the
driving should forget the place (the score falls); a score that stays near 100 % up to the heads means the heads can
act on "where am I" instead of on the road. Also the number to watch during v6 training.
    py -3.13 v5/explain_identity.py [--per-session 40]          (GPU, no simulator)
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

import explain_common as E
import torch

STAGES = ["pixels"] + [f"conv{k}" for k in range(1, 8)] + ["layer1", "layer2", "shared", "motion", "shared_motion"]


def features(m, X, pictures):
    out = {k: [] for k in STAGES}
    for i in range(0, len(X), 32):
        _, f = m.stages(torch.from_numpy(np.stack(X[i:i + 32])).to(E.dev), cnn_pool=(3, 4))
        for k in STAGES[1:]:
            out[k].append(f[k].float().cpu().numpy())
    out = {k: np.concatenate(v) for k, v in out.items() if k != "pixels"}
    out["pixels"] = np.stack([cv2.resize(p, (16, 12), interpolation=cv2.INTER_AREA).ravel() / 255.0 for p in pictures])
    return out


def track_data(m, per_session, max_sessions=12):
    out = []                                                             # (task, place, group, features)
    rng = np.random.default_rng(0)
    for t in E.TRACKS:
        ses = E.track_sessions(t)
        for j in rng.permutation(len(ses))[:max_sessions]:
            s = ses[j]
            fr = pd.read_csv(os.path.join(s, "frames.csv"), usecols=["image", "t", "speed", "wheels_out"])
            ts = fr.t.to_numpy()
            ok = np.flatnonzero((fr.speed > 1.0) & (fr.wheels_out < 3) & (np.arange(len(fr)) >= 15))
            hs = []
            for i in ok[np.linspace(0, len(ok) - 1, min(per_session, len(ok))).astype(int)] if len(ok) else []:
                h = E.history(ts, i)
                if ts[i] - ts[h[-1]] <= 0.6:
                    hs.append(h)
            need = sorted({k for h in hs for k in h})                     # every picture once, read in parallel
            got = dict(zip(need, E.read_pictures(s, [fr.image[k] for k in need])))
            X = [E.stack([got[k] for k in h]) for h in hs]
            pics = [got[h[0]] for h in hs]
            if X:
                out.append(("A: trained tracks", t, s, features(m, X, pics)))
        print(t, "read", flush=True)
    return out


def v6_data(m, per_run):
    out = []
    runs = [p for p in E.run_paths() if os.path.basename(os.path.dirname(p)) != "scene"
            or p.endswith(("__base.npz", "__repeat.npz"))]
    for r in E.iter_runs(runs):
        p = r["path"]
        ok = np.flatnonzero(E.on_road(r) & (np.arange(len(r["t"])) >= 15))
        if not len(ok):
            continue
        idx = ok[np.linspace(0, len(ok) - 1, min(per_run, len(ok))).astype(int)]
        X = [E.stack([r["frames"][k] for k in E.history(r["t"], i)]) for i in idx]
        out.append(("B: v6 roads", r["road"], p, features(m, X, [r["frames"][i] for i in idx])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-session", type=int, default=40)
    args = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    m = E.Model()
    data = track_data(m, args.per_session) + v6_data(m, 3 * args.per_session)
    rows = []
    for task in sorted({d[0] for d in data}):
        sel = [d for d in data if d[0] == task]
        groups = {}
        for _, place, g, _f in sel:
            groups.setdefault(place, []).append(g)
        places = sorted(p for p, g in groups.items() if len(g) >= 2)
        if len(places) < 2:
            print(f"{task}: needs at least 2 places with 2 drives each, skipped")
            continue
        for fold in range(3):                                             # 3 different held-out thirds of the drives
            rng = np.random.default_rng(fold)
            held = set()
            for p in places:
                g = list(rng.permutation(groups[p]))
                held |= set(g[:max(1, len(g) // 3)])
            for stage in STAGES:
                tr = [d for d in sel if d[1] in places and d[2] not in held]
                te = [d for d in sel if d[1] in places and d[2] in held]
                Xtr = np.concatenate([d[3][stage] for d in tr])
                ytr = np.concatenate([[d[1]] * len(d[3][stage]) for d in tr])
                Xte = np.concatenate([d[3][stage] for d in te])
                yte = np.concatenate([[d[1]] * len(d[3][stage]) for d in te])
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
                scale = np.sqrt(Xtr.shape[1])                             # the same penalty for wide and narrow stages
                clf = LogisticRegression(C=1.0, max_iter=3000).fit((Xtr - mu) / sd / scale, ytr)
                rows.append(dict(task=task, fold=fold, stage=stage, features=Xtr.shape[1], places=len(places),
                                 chance_pct=100 / len(places),
                                 accuracy_pct=100 * balanced_accuracy_score(yte, clf.predict((Xte - mu) / sd / scale))))
            print(task, "fold", fold, "done", flush=True)
    if not rows:
        raise SystemExit("nothing to classify")
    df = pd.DataFrame(rows)
    E.save_table(df, "identity.csv")
    g = df.groupby(["task", "stage"]).accuracy_pct.agg(["mean", "min", "max"])
    for task in df.task.unique():
        d = df[df.task == task]
        print(f"\n{task}: {int(d.places.iloc[0])} places, chance {d.chance_pct.iloc[0]:.0f} %\n",
              g.loc[task].reindex(STAGES).round(1).to_string())

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=130)
    x = np.arange(len(STAGES))
    for task, col in zip(sorted(df.task.unique()), ("#2a6fb0", "#d9822b")):
        t = g.loc[task].reindex(STAGES)
        ax.plot(x, t["mean"], "o-", color=col, label=task)
        ax.fill_between(x, t["min"], t["max"], color=col, alpha=0.15, lw=0)
        ax.axhline(df[df.task == task].chance_pct.iloc[0], color=col, lw=0.8, ls="--")
    ax.set_xticks(x, STAGES, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("place named right (%)"); ax.set_ylim(0, 102)
    ax.set_title("Can the place be named from each stage? (dashed: chance)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(E.IMG, "v51_identity.png"))
    print("figure:", os.path.join(E.IMG, "v51_identity.png"))


if __name__ == "__main__":
    main()
