"""Study 8: are v5.1's FROZEN vision layers good enough for new roads, if what comes after them learns on new roads?
Same readers and stages as study 5 (explain_heads.py), but trained on saved v6 drives (studies 1 and 3, older drives:
pictures + truth already on disk, nothing recorded) and tested on v6 ROADS THEY NEVER SAW: the roads are split into
4 groups, each group in turn held out (all drives of a road stay in the same group); one training road is kept
aside for early stopping. 3 seeds per fold.
Compare with study 5 (readers trained on the 5 tracks): if these errors come near the tracks' own, the frozen vision
layers carry what new roads need and only the later layers must learn.
    py -3.13 v5/explain_frozen.py          (GPU, no simulator)
"""
import os

import numpy as np
import pandas as pd
import torch

import explain_common as E
import explain_heads as Hd
import sim_drive as S

FOLDS = 4


def v6_all(m):
    """every saved v6 drive with pictures (all looks), every on-road frame -> per road a list of (features, truth)"""
    by_road = {}
    for r in E.iter_runs(E.run_paths()):
        d = r["d"]
        idx = np.flatnonzero(E.on_road(r))
        if not len(idx):
            continue
        y = np.full((len(idx), len(Hd.TARGETS)), np.nan)
        y[:, 0] = 100 * d["n"][idx] / r["hw"]
        y[:, 1] = np.degrees(d["xi"][idx])
        if "s_abs" in d:
            tr = S.load_track(f"loop_v6_{r['road']}")
            for k, a in enumerate(Hd.AHEAD):
                y[:, 2 + k] = np.interp(np.mod(d["s_abs"][idx] + a, tr.length), np.r_[tr.s, tr.length],
                                        np.r_[tr.kappa, tr.kappa[0]])
        y[:, -1] = d["expert_steer"][idx]
        f, own = Hd.features(m, [r["frames"][i] for i in idx])
        by_road.setdefault(r["road"], []).append((f, y, own))
        print(f"  {r['road']} {r['tag']}: {len(idx)} frames", flush=True)
    return by_road


def join(by_road, roads, stage):
    parts = [p for rd in roads for p in by_road[rd]]
    return (torch.cat([p[0][stage] for p in parts]).to(E.dev),
            torch.tensor(np.concatenate([p[1] for p in parts]), dtype=torch.float32, device=E.dev))


def main():
    m = E.Model()
    by_road = v6_all(m)
    roads = sorted(by_road)
    rng = np.random.default_rng(0)
    order = list(rng.permutation(roads))
    groups = [order[k::FOLDS] for k in range(FOLDS)]
    print("roads:", len(roads), "| frames:", sum(len(p[1]) for v in by_road.values() for p in v), "| groups:", groups,
          flush=True)
    rows = []
    for k, test in enumerate(groups):
        rest = [r for r in roads if r not in test]
        stop = [rest[k % len(rest)]]
        fit = [r for r in rest if r not in stop]
        for stage in Hd.STAGES:
            F, St, T = join(by_road, fit, stage), join(by_road, stop, stage), join(by_road, test, stage)
            for seed in range(Hd.SEEDS):
                pred = Hd.train_head(F, St, seed)
                err = (pred(T[0]) - T[1]).abs().cpu().numpy()
                for j, name in enumerate(Hd.TARGETS):
                    e = err[:, j][np.isfinite(err[:, j])]
                    if len(e):
                        rows.append(dict(fold=k, stage=stage, seed=seed, target=name, frames=len(e),
                                         median_error=float(np.median(e))))
        own = np.concatenate([p[2] for rd in test for p in by_road[rd]])
        y = np.concatenate([p[1] for rd in test for p in by_road[rd]])
        for j, name in enumerate(Hd.TARGETS[:2]):
            rows.append(dict(fold=k, stage="v5.1 itself", seed=0, target=name, frames=len(y),
                             median_error=float(np.median(np.abs(own[:, j] - y[:, j])))))
        print(f"fold {k + 1}/{FOLDS} done (held out {test})", flush=True)
    df = pd.DataFrame(rows)
    E.save_table(df, "frozen.csv")
    g = df.groupby(["target", "stage"]).median_error.agg(["mean", "std"]).unstack("stage")
    ref = pd.read_csv(os.path.join(E.OUT, "heads_summary.csv")).set_index(["target", "stage"])
    out = []
    for (t, s), _ in ref.iterrows():
        sel = df[(df.target == t) & (df.stage == s)]
        out.append(dict(target=t, stage=s, tracks_trained_on_tracks=ref.loc[(t, s), "tracks"],
                        v6_trained_on_tracks=ref.loc[(t, s), "v6 roads"],
                        v6_trained_on_other_v6_roads=sel.median_error.mean(),
                        spread_over_folds=sel.groupby("fold").median_error.mean().std()))
    o = pd.DataFrame(out)
    E.save_table(o, "frozen_summary.csv")
    print("\nmedian |error| on unseen roads / sessions:\n", o.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
