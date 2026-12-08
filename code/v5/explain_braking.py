"""Study 2b (part of the autopsy): braking, from the saved model-alone drives of study 1 (v6 roads) and v5.1's own DAgger drives on the tracks. No GPU."""
import glob
import os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))           # the repo root
D = os.path.join(R, "v6", "roads", "explain_runs", "swap")
ep = []
for p in sorted(glob.glob(os.path.join(D, "*__none.npz"))):
    z = np.load(p); a = z["run1"]; c = list(z["cols"]); g = lambda k: a[:, c.index(k)]
    t, ped, ref, v, est, plan, wo = (g(k) for k in ("t", "pedal", "ref_pedal", "speed", "model_speed", "model_plan_speed", "wheels_out"))
    out = np.flatnonzero(wo >= 3); te = t[out[0]] if len(out) else np.inf
    b = (ref < -0.2) & (t > 1.0) & (t < te)
    i = 0
    while i < len(t):
        if not b[i]: i += 1; continue
        j = i
        while j < len(t) and (b[j] or (j + 4 < len(t) and b[j:j + 4].any())): j += 1
        if t[j - 1] - t[i] >= 0.15:
            w = (t >= t[i]) & (t <= t[j - 1] + 0.3) & (t < te)
            first = np.flatnonzero(w & (ped < 0))
            ep.append(dict(road=os.path.basename(p).split("__")[0], start=round(t[i], 2),
                           fatal=bool(np.isfinite(te) and te - t[i] < 2.5),
                           braked=bool(len(first)), lag=(t[first[0]] - t[i]) if len(first) else np.nan,
                           expert_min=ref[w].min(), model_min=ped[w].min(),
                           speed_minus_plan=(v - plan)[w].max(), read_minus_true=(est - v)[w].mean(), v=v[i]))
        i = j
df = pd.DataFrame(ep)
print(df.round(2).to_string(index=False))
print("\nby outcome:")
print(df.groupby("fatal").agg(episodes=("road", "size"), model_braked=("braked", "mean"), lag_s=("lag", "median"),
      expert_min=("expert_min", "median"), model_min=("model_min", "median"), over_plan=("speed_minus_plan", "median"),
      read_minus_true=("read_minus_true", "median"), speed=("v", "median")).round(2).T.to_string())


for mode in ("none", "steer"):
    P = []; E = []; D = []
    for p in glob.glob(os.path.join(R, "v6", "roads", "explain_runs", "swap", f"*__{mode}.npz")):
        z = np.load(p); a = z["run1"]; c = list(z["cols"]); g = lambda k: a[:, c.index(k)]
        m = (g("t") > 1) & (g("wheels_out") < 3)
        P.append(g("pedal")[m]); E.append(g("ref_pedal")[m]); D.append(g("model_speed")[m] - g("speed")[m])
    P, E, D = map(np.concatenate, (P, E, D))
    print(f"v6 roads, mode {mode}: frames {len(P)}  model brakes {100*(P<0).mean():.1f} %  expert would brake {100*(E<-0.2).mean():.1f} %  "
          f"model pedal when expert brakes {np.median(P[E<-0.2]):.2f}  speed read - true {D.mean():.2f}")
rows = []
for f in glob.glob(os.path.join(R, "recordings_v5", "*", "*", "dagger_*", "frames.csv")):
    h = pd.read_csv(f, nrows=1)
    d = pd.read_csv(f, usecols=["label_pedal", "model_pedal", "speed", "wheels_out", "dagger_model", "acted"] if "acted" in h else ["label_pedal", "model_pedal", "speed", "wheels_out", "dagger_model"])
    d["track"] = f.split(os.sep)[-4]; rows.append(d)
d = pd.concat(rows); d = d[(d.speed > 1) & (d.wheels_out < 3) & (d.model_pedal != 0)]
print("\ndagger drive models:", d.dagger_model.astype(str).value_counts().head().to_dict())
for k, g in d.groupby("dagger_model"):
    b = g.label_pedal < -0.2
    print(f"tracks, {k}: frames {len(g)}  model brakes {100*(g.model_pedal<0).mean():.1f} %  expert brakes {100*b.mean():.1f} %  model pedal when expert brakes {g.model_pedal[b].median():.2f}")

