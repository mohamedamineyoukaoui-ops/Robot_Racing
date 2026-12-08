"""Study 2: autopsy of each failure: in the seconds before v5.1 leaves the road, WHAT goes wrong FIRST?
Drives used: the model-alone drives of study 1 (explain_runs/swap/<road>__none.npz; they have the 6 % expert's command
and the pose logged), plus the older drives with pictures (v6/roads/traces_motion; no expert command there).
Per frame, the network is run offline on the saved pictures and compared with the truth and with the expert:
    position        |model's position - true position|           (% of the half-width)
    heading         |model's heading - true heading|             (deg)
    speed reading   |model's speed - true speed|                 (m/s)
    steering        |model's steering - expert's steering|
    pedal           model's pedal - expert's pedal               (+ = more gas than the expert)
    too fast        true speed - the model's own planned speed   (m/s)
    line offset     |distance from the expert's line|            (m)
A signal's ALARM level is its 95th percentile over the healthy frames (more than --window s before any excursion, all
runs pooled). Its onset in a failure is the earliest time inside the window from which it stays above the alarm level
for --hold s. The table says how long before the exit each signal raised its alarm, and which came first.
    py -3.13 v5/explain_autopsy.py [--window 3] [--hold 0.25]          (GPU, no simulator)
"""
import argparse
import os

import numpy as np
import pandas as pd

import explain_common as E
from ref_expert import RefExpert

SIGNALS = ["position", "heading", "speed reading", "steering", "pedal", "too fast", "line offset"]
UNIT = {"position": "% of half-width", "heading": "deg", "speed reading": "m/s", "steering": "units",
        "pedal": "units", "too fast": "m/s", "line offset": "m"}


def signals(m, run):
    d = run["d"]
    idx = np.arange(15, len(run["t"]))
    o = m.run_outputs(run, idx)
    d = {k: v[idx] for k, v in d.items()}
    s = {"position": np.abs(o["position"] - 100 * d["n"] / run["hw"]),
         "heading": np.degrees(np.abs(o["xi"] - d["xi"])),
         "speed reading": np.abs(o["speed"] - d["speed"]),
         "too fast": d["speed"] - o["plan_speed"]}
    if "ref_steer" in d and np.isfinite(d["ref_steer"]).any():
        s["steering"] = np.abs(o["steer"] - d["ref_steer"])
        s["pedal"] = o["pedal"] - d["ref_pedal"]
        ref = RefExpert(f"loop_v6_{run['road']}", E.PCT)
        s["line offset"] = np.abs(d["n"] - ref.at(ref.L.n_off, d["s_abs"]))
    return d, s, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=3.0)
    ap.add_argument("--hold", type=float, default=0.25)
    args = ap.parse_args()
    swap = os.path.join(E.RUNS, "swap")
    paths = [p for p in E.run_paths(swap) if p.endswith("__none.npz")]
    old = E.run_paths(os.path.join(E.CM, "v6", "roads", "traces_motion"))
    have = {os.path.basename(p).split("__")[0] for p in paths}
    paths += [p for p in old if os.path.basename(p)[4:-4] not in have]
    if not paths:
        raise SystemExit("no model-alone drives with pictures")
    m = E.Model()
    runs, healthy = [], {k: [] for k in SIGNALS}
    for p in paths:
        r = E.load_run(p)
        d, s, o = signals(m, r)
        out = np.flatnonzero(d["wheels_out"] >= 3)
        t_exit = float(d["t"][out[0]]) if len(out) else None
        ok = (d["speed"] >= 1.0) & (np.abs(d["n"]) <= r["hw"] + 0.3)
        if t_exit is not None:
            ok &= d["t"] < t_exit - args.window
        for k, v in s.items():
            healthy[k].append(v[ok & np.isfinite(v)])
        r.pop("frames")                                                    # memory: only the signals are kept
        runs.append((r, d, s, t_exit))
        print(r["road"], "left the road at %.2f s" % t_exit if t_exit is not None else "stayed on", flush=True)
    level = {k: float(np.percentile(np.concatenate(v), 95)) for k, v in healthy.items() if v and
             sum(len(a) for a in v) > 50}
    print("\nalarm levels (95 % of healthy frames are below):", {k: round(v, 3) for k, v in level.items()})
    rows = []
    for r, d, s, t_exit in runs:
        if t_exit is None:
            continue
        w = (d["t"] >= t_exit - args.window) & (d["t"] <= t_exit)
        tw = d["t"][w]
        row = dict(road=r["road"], source=r["tag"], exit_s=round(t_exit, 2), exit_m=round(float(d["s"][w][-1]), 1),
                   exit_side="left" if d["n"][w][-1] > 0 else "right",
                   speed_at_exit=round(float(d["speed"][w][-1]), 2))
        for k in SIGNALS:
            row[k] = np.nan
            if k not in s or k not in level:
                continue
            above = s[k][w] > level[k]
            for i in np.flatnonzero(above):
                run_end = tw <= tw[i] + args.hold
                if tw[-1] >= tw[i] + args.hold - 0.03 and above[i:][run_end[i:]].all():
                    row[k] = round(float(t_exit - tw[i]), 2)                      # seconds before the exit
                    break
        found = {k: row[k] for k in SIGNALS if np.isfinite(row[k])}
        row["first"] = max(found, key=found.get) if found else "nothing"
        rows.append(row)
    if not rows:
        raise SystemExit("no drive left the road: nothing to examine")
    df = pd.DataFrame(rows)
    E.save_table(df, "autopsy.csv")
    print("\nseconds before leaving the road at which each signal raised its alarm (empty = never):\n",
          df.to_string(index=False, na_rep=""))
    summ = pd.DataFrame(dict(signal=SIGNALS,
                             alarm_level=[level.get(k, np.nan) for k in SIGNALS],
                             failures_with_alarm=[int(df[k].notna().sum()) for k in SIGNALS],
                             median_lead_s=[df[k].median() for k in SIGNALS],
                             times_first=[int((df["first"] == k).sum()) for k in SIGNALS]))
    E.save_table(summ, "autopsy_summary.csv")
    print(f"\n{len(df)} failures:\n", summ.to_string(index=False))
    print("(an onset at the full window means the signal was already bad before the window started)")

    import matplotlib.pyplot as plt
    shown = [k for k in SIGNALS if k in level]
    fail = [x for x in runs if x[3] is not None]
    fig, ax = plt.subplots(len(shown), len(fail), figsize=(2.6 * len(fail), 1.5 * len(shown)), dpi=120, squeeze=False,
                           sharex=True)
    for j, (r, d, s, t_exit) in enumerate(fail):
        w = (d["t"] >= t_exit - args.window) & (d["t"] <= t_exit + 0.5)
        for i, k in enumerate(shown):
            a = ax[i][j]
            if k in s:
                a.plot(d["t"][w] - t_exit, s[k][w], color="#2a6fb0", lw=1.2)
            a.axhline(level[k], color="#d9822b", lw=0.8, ls="--")
            a.axvline(0, color="#999999", lw=0.8)
            a.spines[["top", "right"]].set_visible(False)
            a.tick_params(labelsize=7)
            if j == 0:
                a.set_ylabel(f"{k}\n({UNIT[k]})", fontsize=7)
            if i == 0:
                a.set_title(r["road"], fontsize=9)
    for a in ax[-1]:
        a.set_xlabel("s from leaving", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(E.IMG, "v51_autopsy.png"))
    print("figure:", os.path.join(E.IMG, "v51_autopsy.png"))


if __name__ == "__main__":
    main()
