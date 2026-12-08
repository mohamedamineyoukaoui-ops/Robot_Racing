"""Study 1: do v5.1's failures come from its steering or from its pedal?
Each v6 road is driven 1 lap at 6 % four ways (v6/drive_v6.py --swap):
    none    the model steers and does the pedal (baseline)
    steer   the 6 % expert steers, the model does the pedal       -> failures left here are the PEDAL's
    pedal   the model steers, the 6 % expert does the pedal       -> failures left here are the STEERING's
    both    the expert drives (control: the road must be drivable by it; the model only watches)
Every picture and every frame is kept (v6/roads/explain_runs/swap/<road>__<mode>.npz): studies 2 and 4-6 use them.
NEEDS the simulator. Finished drives are skipped when run again.
    py -3.13 v5/explain_swap.py [--roads rrl,gtrack] [--modes none,steer,pedal,both] [--port 9091]
    py -3.13 v5/explain_swap.py --report          (only the table, from the saved drives)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import explain_common as E

DIR = os.path.join(E.RUNS, "swap")
MODES = ["none", "steer", "pedal", "both"]


def report():
    rows = []
    for p in E.run_paths(DIR, need_frames=False):
        if not os.path.exists(p.replace(".npz", ".json")):
            continue
        r = E.load_run(p)
        with open(p.replace(".npz", ".json")) as f:
            s = json.load(f)["runs"][0]
        d = r["d"]
        m = d["speed"] > 1.0
        rows.append(dict(road=r["road"], mode=r["tag"], finished=int(s["laps_completed"] >= 1), result=s["result"],
                         metres_before_leaving=s["metres_before_first_excursion"], lap_m=round(r["length"], 1),
                         seconds_off=s["seconds_with_3plus_out"], mean_speed=float(d["speed"][m].mean()),
                         pedal_minus_expert=float(np.nanmean((d["sent_pedal"] - d["ref_pedal"])[m]))))
    if not rows:
        raise SystemExit("no saved drives yet")
    df = pd.DataFrame(rows)
    df["clean"] = ((df.finished == 1) & (df.seconds_off == 0)).astype(int)
    df["share_before_leaving"] = np.where(df.clean == 1, 1.0, np.minimum(df.metres_before_leaving / df.lap_m, 1.0))
    E.save_table(df, "swap_runs.csv")
    g = df.groupby("mode").agg(roads=("road", "size"), finished=("finished", "sum"), clean=("clean", "sum"),
                               share_before_leaving=("share_before_leaving", "mean"),
                               seconds_off=("seconds_off", "mean"), mean_speed=("mean_speed", "mean"))
    g = g.reindex([m for m in MODES if m in g.index])
    print("\n", g.round(2).to_string())
    w = df.pivot(index="road", columns="mode", values="share_before_leaving")
    print("\nshare of the lap driven before first leaving the road:\n", w.round(2).to_string())
    c = df.pivot(index="road", columns="mode", values="clean")
    if set(MODES) <= set(c.columns):
        c = c.dropna()
        valid = c[(c["both"] == 1) & (c["none"] == 0)]
        verdict = [("steering" if r["steer"] and not r["pedal"] else
                    "pedal" if r["pedal"] and not r["steer"] else
                    "fixing either one is enough" if r["steer"] and r["pedal"] else "both are wrong")
                   for _, r in valid.iterrows()]
        print(f"\n{len(valid)} roads where the model leaves the road and the expert drives cleanly; what is at fault "
              "(= which expert half cures it):")
        print(pd.Series(verdict, index=valid.index, dtype=object).to_string() if len(valid) else "  none")
        if len(valid):
            print(pd.Series(verdict).value_counts().to_string())
    import matplotlib.pyplot as plt
    modes = [m for m in MODES if m in w.columns]
    col = dict(none="#555555", steer="#2a6fb0", pedal="#d9822b", both="#3a9a5b")
    label = dict(none="model alone", steer="expert steers", pedal="expert does the pedal", both="expert alone")
    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=130)
    x, wd = np.arange(len(w)), 0.8 / len(modes)
    for k, m in enumerate(modes):
        ax.bar(x + (k - (len(modes) - 1) / 2) * wd, 100 * w[m], wd, color=col[m], label=label[m])
    ax.set_xticks(x, w.index, rotation=45, ha="right")
    ax.set_ylabel("% of the lap before leaving the road")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(E.IMG, "v51_swap.png"))
    print("figure:", os.path.join(E.IMG, "v51_swap.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roads", default=",".join(E.ROADS))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--port", type=int, default=9091)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    os.makedirs(DIR, exist_ok=True)
    if not args.report:
        todo = [(r, m) for r in args.roads.split(",") for m in args.modes.split(",")
                if not os.path.exists(os.path.join(DIR, f"{r}__{m}.json"))]
        for k, (road, mode) in enumerate(todo):
            rel = os.path.relpath(os.path.join(DIR, f"{road}__{mode}.npz"), E.CM)
            s = E.drive(road, rel, args.port, swap=mode)["runs"][0]
            print(f"[{k + 1}/{len(todo)}] {road:10s} {mode:6s} {s['result']}, laps {s['laps_completed']}, "
                  f"{s['metres_before_first_excursion']} m before leaving", flush=True)
    report()


if __name__ == "__main__":
    main()
