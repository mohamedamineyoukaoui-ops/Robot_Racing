"""Ranking of the live validation tests (live_val_tests.py) with lap times (2026-12-06):
  - a CLEAN lap = a completed lap with never 3+ wheels over the line: it counts as completed
  - a lap with a brief exit (out, then back) still counts for the TIMING, not as a completed lap
  - pace = each lap's time / the fastest of the 4 models on the same road, mode and lap number (lap 1 vs lap 1: every
    lap 1 starts standing), averaged over all the model's laps; 1.00 = always the fastest
Rank: clean laps, then pace. Per lap from the frame traces (live_val_<ckpts>/*.npz); runs without a trace (the first 5,
before traces were added) from their summary (0 s over the line = every lap clean).
    py -3.13 project/v6/live_val_rank.py --ckpts s1   -> prints + docs/v6/live_val_<ckpts>_ranking.md"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "roads", "drive_logs")
DOCS = os.path.join(os.path.dirname(HERE), "docs", "v6")
NAMES = {"v60": "v6.0 wide", "v61": "v6.1 v5.1-net", "v62": "v6.2 wide+side+anti-place", "v63": "v6.3 control"}
MODES = {"3pct": "3 %", "safe": "safe"}


def label(ph):
    return "safe" if ph == "safe" else ("3 %" if ph == "3pct" else f"{ph[1:]} %")


def order(phases):
    """p0..p8, 3pct, safe"""
    return sorted(phases, key=lambda p: (p == "safe", p == "3pct", int(p[1:]) if p[1:].isdigit() else 0))


def laps_of(run, trace):
    """[(lap time s, clean)] of the completed laps"""
    if trace and os.path.exists(trace):
        z = np.load(trace)
        a, length = z["run1"], float(z["length"])
        t, s, out = a[:, 0], a[:, 1], a[:, 4] >= 3
        laps, start, k = [], 0, 1
        for i in range(len(a)):
            if s[i] >= k * length:
                laps.append((t[i] - t[start], not out[start:i + 1].any()))
                start, k = i, k + 1
        return laps
    clean = (run.get("seconds_with_3plus_out") or 0) == 0
    return [(lt, clean) for lt in run["lap_times"]]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="s1")
    ap.add_argument("--name", default=None, help="results name (default live_val_<ckpts>; tracks: tracks_<ckpts>)")
    a = ap.parse_args()
    name = a.name or f"live_val_{a.ckpts}"
    runs = {}
    for f in sorted(glob.glob(os.path.join(LOGS, f"{name}*.jsonl"))):
        for ln in open(f):
            j = json.loads(ln)
            runs[(j["phase"], j["road"], j["model"])] = j
    laps = {}
    for k, r in runs.items():
        tr = os.path.join(os.path.dirname(HERE), r["trace"]) if r.get("trace") else None
        laps[k] = laps_of(r, tr)
        n_sum = r["laps_completed"]
        if len(laps[k]) != n_sum:                                        # trace and summary must agree
            print(f"WARNING {k}: {len(laps[k])} laps in the trace, {n_sum} in the summary")
    PHASEKEYS = list(runs)
    models = sorted({m for _, _, m in runs})
    roads = sorted({r for _, r, _ in runs})
    what = "the 5 original tracks" if name.startswith("tracks") else f"{len(roads)} validation roads (never trained on)"
    out = [f"# v6 live tests, ranking with lap times (checkpoints {a.ckpts}, {what}, 3 laps asked)\n",
           f"- **clean laps** = completed laps never 3+ wheels over the line (out of {3 * len(roads)} = {len(roads)} x 3 per setting)",
           "- **laps with an exit** = completed, but the car went out and came back: counted for the timing only",
           "- **pace** = lap time / the fastest of the 4 models on the same road, mode and lap number, averaged "
           "over all the model's laps (1.00 = always the fastest; 1.05 = 5 % slower)",
           "- **rank** = clean laps, then pace\n"]
    for ph in order({k[0] for k in PHASEKEYS}):
        rows = []
        for m in models:
            ratios, clean, dirty, over = [], 0, 0, 0.0
            for road in roads:
                mine = laps.get((ph, road, m), [])
                for i, (lt, ok) in enumerate(mine):
                    best = min(laps[(ph, road, o)][i][0] for o in models
                               if (ph, road, o) in laps and len(laps[(ph, road, o)]) > i)
                    ratios.append(lt / best)
                    clean += ok
                    dirty += not ok
                over += runs.get((ph, road, m), {}).get("seconds_with_3plus_out") or 0
            rows.append((m, clean, dirty, float(np.mean(ratios)) if ratios else float("nan"), over))
        rows.sort(key=lambda x: (-x[1], x[3]))
        out.append(f"## {label(ph)}\n")
        out.append(f"| rank | model | clean laps (of {3 * len(roads)}) | laps with an exit | all laps | pace | seconds over the line |")
        out.append("|---|---|---|---|---|---|---|")
        for i, (m, c, d, p, o) in enumerate(rows):
            out.append(f"| {i + 1} | {NAMES[m]} | **{c}** | {d} | {c + d} | {p:.3f} | {o:.1f} |")
        out.append("")
    out.append("## Both modes together\n")
    out.append(f"| rank | model | clean laps (of {3 * len(roads) * len({k[0] for k in PHASEKEYS})}) | laps with an exit | pace |")
    out.append("|---|---|---|---|---|")
    tot = []
    for m in models:
        ratios, c, d = [], 0, 0
        for ph in order({k[0] for k in PHASEKEYS}):
            for road in roads:
                for i, (lt, ok) in enumerate(laps.get((ph, road, m), [])):
                    best = min(laps[(ph, road, o)][i][0] for o in models
                               if (ph, road, o) in laps and len(laps[(ph, road, o)]) > i)
                    ratios.append(lt / best); c += ok; d += not ok
        tot.append((m, c, d, float(np.mean(ratios))))
    tot.sort(key=lambda x: (-x[1], x[3]))
    for i, (m, c, d, p) in enumerate(tot):
        out.append(f"| {i + 1} | {NAMES[m]} | **{c}** | {d} | {p:.3f} |")
    text = "\n".join(out) + "\n"
    p = os.path.join(DOCS, f"{name}_ranking.md")
    open(p, "w", encoding="utf8").write(text)
    print(text)
    print(p)


if __name__ == "__main__":
    main()
