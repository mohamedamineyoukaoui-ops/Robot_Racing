"""Comparison table of the live validation tests (live_val_tests.py): per model and mode, and per road.
    py -3.13 project/v6/live_val_table.py --ckpts s1   -> prints markdown + writes docs/v6/live_val_<ckpts>.md
Measures kept plain (the operator's rule): laps done of 3, lap time, seconds over the line (3+ wheels out)."""
import argparse
import glob
import json
import os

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


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="s1")
    ap.add_argument("--name", default=None, help="results name (default live_val_<ckpts>; tracks: tracks_<ckpts>)")
    a = ap.parse_args()
    name = a.name or f"live_val_{a.ckpts}"
    rows = {}
    for f in sorted(glob.glob(os.path.join(LOGS, f"{name}*.jsonl"))):
        for ln in open(f):
            j = json.loads(ln)
            rows[(j["phase"], j["road"], j["model"])] = j                # the last result of a test counts
    PHASEKEYS = list(rows)
    roads = sorted({r for _, r, _ in rows})
    models = sorted({m for _, _, m in rows})
    out = [f"# v6 live tests on the 16 validation roads (never trained on), checkpoints {a.ckpts}\n",
           "Each run: 3 laps asked. **laps** = laps done out of 3; **over** = seconds with 3+ wheels over the line;"
           " **lap** = mean lap time of the completed laps.\n"]
    out.append("## Overall\n")
    out.append("| model | mode | roads finished (3/3) | laps done (of 3 per road) | seconds over the line | off the road | "
               "mean delay ms | runs |")
    out.append("|---|---|---|---|---|---|---|---|")
    for ph in order({k[0] for k in PHASEKEYS}):
        for m in models:
            rs = [rows[k] for k in rows if k[0] == ph and k[2] == m]
            if not rs:
                continue
            fin = sum(r["laps_completed"] >= 3 for r in rs)
            laps = sum(r["laps_completed"] for r in rs)
            over = sum(r.get("seconds_with_3plus_out") or 0 for r in rs)
            off = sum(r["result"] in ("off the road", "simulator closed") for r in rs)
            dl = [r["delay_p50"] for r in rs if r.get("delay_p50") is not None]
            out.append(f"| {NAMES.get(m, m)} | {label(ph)} | **{fin}/{len(rs)}** | {laps}/{3 * len(rs)} | {over:.1f} | "
                       f"{off} | {f'{sum(dl) / len(dl):.0f}' if dl else '-'} | {len(rs)} |")
    for ph in order({k[0] for k in PHASEKEYS}):
        out.append(f"\n## Per road, {label(ph)}  (laps done of 3 / seconds over / mean lap s)\n")
        out.append("| road | " + " | ".join(NAMES.get(m, m) for m in models) + " |")
        out.append("|---|" + "---|" * len(models))
        for road in roads:
            cells = []
            for m in models:
                r = rows.get((ph, road, m))
                if r is None:
                    cells.append("not run")
                    continue
                lt = r["lap_times"]
                cells.append(f"{r['laps_completed']}/3 · {r.get('seconds_with_3plus_out') or 0:.1f} s"
                             + (f" · {sum(lt) / len(lt):.1f}" if lt else "")
                             + ("" if r["result"] == "finished" else f" ({r['result']}, {r.get('metres_driven')} m)"))
            out.append(f"| {road.replace('loop_v6_', '')} | " + " | ".join(cells) + " |")
    text = "\n".join(out) + "\n"
    os.makedirs(DOCS, exist_ok=True)
    p = os.path.join(DOCS, f"{name}.md")
    open(p, "w", encoding="utf8").write(text)
    print(text)
    print(p)


if __name__ == "__main__":
    main()
