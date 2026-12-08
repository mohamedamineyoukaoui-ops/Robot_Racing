"""All v5 models x every % (0-6): tracks finished / clean of 5 and mean best-lap gap to the expert, plus v4.6 and the
expert laps -> section '## All models at every %' of docs/v5/6_tests.md (rewritten each time). From the pct_sweep logs."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pct_sweep as P

R = P.done_runs()
if not R:
    raise SystemExit("No local sweep runs found in logs/.")
L = ["## All models at every % (auto, v5/compare_table.py)", "",
     "Cells: tracks finished / clean (0 s over) of 5, mean best-lap gap to the expert over the finished tracks "
     "(best lap after the first). Full per-track cells: docs/results/pct_sweep.md.", "",
     "| model | " + " | ".join(f"{p}%" for p in P.PCTS) + " |", "|---|" + "---|" * len(P.PCTS)]
for n, c in P.MODELS:
    row = []
    for p in P.PCTS:
        rs = [R.get((c, t, float(p))) for t in P.TRACKS]
        if not any(rs):
            row.append("–"); continue
        fin = [(r, t) for r, t in zip(rs, P.TRACKS) if r and r["laps_completed"] == 3]
        clean = sum(1 for r, t in fin if r["seconds_with_3plus_out"] == 0)
        g = [100 * (min(r["lap_times"][1:]) / P.EXPERT_LAP[t] - 1) for r, t in fin]
        miss = sum(1 for r in rs if r is None)
        row.append(f"{len(fin)} / {clean}" + (f", {sum(g) / len(g):+.1f}%" if g else "") + (f" ({miss} not run)" if miss else ""))
    L.append(f"| {n} | " + " | ".join(row) + " |")
L += ["| v4.6 (pace 0.8, no % dial) | 3 / 2, +17.7% | | | | | | |", "",
      "Expert laps: " + ", ".join(f"{t} {v} s" for t, v in P.EXPERT_LAP.items()) + ".", ""]
p = os.path.join(P.CM, "docs", "results", "tests.md")
s = open(p, encoding="utf-8").read()
s = re.sub(r"## All models at every % \(auto.*?(?=\n## )", "", s, flags=re.S)
s = s.replace("## All driving runs", "\n".join(L) + "\n## All driving runs", 1)
open(p, "w", encoding="utf-8").write(s)
print("\n".join(L))
