"""Replace road surfaces with line-like streaks (2026-11-28): streak ratio >= LIMIT (road_streaks.py; the
test track roboracingleague_1's own floor scores ~0.24). Each named road gets simdata/loops/<road>.surface.json
{"redraw": n+1}, its look is re-made (make_looks.py: new surface from its own draws, same painted lines) and measured
again; up to 5 times. No simulator needed (measured on the texture).
    py -3.13 project/v6/research/fix_surfaces.py loop_v6_mix20 loop_v6_mix28  -> fix_surfaces.json
"""
import json
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
LOOPS = os.path.join(os.path.dirname(os.path.dirname(V6)), "simdata", "loops")
OUT = os.path.join(HERE, "fix_surfaces.json")
PY = sys.executable
LIMIT, TRIES = 0.3, 5
sys.path.insert(0, HERE)
from fix_grounds import option  # noqa: E402


def main():
    todo = sys.argv[1:]
    log = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for _ in range(TRIES):
        if not todo:
            break
        for n in todo:
            p = os.path.join(LOOPS, f"{n}.surface.json")
            k = (json.load(open(p))["redraw"] if os.path.exists(p) else 0) + 1
            json.dump({"redraw": k}, open(p, "w"))
        out = subprocess.run([PY, os.path.join(V6, "sim_style", "make_looks.py")] + [option(n) for n in todo],
                             check=True, capture_output=True, text=True).stdout
        subprocess.run([PY, os.path.join(HERE, "road_streaks.py")], check=True, capture_output=True)
        df = pd.read_csv(os.path.join(HERE, "road_streaks.csv")).set_index("road")
        still = []
        for n in todo:
            r = float(df.loc[n, "streak_ratio"])
            kind = next((ln.split("road ", 1)[1].split(", centre")[0] for ln in out.splitlines() if ln.startswith(n + ":")), "?")
            log.setdefault(n, []).append(dict(surface=kind, streak_ratio=r))
            print(f"{n}: road {kind}: streak ratio {r:.2f} -> {'STILL STREAKY' if r >= LIMIT else 'ok'}", flush=True)
            if r >= LIMIT:
                still.append(n)
        json.dump(log, open(OUT, "w"), indent=1)
        todo = still
    print("done; still streaky:", todo, flush=True)


if __name__ == "__main__":
    main()
