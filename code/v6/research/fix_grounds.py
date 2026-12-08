"""Replace white / near-white grounds (2026-11-28: "I don't want them"), judged by the CAMERA (light and
fog included), in a closed loop with the simulator:
  1. each named road gets simdata/loops/<road>.ground.json {"redraw": n+1}: make_looks.py draws its ground again
     from the non-pale kinds (own random draws: the rest of the look is unchanged);
  2. its car-camera pictures are retaken (view_roads.py --no-sheet) and its ground measured (ground_whiteness.py);
  3. still white (grey >= 185 and saturation < 70) -> drawn again; up to 5 times.
    py -3.13 project/v6/research/fix_grounds.py loop_v6_mix48 ...  -> fix_grounds.json (every attempt)
"""
import json
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
DRIVER = os.path.dirname(os.path.dirname(V6))
LOOPS = os.path.join(DRIVER, "simdata", "loops")
OUT = os.path.join(HERE, "fix_grounds.json")
PY = sys.executable
WHITE_GREY, WHITE_SAT, TRIES = 185, 70, 5


def option(n):
    if n == "loop_v6_mix1":
        return n + ":eyes"
    if n == "loop_v6_mix4":
        return n + ":skyeye"
    if "chain" in n or "tight" in n:
        return n + ":rrl"
    return n


def main():
    todo = sys.argv[1:]
    log = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for _ in range(TRIES):
        if not todo:
            break
        for n in todo:
            p = os.path.join(LOOPS, f"{n}.ground.json")
            k = (json.load(open(p))["redraw"] if os.path.exists(p) else 0) + 1
            json.dump({"redraw": k}, open(p, "w"))
        out = subprocess.run([PY, os.path.join(V6, "sim_style", "make_looks.py")] + [option(n) for n in todo],
                             check=True, capture_output=True, text=True).stdout
        subprocess.run([PY, os.path.join(V6, "view_roads.py"), "--no-sheet"] + todo, check=True)
        subprocess.run([PY, os.path.join(HERE, "ground_whiteness.py")], check=True, capture_output=True)
        df = pd.read_csv(os.path.join(HERE, "ground_whiteness.csv")).set_index("road")
        still = []
        for n in todo:
            g, s = float(df.loc[n, "ground_grey"]), float(df.loc[n, "ground_sat"])
            kind = next((ln.split("ground ", 1)[1].split(", light")[0] for ln in out.splitlines() if ln.startswith(n + ":")), "?")
            white = g >= WHITE_GREY and s < WHITE_SAT
            log.setdefault(n, []).append(dict(redraw=json.load(open(os.path.join(LOOPS, f"{n}.ground.json")))["redraw"],
                                              ground=kind, grey=g, sat=s, white=white))
            print(f"{n}: ground {kind}: grey {g:.0f}, saturation {s:.0f} -> {'STILL WHITE' if white else 'ok'}", flush=True)
            if white:
                still.append(n)
        json.dump(log, open(OUT, "w"), indent=1)
        todo = still
    print("done; still white:", todo, flush=True)


if __name__ == "__main__":
    main()
