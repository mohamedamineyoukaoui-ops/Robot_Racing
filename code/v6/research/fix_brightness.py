"""Bring the v6 roads' picture brightness into the test tracks' range (2026-11-28: "keep some [darker], but
make over 80 % in the right interval"). Closed loop with the simulator:
  - brightness = mean grey level of the cropped driving picture (what the model sees), median of the road's 3
    pictures (view_roads.py); the 5 test tracks measure 109 (warren) to 160 (generated_track) the same way;
  - KEEP_SHARE of the roads (chosen by a hash of the name, the same every time) keep their own light, whatever it is;
  - every other road outside [LO, HI] gets simdata/loops/<road>.light.json {"boost": b} (the whole light x b, read by
    make_looks.py), its look re-made (same random draws), its pictures retaken, and is measured again; up to 5 rounds.
    py -3.13 project/v6/research/fix_brightness.py   -> fix_brightness.json (every round)
"""
import json
import os
import subprocess
import sys
import zlib

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
DRIVER = os.path.dirname(os.path.dirname(V6))
LOOPS = os.path.join(DRIVER, "simdata", "loops")
OUT = os.path.join(HERE, "fix_brightness.json")
PY = sys.executable
LO, HI, TARGET_LO, TARGET_HI = 109.0, 160.0, 122.0, 148.0
KEEP_SHARE, BOOST_MIN, BOOST_MAX, ROUNDS = 0.15, 0.5, 3.0, 5
sys.path.insert(0, HERE)
from fix_grounds import option  # noqa: E402


def brightness(name):
    pic = cv2.imread(os.path.join(V6, "roads", f"view_{name}.png"))
    vals = [cv2.cvtColor(pic[90:, 384 * j:384 * (j + 1)], cv2.COLOR_BGR2GRAY).mean() for j in range(3)]
    return float(np.median(vals))


def kept(name):
    return (zlib.crc32(("keeplight:" + name).encode()) % 1000) / 1000.0 < KEEP_SHARE


def main():
    _tl = json.load(open(os.path.join(V6, "roads", "training_roads.json")))
    roads = sorted(_tl["training"] + _tl.get("heldout", []))              # looks: held-out roads too
    log = {}
    todo = [r for r in roads if not kept(r)]
    for rnd in range(ROUNDS + 1):
        b = {r: brightness(r) for r in todo}
        for r in todo:
            log.setdefault(r, []).append(dict(round=rnd, brightness=round(b[r], 1)))
        out = [r for r in todo if not LO <= b[r] <= HI]
        print(f"round {rnd}: {len(todo) - len(out)} of {len(todo)} in [{LO:.0f}, {HI:.0f}]", flush=True)
        if not out or rnd == ROUNDS:
            break
        for r in out:
            p = os.path.join(LOOPS, f"{r}.light.json")
            cur = json.load(open(p))["boost"] if os.path.exists(p) else 1.0
            target = TARGET_LO if b[r] < LO else TARGET_HI
            new = float(np.clip(cur * (target / max(b[r], 5.0)) ** 1.3, BOOST_MIN, BOOST_MAX))
            json.dump({"boost": round(new, 3)}, open(p, "w"))
            log[r][-1]["new_boost"] = round(new, 3)
        subprocess.run([PY, os.path.join(V6, "sim_style", "make_looks.py")] + [option(r) for r in out], check=True,
                       capture_output=True)
        subprocess.run([PY, os.path.join(V6, "view_roads.py"), "--no-sheet"] + out, check=True, capture_output=True)
        todo = out + [r for r in todo if r not in out]                    # everyone re-measured next round
        json.dump(log, open(OUT, "w"), indent=1)
    allb = {r: brightness(r) for r in roads}
    inside = [r for r in roads if LO <= allb[r] <= HI]
    json.dump(dict(rounds=log, final=allb, kept=[r for r in roads if kept(r)]), open(OUT, "w"), indent=1)
    print(f"done: {len(inside)} of {len(roads)} roads in [{LO:.0f}, {HI:.0f}] ({100 * len(inside) / len(roads):.0f} %); "
          f"kept with their own light: {sum(kept(r) for r in roads)}", flush=True)


if __name__ == "__main__":
    main()
