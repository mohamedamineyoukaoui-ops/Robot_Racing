"""Half of the 1.8 m roads narrowed into the 1.2-1.4 m window (2026-11-28): every second 1.8 m road (sorted
by name), alternately 1.2 and 1.4 m. Then everything that depends on the width is redone, in order:
  1. width in simdata/loops/<road>.road.json (old files backed up in simdata/loops/backup_widths_2026-11-28/);
  2. the old expert family files backed up (same folder), the look re-made (texture, lines.json, geometry.json);
  3. the expert families re-solved (family_queue.py, 6 at a time) - in parallel with:
  4. pictures (view_roads.py), brightness (fix_brightness.py) and line visibility (fix_line_contrast.py);
  5. road library, overview sheet, v6_roads.md and v6_experts.md.
    py -3.13 project/v6/research/narrow_roads.py
"""
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
CM = os.path.dirname(V6)
DRIVER = os.path.dirname(CM)
LOOPS = os.path.join(DRIVER, "simdata", "loops")
DATA = os.path.join(DRIVER, "simdata")
BK = os.path.join(LOOPS, "backup_widths_2026-11-28")
PY = sys.executable
sys.path.insert(0, os.path.join(V6, "sim_style"))
sys.path.insert(0, HERE)
import make_looks as ML  # noqa: E402
from fix_grounds import option  # noqa: E402


def run(args, **kw):
    print(">", " ".join(os.path.basename(a) for a in args[:3]), "...", flush=True)
    return subprocess.run([PY] + args, check=True, **kw)


def main():
    _tl = json.load(open(os.path.join(V6, "roads", "training_roads.json")))
    roads = sorted(_tl["training"] + _tl.get("heldout", []))              # looks: held-out roads too
    wide = sorted(r for r in roads if abs(ML.road_spec(r)[0] - 1.8) < 1e-6)
    pick = wide[::2]
    new_w = {r: (1.2 if i % 2 == 0 else 1.4) for i, r in enumerate(pick)}
    os.makedirs(BK, exist_ok=True)
    for r, w in new_w.items():
        p = os.path.join(LOOPS, f"{r}.road.json")
        spec = json.load(open(p)) if os.path.exists(p) else {"road_w": ML.road_spec(r)[0], "shoulder": ML.road_spec(r)[1]}
        if os.path.exists(p):
            shutil.copy2(p, BK)
        spec["road_w"] = w
        json.dump(spec, open(p, "w"), indent=1)
        for f in glob.glob(os.path.join(DATA, f"family_{r}.json")) + glob.glob(os.path.join(DATA, f"family_{r}_*.npz")):
            shutil.move(f, os.path.join(BK, os.path.basename(f)))
        print(f"{r}: 1.8 -> {w} m", flush=True)
    run([os.path.join(V6, "sim_style", "make_looks.py")] + [option(r) for r in pick])
    env = dict(os.environ, FAMILY_MODE="v6", V6_MAX_RUN="6")
    experts = subprocess.Popen([PY, os.path.join(V6, "family_queue.py")] + pick, env=env)
    run([os.path.join(V6, "view_roads.py"), "--no-sheet"] + pick)
    run([os.path.join(HERE, "fix_brightness.py")])
    run([os.path.join(HERE, "fix_line_contrast.py")] + pick)
    experts.wait()
    run([os.path.join(V6, "export_roads.py")])
    import cv2
    import numpy as np
    rows = [cv2.imread(f) for f in sorted(glob.glob(os.path.join(V6, "roads", "view_loop_v6_*.png")))]
    rows = [x for x in rows if x is not None and x.shape[1] == rows[0].shape[1]]
    cv2.imwrite(os.path.join(CM, "docs", "v6", "img", "v6_roads_in_sim.png"),
                cv2.resize(np.concatenate(rows, 0), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    run([os.path.join(V6, "make_roads_md.py")])
    sys.path.insert(0, V6)
    import overnight
    n = overnight.experts_md(roads)
    print(f"experts md: {n} of {len(roads)} roads have their family", flush=True)
    print("narrowed:", new_w, flush=True)


if __name__ == "__main__":
    main()
