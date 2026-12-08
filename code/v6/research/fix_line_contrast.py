"""Fix the v6 roads whose white lines are too faint (docs/research/v6_research.md 1b; the operator, 2026-11-27: "some
should be fainter [than the tracks], but only a little").

Measured in the simulator, in a closed loop:
  1. per road: install it, load generated_road, put the car at 4 places along the lap, each time 0.3 m inside the
     left and inside the right line (a line near the car, as when driving), take the driving camera's picture;
     contrast = how much brighter the white-line pixels are than the road pixels beside them, on the NEAR half of the
     picture (rows 150-293 of the cropped picture; line_contrast.measure), median over the pictures;
  2. a road under FLOOR gets a stronger line visibility (simdata/loops/<road>.visibility.json, read by make_looks.py):
     first a darker road surface (never darker than x0.35), then, if that is not enough, brighter light; its look is
     re-made (same random draws: everything else stays identical);
  3. the fixed roads are measured again; up to ROUNDS rounds.
FLOOR 45 grey levels: the faintest test track (warehouse) measures 58 the same way (near half, while driving).

    py -3.13 project/v6/research/fix_line_contrast.py [road ...]      (default: every v6 road)
        -> project/v6/research/fix_line_contrast.json (every round's measurement and change)
"""
import glob
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
CM = os.path.dirname(V6)
DRIVER = os.path.dirname(CM)
sys.path.insert(0, os.path.join(DRIVER, "expert"))
sys.path.insert(0, V6)
sys.path.insert(0, HERE)
import lines_v6 as L  # noqa: E402
from line_contrast import measure  # noqa: E402

FLOOR, TARGET, ROUNDS = 45.0, 52.0, 4
GAIN_MIN, BOOST_MAX = 0.35, 3.0
NEAR_ROW = 150
OUT = os.path.join(HERE, "fix_line_contrast.json")
LOOPS = os.path.join(DRIVER, "simdata", "loops")
CAM = dict(msg_type="cam_config", fov="150", fish_eye_x="0", fish_eye_y="0", img_w="384", img_h="384",
           img_d="3", img_enc="PNG", offset_x="0.0", offset_y="1.0", offset_z="2.0", rot_x="30")
PY = sys.executable


def option(n):                                                           # as resume_chain.py
    if n == "loop_v6_mix1":
        return n + ":eyes"
    if n == "loop_v6_mix4":
        return n + ":skyeye"
    if "chain" in n or "tight" in n:
        return n + ":rrl"
    return n


def half_width(name):
    return float(json.load(open(os.path.join(DRIVER, "simdata", "geometry.json")))[name]["half_width"])


def load(link, name):
    import loops
    loops.load_road(link, name)                                         # under the road-files lock (several sims)
    for _ in range(15):
        if link.wait_tel(2.0) is not None:
            break
    link.send(CAM); time.sleep(0.5)


def grab(link, n=8):
    for _ in range(n):
        link.wait_tel(2.0); link.control(0, -1.0, 1.0)
    return cv2.imdecode(np.frombuffer(link.image, np.uint8), cv2.IMREAD_COLOR)


def measure_road(link, name):
    """median near-line contrast over 8 pictures (4 places x a line on each side)"""
    load(link, name)
    g = L.road(name)
    nodes = np.load(os.path.join(L.DATA, f"nodes_{name}.npz"))["nodes"]
    hw = half_width(name)
    vals = []
    for frac in (0.0, 0.25, 0.5, 0.75):
        i = int(frac * len(nodes))
        d = nodes[(i + 2) % len(nodes)] - nodes[i - 2]
        hd = np.arctan2(d[1], d[0])
        for side in (1, -1):
            c = g["centre"][i] + side * (hw - 0.3) * g["left"][i]
            link.set_position(c[0] * L.SCALE, c[1] * L.SCALE, 90.0 - np.degrees(hd), y=0.07 * L.SCALE)
            img = grab(link)[L.CROP:, :, ::-1]
            cls = L.mask(g, (c[0], c[1], hd, 0.0, 0.0))
            cls[:NEAR_ROW] = 0
            v = measure(img, cls)[0]
            if np.isfinite(v):
                vals.append(float(v))
    return float(np.median(vals)) if vals else float("nan"), vals


def texture_contrast(name):
    """(line brightness, road brightness beside the lines) in the road texture, grey levels"""
    st = dict(ln.split("=", 1) for ln in open(os.path.join(LOOPS, f"{name}.style.txt")).read().splitlines()
              if ln.startswith("road_texture="))
    prof = np.asarray(Image.open(st["road_texture"]).convert("L")).astype(float).mean(1)
    spec = json.load(open(os.path.join(LOOPS, f"{name}.lines.json")))
    line, road = [], []
    for ln in spec["lines"]:
        if ln["kind"] not in ("left", "right"):
            continue
        r, w = ln["row"], max(ln["width_px"], 2)
        line.append(prof[int(r - w / 4):int(r + w / 4) + 1].mean())
        inner = prof[int(r - 2.5 * w):int(r - w)] if ln["kind"] == "left" else prof[int(r + w):int(r + 2.5 * w)]
        road.append(np.median(inner))                                    # left line: the road is at lower rows
    return float(np.mean(line)), float(np.mean(road))


def strengthen(name, contrast):
    """a stronger visibility setting for a road measured under FLOOR; returns the new setting"""
    p = os.path.join(LOOPS, f"{name}.visibility.json")
    v = json.load(open(p)) if os.path.exists(p) else dict(surface_gain=1.0, light_boost=1.0)
    lb, rb = texture_contrast(name)                                      # as currently drawn (with the current gain)
    need = (TARGET / max(contrast, 3.0)) ** 2                            # camera contrast ~ texture contrast ^ 0.5
    want_road = lb - (lb - rb) * need                                    # the road brightness that gives it
    gain = v["surface_gain"] * max(want_road, 0.0) / max(rb, 1.0)
    if gain >= GAIN_MIN:
        v["surface_gain"] = round(gain, 3)
    else:                                                                # the surface alone can't: light too
        v["surface_gain"] = GAIN_MIN
        v["light_boost"] = round(min(BOOST_MAX, v["light_boost"] * min(1.5, (TARGET / max(contrast, 3.0)) ** 1.3)), 3)
    json.dump(v, open(p, "w"), indent=1)
    return v


def main():
    from simlink import SimLink
    names = sys.argv[1:] or sorted(n for n in (os.path.basename(p)[:-len(".style.txt")] for p in glob.glob(os.path.join(LOOPS, "loop_v6_*.style.txt")))
                                   if os.path.exists(os.path.join(LOOPS, f"{n}.txt")) and os.path.exists(os.path.join(LOOPS, f"{n}.lines.json")))
    log = json.load(open(OUT)) if sys.argv[1:] and os.path.exists(OUT) else {}     # named roads: keep the history
    start = 1 + max((e["round"] for r in log.values() for e in r), default=-1)
    todo = list(names)
    link = SimLink("127.0.0.1", int(os.environ.get("SIM_PORT", "9091")), keep_images=True)
    try:
        for rnd in range(start, start + ROUNDS + 1):
            low = []
            for name in todo:
                c, vals = measure_road(link, name)
                log.setdefault(name, []).append(dict(round=rnd, contrast=c, pictures=vals))
                print(f"round {rnd} {name}: {c:.0f} ({len(vals)} pictures)", flush=True)
                if np.isfinite(c) and c < FLOOR:
                    low.append((name, c))
                json.dump(log, open(OUT, "w"), indent=1)
            if not low or rnd == start + ROUNDS:
                break
            for name, c in low:
                v = strengthen(name, c)
                log[name][-1]["new_setting"] = v
                print(f"   {name}: {c:.0f} < {FLOOR:.0f} -> surface x{v['surface_gain']}, light x{v['light_boost']}",
                      flush=True)
            subprocess.run([PY, os.path.join(V6, "sim_style", "make_looks.py")] + [option(n) for n, _ in low],
                           check=True)
            json.dump(log, open(OUT, "w"), indent=1)
            todo = [n for n, _ in low]
    finally:
        link.close()
    final = {n: r[-1]["contrast"] for n, r in log.items()}
    bad = [n for n, c in final.items() if np.isfinite(c) and c < FLOOR]
    print(f"done: {len(final)} roads, under {FLOOR:.0f}: {len(bad)} {bad}", flush=True)


if __name__ == "__main__":
    main()
