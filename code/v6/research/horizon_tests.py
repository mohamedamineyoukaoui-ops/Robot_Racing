"""The pale band at the horizon of the open v6 roads (not on any test track): what it is and what removes it.
Per road, the car's camera on the road at its start, with the road's look changed only in the file the simulator
reads (sim/generated_road_style.txt; the road's own files are never touched):
  as now | black ground (if the band stays, it is the sky reflected by the ground) | ground_gloss=0 (needs the
  V6Style.dll with ground_gloss) | far scenery (distant buildings, walls, tree lines) | fog
    py -3.13 project/v6/research/horizon_tests.py loop_v6_mix26 loop_v6_mix49 ...
        -> docs/img/v6_horizon_tests.png
"""
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
CM = os.path.dirname(V6)
DRIVER = os.path.dirname(CM)
sys.path.insert(0, os.path.join(DRIVER, "expert"))
sys.path.insert(0, os.path.join(V6, "sim_style"))
sys.path.insert(0, HERE)
import fix_line_contrast as F  # noqa: E402
import make_looks as ML  # noqa: E402

STYLE_FILE = r"C:\DonkeySim\sim\generated_road_style.txt"
LOOPS = F.LOOPS


def far_scenery(name, rng):
    """distant scenery all around, 12-60 m from the road (never near it): building blocks with wall / poster
    pictures, long walls, tree lines; like the test tracks' halls, stands and trees at the horizon"""
    c = ML.MS.centre_line(name)
    mid = (c.max(0) + c.min(0)) / 2
    r0 = np.hypot(*(c - mid).T).max() + 12.0                             # beyond the farthest road part + 12 m
    out = []
    for a in np.linspace(0, 2 * np.pi, int(rng.integers(14, 24)), endpoint=False) + rng.uniform(0, 0.3):
        a += rng.uniform(-0.1, 0.1)
        r = r0 + rng.uniform(0, 40)
        x, y = mid + r * np.array([np.cos(a), np.sin(a)])
        yaw = float(np.degrees(np.arctan2(mid[0] - x, mid[1] - y)))      # facing the road
        kind = rng.choice(["building", "wall", "trees"])
        if kind == "building":
            w, h, d = rng.uniform(4, 14), rng.uniform(3, 15), rng.uniform(3, 10)
            g = rng.uniform(0.4, 0.9)
            out.append(ML.prim("cube", x, h / 2, y, (0, yaw, 0), (w, h, d), (g, g, g * rng.uniform(0.9, 1.1)),
                               ML.P(ML.HALL_WALLS[int(rng.integers(len(ML.HALL_WALLS)))])))
        elif kind == "wall":
            w, h = rng.uniform(8, 25), rng.uniform(2, 6)
            out.append(ML.prim("quad", x, h / 2, y, (0, yaw + 180, 0), (w, h, 1), (1, 1, 1),
                               ML.P(ML.HALL_WALLS[int(rng.integers(len(ML.HALL_WALLS)))])))
        else:
            side = np.array([np.cos(a + np.pi / 2), np.sin(a + np.pi / 2)])
            for k in range(int(rng.integers(4, 10))):
                p = np.array([x, y]) + side * (k - 4) * rng.uniform(2, 4)
                tree = os.path.join(ML.MS.PROPS, rng.choice(["oak-01", "Broadleaf_Mobile"]))
                out.append(f"prop={tree},{p[0] * ML.W:.2f},{p[1] * ML.W:.2f},{rng.uniform(0, 360):.0f},"
                           f"{rng.uniform(1.5, 3.0):.2f}")
    return out


def gt_sky(lines):
    """generated_track's sky: tint 0.375 unless the look sets its own (dusk, overcast), exposure at most 1.3"""
    out, has_tint = [], any(ln.startswith("sky_tint=") for ln in lines)
    for ln in lines:
        if ln.startswith("sky_exposure="):
            ln = f"sky_exposure={min(float(ln.split('=')[1]), 1.3):.2f}"
        out.append(ln)
    return out if has_tint else out + ["sky_tint=0.375,0.375,0.375"]


def variants(name):
    base = [ln for ln in open(os.path.join(LOOPS, f"{name}.style.txt")).read().splitlines()
            if not ln.startswith("ground_gloss=")]
    return [("as now", base),
            ("gloss 0", base + ["ground_gloss=0"]),
            ("gloss 0 + gtrack sky", gt_sky(base) + ["ground_gloss=0"])]


H = 162


def strip(img):
    """how much lighter the far-ground strip just below the horizon is than the ground right below it (grey levels;
    generated_track: ~5)"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    return float(np.median(g[H + 1:H + 8]) - np.median(g[H + 10:H + 16]))

def main():
    import loops
    from simlink import SimLink
    names = sys.argv[1:]
    link = SimLink("127.0.0.1", int(os.environ.get("SIM_PORT", "9091")), keep_images=True)
    rows = []
    try:
        for name in names:
            g = F.L.road(name)
            nodes = np.load(os.path.join(F.L.DATA, f"nodes_{name}.npz"))["nodes"]
            pics = []
            for label, lines in variants(name):
                loops.load_road(link, name, style_lines=lines)          # under the road-files lock
                for _ in range(15):
                    if link.wait_tel(2.0) is not None:
                        break
                link.send(F.CAM); time.sleep(0.5)
                d = nodes[2] - nodes[-2]
                hd = np.arctan2(d[1], d[0])
                c = g["centre"][0]
                link.set_position(c[0] * F.L.SCALE, c[1] * F.L.SCALE, 90.0 - np.degrees(hd), y=0.07 * F.L.SCALE)
                im = F.grab(link)[:260].copy()
                s = strip(im)
                cv2.putText(im, f"{label}: strip {s:+.0f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                pics.append(im)
                print(name, label, round(s), flush=True)
            row = np.concatenate(pics, 1)
            cv2.putText(row, name, (8, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            rows.append(cv2.resize(row, None, fx=0.5, fy=0.5))
    finally:
        loops.install(names[-1])                                         # the road's real look back
        link.close()
    dst = os.path.join(CM, "docs", "img", "v6_horizon_tests.png")
    cv2.imwrite(dst, np.concatenate(rows, 0))
    print(dst)


if __name__ == "__main__":
    main()
