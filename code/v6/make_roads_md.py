"""docs/v6/v6_roads.md: every v6 road with its map from above, its pictures in the simulator (view_roads.py), its
measurements and its look (its style file). Re-run after new roads or new pictures.

    py -3.13 project/v6/make_roads_md.py
"""
import json
import os
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import road_gen as G  # noqa: E402

DRIVER = os.path.dirname(os.path.dirname(HERE))
DOC = os.path.join(os.path.dirname(HERE), "docs", "v6")
IMG = os.path.join(DOC, "img", "roads")
LOOPS = os.path.join(DRIVER, "simdata", "loops")
KIND = {"rrl": "like roboracingleague_1", "gtrack": "like generated_track", "warren": "like warren",
        "warehouse": "like warehouse", "monaco": "like mini_monaco"}


def roads():
    names = sorted(f[:-4] for f in os.listdir(LOOPS) if f.startswith("loop_v6_") and f.endswith(".txt")
                   and not f.endswith(".style.txt"))
    order = lambda n: (0 if n.split("_")[-1] in KIND else 1 if "chain" in n else 2,                # noqa: E731
                       int("".join(ch for ch in n if ch.isdigit()) or 0), n)
    return sorted(names, key=order)


def centre(name):
    n = np.load(os.path.join(DRIVER, "simdata", f"nodes_{name}.npz"))["nodes"]
    d = np.roll(n, -1, 0) - np.roll(n, 1, 0)
    d /= np.hypot(*d.T)[:, None]
    return n + 0.26 * np.c_[-d[:, 1], d[:, 0]]


def curvature(c):
    d1 = (np.roll(c, -1, 0) - np.roll(c, 1, 0)) / 2
    d2 = np.roll(c, -1, 0) - 2 * c + np.roll(c, 1, 0)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3


def map_png(name, path):
    c = centre(name)
    k = curvature(c)
    k = np.convolve(np.r_[k[-3:], k, k[:3]], np.ones(7) / 7, "valid")
    q = c - (c.max(0) + c.min(0)) / 2
    t = np.roll(q, -1, 0) - np.roll(q, 1, 0); t /= np.hypot(*t.T)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    for s in (1, -1):
        e = q + s * 0.5 * nrm
        ax.plot(*np.r_[e, e[:1]].T, color="#777", lw=0.6)
    ax.scatter(*q.T, c=np.clip(np.abs(k), 0, 1.45), cmap="viridis", s=1.5, vmin=0, vmax=1.45)
    ax.plot(*q[0], "r>", ms=7)
    lim = max(11.5, np.abs(q).max() + 1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)
    f = G.features(c, k, G.f_ds(c))
    return f


def look(name):
    p = os.path.join(LOOPS, f"{name}.style.txt")
    if not os.path.exists(p):
        return "generated_road's original look"
    kv, props = {}, {"tree": 0, "chair": 0, "cone": 0, "object": 0}
    for ln in open(p).read().splitlines():
        if ln.startswith("prop="):
            f = ln.split("=", 1)[1].split(",")[0]
            props["tree" if ("oak" in f or "Broadleaf" in f) else "chair" if "chair" in f else "cone"] += 1
        elif ln.startswith("prim="):
            props["object"] += 1
        elif "=" in ln:
            a, b = ln.split("=", 1)
            kv[a] = b
    desc = LOOK_LOG.get(name)                                             # make_looks' own line: road, centre, ground,
    vis = os.path.join(LOOPS, f"{name}.visibility.json")                 # light (generation 4: real roads)
    vis = json.load(open(vis)) if os.path.exists(vis) else None
    light = f"sun {kv.get('sun_intensity', '1')}, sky {kv.get('sky_exposure', '-')}" + (", fog" if "fog" in kv else "")
    head = desc if desc else f"ground: {os.path.basename(kv.get('ground_texture', '')) or 'tinted sand'}"
    tail = (f"; line visibility: surface x{vis['surface_gain']}, light x{vis['light_boost']}" if vis else "")
    return (f"{head} ({light}){tail}; beside the road: {props['tree']} trees, {props['chair']} chairs, "
            f"{props['cone']} cones, {props['object']} other objects")


def look_log():
    """road -> its description printed by make_looks.py (roads/looks_gen4.log; the latest line of each road)"""
    p = os.path.join(HERE, "roads", "looks_gen4.log")
    out = {}
    if os.path.exists(p):
        for ln in open(p, encoding="utf-8-sig", errors="ignore").read().splitlines():
            if ln.startswith("loop_v6_") and ": " in ln:
                n, d = ln.split(": ", 1)
                out[n] = d.split(", line visibility")[0]
    return out


LOOK_LOG = look_log()
_tr = os.path.join(HERE, "roads", "training_roads.json")
EXCLUDED = json.load(open(_tr))["excluded"] if os.path.exists(_tr) else {}


def main():
    os.makedirs(IMG, exist_ok=True)
    names = roads()
    out = ["# v6 roads", "",
           f"{len(names)} closed roads for v6 training, made by `project/v6/road_gen_gpu.py` (shapes) and "
           "`project/v6/sim_style/make_looks.py` (looks), driven in the patched simulator (`generated_road`). "
           "The 5 original tracks are kept for evaluation only.", "",
           "Every road: closed, clockwise, never crosses itself, two road parts at least 1.3 m apart (centre to "
           "centre), sharpest bend at most 1.45 1/m. Nothing on the road: every object beside it is at least "
           "1.2 m from the road centre (0.7 m beyond the line), without collider.", "",
           "**Looks (generation 4, 2026-11-28: real roads).** Every road surface is asphalt: the simulator's own "
           "(about half) or cracked, darkness varied a little, 1 road in 5 mildly coloured (red, blue, green), with "
           "darker wheel-worn bands; bright white edge lines; a yellow centre line, dashed, solid or (a few) none. "
           "Around it: natural grounds (grass, rocky grass, sand, hay, concrete, cracked), trees along the road, "
           "sometimes a guard rail, buildings / walls / tree lines in the distance; light: day, overcast or golden "
           "hour, never dim; about 1 road in 4 an indoor hall (all chain / tight roads, as roboracingleague_1). "
           "The ground never mirrors the sky (gloss 0). Every road's lines were measured in the simulator and made "
           "visible enough where needed ('line visibility'; research/fix_line_contrast.py). Shapes, widths and "
           "line positions are unchanged, so the experts are unchanged.", "",
           "Each road: its map from above (colour = how sharp, red arrow = start), then the car's own camera at the "
           "start, 1/3 and 2/3 of the lap, and a close view from above at the start line.", ""]
    for name in names:
        tag = name.replace("loop_v6_", "")
        kind = KIND.get(tag, "consecutive sharp turns (roboracingleague_1's kind)" if "chain" in tag else "variety")
        f = map_png(name, os.path.join(IMG, f"{name}_map.png"))
        view = os.path.join(HERE, "roads", f"view_{name}.png")
        if name in EXCLUDED:
            kind += f" — EXCLUDED from training: {EXCLUDED[name]}"
        out += [f"## {tag}: {kind}", "",
                f"{f['length']:.1f} m · sharpest {f['max_k']:.2f} 1/m · mean |curvature| {f['mean_k']:.2f} · "
                f"{f['bends']} bends · {f['hairpins']} hairpins · longest straight {f['straight']:.1f} m · "
                f"closest approach {f['clear']:.2f} m", "",
                f"Look: {look(name)}", "",
                f"![{tag} map](img/roads/{name}_map.png)"]
        if os.path.exists(view):
            shutil.copyfile(view, os.path.join(IMG, f"{name}_view.png"))
            out += ["", f"![{tag} in the simulator](img/roads/{name}_view.png)"]
        else:
            out += ["", "(pictures in the simulator: not taken yet)"]
        eye = os.path.join(HERE, "roads", f"eye_{name}.png")
        style = os.path.join(LOOPS, f"{name}.style.txt")
        if os.path.exists(eye) and os.path.getmtime(eye) >= os.path.getmtime(style):   # only if it shows this look
            shutil.copyfile(eye, os.path.join(IMG, f"{name}_eye.png"))
            out += ["", "Driving towards the sun's direction:", "", f"![{tag} eye](img/roads/{name}_eye.png)"]
        out.append("")
    open(os.path.join(DOC, "v6_roads.md"), "w", encoding="utf-8").write("\n".join(out))
    print(f"{len(names)} roads ->", os.path.join(DOC, "v6_roads.md"))


if __name__ == "__main__":
    main()
