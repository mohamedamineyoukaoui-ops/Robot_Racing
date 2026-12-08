"""A training road copied under a new name, to be recorded with another LOOK (the operator 2026-12-06: "use old random
roads and just change the appearances, that lets you with already existing experts"). The expert, its safety work
and every check depend only on the road's SHAPE (the line cache key has no name in it: sim_drive.load_line), so the
copy carries them all unchanged:
    simdata/loops/<src>.txt / .lines.json / .road.json   (shape, painted line positions, width)
    simdata/nodes_<src>.npz, line_<src>_<hash>.npz, family_<src>.json + family_<src>_*.npz   (the experts)
    simdata/geometry.json entry (offset, half width, per-road grip)
    v6/roads/recovery_limits/<src>.npz, recovery_limits_v2/<src>.npz   (the recorder's safe setup sizes)
    v6/roads/unsafe_experts.json entry   (experts the recorder must never drive)
NOT copied: the look (.style.txt, .light.json, .ground.json, textures): the new look is made by track_looks.py.
The recorder re-checks every expert live on the copy (clean_000), as on any road.
    py -3.13 project/v6/research/clone_road.py loop_v6_mix16 loop_v6_lk_mm1 [...pairs]
"""
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
DRIVER = os.path.dirname(os.path.dirname(V6))
DATA = os.path.join(DRIVER, "simdata")
LOOPS = os.path.join(DATA, "loops")
ROADS = os.path.join(V6, "roads")


def copy(src_path, src, new):
    dst = os.path.join(os.path.dirname(src_path), os.path.basename(src_path).replace(src, new, 1))
    shutil.copyfile(src_path, dst)
    return os.path.basename(dst)


def clone(src, new):
    done = []
    for ext in (".txt", ".lines.json", ".road.json"):
        p = os.path.join(LOOPS, src + ext)
        if os.path.exists(p):
            done.append(copy(p, src, new))
    for pat in (f"nodes_{src}.npz", f"line_{src}_*.npz", f"family_{src}.json", f"family_{src}_*.npz"):
        for p in glob.glob(os.path.join(DATA, pat)):
            done.append(copy(p, src, new))
    fam = os.path.join(DATA, f"family_{new}.json")
    j = json.load(open(fam))
    j["track"] = new
    j["cloned_from"] = src
    json.dump(j, open(fam, "w"), indent=1)
    for d in ("recovery_limits", "recovery_limits_v2"):
        p = os.path.join(ROADS, d, f"{src}.npz")
        if not os.path.exists(p):
            if d == "recovery_limits":
                raise SystemExit(f"{src}: no {d} (never record without limits)")
            continue                                                     # v2 = tight-bend tables, only some roads
            #                                                              (missing = no push, as on the source road)
        done.append(copy(p, src, new))
    g = json.load(open(os.path.join(DATA, "geometry.json")))
    g[new] = dict(g[src], note=f"copy of {src} (shape, experts, limits) with another look: research/clone_road.py")
    json.dump(g, open(os.path.join(DATA, "geometry.json"), "w"), indent=1)
    up = os.path.join(ROADS, "unsafe_experts.json")
    u = json.load(open(up))
    u["roads"][new] = u["roads"].get(src, {})
    json.dump(u, open(up, "w"), indent=1)
    print(f"{src} -> {new}: {len(done)} files, geometry + unsafe entries", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    for src, new in zip(a[::2], a[1::2]):
        clone(src, new)
