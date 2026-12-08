"""The props extracted from the simulator's other scenes (props/<name>/mesh.obj from UnityPy, sub<i>.png) rewritten for
V6Style.cs: Unity's frame (UnityPy's OBJ export mirrors x: undone, faces re-wound), Y up, base on the ground (min y = 0),
world units (the prefab's scale applied), and mats.txt: one line per submesh "png|-, cutout 0/1, r, g, b".

    py -3.13 project/v6/sim_style/normalize_props.py   -> props/<name>/unity.obj, mats.txt
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROPS = {  # name: (scale, up axis fix, per-submesh (cutout, colour))
    "Broadleaf_Mobile": (1.0, None, [(0, (1, 1, 1)), (1, (1, 1, 1))]),
    "oak-01": (1.0, None, [(1, (0.8, 0.8, 0.8)), (1, (0.8, 0.8, 0.8)), (0, (0.8, 0.8, 0.8))]),
    "chair": (2.0, None, [(0, (0.08, 0.08, 0.08))]),
    "cone": (0.01, "z", [(0, (1, 1, 1))]),
}

for name, (scale, up, mats) in PROPS.items():
    d = os.path.join(HERE, "props", name)
    V, VT, VN, out_f = [], [], [], []
    groups = []
    for line in open(os.path.join(d, "mesh.obj")):
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            V.append([float(x) for x in p[1:4]])
        elif p[0] == "vt":
            VT.append([float(x) for x in p[1:3]])
        elif p[0] == "vn":
            VN.append([float(x) for x in p[1:4]])
        elif p[0] == "g":
            groups.append([])
        elif p[0] == "f":
            if not groups:
                groups.append([])
            groups[-1].append(p[1:][::-1])                              # re-wound (x is mirrored back below)
    V, VN = np.array(V), np.array(VN) if VN else np.zeros((0, 3))
    V[:, 0] *= -1
    if len(VN):
        VN[:, 0] *= -1
    if up == "z":                                                        # z-up mesh -> y-up: (x, y, z) -> (x, z, -y)
        V = np.c_[V[:, 0], V[:, 2], -V[:, 1]]
        if len(VN):
            VN = np.c_[VN[:, 0], VN[:, 2], -VN[:, 1]]
    V *= scale
    V[:, 1] -= V[:, 1].min()
    groups = [g for g in groups if g]
    assert len(groups) == len(mats), (name, len(groups), len(mats))
    with open(os.path.join(d, "unity.obj"), "w", newline="\n") as f:
        for v in V:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for t in VT:
            f.write(f"vt {t[0]:.5f} {t[1]:.5f}\n")
        for n in VN:
            f.write(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}\n")
        for i, g in enumerate(groups):
            f.write(f"g sub{i}\n")
            for face in g:
                f.write("f " + " ".join(face) + "\n")
    with open(os.path.join(d, "mats.txt"), "w", newline="\n") as f:
        for i, (cut, col) in enumerate(mats):
            png = os.path.join(d, f"sub{i}.png")
            f.write(f"{png if os.path.exists(png) else '-'},{cut},{col[0]},{col[1]},{col[2]}\n")
    ext = V.max(0) - V.min(0)
    print(f"{name}: {len(V)} vertices, {len(groups)} submeshes, size {ext.round(2)} world units "
          f"({(ext / 8).round(2)} m)")
