"""the operator's eye model (EyeCataractSim, Final_Seamless_Eye) as two v6 props:
    props/eye      lit (Standard): eyes lying beside the road like trees, looking at it
    props/eye_sky  unlit: the eye that replaces the sun (the sun lights the scene FROM it, so a lit eye would show its
                   dark side to the road); solid-colour textures for the unlit cutout shader
Visible parts only: sclera, iris, pupil, arteries, veins, optic nerve (the cornea is clear: left out).
Normalized: Unity's frame (x mirrored back, faces re-wound), centre of the eyeball at the origin, 1 unit across,
looking along +z.

    py -3.13 project/v6/sim_style/make_eye.py
"""
import os

import numpy as np
from PIL import Image

SRC = r"C:\Users\user\OneDrive\Bureau\EyeCataractSim\raw_assets_3d_model\Final_Seamless_Eye"
HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = [("sclera_full_tri.obj", (0.93, 0.91, 0.88)), ("iris_full_tri.obj", (0.18, 0.42, 0.72)),
         ("Pupil_tri.obj", (0.02, 0.02, 0.02)), ("artery_full_tri.obj", (0.78, 0.08, 0.08)),
         ("vein_full_tri.obj", (0.42, 0.05, 0.14)), ("optic_nerve_full_tri.obj", (0.86, 0.80, 0.70))]


def read(path):
    V, VT, VN, F = [], [], [], []
    for line in open(path):
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            V.append([float(x) for x in p[1:4]])
        elif p[0] == "vt":
            VT.append([float(x) for x in p[1:3]])
        elif p[0] == "vn":
            VN.append([float(x) for x in p[1:4]])
        elif p[0] == "f":
            F.append(p[1:])
    return np.array(V), VT, np.array(VN) if VN else np.zeros((0, 3)), F


def main():
    sclera = read(os.path.join(SRC, PARTS[0][0]))[0]
    centre = (sclera.max(0) + sclera.min(0)) / 2
    size = (sclera.max(0) - sclera.min(0))[:2].max()                     # eyeball diameter (x / y)
    for folder, unlit in (("eye", False), ("eye_sky", True)):
        d = os.path.join(HERE, "props", folder)
        os.makedirs(d, exist_ok=True)
        lines_v, lines_t, lines_n, groups = [], [], [], []
        nv = nt = nn = 0
        for f, col in PARTS:
            V, VT, VN, F = read(os.path.join(SRC, f))
            V = (V - centre) / size
            V[:, 0] *= -1                                                # Unity's frame
            if len(VN):
                VN[:, 0] *= -1
            lines_v += [f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in V]
            lines_t += [f"vt {a:.5f} {b:.5f}" for a, b in VT]
            lines_n += [f"vn {a:.5f} {b:.5f} {c:.5f}" for a, b, c in VN]
            g = []
            for face in F:
                out = []
                for ref in face[::-1]:                                   # re-wound
                    q = ref.split("/")
                    i = int(q[0]) + nv
                    t = str(int(q[1]) + nt) if len(q) > 1 and q[1] else ""
                    n = str(int(q[2]) + nn) if len(q) > 2 and q[2] else ""
                    out.append(f"{i}/{t}/{n}")
                g.append("f " + " ".join(out))
            groups.append(g)
            nv, nt, nn = nv + len(V), nt + len(VT), nn + len(VN)
        with open(os.path.join(d, "unity.obj"), "w", newline="\n") as fo:
            fo.write("\n".join(lines_v + lines_t + lines_n) + "\n")
            for i, g in enumerate(groups):
                fo.write(f"g sub{i}\n" + "\n".join(g) + "\n")
        with open(os.path.join(d, "mats.txt"), "w", newline="\n") as fo:
            for i, (f, col) in enumerate(PARTS):
                if unlit:                                                # unlit cutout: the colour is the texture
                    png = os.path.join(d, f"sub{i}.png")
                    Image.new("RGBA", (4, 4), tuple(int(c * 255) for c in col) + (255,)).save(png)
                    fo.write(f"{png},2,1,1,1\n")
                else:
                    fo.write(f"-,0,{col[0]},{col[1]},{col[2]}\n")
        print(f"{folder}: {nv} vertices, {len(groups)} parts", flush=True)


if __name__ == "__main__":
    main()
