"""Feasibility test (2026-12-04, builder option 'masks on the fly'): the v6 roads are flat (height constant to 0.04 mm,
pitch / roll 0), so every picture pixel looks at a FIXED ground point in the car's frame. A mask is then: those fixed
points moved by the car's pose -> each one's lateral offset from the road's centre path -> its class. No pictures,
no drawing; the same few array operations for every frame (GPU-friendly). Compared here with lines_v6.mask (the
polygon drawing, checked against real pictures: docs/v6/img/lines_v6_check.png) on recorded frames.
    py -3.13 project/v6/data_check/mask_fast_test.py
"""
import glob, os, sys, time
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lines_v6 as L

C = L.CAM
F = (L.SIZE / 2) / np.tan(np.radians(C["fov"] / 2))
vv, uu = np.mgrid[L.CROP:L.SIZE, 0:L.SIZE] + 0.5 - 0.5                  # pixel centres (cv2 fill convention)
TH = np.radians(C["tilt"])
k = (C["cy"] - vv) / F
den = np.sin(TH) - k * np.cos(TH)
SKY = den <= 1e-6
A = np.where(SKY, np.nan, C["h"] * (np.cos(TH) + k * np.sin(TH)) / np.where(SKY, 1, den))   # m ahead (camera axis)
Z = A * np.cos(TH) + C["h"] * np.sin(TH)
B = (C["cx"] - uu) / F * Z                                              # m to the left


def prep(g, sub=8):
    c, lf, n = g["centre"], g["left"], g["n"]
    i = np.arange(n * sub) / sub
    i0 = np.floor(i).astype(int) % n; t = (i - np.floor(i))[:, None]; i1 = (i0 + 1) % n
    cc = c[i0] * (1 - t) + c[i1] * t
    ll = lf[i0] * (1 - t) + lf[i1] * t
    return dict(cc=cc, ll=ll, idx=i, tree=cKDTree(cc))


def fast_mask(g, P, ps):
    x, y, hd, _, _ = ps
    hd = hd + np.radians(C.get("yaw", 0.0))
    fwd = np.array([np.cos(hd), np.sin(hd)]); left = np.array([-fwd[1], fwd[0]])
    cam = np.array([x, y]) + C["fwd"] * fwd + C.get("lat", 0.0) * left
    ok = ~SKY & (np.hypot(A, B) <= 25.0)
    pts = cam + A[ok][:, None] * fwd + B[ok][:, None] * left
    _, j = P["tree"].query(pts)
    lat = np.einsum("ij,ij->i", pts - P["cc"][j], P["ll"][j])
    u = (0.2 * P["idx"][j]) % 1.0
    whites = [l for l in g["lines"] if l["kind"] in ("left", "right")]
    lo, hi = min(l["lat"] for l in whites), max(l["lat"] for l in whites)
    cls = np.where((lat >= lo) & (lat <= hi), 1, 0).astype(np.uint8)
    for l in sorted(g["lines"], key=lambda l: l["kind"] != "yellow"):
        inn = np.abs(lat - l["lat"]) <= l["w"] / 2
        if l["dash"] is not None:
            inn &= (u >= l["dash"][0]) & (u <= l["dash"][1])
        cls[inn] = {"left": 2, "right": 3, "yellow": 4}[l["kind"]]
    out = np.zeros(A.shape, np.uint8); out[ok] = cls
    return out


def main():
    rng = np.random.default_rng(0)
    files = sorted(glob.glob(os.path.join(HERE, "..", "..", "recordings_v6", "loop_v6_*", "*", "*", "frames.csv")))
    roads = sorted({f.replace("\\", "/").split("/")[-4] for f in files})
    rows = []
    for r in rng.choice(roads, 12, replace=False):
        g = L.road(r); P = prep(g)
        fs = [f for f in files if f.replace("\\", "/").split("/")[-4] == r]
        d = pd.read_csv(rng.choice(fs))
        for i in rng.choice(len(d), min(5, len(d)), replace=False):
            tel = {c[4:]: d[c].iloc[i] for c in d.columns if c.startswith("tel_")}
            ps = L.pose_from_tel(tel)
            t0 = time.time(); ref = L.mask(g, ps); t1 = time.time(); new = fast_mask(g, P, ps); t2 = time.time()
            agree = (ref == new).mean()
            lines_ref = ref >= 2
            line_agree = ((ref == new) & lines_ref).sum() / max(lines_ref.sum(), 1)
            rows.append(dict(road=r, agree=agree, line_pixels=int(lines_ref.sum()), line_agree=line_agree,
                             ms_ref=1000 * (t1 - t0), ms_new=1000 * (t2 - t1)))
    df = pd.DataFrame(rows)
    print(df.groupby("road")[["agree", "line_agree", "ms_ref", "ms_new"]].mean().round(4).to_string())
    print("\nALL: pixels agree %.4f (worst frame %.4f) | line pixels agree %.4f (worst %.4f) | ms per frame: drawing %.0f, new (CPU, numpy) %.0f"
          % (df.agree.mean(), df.agree.min(), df.line_agree.mean(), df.line_agree.min(), df.ms_ref.mean(), df.ms_new.mean()))
    df.to_csv(os.path.join(HERE, "mask_fast_test.csv"), index=False)


if __name__ == "__main__":
    main()
