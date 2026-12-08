"""Where are the yellow dashes really? (2026-12-04: the gtrack3 visual check showed a painted yellow dash where the mask
had none.) lines_v6 assumes the texture repeats every 5 path points (u = 0.2 x point index) and the dash is painted
for u's fraction in lines.json's dash (e.g. 0.28-0.72).

For many recorded frames of a road (pictures from a downloaded dataset zip), the yellow line's centre is sampled at
fine path index i (0.02 points), 0.6-4 m ahead of the car, projected into the picture, and its yellowness
(min(R, G) - B, 3x3 mean) read. Output: per road, the yellowness against the assumed u fraction, and the best period /
phase found by search (in path points), with the share of the paint explained.
    py -3.13 project/v6/masks/dash_study.py <zip> <road> [frames]
"""
import os, sys, zipfile
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import lines_v6 as L, mix as MX  # noqa


def samples(zpath, road, n_frames=150, seed=0):
    g = L.road(road)
    yl = [l for l in g["lines"] if l["kind"] == "yellow"][0]
    n = g["n"]
    ii = np.arange(0, n, 0.02)
    i0 = np.floor(ii).astype(int) % n; t = (ii - np.floor(ii))[:, None]; i1 = (i0 + 1) % n
    pts = (g["centre"][i0] * (1 - t) + g["centre"][i1] * t) + yl["lat"] * (g["left"][i0] * (1 - t) + g["left"][i1] * t)
    rng = np.random.default_rng(seed)
    out = []
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        rels = sorted({m.rsplit("/", 1)[0] for m in names if m.endswith("/frames.csv")})
        for rel in rng.choice(rels, min(len(rels), n_frames), replace=True):
            d = pd.read_csv(os.path.join(CM, "recordings_v6", *rel.split("/"), "frames.csv"))
            if not len(d):
                continue
            r = d.iloc[int(rng.integers(len(d)))]
            m = f"{rel}/images/{r.image}"
            if m not in names:
                continue
            bgr = cv2.imdecode(np.frombuffer(z.read(m), np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
            yel = cv2.blur(np.clip(np.minimum(bgr[..., 2], bgr[..., 1]) - bgr[..., 0], 0, 255), (3, 3))
            ps = MX.base_pose(L.pose_from_tel(dict(pos_x=r.tel_pos_x, pos_z=r.tel_pos_z, yaw=r.tel_yaw,
                                                   pitch=r.tel_pitch, roll=r.tel_roll)))
            dist = np.hypot(pts[:, 0] - ps[0], pts[:, 1] - ps[1])
            near = (dist > 0.6) & (dist < 4.0)
            u, v = L.project(pts[near], ps)
            ok = np.isfinite(u) & (u >= 1) & (u < 383) & (v >= L.CROP + 1) & (v < 383)
            vals = yel[np.round(v[ok]).astype(int), np.round(u[ok]).astype(int)]
            for a, b in zip(ii[near][ok], vals):
                out.append((rel, int(r.frame), a, b))
    return pd.DataFrame(out, columns=["session", "frame", "i", "yel"])


def main():
    zpath, road = sys.argv[1], sys.argv[2]
    nf = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    df = samples(zpath, road, nf)
    df.to_csv(os.path.join(HERE, f"dash_{road}.csv"), index=False)
    g = L.road(road); yl = [l for l in g["lines"] if l["kind"] == "yellow"][0]
    paint = df.yel > float(os.environ.get("YEL_T", 25))
    print(road, "samples", len(df), "paint share", round(paint.mean(), 3), "dash", yl["dash"], "points", g["n"])
    u = (0.2 * df.i) % 1
    on = (u >= yl["dash"][0]) & (u <= yl["dash"][1])
    print(f"assumed pattern: paint where on {paint[on].mean():.3f}, paint where off {paint[~on].mean():.3f}")
    # paint share along the loop, in 40 parts: does the pattern drift?
    part = (df.i / g["n"] * 20).astype(int)
    print("per part of the loop: paint on / off  ", " ".join(f"{paint[on & (part == k)].mean():.2f}/{paint[~on & (part == k)].mean():.2f}" for k in range(20)))
    best = None
    for P in np.arange(4.0, 6.01, 0.005):
        for ph in np.arange(0, 1, 0.02):
            uu = (df.i / P + ph) % 1
            o = (uu >= yl["dash"][0]) & (uu <= yl["dash"][1])
            sc = paint[o].mean() - paint[~o].mean()
            if best is None or sc > best[0]:
                best = (sc, P, ph)
    print("best period %.3f points, phase %.2f: contrast %.3f" % (best[1], best[2], best[0]))


if __name__ == "__main__":
    main()
