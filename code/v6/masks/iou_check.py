"""Independent accuracy check of the mixed masks (not the edge measure mix.py fits on): in every row, around a white /
yellow line (the union of the geometry and the mixed band, +-PAD px), the paint is the pixels brighter than halfway
between the road (20th percentile) and the paint (90th percentile) of that window, only when the two differ by >= 30
grey levels (a clear line). IoU of each mask's band with that paint, near (rows >= 147) / far.
    py -3.13 project/v6/masks/iou_check.py
"""
import os, sys
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "data_check"), os.path.dirname(HERE)]
import mix as MX, lines_v6 as L, mask_vs_pictures as MV  # noqa
PAD = 12


def main():
    fr = pd.read_csv(os.path.join(CM, "v6", "data_check", "mask_vs_pictures.csv"))[["road", "session", "frame"]].drop_duplicates()
    acc = {}
    for _, r in fr.iterrows():
        d = pd.read_csv(os.path.join(CM, "recordings_v6", r.session, "frames.csv")); i = int(np.flatnonzero(d.frame == r.frame)[0])
        f = os.path.join(MV.OUT, "pics", r.session, "images", d.image.iloc[i])
        if not os.path.exists(f):
            continue
        rgb = cv2.imread(f)[L.CROP:, :, ::-1].copy(); a = rgb.astype(np.float32)
        g = L.road(r.road); ps0 = MV.pose_at(d, i, 0.0)
        ms = {"geo": MX.geo_mask(g, MX.base_pose(ps0)), "mix": MX.mixed(rgb, g, ps0)[0]}
        for c in (2, 3, 4):
            ch = np.clip(np.minimum(a[..., 0], a[..., 1]) - a[..., 2], 0, 255) if c == 4 else a.min(2)
            for y in range(rgb.shape[0]):
                u = (ms["geo"][y] == c) | (ms["mix"][y] == c)
                bs = MX._bands(u)
                if len(bs) != 1:
                    continue
                lo, hi = max(bs[0][0] - PAD, 0), min(bs[0][1] + PAD, rgb.shape[1] - 1)
                w = ch[y, lo:hi + 1]
                p20, p90 = np.percentile(w, 20), np.percentile(w, 90)
                if p90 - p20 < 30:
                    continue
                paint = w > 0.5 * (p20 + p90)
                part = "near" if y >= 147 else "far"
                for k, m in ms.items():
                    band = m[y, lo:hi + 1] == c
                    acc.setdefault((k, part, c), np.zeros(2))
                    acc[(k, part, c)] += [(band & paint).sum(), (band | paint).sum()]
    df = pd.DataFrame([dict(mask=k, part=p, line=c, iou=v[0] / v[1]) for (k, p, c), v in acc.items()])
    print(df.pivot_table(index=["part", "line"], columns="mask", values="iou").round(3).to_string())
    tot = {}
    for (k, p, c), v in acc.items():
        tot.setdefault((k, p), np.zeros(2)); tot[(k, p)] += v
    for (k, p), v in sorted(tot.items()):
        print(k, p, round(v[0] / v[1], 3))


if __name__ == "__main__":
    main()
