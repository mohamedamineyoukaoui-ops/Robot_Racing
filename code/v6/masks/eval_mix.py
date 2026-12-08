"""Held-out accuracy of the mixed masks (mix.py) on the 126 downloaded recorded pictures: the correction is fitted on
the even rows only; on the odd rows the paint's own left / right edges (mix._edges) are compared with the band edges
of (a) the geometry-only mask, (b) the mixed mask. Per line class, near (rows >= 147) / far.
    py -3.13 project/v6/masks/eval_mix.py      -> eval_mix.csv
"""
import os, sys
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "data_check"), os.path.dirname(HERE)]
import mix as MX, lines_v6 as L, mask_vs_pictures as MV  # noqa


def edge_err(gx, cls, c, rows_ok):
    e = MX._edges(gx, cls, c)
    if not len(e):
        return np.zeros((0, 3))
    e = e[rows_ok[e[:, 0].astype(int)]]
    return np.c_[e[:, 0], e[:, 1] - 0.5 * e[:, 2], e[:, 1] + 0.5 * e[:, 2]]   # row, left-edge err, right-edge err


def main():
    fr = pd.read_csv(os.path.join(CM, "v6", "data_check", "mask_vs_pictures.csv"))[["road", "session", "frame"]].drop_duplicates()
    rows = []
    odd = (np.arange(294) // 20) % 2 == 1 if os.environ.get("HOLD") == "block" else np.arange(294) % 2 == 1
    for _, r in fr.iterrows():
        d = pd.read_csv(os.path.join(CM, "recordings_v6", r.session, "frames.csv")); i = int(np.flatnonzero(d.frame == r.frame)[0])
        f = os.path.join(MV.OUT, "pics", r.session, "images", d.image.iloc[i])
        if not os.path.exists(f):
            continue
        rgb = cv2.imread(f)[L.CROP:, :, ::-1].copy()
        g = L.road(r.road); ps0 = MV.pose_at(d, i, 0.0)
        geo = MX.geo_mask(g, MX.base_pose(ps0))
        mixd, info = MX.mixed(rgb, g, ps0, fit_rows=~odd)
        a = rgb.astype(np.float32)
        gxs = {2: MX._grad(a.min(2)), 4: MX._grad(np.clip(np.minimum(a[..., 0], a[..., 1]) - a[..., 2], 0, 255))}
        for c in (2, 3, 4):
            gx = gxs[4 if c == 4 else 2]
            for name, m in (("geo", geo), ("mix", mixd)):
                for row, el, er in edge_err(gx, m, c, odd):
                    rows.append(dict(road=r.road, session=r.session, line=c, mask=name, part="near" if row >= 147 else "far",
                                     row=int(row), err_l=el, err_r=er, applied=bool(info.get(c, {}).get("applied"))))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(HERE, "eval_mix.csv"), index=False)
    df["abs"] = 0.5 * (df.err_l.abs() + df.err_r.abs())
    df["w1"] = (df.err_l.abs() <= 1) & (df.err_r.abs() <= 1)
    print(df.groupby(["mask", "part"]).agg(mean=("abs", "mean"), median=("abs", "median"), within1=("w1", "mean"), n=("abs", "size")).round(3))
    print(df.groupby(["mask", "line"]).agg(mean=("abs", "mean"), within1=("w1", "mean"), mean_l=("err_l", "mean"), mean_r=("err_r", "mean")).round(3))
    print(df[df["mask"] == "mix"].groupby("road")["abs"].mean().round(2).to_string())


if __name__ == "__main__":
    main()
