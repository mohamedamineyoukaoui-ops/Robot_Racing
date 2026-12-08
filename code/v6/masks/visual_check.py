"""Visual check of the mixed masks (the operator: "make visual verifications"): per frame, the picture with the line
outlines of the geometry-only mask (red) and the mixed mask (green), whole picture + 3x zoom on the near lines.
    py -3.13 project/v6/masks/visual_check.py [n_frames] [out.png]
"""
import os, sys
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "data_check"), os.path.dirname(HERE)]
import mix as MX, lines_v6 as L, mask_vs_pictures as MV


def outline(img, cls, colour, classes=(2, 3, 4)):
    m = np.isin(cls, classes).astype(np.uint8)
    e = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)).astype(bool)
    img[e] = colour
    return img


def tile(rgb_bgr, geo, mixd, title):
    full = rgb_bgr.copy()
    outline(full, geo, (0, 0, 255)); outline(full, mixd, (0, 255, 0))
    # zoom: the near part where a line is
    ys, xs = np.nonzero(np.isin(mixd[150:], (2, 3, 4)))
    if len(xs):
        cx = int(np.clip(np.median(xs), 64, 384 - 64)); y0 = 150 + int(np.clip(np.median(ys) - 32, 0, 144 - 64))
    else:
        cx, y0 = 192, 200
    crop = rgb_bgr[y0:y0 + 64, cx - 64:cx + 64]
    z = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    gz = cv2.resize(geo[y0:y0 + 64, cx - 64:cx + 64], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    mz = cv2.resize(mixd[y0:y0 + 64, cx - 64:cx + 64], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    outline(z, gz, (0, 0, 255)); outline(z, mz, (0, 255, 0))
    z = cv2.resize(z, (int(384 * 192 / 294 * 1.5), 288))[:, :384] if False else cv2.resize(z, (384, 192))
    full = cv2.resize(full, (384, 294))
    t = np.concatenate([full, np.zeros((192, 384, 3), np.uint8)], 0)
    t[294:294 + 192] = z
    cv2.putText(t, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return t


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(CM, "docs", "v6", "img", "v6_masks_mixed_check.png")
    fr = pd.read_csv(os.path.join(CM, "v6", "data_check", "mask_vs_pictures.csv"))[["road", "session", "frame"]].drop_duplicates()
    if os.environ.get("NOGUARD"):
        MX.MAX_DC = MX.MAX_DW = 1e9
    if os.environ.get("SESS"):                                           # given sessions (comma separated, road/expert/kind)
        want = os.environ["SESS"].split(",")
        fr = fr[fr.session.apply(lambda x: any(x.endswith(w) for w in want))].drop_duplicates("session")
    elif os.environ.get("WORST"):                                          # the frames the held-out test scores worst
        ev = pd.read_csv(os.path.join(HERE, "eval_mix.csv")); ev = ev[ev["mask"] == "mix"]
        ev["abs"] = 0.5 * (ev.err_l.abs() + ev.err_r.abs())
        worst = ev.groupby("session")["abs"].mean().sort_values(ascending=False).index[:n]
        fr = fr[fr.session.isin(worst)].drop_duplicates("session")
    else:
        fr = fr.sample(n, random_state=int(os.environ.get("SEED", 1)))
    tiles = []
    for _, r in fr.iterrows():
        d = pd.read_csv(os.path.join(CM, "recordings_v6", r.session, "frames.csv")); i = int(np.flatnonzero(d.frame == r.frame)[0])
        bgr = cv2.imread(os.path.join(MV.OUT, "pics", r.session, "images", d.image.iloc[i]))[L.CROP:]
        g = L.road(r.road); ps0 = MV.pose_at(d, i, 0.0)
        mixd, info = MX.mixed(bgr[..., ::-1].copy(), g, ps0)
        geo = MX.geo_mask(g, MX.base_pose(ps0))
        app = "".join(f" {c}:{'Y' if v.get('applied') else 'n'}{v['rows']}" for c, v in info.items())
        tiles.append(tile(bgr, geo, mixd, f"{r.road[8:]} {r.session.split('/')[-1]}{app}"))
    rows = [np.concatenate(tiles[k:k + 4], 1) for k in range(0, len(tiles), 4)]
    cv2.imwrite(out, np.concatenate(rows, 0)); print(out)
