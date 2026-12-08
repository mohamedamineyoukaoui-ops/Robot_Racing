"""Study 4: what does each of v5.1's outputs DEPEND on? Parts of the picture are hidden (in all 8 input pictures) and
the change of every output is measured.
Hidden parts:
    bands        top (rows 0-60), horizon (60-120), mid road (120-200), near road (200-294): filled with the picture's
                 mean colour
    surfaces     road surface between the lines / everything outside the road: filled with that part's own mean colour
                 (the texture goes, the outline stays)
    lines        left white / right white / yellow / all lines: painted over from their surroundings (inpainting)
    controls     "<line> control": the same shape moved 45 px sideways, painted over the same way. A line matters only
                 as far as hiding it changes more than its control.
Frames: the trained tracks (recordings_v5 DAgger sessions, masks5.npz) and v6 drives with the pose saved (studies 1 and
3: masks from lines_v6's geometry). Drives older than 2026-11-29 have no pose: bands only.
Limit: a grey band is a picture the network never saw; compare parts with each other, not with zero.
    py -3.13 v5/explain_occlude.py [--per-source 400]          (GPU, no simulator)
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

import explain_common as E
import lines_v6 as L

BANDS = {"top": (0, 60), "horizon": (60, 120), "mid road": (120, 200), "near road": (200, 294)}
LINES = {"left line": (2,), "right line": (3,), "yellow line": (4,), "all lines": (2, 3, 4)}
SURFACES = {"road surface": 1, "outside": 0}
VARIANTS = list(BANDS) + list(SURFACES) + [v for k in LINES for v in (k, k + " control")]
KEYS = ["steer", "pedal", "plan_speed", "speed", "position", "xi"]
SHIFT = 45


def hide(img, cls, what):
    """-> (picture with `what` hidden, share of pixels changed) or (None, 0) if there is nothing to hide"""
    if what in BANDS:
        a, b = BANDS[what]
        out = img.copy()
        out[a:b] = img.reshape(-1, 3).mean(0).astype(np.uint8)
        return out, (b - a) / img.shape[0]
    if cls is None:
        return None, 0.0
    if what in SURFACES:
        m = cls == SURFACES[what]
        if not m.any():
            return None, 0.0
        out = img.copy()
        out[m] = img[m].mean(0).astype(np.uint8)
        return out, float(m.mean())
    base = what.replace(" control", "")
    k = np.ones((5, 5), np.uint8)
    m = cv2.dilate(np.isin(cls, LINES[base]).astype(np.uint8), k)
    if what.endswith("control"):
        lines = cv2.dilate(np.isin(cls, (2, 3, 4)).astype(np.uint8), k)
        m = np.roll(m, SHIFT, axis=1) & (1 - lines)                       # same shape beside it, on no line
    if m.sum() < 20:
        return None, 0.0
    return cv2.inpaint(np.ascontiguousarray(img), m * 255, 3, cv2.INPAINT_TELEA), float(m.mean())


def track_samples(per_source):
    """(source, [8 pictures], [8 masks], truth) from the trained tracks' DAgger sessions"""
    out = []
    per_session = max(1, per_source // (len(E.TRACKS) * 3))
    for t in E.TRACKS:
        for s in E.track_sessions(t, "dagger")[:3]:
            mp = os.path.join(s, "masks5.npz")
            if not os.path.exists(mp):
                continue
            fr = pd.read_csv(os.path.join(s, "frames.csv"), usecols=["image", "t", "speed", "n", "xi", "wheels_out"])
            z = np.load(mp)
            cls = z["cls"]
            assert len(cls) == len(fr), s
            ts = fr.t.to_numpy()
            ok = np.flatnonzero((fr.speed > 1.0) & (fr.wheels_out < 3) & (np.arange(len(fr)) >= 15))
            for i in ok[np.linspace(0, len(ok) - 1, min(per_session, len(ok))).astype(int)]:
                h = E.history(ts, i)
                if ts[i] - ts[h[-1]] > 0.6:                               # a gap in the recording
                    continue
                out.append(("tracks", [E.read_picture(s, fr.image[k]) for k in h], [cls[k] for k in h],
                            dict(speed=fr.speed[i], position=100 * fr.n[i] / E.paint(t), xi=fr.xi[i])))
            del cls
    return out


def v6_samples(per_source):
    runs = [p for p in E.run_paths() if os.path.basename(os.path.dirname(p)) != "scene"
            or p.endswith(("__base.npz", "__repeat.npz"))]                # only unchanged looks
    if not runs:
        return []
    per_run = max(1, per_source // len(runs))
    out = []
    for p in runs:
        r = E.load_run(p)
        d = r["d"]
        ok = np.flatnonzero(E.on_road(r) & (np.arange(len(r["t"])) >= 15))
        if not len(ok):
            continue
        g = L.road(f"loop_v6_{r['road']}") if "x" in d else None
        for i in ok[np.linspace(0, len(ok) - 1, min(per_run, len(ok))).astype(int)]:
            h = E.history(r["t"], i)
            masks = [None] * 8 if g is None else [L.mask(g, L.pose_from_tel(E.tel_pose(r, k))) for k in h]
            out.append(("v6 roads", [r["frames"][k].copy() for k in h], masks,
                        dict(speed=d["speed"][i], position=100 * d["n"][i] / r["hw"], xi=d["xi"][i])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=400)
    args = ap.parse_args()
    m = E.Model()
    samples = track_samples(args.per_source) + v6_samples(args.per_source)
    src = np.array([s[0] for s in samples])
    print({k: int((src == k).sum()) for k in np.unique(src)}, flush=True)
    base = m.outputs(np.stack([E.stack(s[1]) for s in samples]))
    truth = {k: np.array([s[3][k] for s in samples]) for k in ("speed", "position", "xi")}
    rows = []
    for v in VARIANTS:
        X, idx, share = [], [], []
        for j, (_, pics, masks, _t) in enumerate(samples):
            done = [hide(p, c, v) for p, c in zip(pics, masks)]
            if done[0][0] is None:                                        # nothing to hide in the current picture
                continue
            X.append(E.stack([o if o is not None else p for (o, _), p in zip(done, pics)]))
            idx.append(j)
            share.append(done[0][1])
        if not X:
            continue
        o = m.outputs(np.stack(X))
        idx, share = np.array(idx), np.array(share)
        for s in np.unique(src[idx]):
            k = src[idx] == s
            row = dict(source=s, hidden=v, frames=int(k.sum()), pixels_pct=100 * float(share[k].mean()))
            for key in KEYS:
                delta = o[key][k] - base[key][idx[k]]
                if key == "xi":
                    delta = np.degrees(delta)
                row[f"{key}_change"] = float(np.mean(np.abs(delta)))
            row["speed_shift"] = float(np.mean(o["speed"][k] - base["speed"][idx[k]]))
            for key in ("speed", "position", "xi"):
                e1 = np.abs(o[key][k] - truth[key][idx[k]])
                e0 = np.abs(base[key][idx[k]] - truth[key][idx[k]])
                row[f"{key}_error_change"] = float(np.median(e1) - np.median(e0)) * (57.2958 if key == "xi" else 1.0)
            rows.append(row)
        print("done:", v, flush=True)
    df = pd.DataFrame(rows)
    E.save_table(df, "occlusion.csv")
    cols = [f"{k}_change" for k in KEYS]
    for s, g in df.groupby("source"):
        print(f"\n{s}: mean |change| when hidden\n",
              g.set_index("hidden")[["frames", "pixels_pct"] + cols].round(3).to_string())

    import matplotlib.pyplot as plt
    sources = list(df.source.unique())
    top = df[cols].max()                                                   # one colour scale per output
    fig, ax = plt.subplots(1, len(sources), figsize=(6.5 * len(sources), 5.5), dpi=130, squeeze=False)
    names = ["steer", "pedal", "plan speed", "speed (m/s)", "position (%)", "heading (deg)"]
    for a, s in zip(ax[0], sources):
        g = df[df.source == s].set_index("hidden").reindex([v for v in VARIANTS if v in set(df.hidden)])
        a.imshow((g[cols] / top).to_numpy(float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(len(g)):
            for j, c in enumerate(cols):
                x = g[c].iloc[i]
                if np.isfinite(x):
                    a.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=7,
                           color="white" if x / top[c] > 0.6 else "black")
        a.set_xticks(range(len(cols)), names, rotation=30, ha="right", fontsize=8)
        a.set_yticks(range(len(g)), g.index, fontsize=8)
        a.set_title(f"{s}: how much each output changes when a part is hidden", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(E.IMG, "v51_occlusion.png"))
    # one example of every variant (a v6 frame if there is one)
    j = int(np.flatnonzero(src == src[-1])[0])
    _, pics, masks, _t = samples[j]
    tiles = []
    for v in ["as it is"] + VARIANTS:
        o = pics[0] if v == "as it is" else hide(pics[0], masks[0], v)[0]
        if o is None:
            continue
        o = np.ascontiguousarray(cv2.resize(o, (256, 196)))
        cv2.putText(o, v, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        tiles.append(o)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
    cv2.imwrite(os.path.join(E.IMG, "v51_occlusion_examples.png"),
                np.concatenate([np.concatenate(tiles[i:i + 5], 1) for i in range(0, len(tiles), 5)], 0)[..., ::-1])
    print("figures in", E.IMG)


if __name__ == "__main__":
    main()
