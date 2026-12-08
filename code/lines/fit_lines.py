"""Refit each painted line's offset from the track centre (camera.LINES) so the projected lines sit on what the image
detector finds. Only the part 0.6-3 m ahead is used (accurate there; near the car the 150 deg lens magnifies errors).

    py -3.13 lines/fit_lines.py   -> lines/lines.json
"""
import json
import os

import cv2
import numpy as np

import camera as K
import check as Ch
import detect as D


def hit_rate(scene, frames, n, colour):
    tr = K.track(scene)
    p = tr.c + n * tr.nrm
    pl = np.vstack([p, p[:1]])
    seg = np.hypot(*np.diff(pl, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    si = np.arange(0, s[-1], 0.02)
    pts = np.column_stack([np.interp(si, s, pl[:, 0]), np.interp(si, s, pl[:, 1])])
    hit = tot = 0
    for det, ps in frames:
        u, v, z = K.project(pts, ps, max_dist=3.0)
        rng = np.hypot(*(pts - np.array(ps[:2])).T)
        ok = np.isfinite(u) & (rng > 0.6) & (u >= 0) & (u < 384) & (v >= K.CROP + 76) & (v < 384)
        if ok.sum() < 5:
            continue
        hit += det[(v[ok] - K.CROP).astype(int), u[ok].astype(int)].sum()
        tot += ok.sum()
    return hit / max(tot, 1)


if __name__ == "__main__":
    out = {}
    for scene, lines in K.LINES.items():
        fr = Ch.frames(scene, 60, seed=3)
        dets = {"white": [], "yellow": []}
        for _, rgb, ps in fr:
            dets["white"].append((cv2.dilate(D.white(rgb, scene).astype(np.uint8), np.ones((3, 3))), ps))
            dets["yellow"].append((cv2.dilate(D.yellow(rgb, scene).astype(np.uint8), np.ones((3, 3))), ps))
        out[scene] = {}
        for colour, ns in lines.items():
            fitted = []
            for n0 in ns:
                cand = n0 + np.arange(-0.15, 0.151, 0.01)
                rates = [hit_rate(scene, dets[colour], n, colour) for n in cand]
                best = float(cand[int(np.argmax(rates))])
                fitted.append(round(best, 3))
                print(f"{scene:20s} {colour:6s} {n0:+.3f} -> {best:+.3f}  (hit {max(rates):.2f}, was "
                      f"{rates[15]:.2f})", flush=True)
            out[scene][colour] = fitted
    json.dump(out, open(os.path.join(K.HERE, "lines.json"), "w"), indent=1)
