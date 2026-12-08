"""Investigation 1c: why are some v6 roads' lines faint in the camera? Per road, compared with its camera contrast
(line_contrast.csv): the contrast already in its road TEXTURE (white-line rows vs the road rows beside them), its light
(sun intensity, ambient, sky exposure from <road>.style.txt), its line width (cm) and road width.
    py -3.13 project/v6/research/line_contrast_cause.py
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LOOPS = os.path.join(DRIVER, "simdata", "loops")


def style(name):
    out = {}
    for ln in open(os.path.join(LOOPS, f"{name}.style.txt")).read().splitlines():
        k, _, v = ln.partition("=")
        if k in ("road_texture", "sun_intensity", "ambient", "sky_exposure", "road_width", "fog_density"):
            out[k] = v
    return out


def main():
    cam = pd.read_csv(os.path.join(HERE, "line_contrast.csv"))
    cam = cam[cam.group == "v6 roads"].groupby("where").contrast.median()
    rows = []
    for name, c in cam.items():
        st = style(name)
        spec = json.load(open(os.path.join(LOOPS, f"{name}.lines.json")))
        tex = np.asarray(Image.open(st["road_texture"]).convert("L")).astype(float)       # rows = across the road
        prof = tex.mean(1)
        half = float(spec["road_width"]) / 8
        ppm = tex.shape[0] / (2 * half)
        tc, wcm = [], []
        for L in spec["lines"]:
            if L["kind"] not in ("left", "right"):
                continue
            r, w = L["row"], L["width_px"]
            line = prof[int(r - w / 4):int(r + w / 4) + 1].mean()
            inner = r + (1.5 * w if L["kind"] == "left" else -1.5 * w)                  # the road side of the line
            side = prof[int(min(inner, r)) - int(w) if L["kind"] == "right" else int(r + w): int(r + 2 * w)] \
                if L["kind"] == "left" else prof[int(r - 2 * w):int(r - w)]
            tc.append(line - np.median(side))
            wcm.append(100 * w / ppm)
        amb = np.mean([float(x) for x in st.get("ambient", "1,1,1").split(",")])
        rows.append(dict(road=name, camera=c, texture=np.mean(tc), line_cm=np.mean(wcm),
                         road_w=spec.get("road_w", 1.0), sun=float(st.get("sun_intensity", 1)), ambient=amb,
                         sky=float(st.get("sky_exposure", 1)), fog="fog_density" in st))
    df = pd.DataFrame(rows)
    df["light"] = df.sun + df.ambient
    df.to_csv(os.path.join(HERE, "line_contrast_cause.csv"), index=False)
    print("correlation with the camera contrast:")
    print(df[["texture", "line_cm", "road_w", "sun", "ambient", "light", "sky"]].corrwith(df.camera).round(2).to_string())
    print("\ncamera contrast, median by group:")
    print(" texture contrast < 100:", df[df.texture < 100].camera.median(), "n", (df.texture < 100).sum(),
          "| >= 100:", df[df.texture >= 100].camera.median(), "n", (df.texture >= 100).sum())
    q = df.light.quantile([1 / 3, 2 / 3]).to_numpy()
    for lab, m in (("dim", df.light < q[0]), ("mid", (df.light >= q[0]) & (df.light < q[1])), ("bright", df.light >= q[1])):
        print(f" light {lab}: camera {df[m].camera.median():.0f} (n {m.sum()})")
    print(" fog:", df[df.fog].camera.median(), "n", int(df.fog.sum()), "| no fog:", df[~df.fog].camera.median())
    print("\nfaintest 10:\n", df.sort_values("camera").head(10).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
