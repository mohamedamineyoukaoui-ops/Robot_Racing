"""PREVIEW of a "real road" look (2026-11-28: make some roads more like real-world roads). Nothing of the
road's own files is changed: the look goes only to the file the simulator reads (loops.load_road style_lines), its
textures to sim/v6_textures/<road>_real_*.png.
Real road: asphalt (the simulator's own, or cracked) at normal darkness with darker wheel-worn bands, solid white
edge lines (bright), a yellow centre line (dashed 60 %, solid 40 %), grass or dirt verges, trees along the road, a
guard rail along part of it, buildings / walls / tree lines in the distance, plain daylight, matte ground.
    py -3.13 project/v6/research/real_road_preview.py loop_v6_mix13 loop_v6_gtrack ...
        -> docs/img/v6_real_road_preview.png (per road: its current look | the real-road look, 2 places)
"""
import os
import sys
import zlib

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
CM = os.path.dirname(V6)
DRIVER = os.path.dirname(CM)
sys.path.insert(0, os.path.join(DRIVER, "expert"))
sys.path.insert(0, os.path.join(V6, "sim_style"))
sys.path.insert(0, V6)
sys.path.insert(0, HERE)
import make_looks as ML  # noqa: E402
import fix_line_contrast as F  # noqa: E402

MS = ML.MS


def wear(a, lay, road_w, rng):
    """darker bands where wheels run: in each half of the road, a band 0.15 m wide around a quarter of the width"""
    rows = np.arange(a.shape[0])[:, None]
    f = np.ones((a.shape[0], 1))
    for lat in (-road_w / 4, road_w / 4):
        r, w = lay["row"](lat), 0.15 * lay["ppm"] / 2
        f -= rng.uniform(0.06, 0.12) * np.exp(-0.5 * ((rows - r) / w) ** 2)
    return a * f[..., None]


def real_style(name):
    rng = np.random.default_rng(zlib.crc32(("real1:" + name).encode()))
    road_w, sh = ML.road_spec(name)
    lay = ML.layout(road_w, sh)
    MS.MIN_FROM_CENTRE = max(1.2, road_w / 2 + 0.7)
    if rng.random() < 0.6:                                               # the simulator's own clean asphalt
        base = MS.clean_asphalt(np.asarray(Image.open(MS.BASE).convert("RGB")).astype(float))
        core = base[122:902] * rng.uniform(0.7, 1.0)
        a = ML.bands(core, base, lay, road_w)
    else:                                                                # real cracked asphalt
        a = ML.tile_crop(Image.open(ML.P("AsphaltCracked.png")), 2.0, 1.25, 2 * lay["half"], rng) * rng.uniform(0.6, 0.85)
    a = wear(np.clip(a, 0, 255), lay, road_w, rng)
    centre = "dashed" if rng.random() < 0.6 else "solid"
    img, lines = ML.paint_lines(a, rng, lay, road_w, centre, white_rgb=(245, 245, 240))
    road = os.path.join(ML.TEX, f"{name}_real_road.png")
    Image.fromarray(img).save(road)
    gkind = "grass" if rng.random() < 0.7 else "sand"
    f, (lo, hi) = ML.GROUND_IMG[{"grass": "grass", "sand": "sand"}[gkind]]
    gim = Image.open(ML.P(f)).convert("RGB")
    gim.thumbnail((1024, 1024))
    gp = os.path.join(ML.TEX, f"{name}_real_ground.png")
    gim.save(gp)
    out = [f"road_texture={road}", f"road_width={lay['half'] * 8:.4f}", f"ground_texture={gp}",
           f"ground_tiling={ML.GROUND_M / rng.uniform(lo, hi):.1f}",
           "ground_tint=" + ",".join(f"{v:.3f}" for v in rng.uniform(0.8, 0.95, 3)), "ground_gloss=0",
           f"sun_intensity={rng.uniform(0.9, 1.2):.2f}", f"sun_rotation={rng.uniform(35, 70):.0f},{rng.uniform(0, 360):.0f}",
           f"shadow_strength={rng.uniform(0.6, 0.9):.2f}", f"sky_exposure={rng.uniform(1.0, 1.3):.2f}",
           "sun_color=1,0.97,0.92"]
    out += MS.scatter(name, rng, kinds=("tree",))                        # trees along the road
    c = MS.centre_line(name)                                             # a guard rail along part of the road
    i0 = int(rng.integers(len(c)))
    for k in range(i0, i0 + min(len(c) // 4, 40), 4):
        p, q = c[k % len(c)], c[(k + 4) % len(c)]
        d = q - p
        left = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-6)
        m = (p + q) / 2 + left * (road_w / 2 + 0.9)
        yaw = float(np.degrees(np.arctan2(d[0], d[1]))) - 90.0
        out.append(ML.prim("quad", m[0], 0.12, m[1], (0, yaw, 0), (np.hypot(*d), 0.25, 1), (1, 1, 1),
                           ML.P("railing.png")))
    out += ML.far_scenery(name, rng)
    return out


def main():
    import loops
    from simlink import SimLink
    names = sys.argv[1:]
    link = SimLink("127.0.0.1", int(os.environ.get("SIM_PORT", "9091")), keep_images=True)
    rows = []
    try:
        for name in names:
            g = F.L.road(name)
            nodes = np.load(os.path.join(F.L.DATA, f"nodes_{name}.npz"))["nodes"]
            pics = []
            for label, style in (("now", None), ("real road", real_style(name))):
                loops.load_road(link, name, style_lines=style)
                for _ in range(15):
                    if link.wait_tel(2.0) is not None:
                        break
                link.send(F.CAM); time.sleep(0.5)
                for frac in (0.0, 0.5):
                    i = int(frac * len(nodes))
                    d = nodes[(i + 2) % len(nodes)] - nodes[i - 2]
                    hd = np.arctan2(d[1], d[0])
                    cc = g["centre"][i]
                    link.set_position(cc[0] * F.L.SCALE, cc[1] * F.L.SCALE, 90.0 - np.degrees(hd), y=0.07 * F.L.SCALE)
                    im = F.grab(link)[:300].copy()
                    cv2.putText(im, f"{name[8:]}: {label}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    pics.append(im)
                print(name, label, flush=True)
            rows.append(np.concatenate(pics, 1))
    finally:
        loops.install(names[-1])                                         # the road's own look back in the file
        link.close()
    dst = os.path.join(CM, "docs", "img", "v6_real_road_preview.png")
    cv2.imwrite(dst, cv2.resize(np.concatenate(rows, 0), None, fx=0.5, fy=0.5))
    print(dst)


import time  # noqa: E402

if __name__ == "__main__":
    main()
