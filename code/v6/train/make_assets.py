"""v6's own assets (made once on the PC) -> v6/train/assets/:
    line_grow.npy   (roads, H) per road (settings.ROADS order) and cropped row: how far the line target is grown before
                    the augmentation keeps the lines real: 1/10 of the painted white line's width in px there, 1..3 px
                    (v5's rule, v5/make_assets.py), with each road's own white-line width (simdata/loops/<road>.lines.json
                    via lines_v6.road) and the camera model (v6/camera_v6.json = lines/camera.json, checked equal)
    backgrounds/, cars/, places365/   copied from v5/assets (the same pictures as v5)
    py -3.13 project/v6/train/make_assets.py
"""
import json, os, shutil, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as C                                                     # noqa: E402

OUT = os.path.join(HERE, "assets")


def main():
    sys.path.insert(0, os.path.join(C.PROJECT, "lines")); sys.path.insert(0, C.V6)
    import detect as Dt, lines_v6 as L
    assert json.load(open(os.path.join(C.V6, "camera_v6.json"))) == json.load(open(os.path.join(C.PROJECT, "lines", "camera.json")))
    widths, grow = {}, []
    for r in C.ROADS:
        g = L.road(r)
        w = [ln["w"] for ln in g["lines"] if ln["kind"] in ("left", "right")]
        assert len(w) == 2, (r, g["lines"])
        widths[r] = float(np.mean(w))
        grow.append(np.clip(Dt.side_distance(round(widths[r], 4)) // 10, 1, 3))
    grow = np.stack(grow).astype(np.int8)
    assert grow.shape == (len(C.ROADS), C.H), grow.shape
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "line_grow.npy"), grow)
    json.dump(dict(roads=C.ROADS, white_line_w=widths), open(os.path.join(OUT, "line_widths.json"), "w"), indent=1)
    src = os.path.join(C.PROJECT, "v5", "assets")
    for sub in ("backgrounds", "cars", "places365"):
        shutil.copytree(os.path.join(src, sub), os.path.join(OUT, sub), dirs_exist_ok=True)
    ws = np.array(list(widths.values()))
    print(f"line_grow {grow.shape}; white line widths {ws.min() * 100:.1f}-{ws.max() * 100:.1f} cm; "
          f"grow values {dict(zip(*np.unique(grow, return_counts=True)))}", flush=True)


if __name__ == "__main__":
    main()
