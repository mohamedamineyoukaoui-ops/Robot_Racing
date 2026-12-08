"""Check: how wide (and long) is the car, relative to the 1.0 m lane? ("2 wheels out" rule)

Camera B is placed above the car looking straight down; the car (painted magenta) is parked centred on
the start straight. The two white lane lines, 1.0 m apart, give the scale; the magenta pixels give the
body. Saves the overhead images so the wheels can also be checked by eye.

    py -3.13 checks/car_width_check.py       (from the driver folder, local simulator running)
Output: checks/output/car_width_*.png and printed measurements.
"""
import io
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "expert"))
from fetch_nodes import POS_SCALE
from PIL import Image
from simlink import SimLink

OUT = os.path.join(HERE, "output")
POS = (1.0, -3.27)              # start straight, lane centre, heading -x


class LinkB(SimLink):
    """Also keeps the second camera's image."""
    def _on(self, j):
        img_b = j.get("imageb")
        if img_b is not None:
            import base64
            self.image_b = base64.b64decode(img_b)
        super()._on(j)


def main():
    s = LinkB(keep_images=True)
    s.image_b = None
    s.load_scene("roboracingleague_1")
    s.send({"msg_type": "car_config", "body_style": "donkey", "body_r": "255", "body_g": "0", "body_b": "255",
            "car_name": "W", "font_size": "100"})
    time.sleep(0.5)
    s.set_position(POS[0] * POS_SCALE, POS[1] * POS_SCALE, 270.0, y=0.07 * POS_SCALE)
    s.control(0, 0, 1.0)
    for h in (6, 10):
        s.send({"msg_type": "cam_config_b", "fov": "60", "fish_eye_x": "0", "fish_eye_y": "0", "img_w": "400",
                "img_h": "400", "img_d": "3", "img_enc": "PNG", "offset_x": "0", "offset_y": str(h),
                "offset_z": "0", "rot_x": "90"})
        time.sleep(1.5)
        s.wait_tel()
        if s.image_b is None:
            print("no second-camera image received")
            break
        im = Image.open(io.BytesIO(s.image_b)).convert("RGB")
        path = os.path.join(OUT, f"car_width_h{h}.png")
        im.save(path)
        a = np.asarray(im).astype(int)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        body = (r > 150) & (b > 150) & (g < 90)                         # magenta paint
        white = (r > 200) & (g > 200) & (b > 200)
        ys, xs = np.nonzero(body)
        print(f"height {h}: saved {path}; magenta px {body.sum()}, white px {white.sum()}")
        if body.sum() == 0:
            continue
        # car heads -x in the world; find the lane lines as the two white bands across the image
        cols = white.sum(0)
        rows = white.sum(1)
        print(f"  body bbox: x {xs.min()}..{xs.max()} ({xs.max() - xs.min() + 1} px), "
              f"y {ys.min()}..{ys.max()} ({ys.max() - ys.min() + 1} px)")
        for name, prof in (("columns", cols), ("rows", rows)):
            peaks = np.nonzero(prof > 0.5 * prof.max())[0] if prof.max() > 0 else []
            if len(peaks):
                groups = np.split(peaks, np.nonzero(np.diff(peaks) > 3)[0] + 1)
                centres = [float(gp.mean()) for gp in groups]
                print(f"  white bands along {name}: centres {np.round(centres, 1)}")
    s.send({"msg_type": "cam_config_b", "enabled": "false"})
    s.close()


if __name__ == "__main__":
    main()
