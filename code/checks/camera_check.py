"""Check: which camera setup shows the track best? (field of view, height, tilt)

The car is placed on the optimal line at three hard spots (hairpin entry, S-bend, straight before a
hairpin) and photographed with each camera setup. One grid per spot: rows = setups.

    py -3.13 checks/camera_check.py          (from the driver folder, local simulator running)
Output: checks/output/camera_<spot>.png
"""
import io
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "expert"))
from fetch_nodes import POS_SCALE
from PIL import Image, ImageDraw
from simlink import SimLink
import sim_drive as S
from driver import Car

OUT = os.path.join(HERE, "output")
SPOTS = {"hairpin_entry": 3.0, "s_bend": 9.5, "straight_end": 25.0}     # distance along the lap (m)
# (label, fov, offset_y (height, world units), offset_z (forward), rot_x (tilt down, deg))
SETUPS = [
    ("fov90", 90, 0, 0, 0), ("fov120", 120, 0, 0, 0), ("fov150 (race.py)", 150, 0, 0, 0),
    ("fov120 up1 tilt15", 120, 1, 0, 15), ("fov120 up2 tilt25", 120, 2, 0, 25),
    ("fov150 up1 tilt15", 150, 1, 0, 15), ("fov150 up2 tilt25", 150, 2, 0, 25),
]
ROUND2 = [                     # tilt sign and forward offset (to clear the car's own body)
    ("fov120 tilt+30", 120, 0, 0, 30), ("fov120 tilt-30", 120, 0, 0, -30),
    ("fov120 fwd1", 120, 0, 1, 0), ("fov120 fwd2", 120, 0, 2, 0),
    ("fov120 up1 fwd2 tilt+30", 120, 1, 2, 30), ("fov120 up1 fwd2 tilt-30", 120, 1, 2, -30),
    ("fov150 fwd2", 150, 0, 2, 0), ("fov150 up1 fwd2 tilt+30", 150, 1, 2, 30),
]
FINAL = [                      # finalists: no own body, little ceiling
    ("fov120 up1 fwd2 tilt20", 120, 1, 2, 20), ("fov120 up1 fwd2 tilt30", 120, 1, 2, 30),
    ("fov150 up1 fwd2 tilt20", 150, 1, 2, 20), ("fov150 up1 fwd2 tilt30", 150, 1, 2, 30),
]
if len(sys.argv) > 1 and sys.argv[1] == "final":
    SETUPS = FINAL
    SPOTS = {"final_straight": 22.0, "final_hairpin_entry": 3.0, "final_hairpin_apex": 5.5,
             "final_s_bend": 9.5}
if len(sys.argv) > 1 and sys.argv[1] == "round2":
    SETUPS, SPOTS = ROUND2, {"hairpin_entry_r2": 3.0, "s_bend_r2": 9.5}
W = H = 255


def cam(link, fov, oy, oz, rx):
    link.send({"msg_type": "cam_config", "fov": str(fov), "fish_eye_x": "0", "fish_eye_y": "0",
               "img_w": str(W), "img_h": str(H), "img_d": "3", "img_enc": "PNG",
               "offset_x": "0", "offset_y": str(oy), "offset_z": str(oz), "rot_x": str(rx)})


def main():
    Car.configure(**S.SIM_CAR)
    tr = S.load_track("roboracingleague_1")
    L = S.load_line(tr, "roboracingleague_1", 0.12)
    link = SimLink(keep_images=True)
    link.load_scene("roboracingleague_1")
    for spot, s in SPOTS.items():
        i = int(np.argmin(np.abs(tr.s - s)))
        x, y = L.p[i]
        yaw = 90.0 - np.degrees(L.th[i])
        tiles = []
        for label, fov, oy, oz, rx in SETUPS:
            cam(link, fov, oy, oz, rx)
            link.set_position(x * POS_SCALE, y * POS_SCALE, yaw, y=0.07 * POS_SCALE)
            link.control(0, 0, 1.0)
            time.sleep(0.6)
            for _ in range(3):
                link.wait_tel()
            im = Image.open(io.BytesIO(link.image)).convert("RGB").resize((W, H))
            ImageDraw.Draw(im).text((4, 4), label, fill=(255, 255, 0))
            tiles.append(im)
        grid = Image.new("RGB", (W * 4, H * ((len(tiles) + 3) // 4)), (30, 30, 30))
        for k, im in enumerate(tiles):
            grid.paste(im, ((k % 4) * W, (k // 4) * H))
        path = os.path.join(OUT, f"camera_{spot}.png")
        grid.save(path)
        print("saved", path, flush=True)
    link.close()


if __name__ == "__main__":
    main()
