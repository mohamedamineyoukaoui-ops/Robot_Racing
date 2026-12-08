"""Check: are other cars visible in our camera, and do cars collide?

Client A loads the scene; client B connects and gets its own car. B is teleported at several distances
in front of A on the start straight; A's camera frames are saved. Then B is placed right on top of A's
path and A drives into it: do we get a 'hit', does A stop?

    py -3.13 checks/other_cars_check.py      (from the driver folder, local simulator running)
Output: checks/output/other_cars_*.png and printed results.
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
A_POS = (2.6, -3.27)            # on the start straight, heading -x (yaw 270)
Y = 0.07 * POS_SCALE


def car_config(link, name, rgb):
    link.send({"msg_type": "car_config", "body_style": "donkey", "body_r": str(rgb[0]), "body_g": str(rgb[1]),
               "body_b": str(rgb[2]), "car_name": name, "font_size": "100"})


def snap(link, path):
    link.wait_tel()
    link.wait_tel()
    Image.open(io.BytesIO(link.image)).save(path)


def main():
    a = SimLink(keep_images=True)
    a.load_scene("roboracingleague_1")
    car_config(a, "A", (255, 0, 255))
    time.sleep(0.5)
    b = SimLink(keep_images=True)
    time.sleep(2.0)
    print("B events:", [e.get("msg_type") for e in b.events][:10], "| B telemetry frames:", b.n_tel)
    if not b.car_loaded.is_set() and b.n_tel == 0:          # some builds need B to ask for the scene too
        b.send({"msg_type": "load_scene", "scene_name": "roboracingleague_1"})
        time.sleep(3.0)
        print("after load_scene from B:", [e.get("msg_type") for e in b.events][:10], "| frames:", b.n_tel)
    car_config(b, "B", (0, 200, 255))
    time.sleep(0.5)
    if b.n_tel == 0:
        print("B has no car / no telemetry: cannot test visibility")
        return
    # A parked on the straight; B at several distances ahead (A drives towards -x)
    a.set_position(A_POS[0] * POS_SCALE, A_POS[1] * POS_SCALE, 270.0, y=Y)
    a.control(0, 0, 1.0)
    for d in (0.6, 1.2, 2.0):
        b.set_position((A_POS[0] - d) * POS_SCALE, (A_POS[1] + 0.15) * POS_SCALE, 270.0, y=Y)
        b.control(0, 0, 1.0)
        time.sleep(0.8)
        path = os.path.join(OUT, f"other_cars_ahead_{d:.1f}m.png")
        snap(a, path)
        tb = b.wait_tel()
        print(f"B {d:.1f} m ahead (B at {tb['pos_x']:.2f},{tb['pos_z']:.2f}) -> saved {path}")
    # no car: reference frame
    b.set_position(20 * POS_SCALE, 20 * POS_SCALE, 0.0, y=Y)
    time.sleep(0.8)
    snap(a, os.path.join(OUT, "other_cars_none.png"))
    # collision: B parked 1.2 m ahead in A's path, A drives into it
    b.set_position((A_POS[0] - 1.2) * POS_SCALE, A_POS[1] * POS_SCALE, 270.0, y=Y)
    b.control(0, 0, 1.0)
    a.set_position(A_POS[0] * POS_SCALE, A_POS[1] * POS_SCALE, 270.0, y=Y)
    time.sleep(0.8)
    hits, xs = set(), []
    for _ in range(50):
        a.control(0.0, 0.5, 0.0)
        ta = a.wait_tel()
        if ta["hit"] != "none":
            hits.add(ta["hit"])
        xs.append(ta["pos_x"])
    tb = b.wait_tel()
    print(f"collision test: A hits {sorted(hits) or 'none'} | A x {xs[0]:.2f} -> {xs[-1]:.2f} "
          f"(B parked at x {A_POS[0] - 1.2:.2f}) | B now at x {tb['pos_x']:.2f}, z {tb['pos_z']:.2f}")
    a.control(0, 0, 1.0)
    b.close()
    a.close()


if __name__ == "__main__":
    main()
