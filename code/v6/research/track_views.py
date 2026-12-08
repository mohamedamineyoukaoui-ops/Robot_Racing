"""Car-camera views of the real tracks (the operator 2026-12-06: training roads with the tracks' looks, so the models
know their walls / grounds / backgrounds without ever seeing their roads). For each track: the driving camera
(drive_v6's, 384 px) on the road centre at N points along the lap, plus a high view from behind and one from above.
    SIM_PORT=9091 py -3.13 project/v6/research/track_views.py mini_monaco warren ...
        -> project/v6/research/track_views/<track>_sheet.png (+ one png per view)
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
DRIVER = os.path.dirname(os.path.dirname(V6))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
OUT = os.path.join(HERE, "track_views")
SCALE = 8.0


def cam(fov, y, z, rot):
    return dict(msg_type="cam_config", fov=str(fov), fish_eye_x="0", fish_eye_y="0", img_w="384", img_h="384",
                img_d="3", img_enc="PNG", offset_x="0.0", offset_y=str(y), offset_z=str(z), rot_x=str(rot))


DRIVE = cam(150, 1.0, 2.0, 30)
BEHIND = cam(90, 6.0, -10.0, 20)
ABOVE = cam(90, 30.0, 0.0, 90)


def grab(link, n=8):
    for _ in range(n):
        link.wait_tel(2.0); link.control(0, -1.0, 1.0)
    return link.image


def main():
    import cv2
    from simlink import SimLink
    from sim_drive import geometry
    os.makedirs(OUT, exist_ok=True)
    n_pts = 8
    link = SimLink("127.0.0.1", int(os.environ.get("SIM_PORT", "9091")), keep_images=True)
    try:
        for track in [a for a in sys.argv[1:] if not a.startswith("--")]:
            link.send({"msg_type": "exit_scene"}); time.sleep(3)
            link.car_loaded.clear()
            link.load_scene(track)
            for _ in range(10):
                if link.wait_tel(2.0) is not None:
                    break
            nodes = np.load(os.path.join(DRIVER, "simdata", f"nodes_{track}.npz"))["nodes"]
            off = geometry(track)["offset"]
            pics = []
            for setting, n in ((DRIVE, n_pts), (BEHIND, 2), (ABOVE, 2)):
                link.send(setting); time.sleep(0.6)
                for k in range(n):
                    i = int(k / n * len(nodes)) + (len(nodes) // 7 if setting is not DRIVE else 0)
                    i %= len(nodes)
                    d = nodes[(i + 2) % len(nodes)] - nodes[i - 2]
                    left = np.array([-d[1], d[0]]) / np.hypot(*d)
                    c = nodes[i] + off * left
                    link.set_position(c[0] * SCALE, c[1] * SCALE, 90.0 - np.degrees(np.arctan2(d[1], d[0])),
                                      y=0.07 * SCALE)
                    img = cv2.imdecode(np.frombuffer(grab(link), np.uint8), cv2.IMREAD_COLOR)
                    cv2.imwrite(os.path.join(OUT, f"{track}_{len(pics):02d}.png"), img)
                    pics.append(img)
            rows = [np.concatenate(pics[r:r + 4], 1) for r in range(0, 12, 4)]
            cv2.imwrite(os.path.join(OUT, f"{track}_sheet.png"), np.concatenate(rows, 0))
            print(f"{track}: {len(pics)} views", flush=True)
    finally:
        link.close()


if __name__ == "__main__":
    main()
