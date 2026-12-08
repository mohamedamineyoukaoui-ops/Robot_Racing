"""Look at v6 roads in the patched simulator (loop + look patches): for each road, install it (points + look), load
generated_road, then take the car's own camera (v5's driving camera) at 3 places along the lap and a close view from
above at the start. Also checks the simulator built OUR road (its first path point = ours) and that a car placed there
sits at the road's start.

    py -3.13 project/v6/view_roads.py loop_v6_rrl loop_v6_gtrack ...
        -> project/v6/roads/view_<name>.png (4 pictures) and docs/v6/img/v6_roads_in_sim.png (all roads)
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
OUT = os.path.join(HERE, "roads")
IMG = os.path.join(os.path.dirname(HERE), "docs", "v6", "img")
SCALE = 8.0
DRIVE_CAM = dict(msg_type="cam_config", fov="150", fish_eye_x="0", fish_eye_y="0", img_w="384", img_h="384",
                 img_d="3", img_enc="PNG", offset_x="0.0", offset_y="1.0", offset_z="2.0", rot_x="30")
TOP_CAM = dict(msg_type="cam_config", fov="90", fish_eye_x="0", fish_eye_y="0", img_w="384", img_h="384",
               img_d="3", img_enc="PNG", offset_x="0.0", offset_y="20.0", offset_z="0.0", rot_x="90")


def grab(link, n=8):
    for _ in range(n):                                                   # a few frames: the camera settles
        link.wait_tel(2.0); link.control(0, -1.0, 1.0)
    return link.image


def place(link, nodes, i):
    """car on the road centre at node i, facing along the road"""
    import loops
    p = nodes[i]
    d = nodes[(i + 2) % len(nodes)] - nodes[i - 2]
    left = np.array([-d[1], d[0]]) / np.hypot(*d)
    c = p + loops.GEOMETRY["offset"] * left                              # nodes are in the right lane
    heading = np.arctan2(d[1], d[0])
    link.set_position(c[0] * SCALE, c[1] * SCALE, 90.0 - np.degrees(heading), y=0.07 * SCALE)


def main():
    import cv2
    import loops
    from simlink import SimLink
    from fetch_nodes import fetch_nodes
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheet_too = "--no-sheet" not in sys.argv                            # a partial run must not overwrite the sheet
    link = SimLink("127.0.0.1", int(os.environ.get("SIM_PORT", "9091")), keep_images=True)
    rows = []
    try:
        for name in names:
            loops.load_road(link, name)                                 # under the road-files lock (several sims)
            for _ in range(15):                                          # big looks load slower: wait for telemetry
                if link.wait_tel(2.0) is not None:
                    break
            nodes = np.load(os.path.join(loops.DATA, f"nodes_{name}.npz"))["nodes"]
            got = np.asarray(fetch_nodes(link))
            same = len(got) >= len(nodes) and float(np.abs(got[:len(nodes)] - nodes).max()) < 0.01
            pics = []
            link.send(DRIVE_CAM); time.sleep(0.5)
            for frac in (0.0, 1 / 3, 2 / 3):
                place(link, nodes, int(frac * len(nodes)))
                pics.append(cv2.imdecode(np.frombuffer(grab(link), np.uint8), cv2.IMREAD_COLOR))
            link.send(TOP_CAM); time.sleep(0.5)
            place(link, nodes, 0)
            pics.append(cv2.imdecode(np.frombuffer(grab(link, 10), np.uint8), cv2.IMREAD_COLOR))
            row = np.concatenate(pics, 1)
            cv2.putText(row, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(OUT, f"view_{name}.png"), row)
            rows.append(row)
            print(f"{name}: road built from our file: {same}", flush=True)
    finally:
        link.close()
    if rows and sheet_too:
        sheet = np.concatenate(rows, 0)
        cv2.imwrite(os.path.join(IMG, "v6_roads_in_sim.png"), cv2.resize(sheet, None, fx=0.6, fy=0.6,
                                                                        interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main()
