"""Check the v6 geometry line masks (lines_v6.py) against real pictures: the car is placed at several spots of a road
(small side and heading offsets), its picture and telemetry pose taken, the mask drawn over the picture.
Score on roads whose white lines are easy to see (plain asphalt): of the mask's white-line pixels, the share that
is bright paint in the picture (and of the bright paint near the road, the share the mask covers), near the car
(bottom half of the cropped picture) and far (top half).

    py -3.13 project/v6/check_lines_v6.py loop_v6_mix19 [more roads]
        -> project/v6/roads/lines_check_<road>.png, docs/v6/img/lines_v6_check.png
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "expert"))
import lines_v6 as L  # noqa: E402
import view_roads as VR  # noqa: E402

COL = np.array([[0, 0, 0], [0, 0, 0], [255, 60, 60], [60, 120, 255], [255, 210, 0]], np.uint8)


def overlay(img, cls):
    """picture (cropped) with the mask's lines drawn as thin coloured outlines and the road area tinted"""
    import cv2
    out = img.copy()
    road = cls == 1
    out[road] = (0.75 * out[road] + 0.25 * np.array([0, 255, 0])).astype(np.uint8)
    for c in (2, 3, 4):
        m = (cls == c).astype(np.uint8)
        edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        out[edge] = COL[c][::-1]
    return out


def main():
    import cv2
    import loops
    from simlink import SimLink
    names = sys.argv[1:]
    link = SimLink("127.0.0.1", 9091, keep_images=True)
    sheets, stats = [], []
    try:
        for name in names:
            loops.install(name)
            link.send({"msg_type": "exit_scene"}); time.sleep(3)
            link.car_loaded.clear(); link.load_scene("generated_road"); time.sleep(1.5)
            link.send(VR.DRIVE_CAM); time.sleep(0.5)
            nodes = np.load(os.path.join(L.DATA, f"nodes_{name}.npz"))["nodes"]
            g = L.road(name)
            rng = np.random.default_rng(0)
            pics = []
            for k in range(8):
                i = int(k * len(nodes) / 8)
                d = nodes[(i + 2) % len(nodes)] - nodes[i - 2]
                left = np.array([-d[1], d[0]]) / np.hypot(*d)
                c = nodes[i] + 0.26 * left + rng.uniform(-0.2, 0.2) * left
                hd = np.degrees(np.arctan2(d[1], d[0])) + rng.uniform(-12, 12)
                link.set_position(c[0] * 8, c[1] * 8, 90.0 - hd, y=0.56)
                for _ in range(8):
                    link.wait_tel(); link.control(0, -1.0, 1.0)
                tel = link.tel
                img = cv2.imdecode(np.frombuffer(link.image, np.uint8), cv2.IMREAD_COLOR)[L.CROP:]
                cls = L.mask(g, L.pose_from_tel(tel))
                # bright paint: brighter than its surroundings, low colour (white); road area +-0.3 m only
                grey = img.min(2).astype(np.float32)
                local = cv2.blur(grey, (21, 21))
                paint = (grey - local > 25) & (img.max(2).astype(int) - img.min(2) < 60)
                near_road = cv2.dilate((cls > 0).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
                paint &= near_road
                white = (cls == 2) | (cls == 3)
                wd = cv2.dilate(white.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                pd = cv2.dilate(paint.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                h = cls.shape[0] // 2
                for part, sl in (("near", slice(h, None)), ("far", slice(L.horizon_row() if hasattr(L, "horizon_row") else 80, h))):
                    a, b = white[sl], paint[sl]
                    prec = (a & pd[sl]).sum() / max(a.sum(), 1)
                    rec = (b & wd[sl]).sum() / max(b.sum(), 1)
                    stats.append((name, part, prec, rec, int(a.sum())))
                pics.append(overlay(img, cls))
            row = np.concatenate(pics[:4], 1), np.concatenate(pics[4:], 1)
            sheet = np.concatenate(row, 0)
            cv2.putText(sheet, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(HERE, "roads", f"lines_check_{name}.png"), sheet)
            sheets.append(sheet)
    finally:
        link.close()
    for name in names:
        for part in ("near", "far"):
            s = [x for x in stats if x[0] == name and x[1] == part]
            print(f"{name} {part}: mask white pixels on bright paint {np.mean([x[2] for x in s]):.0%}, "
                  f"bright paint covered by the mask {np.mean([x[3] for x in s]):.0%}", flush=True)
    img_dir = os.path.join(os.path.dirname(HERE), "docs", "v6", "img")
    cv2.imwrite(os.path.join(img_dir, "lines_v6_check.png"),
                cv2.resize(np.concatenate(sheets, 0), None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main()
