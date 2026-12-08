"""Record the simulator window to an MP4 (for the operator to watch a drive): finds the window whose title contains
"donkey", grabs its screen area FPS times a second (Pillow ImageGrab), writes it with OpenCV. Stops after --seconds or
when the file <out>.stop appears. Runs in its own process, so the driving loop is not slowed.
    py -3.13 v5/record_screen.py <out.mp4> [--seconds 60] [--fps 20]
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import os
import time

import cv2
import numpy as np
from PIL import ImageGrab


def sim_window():
    user32 = ctypes.windll.user32
    found = []

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if "donkey" in buf.value.lower():
                found.append(hwnd)
        return True
    user32.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)(cb), 0)
    if not found:
        raise SystemExit("simulator window not found")
    r = wt.RECT()
    ctypes.windll.dwmapi.DwmGetWindowAttribute(found[0], 9, ctypes.byref(r), ctypes.sizeof(r))   # visible frame
    return r.left, r.top, r.right, r.bottom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fps", type=float, default=20)
    a = ap.parse_args()
    ctypes.windll.user32.SetProcessDPIAware()
    box = sim_window()
    w, h = (box[2] - box[0]) // 2 * 2, (box[3] - box[1]) // 2 * 2
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    t0, n = time.time(), 0
    while time.time() - t0 < a.seconds and not os.path.exists(a.out + ".stop"):
        img = np.asarray(ImageGrab.grab(bbox=(box[0], box[1], box[0] + w, box[1] + h)))[:, :, ::-1]
        vw.write(np.ascontiguousarray(img))
        n += 1
        time.sleep(max(0.0, t0 + n / a.fps - time.time()))
    vw.release()
    if os.path.exists(a.out + ".stop"):
        os.remove(a.out + ".stop")
    print(f"recorded {n} frames ({n / a.fps:.0f} s) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
