"""Check: brake vs negative throttle vs both, in this simulator.

On the long top straight: accelerate flat out, then apply one deceleration mode and measure the
deceleration against speed. Then the same modes from a standstill: does the car move backwards?

    py -3.13 checks/brake_check.py          (from the driver folder, local simulator running)
Output: checks/output/brake_check.png and a printed table.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "expert"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from driver import Track
from fetch_nodes import POS_SCALE
from simlink import SimLink

OUT = os.path.join(HERE, "output")
nodes = np.load(os.path.join(os.path.dirname(HERE), "simdata", "nodes_roboracingleague_1.npz"))["nodes"]
tr = Track(nodes, half_width=0.5, n=600)

MODES = {                      # name: (throttle, brake) applied after the run-up
    "coast":              (0.0, 0.0),
    "brake 0.5":          (0.0, 0.5),
    "brake 1.0":          (0.0, 1.0),
    "throttle -0.5":      (-0.5, 0.0),
    "throttle -1.0":      (-1.0, 0.0),
    "both 0.5":           (-0.5, 0.5),
    "both 1.0":           (-1.0, 1.0),
}
START = (-0.8, 3.27)           # start of the top straight (telemetry units), heading +x
BRAKE_AT_X = 3.0               # switch from flat-out to the tested mode here


def steer_straight(x):
    """Pure pursuit on the centreline, enough to keep the car straight."""
    _, i = tr.tree.query(x[:2])
    j = (i + int(0.6 / tr.ds)) % tr.n
    d = tr.c[j] - x[:2]
    alpha = np.arctan2(d[1], d[0]) - x[2]
    return float(np.clip(-2 * np.sin(alpha) / max(np.hypot(*d), 1e-3) / 1.27, -1, 1))


def place(link):
    link.reset_car()
    time.sleep(0.5)
    link.set_position(START[0] * POS_SCALE, START[1] * POS_SCALE, 90.0, y=0.07 * POS_SCALE)
    link.control(0, 0, 1.0)
    time.sleep(1.0)
    link.wait_tel()


def run_moving(link, thr, brk):
    place(link)
    rows, phase, t0 = [], "run-up", None
    while True:
        tel = link.wait_tel()
        x = link.state(tel)
        t0 = tel["time"] if t0 is None else t0
        if phase == "run-up" and x[0] >= BRAKE_AT_X:
            phase = "decel"
        if phase == "run-up":
            link.control(steer_straight(x), 1.0, 0.0)
        else:
            link.control(steer_straight(x), thr, brk)
            rows.append([tel["time"], x[0], x[1], x[3], tel["vel_x"], tel["vel_z"]])
            if x[3] < 0.05 or x[0] > 6.3 or tel["time"] - t0 > 12:
                break
    link.control(0, 0, 1.0)
    return np.array(rows)


def run_standstill(link, thr, brk):
    place(link)
    x0 = link.state(link.wait_tel())
    for _ in range(30):                                   # 1.5 s
        link.control(0.0, thr, brk)
        tel = link.wait_tel()
    x1 = link.state(tel)
    along = (x1[:2] - x0[:2]) @ np.array([np.cos(x0[2]), np.sin(x0[2])])
    link.control(0, 0, 1.0)
    return along, x1[3]


def main():
    link = SimLink()
    link.load_scene("roboracingleague_1")
    res = {}
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    print(f"{'mode':15s} {'v at start':>10s} {'decel @3.5':>10s} {'@2.5':>6s} {'@1.5':>6s} {'@0.7':>6s}"
          f" {'stop dist':>9s} | standstill: moved (m), speed")
    for name, (thr, brk) in MODES.items():
        R = run_moving(link, thr, brk)
        t, v = R[:, 0], R[:, 3]
        a = -np.gradient(v, t)
        dist = np.hypot(*(R[-1, 1:3] - R[0, 1:3]))
        def at(vv):
            m = np.abs(v - vv) < 0.35
            return a[m].mean() if m.any() else np.nan
        along, v_end = run_standstill(link, thr, brk)
        res[name] = (R, along)
        print(f"{name:15s} {v[0]:10.2f} {at(3.5):10.2f} {at(2.5):6.2f} {at(1.5):6.2f} {at(0.7):6.2f} "
              f"{dist:8.2f}m | {along:+.3f} m, v {v_end:.2f}", flush=True)
        ax[0].plot(t - t[0], v, label=name)
        ax[1].plot(v[1:-1], a[1:-1], ".", ms=3, label=name)
    link.close()
    ax[0].set_xlabel("time since braking (s)"); ax[0].set_ylabel("speed (m/s)"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].set_xlabel("speed (m/s)"); ax[1].set_ylabel("deceleration (m/s^2)"); ax[1].grid(alpha=.3)
    ax[1].set_ylim(0, 8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "brake_check.png"), dpi=70)


if __name__ == "__main__":
    main()
