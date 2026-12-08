"""Closed roads in generated_road's style for the patched simulator: random bends on a polar curve r(theta) > 0 (never
crosses itself), nodes every 2 world units (0.25 m), first node at the scene's start (50, 50) heading +z.
Checks: max curvature (the car's planning limit is 1.0 1/m), clearance between road parts not neighbours along it.

    py -3.13 make_loop_road.py                         -> the main loop "generated_road" (seed 1, 250 m, gentle)
    py -3.13 make_loop_road.py 7 --style turny --length 150   -> loop_s7_turny
Writes simdata/loops/<name>.txt ("x,y,z" world, first point repeated last: the road builder never joins
last -> first), simdata/nodes_<name>.npz (metres), its geometry entry; `--install` also puts it in the simulator.
"""
import argparse
import os
import shutil
import sys

import numpy as np

DRIVER = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, os.path.join(DRIVER, "expert"))
import loops  # noqa: E402

SCALE = 8.0                                                              # world units per metre (telemetry /8)
STEP_W = 2.0
STYLES = {  # harmonics (k range), amplitude range, curvature cap (1/m), clearance (m)
    "gentle": dict(ks=range(2, 9), amp=(0.04, 0.16), kmax=0.8, clear=3.0),
    "turny": dict(ks=range(3, 13), amp=(0.06, 0.22), kmax=1.0, clear=2.5),
}


def curve(seed, style, length_m, n=20000):
    st = STYLES[style]
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = np.ones(n)
    for k in st["ks"]:                                                   # bends: finer harmonics are smaller
        r += rng.uniform(*st["amp"]) / (k / 3) * np.cos(k * th + rng.uniform(0, 2 * np.pi))
    p = np.c_[r * np.cos(th), r * np.sin(th)]
    seg = np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T)
    return p * (length_m * SCALE / seg.sum()), r.min()


def resample(p, step):
    q = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    t = np.arange(0, s[-1] - step / 2, step)
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]


def checks(p):
    m = p / SCALE
    d1 = np.roll(m, -1, 0) - np.roll(m, 1, 0)
    d2 = np.roll(m, -1, 0) - 2 * m + np.roll(m, 1, 0)
    kap = 4 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (np.hypot(*d1.T) ** 3 + 1e-9)
    ds = np.hypot(*(m - np.roll(m, 1, 0)).T).mean()
    q = m[::4]
    i = np.arange(len(q))
    along = np.abs(i[:, None] - i[None]) * ds * 4
    along = np.minimum(along, len(q) * ds * 4 - along)
    d = np.hypot(*(q[:, None] - q[None]).transpose(2, 0, 1))
    return float(np.abs(kap).max()), float(d[along > 8.0].min())


def make(seed, style="gentle", length_m=250.0, name=None):
    st = STYLES[style]
    for s in range(seed, seed + 500):                                    # the first passing seed from `seed` on
        p, rmin = curve(s, style, length_m)
        if rmin <= 0.2:
            continue
        p = resample(p, STEP_W)
        kmax, clear = checks(p)
        if kmax <= st["kmax"] and clear >= st["clear"]:
            break
    else:
        raise SystemExit("no seed passed")
    name = name or f"loop_s{s}_{style}"                                 # named after the shape it got
    t0 = p[1] - p[-1]
    rot = np.pi / 2 - np.arctan2(t0[1], t0[0])                           # first tangent -> +z
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    p = (p - p[0]) @ R.T + np.array([50.0, 50.0])
    os.makedirs(loops.LOOPS, exist_ok=True)
    with open(os.path.join(loops.LOOPS, f"{name}.txt"), "w", newline="\n") as f:
        for x, z in np.vstack([p, p[:1]]):
            f.write(f"{x:.3f},0.600,{z:.3f}\n")                          # the loader subtracts 0.1 from y: 0.5
    np.savez(os.path.join(loops.DATA, f"nodes_{name}.npz"), nodes=p / SCALE)
    loops.register(name)
    seg = np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T)
    print(f"{name} (shape seed {s}): {len(p)} nodes, {seg.sum() / SCALE:.0f} m, max curvature {kmax:.2f} 1/m, "
          f"clearance {clear:.1f} m", flush=True)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", nargs="?", type=int, default=None)
    ap.add_argument("--style", default="gentle", choices=list(STYLES))
    ap.add_argument("--length", type=float, default=250.0)
    ap.add_argument("--install", action="store_true")
    a = ap.parse_args()
    name = make(1, "gentle", 250.0, "generated_road") if a.seed is None else make(a.seed, a.style, a.length)
    if a.install:
        shutil.copyfile(os.path.join(loops.LOOPS, f"{name}.txt"), loops.SIM_FILE)


if __name__ == "__main__":
    main()
