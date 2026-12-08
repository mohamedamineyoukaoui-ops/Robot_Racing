"""Following-its-line margin on the v6 ROADS (re-verification 2026-11-30): the live laps where the 6 % expert drove alone
(v6/roads/explain_runs/swap/*__both.npz, study 1) + the live tight4 lap (4 % expert, live_check). Real car vs the car
model driving the same expert line (same follower): furthest from its line, widest from the road centre. Only laps
whose line is still the one on disk (real car within 0.2 m of today's line most of the lap) are compared.
    py -3.13 project/v6/research/model_margin_clean_v6.py"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                                       # noqa: E402
import slow_speed_closed_loop as C                                       # noqa: E402

RUNS = os.path.join(HERE, "..", "roads", "explain_runs")


def main():
    C.BASE = dict(C.S.SIM_CAR); C.BASE_LAG = (C.D.LAG, C.D.LAG_SLOW); C.S.MinTimeLine = C.NoSolve
    runs = [(p, os.path.basename(p).split("__")[0], "smooth6") for p in sorted(glob.glob(os.path.join(RUNS, "swap", "*__both.npz")))]
    runs.append((os.path.join(RUNS, "live_check", "tight4_smooth4.npz"), "tight4", "smooth4"))
    print(f"{'road':10s} {'expert':8s} | live: off line, widest | model: off line, widest | live wider by")
    worst, worst_line = [], []
    for p, road, ex in runs:
        z = np.load(p); cols = [str(c) for c in z["cols"]]; a = z["run1"]
        scene = f"loop_v6_{road}"
        try:
            tr, L, paint = C.combo(scene, ex)
        except Exception as err:                                         # noqa: BLE001
            print(f"{road:10s} {ex}: skipped ({err})"); continue
        m = a[:, cols.index("s")] > 3.0
        s = a[m, cols.index("s")] % tr.length
        n = a[m, cols.index("n")]
        e_live = np.abs(n - L.n_off[(s / tr.ds).astype(int) % tr.n])
        if np.median(e_live) > 0.2:
            print(f"{road:10s} {ex:8s} | line changed since (median {np.median(e_live):.2f} m off): skipped"); continue
        w, e, lap = C.drive(scene, ex, None, "speed", laps=2, starts=(0, tr.n // 3, 2 * tr.n // 3))
        n_model = float(C.LAST_NMAX[:, 1].max())                         # widest from the road centre, lap 2
        d_line = float(e_live.max() - e[:, 1].max())
        d = float(np.abs(n).max() - n_model)                             # what the margin is about: nearness to paint
        worst.append(d); worst_line.append(d_line)
        print(f"{road:10s} {ex:8s} | {e_live.max():.3f} {np.abs(n).max():.3f} | {e[:, 1].max():.3f} {n_model:.3f} | "
              f"off line {d_line:+.3f}, WIDEST {d:+.3f}  wheels model {w.max()} live {int(a[m, cols.index('wheels_out')].max())}")
    print(f"\nover {len(worst)} live laps: real WIDEST point beyond the model's, worst {max(worst):+.3f} m "
          f"(following margin in use: 0.07 m); further from its line, worst {max(worst_line):+.3f} m")


if __name__ == "__main__":
    main()
