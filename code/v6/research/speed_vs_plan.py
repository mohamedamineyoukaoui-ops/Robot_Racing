"""Investigation 4 (2026-11-28): does v5.1 drive faster than its OWN planned speed on the new roads?
From the saved drives (project/v6/roads/traces_gen4/v51_<road>_cap<c>.npz, 6 %, 1 lap, real-road looks): per
frame the car's real speed (telemetry), the model's planned speed for that spot (what the expert would do) and the
model's own speed estimate (read from the camera). Per run: share of frames over the plan, mean excess, the excess in
the 2 s before the car left the road, and the camera speed estimate's error.
    py -3.13 project/v6/research/speed_vs_plan.py
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.path.join(os.path.dirname(HERE), "roads", "traces_gen4")


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(TR, "v51_*_cap*.npz"))):
        z = np.load(p)
        cols = list(z["cols"])
        a = z["run1"]
        if a.ndim != 2 or len(a) < 20:
            continue
        g = lambda c: a[:, cols.index(c)]                                # noqa: E731
        t, v, plan, est, wo = g("t"), g("speed"), g("model_plan_speed"), g("model_speed"), g("wheels_out")
        moving = t > 2.0                                                  # after the standing start
        over = (v - plan)[moving]
        out = np.flatnonzero(wo >= 3)
        first_out = t[out[0]] if len(out) else None
        pre = moving & (t > (first_out - 2.0)) & (t < first_out) if first_out else np.zeros_like(moving)
        road, cap = os.path.basename(p)[4:-4].rsplit("_cap", 1)
        rows.append(dict(road=road, cap=float(cap), left_road=first_out is not None,
                         share_over_plan=float((over > 0.05).mean()), mean_excess=float(np.clip(over, 0, None).mean()),
                         excess_before_exit=float(np.clip(v - plan, 0, None)[pre].mean()) if pre.any() else np.nan,
                         speed_est_error=float(np.abs(est - v)[moving].mean()), mean_speed=float(v[moving].mean()),
                         mean_plan=float(plan[moving].mean())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "speed_vs_plan.csv"), index=False)
    print(df.round(2).to_string(index=False))
    for cap in sorted(df.cap.unique()):
        d = df[df.cap == cap]
        print(f"\ncap {cap}: frames over its own plan {100 * d.share_over_plan.mean():.0f} % (mean), excess "
              f"{d.mean_excess.mean():.2f} m/s; just before leaving the road {d.excess_before_exit.mean():.2f} m/s; "
              f"camera speed estimate off by {d.speed_est_error.mean():.2f} m/s")
    n = df[df.cap == 1.0]
    print("no cap, runs that left the road vs finished: over-plan share %.0f %% vs %.0f %%" %
          (100 * n[n.left_road].share_over_plan.mean(), 100 * n[~n.left_road].share_over_plan.mean()))


if __name__ == "__main__":
    main()
