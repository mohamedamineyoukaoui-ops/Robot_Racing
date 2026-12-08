"""Pace levels (docs/v4/v4_builder.md, topic 4): the expert at pace p plans with grip x p, braking x p, the safer
braking-while-turning rule (brake_lat >= 1.1) and a wider edge margin.
v1 (grip only) spun on corner entry: slower corners but full-pace braking -> hard braking while turning in.
pace_sequence() builds that expert for a track; S.SIM_CAR must already hold the track's own expert settings
(geometry.json "expert"), and is restored afterwards."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "expert"))
import sim_drive as S                                                    # noqa: E402
from drive_sequence import Sequence                                      # noqa: E402
from driver import Car                                                   # noqa: E402

PACES = {1.0: 0.0, 0.9: 0.05, 0.8: 0.10}                                 # pace -> extra edge margin (m)
SAFE_BRAKE_LAT = 1.1                                                     # the safer expert's rule (mini_monaco)


def pace_sequence(scene, pace):
    base = dict(S.SIM_CAR)
    if pace < 1.0:
        S.SIM_CAR["mu_g"] = base["mu_g"] * pace
        S.SIM_CAR["a_min"] = base["a_min"] * pace                       # gentler, so earlier, braking
        S.SIM_CAR["brake_lat"] = max(base["brake_lat"], SAFE_BRAKE_LAT)  # finish braking before turning in
    try:
        q = Sequence(scene, extra_margin=PACES[pace])
        q.settings = dict(pace=pace, mu_g=round(S.SIM_CAR["mu_g"], 4), a_min=round(S.SIM_CAR["a_min"], 3),
                          brake_lat=S.SIM_CAR["brake_lat"], margin=round(q.margin, 3))
    finally:
        S.SIM_CAR.clear()
        S.SIM_CAR.update(base)
        Car.configure(**base)
    return q


if __name__ == "__main__":                                               # solve and cache one line:
    scene, pace = sys.argv[1], float(sys.argv[2])                        # py -3.13 pace.py warren 0.8
    S.SIM_CAR.update(S.geometry(scene).get("expert", {}))
    q = pace_sequence(scene, pace)
    print(f"{scene} pace {pace}: lap {q.lap_time:.2f} s, {q.settings}", flush=True)
