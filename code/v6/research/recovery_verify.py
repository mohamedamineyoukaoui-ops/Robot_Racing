"""ACCEPTANCE TEST of the per-point recovery limits (re-verification, 2026-12-01; the operator: "re-verify every single
assumption concretely"). Independent of how the limits were computed: draws setups EXACTLY as the recorder does
(recording/record_v6.py) and simulates them from the worst starts the recorder can produce. Every one must be safe.
    edge   at every point where the recorder may push (SAFETY x the smallest limit of the point and its neighbours
           >= 0.1 m for that nose angle): offset d drawn from the recorder's sizes (EDGE_SIZES) up to that;
           both sides; speed = plan + DV_REAL; travel = line + angle + TRAVEL_DEV; landing TELEPORT_ERR further out
    fast   at every point where B may teleport (SAFETY x limit >= 0.15): excess ~ uniform(0.1, that); heading
           -4/0/+4 deg x landing -/0/+ TELEPORT_ERR; and the C hand-over (on the best expert's line) where allowed
Same car model and margins as the limits. Judged as there (<= 2 wheels over the moved-in line, back on its line as
close as its own no-push start). Earlier version (pair-level limits) found 16,174 unsafe starts (v6_car_model.md 7).
    py -3.13 project/v6/research/recovery_verify.py   [RL_THREADS=12]
"""
import json
import os
import sys
import time

os.environ.setdefault("RL_DEVICE", "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402

import recovery_limits_gpu as G                                          # noqa: E402

SAFETY = 0.9                                                             # = recording/record_v6.SAFETY
LIM = os.environ.get("VERIFY_LIM", os.path.join(G.DRIVER, "project", "v6", "roads", "recovery_limits"))
# VERIFY_LIM=.../recovery_limits_v2: the tight-bend edge tables (noise_limits_gpu.py --edge-only, 2026-12-04)


def nb_min(a):
    return np.minimum(np.minimum(np.roll(a, 1), a), np.roll(a, -1))     # = record_v6.limit(..., i)


def rows_for(tr, L, best, z, e, rng):
    out = []
    hw = tr.hw
    for ang in (0, 4, 8):
        key = f"{e}__edge{ang}"
        if key not in z.files:
            continue
        top = SAFETY * nb_min(z[key])
        for i in np.flatnonzero(top >= 0.1):
            out.append(("edge", "base", int(i), L.p[i, 0], L.p[i, 1], L.th[i], L.v[i], L.kappa[i], 0.0, 0.0, 0.0))
            for side in (-1.0, 1.0):
                d = float(rng.choice([q for q in G.EDGE_D if 0.05 <= q <= top[i] + 1e-9]))   # = record_v6.EDGE_SIZES
                n1 = float(np.clip(L.n_off[i] + side * d, -hw + 0.12, hw - 0.12)) + side * G.TELEPORT_ERR
                p = tr.c[i] + n1 * tr.nrm[i]
                out.append(("edge", f"edge{ang}", int(i), p[0], p[1], L.th[i] + np.radians(ang + G.TRAVEL_DEV) * side,
                            L.v[i] + G.DV_REAL, L.kappa[i], d, top[i] / SAFETY, side))
    key = f"{e}__fast"
    if key in z.files:
        top = SAFETY * nb_min(z[key])
        for i in np.flatnonzero(top >= 0.15):
            out.append(("fast", "base", int(i), L.p[i, 0], L.p[i, 1], L.th[i], L.v[i], L.kappa[i], 0.0, 0.0, 0.0))
            dv = rng.uniform(0.1, top[i])
            for hd in G.FAST_HEAD:
                for dn in (-G.TELEPORT_ERR, 0.0, G.TELEPORT_ERR):
                    p = L.p[i] + dn * tr.nrm[i]
                    out.append(("fast", "B", int(i), p[0], p[1], L.th[i] + np.radians(hd), L.v[i] + dv, L.kappa[i],
                                dv, top[i] / SAFETY, hd + 100 * dn))
            if best is not None:
                out.append(("fast", "C", int(i), best.p[i, 0], best.p[i, 1], best.th[i], L.v[i] + dv, best.kappa[i],
                            dv, top[i] / SAFETY, 0.0))
    return out


def main():
    G.Car.configure(**G.S.SIM_CAR)
    G.guard("at start")
    roads = json.load(open(os.path.join(G.DRIVER, "project", "v6", "roads", "training_roads.json")))["training"]
    if os.environ.get("VERIFY_ROADS"):
        roads = os.environ["VERIFY_ROADS"].split(",")
    unsafe = json.load(open(os.path.join(G.DRIVER, "project", "v6", "roads", "unsafe_experts.json")))["roads"]
    rng = np.random.default_rng(int(os.environ.get("VERIFY_SEED", 7)))
    if os.environ.get("VERIFY_LIM"):                                     # only roads that have such a table
        roads = [r for r in roads if os.path.exists(os.path.join(LIM, f"{r}.npz"))]
    res, t0 = [], time.time()
    for g0 in range(0, len(roads), 3):
        combos = [(r, e, G.load_combo(r, e)) for r in roads[g0:g0 + 3] for e in G.experts_of(r)
                  if e not in unsafe.get(r, {})]                         # the recorder never drives those
        P = G.Pack(combos)
        rows, cids = [], []
        for k, (r, e, (tr, L, paint)) in enumerate(combos):
            z = np.load(os.path.join(LIM, f"{r}.npz"))
            best = None if (e == "best" or "best" in unsafe.get(r, {})) else G.load_combo(r, "best")[1]
            rr = rows_for(tr, L, best, z, e, rng)
            rows += rr; cids += [k] * len(rr)
        for kind, T in (("edge", G.T_EDGE), ("fast", G.T_FAST)):
            sel = [j for j, q in enumerate(rows) if q[0] == kind]
            if not sel:
                continue
            sim_rows = [(q[0], 0.0, 0.0, q[2], q[3], q[4], q[5], q[6], q[7], 0.0) for q in (rows[j] for j in sel)]
            w, x, b = G.simulate(P, sim_rows, [cids[j] for j in sel], T, margin=G.MODEL_MARGIN[kind])
            for m, j in enumerate(sel):
                q = rows[j]
                r, e = P.names[cids[j]]
                res.append((r, e, kind, q[1], q[2], int(w[m]), float(x[m]), float(b[m])) + tuple(q[3:11]))
        print(f"  roads {g0 + 1}-{min(g0 + 3, len(roads))} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(res, columns=["road", "expert", "kind", "tag", "point", "wheels", "e_end", "dv_end", "x", "y", "th", "v",
                                    "kappa", "size", "limit", "variant"])
    base = df[df.tag == "base"].drop_duplicates(["road", "expert", "kind", "point"]).set_index(
        ["road", "expert", "kind", "point"])[["e_end", "dv_end"]]
    base.columns = ["base_e", "base_dv"]
    df = df[df.tag != "base"].join(base, on=["road", "expert", "kind", "point"])
    df["back"] = (df.e_end <= np.maximum(0.15, df.base_e + 0.05)) & (df.dv_end <= np.maximum(0.25, df.base_dv + 0.05))
    df["safe"] = (df.wheels <= 2) & df.back
    df.to_csv(os.path.join(HERE, os.environ.get("VERIFY_OUT", "recovery_verify.csv")), index=False)
    print(f"\n{len(df)} setups drawn as the recorder draws them, from the worst starts | UNSAFE {int((~df.safe).sum())} "
          f"(3+ wheels {int((df.wheels >= 3).sum())}, exits {int((df.wheels >= 4).sum())}, not back {int((~df.back).sum())})")
    print(df.groupby(["kind", "tag"]).safe.agg(["size", "mean"]).round(5).to_string())
    bad = df[~df.safe]
    if len(bad):
        print(bad.groupby(["road", "expert", "kind", "tag"]).size().sort_values(ascending=False).head(20).to_string())


if __name__ == "__main__":
    main()
