"""The safety work of NEW road shapes (2026-12-06: loop_v6_nw*, the track-look roads), with each tool's own code and
rules, nothing of the other roads changed:
  1. expert audit (expert_laps_audit.laps: plain laps, 3 starts, car model): pairs with 3+ wheels over the paint moved
     in by the following margin -> added to roads/unsafe_experts.json (the recorder never drives them)
  2. recovery limits (recovery_limits_gpu, every eligible point) as part "nw0of3" -> merge(3) rewrites the per-point
     tables (roads/recovery_limits/<road>.npz) from all parts (the old roads' parts unchanged -> same tables)
  3. acceptance (recovery_verify, the recorder's worst starts) with seeds 7, 8, 9; unsafe setups -> refused points
     (add_refusals) -> merge again -> verify again, until UNSAFE 0 (at most 4 rounds, else STOP: never record)
    py -3.13 project/v6/research/nw_safety.py loop_v6_nw1 loop_v6_nw2 ...   -> research/nw_safety.log
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PY = sys.executable


def audit(roads):
    import torch
    import expert_laps_audit as A
    G = A.G
    G.Car.configure(**A.S.SIM_CAR)
    out = []
    for r in roads:
        combos = [(r, e, G.load_combo(r, e)) for e in G.experts_of(r)]
        P = G.Pack(combos)
        rows, cids, T = [], [], 0.0
        for k, (_, e, (tr, L, paint)) in enumerate(combos):
            for i0 in (0, tr.n // 3, 2 * tr.n // 3):
                rows.append((L.p[i0, 0], L.p[i0, 1], L.th[i0], L.v[i0], L.kappa[i0], i0)); cids.append(k)
            T = max(T, 3.0 * float(np.sum(tr.ds / np.maximum(L.v, 0.3))) + 1.0)
        col = lambda j: torch.as_tensor([q[j] for q in rows], dtype=G.FT)  # noqa: E731
        sim = G.Sim(P, torch.as_tensor(cids))
        w0, w1, e, dv = A.laps(sim, col(0), col(1), col(2), col(3), col(4), torch.as_tensor([q[5] for q in rows]), T)
        for m, k in enumerate(cids):
            out.append(dict(road=r, expert=combos[k][1], wheels=int(w0[m]), wheels_margin=int(w1[m]),
                            off_line=float(e[m]), over_plan=float(dv[m])))
    d = pd.DataFrame(out)
    g = d.groupby(["road", "expert"]).agg(wheels=("wheels", "max"), wheels_margin=("wheels_margin", "max"),
                                          off_line=("off_line", "max"), over_plan=("over_plan", "max")).reset_index()
    f = os.path.join(HERE, "..", "roads", "unsafe_experts.json")
    u = json.load(open(f))
    for r in roads:
        u["roads"][r] = {q.expert: dict(wheels=int(q.wheels), wheels_with_margin=int(q.wheels_margin),
                                        off_line_m=round(float(q.off_line), 2), over_plan_mps=round(float(q.over_plan), 2))
                         for _, q in g[(g.road == r) & (g.wheels_margin >= 3)].iterrows()}
    json.dump(u, open(f, "w"), indent=1)
    print("audit:", {r: sorted(u["roads"][r]) for r in roads}, flush=True)


def run(args, env=None):
    print(">", " ".join(args), flush=True)
    r = subprocess.run([PY] + args, env=dict(os.environ, **(env or {})), cwd=HERE)
    if r.returncode:
        raise SystemExit(f"STOP: {args[0]} failed ({r.returncode})")


def main():
    roads = sys.argv[1:]
    audit(roads)
    run(["recovery_limits_gpu.py", "--roads", ",".join(roads), "--part", "0/1"], dict(LIMITS_PART_NAME="nw0of3"))
    run(["recovery_limits_gpu.py", "--merge", "3"])
    for rnd in range(4):
        outs = []
        for seed in (7, 8, 9):
            o = f"recovery_verify_nw_r{rnd}_s{seed}.csv"
            run(["recovery_verify.py"], dict(VERIFY_ROADS=",".join(roads), VERIFY_SEED=str(seed), VERIFY_OUT=o))
            outs.append(os.path.join(HERE, o))
        bad = sum(int((~pd.read_csv(o).safe).sum()) for o in outs)
        print(f"round {rnd}: UNSAFE {bad}", flush=True)
        if bad == 0:
            print("NW SAFETY OK", flush=True)
            return
        run(["add_refusals.py"] + outs)
        run(["recovery_limits_gpu.py", "--merge", "3"])
    raise SystemExit("STOP: still unsafe after 4 rounds (never record these)")


if __name__ == "__main__":
    main()
