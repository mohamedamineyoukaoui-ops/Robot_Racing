"""New road SHAPES for the track looks (the operator 2026-12-06: "add also some new ones"): mixed roads (road_gen_gpu's
variety recipe, 1.0 m wide like the tracks), each a different shape from EVERY road already made (training,
validation, chains, track-likes: curvature correlation < road_gen.MAX_CORR), parts >= 2.0 m apart (room for
mini_monaco's barriers + fence on both sides of both parts); picked farthest-point among themselves, half of them
twisty (sharpest bend >= 1.0 1/m, for the mini_monaco look).
    py -3.13 project/v6/research/new_shapes.py --tries 30000 --pick 4 [--write]   -> loop_v6_nw1..
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
sys.path.insert(0, V6)
import road_gen as G  # noqa: E402
import road_gen_gpu as R  # noqa: E402

CLEAR = 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=30000)
    ap.add_argument("--pick", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    out = os.path.join(G.OUT, "gpu")
    pieces = {t: G.track_pieces(t) for t in G.TRACKS}
    P = dict(bends=[b for t in G.TRACKS for b in pieces[t]["bends"]],
             straights=[s for t in G.TRACKS for s in pieces[t]["straights"]])
    t0 = time.perf_counter()
    rs = R.run_family("mixed", P, np.arange(a.tries) + 50_000_000, R.recipe_mixed, [pieces[t]["k"] for t in G.TRACKS])
    ks = R.existing_ks(out)
    rs = [r for r in rs if r["feat"]["clear"] >= CLEAR and r["feat"]["length"] <= 70
          and all(G.max_corr(np.asarray(r["k"]), q) < G.MAX_CORR for q in ks)]
    print(f"{len(rs)} valid, distinct, clear >= {CLEAR} m in {time.perf_counter() - t0:.0f} s", flush=True)
    X = np.array([R.fvec(r["feat"]) for r in rs])
    twisty = np.array([r["feat"]["max_k"] >= 1.0 for r in rs])
    picks, d = [], np.full(len(rs), 1e9)
    while len(picks) < a.pick:
        want_twisty = len(picks) < a.pick // 2
        cand = np.where(twisty == want_twisty, d, -1.0)
        j = int(np.argmax(cand))
        if cand[j] <= 0:
            break
        if all(G.max_corr(np.asarray(rs[j]["k"]), np.asarray(p["k"])) < G.MAX_CORR for p in picks):
            picks.append(rs[j])
        d = np.minimum(d, np.linalg.norm(X - X[j], axis=1))
        d[j] = -1
    made = [(f"loop_v6_nw{i + 1}", r) for i, r in enumerate(picks)]
    json.dump([dict(name=n, seed=r["seed"], k=r["k"], p=r["p"], feat=r["feat"]) for n, r in made],
              open(os.path.join(out, "new_shapes.json"), "w"))
    for n, r in made:
        f = r["feat"]
        print(f"{n}: seed {r['seed']}, {f['length']:.1f} m, sharpest {f['max_k']:.2f}, bends {f['bends']}, "
              f"hairpins {f['hairpins']}, closest {f['clear']:.2f} m, max corr with a track {r['corr']:.2f}", flush=True)
        if a.write:
            G.write(n, G.to_sim(r["p"], r["k"]))


if __name__ == "__main__":
    main()
