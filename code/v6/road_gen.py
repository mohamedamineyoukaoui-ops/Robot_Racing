"""v6 road generator (docs/v6/road_generation_decisions.md, method 2e + 2g): closed roads built from their CURVATURE
along the lap, one family per evaluation track, then the closest to that track's measurements is kept.

A road = a loop of pieces: straights and bends. A bend = curvature ramping up (a clothoid, at most RATE 1/m per m), a
constant part at its peak, ramping down. The pieces of a family come from its track (its bends' angles and peak
curvatures, its straights), each changed at random (+-35 % angle, +-25 % peak, straights 0.3x..1.8x) and SHUFFLED, so
the road has the track's kind of bends but not its shape. Then:
  - the turns are scaled so the loop turns exactly -360 deg (clockwise, like the 5 tracks);
  - the straights' lengths and the bends' peaks are adjusted (least squares) so it closes (end = start) at the
    family's length;
  - checks: closes, never crosses, two road parts >= MIN_CLEAR m apart (centre to centre), |curvature| <= K_CAP (the
    road strip folds above 1.6), fits in MAX_SIZE m;
  - score = distance of its measurements to the track's (length, mean / p90 / max curvature, left / right share,
    bends, hairpins, biggest bend, longest straight, closest approach); the best of N_TRY per family is kept, provided
    its curvature profile is not the track's (max circular correlation, also mirrored, < MAX_CORR).

    py -3.13 project/v6/road_gen.py                 -> project/v6/roads/ (candidates json, figures)
    py -3.13 project/v6/road_gen.py --write         -> also simdata/loops/loop_v6_<family>.txt, nodes, geometry
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
OUT = os.path.join(HERE, "roads")
TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]
SHORT = {"roboracingleague_1": "rrl", "generated_track": "gtrack", "warren": "warren", "warehouse": "warehouse",
         "mini_monaco": "monaco"}
DS = 0.05                     # m, construction step (resampled to 0.25 m = 2 world units for the simulator)
RATE = 2.5                    # 1/m per m: steepest curvature ramp (the tracks: 1.0 .. 2.7)
K_CAP = 1.45                  # 1/m: sharpest centre-line bend (tracks up to 1.43; strip folds above 1.6)
MIN_CLEAR = 1.3               # m centre to centre between road parts (overlap below ~1.25; tracks down to 1.13)
MAX_SIZE = 22.0               # m footprint
N_TRY = 4000                  # candidates per family
HARD = {"roboracingleague_1": 6, "mini_monaco": 6}   # x more candidates: only ~4-5 % pass the checks (tight shapes)
MAX_CORR = 0.75
SCALE, STEP_W, OFFSET = 8.0, 2.0, 0.26   # world units per m; node spacing (world); nodes in the right lane (loops.py)


# ---------------------------------------------------------------- measurements (same as for the tracks)
def runs_of(mask):
    out, cnt = [], 0
    for v in mask:
        if v:
            cnt += 1
        elif cnt:
            out.append(cnt); cnt = 0
    if cnt:
        out.append(cnt)
    if len(out) > 1 and mask[0] and mask[-1]:
        out[0] += out.pop()
    return np.array(out)


def features(c, k, ds):
    a = np.abs(k)
    st = runs_of(a < 0.1) * ds
    idx = np.flatnonzero(np.diff(np.r_[0, (a > 0.3).astype(int), 0]))
    ang = [abs(np.sum(k[s:e]) * ds) * 180 / np.pi for s, e in zip(idx[::2], idx[1::2])]
    step = max(1, int(round(0.25 / ds)))
    sub = c[::step]
    d = np.hypot(*(sub[:, None] - sub[None]).transpose(2, 0, 1))
    m = len(sub)
    g = np.abs(np.arange(m)[:, None] - np.arange(m)[None])
    g = np.minimum(g, m - g) * ds * step
    ext = c.max(0) - c.min(0)
    return dict(length=len(k) * ds, mean_k=float(a.mean()), p90_k=float(np.percentile(a, 90)), max_k=float(a.max()),
                left=float(np.mean(k > 0.1)), right=float(np.mean(k < -0.1)), bends=len(ang),
                biggest=float(max(ang) if ang else 0.0), hairpins=int(sum(x >= 150 for x in ang)),
                straight=float(st.max() if len(st) else 0.0), clear=float(d[g > 3.0].min()),
                size=float(ext.max()), size_min=float(ext.min()))


WEIGHTS = dict(length=(0.08, "rel"), mean_k=(0.12, "rel"), p90_k=(0.12, "rel"), max_k=(0.10, "rel"),
               left=(0.06, "abs"), right=(0.06, "abs"), bends=(1.0, "abs"), biggest=(25.0, "abs"),
               hairpins=(0.5, "abs"), straight=(0.25, "rel"), clear=(0.25, "rel"))


def score(f, t):
    s = 0.0
    for key, (w, kind) in WEIGHTS.items():
        d = (f[key] - t[key]) / (t[key] if kind == "rel" else 1.0)
        s += (d / w) ** 2
    return float(np.sqrt(s / len(WEIGHTS)))


# ---------------------------------------------------------------- the tracks' pieces
def track_pieces(name):
    import sim_drive as S
    tr = S.load_track(name)
    k = np.asarray(tr.kappa)
    L = tr.length
    ds = L / len(k)
    i0 = np.argmin(np.convolve(np.abs(np.r_[k, k[:20]]), np.ones(20), "valid")[:len(k)])
    k = np.roll(k, -i0)
    sgn = np.where(np.abs(k) < 0.15, 0, np.sign(k))
    bends, straights, s = [], [], 0
    for j in range(1, len(k) + 1):
        if j == len(k) or sgn[j] != sgn[s]:
            seg = k[s:j]
            ang = float(np.sum(seg) * ds)
            if sgn[s] == 0 or abs(np.degrees(ang)) < 20:                 # small wiggles count as straight
                straights.append((j - s) * ds)
            else:
                bends.append((ang, float(np.abs(seg).max())))
            s = j
    c = np.asarray(tr.c)
    return dict(bends=bends, straights=straights, length=L, k=np.asarray(tr.kappa), ds=ds,
                feat=features(c, np.asarray(tr.kappa), ds))


# ---------------------------------------------------------------- building a road
N_SUB = 24                    # samples per straight, per ramp, per constant part: a FIXED count whose spacing stretches
                              # with the piece's length, so the road changes smoothly with every setting (the closing
                              # solver needs that)


def bend_parts(ang, peak):
    """one bend turning `ang` rad (signed), peak |curvature| `peak`: (ramp length, constant length, peak, sign)"""
    A = abs(ang)
    peak = min(peak, np.sqrt(A * RATE))                                  # small bends: ramps only (triangle)
    ramp = peak / RATE
    return ramp, max(A - peak * ramp, 0.0) / peak, peak, np.sign(ang)


def assemble(straights, bends):
    """-> step lengths h (m) and curvature k at each step's middle; then positions. Exactly one clockwise turn."""
    u = (np.arange(N_SUB) + 0.5) / N_SUB
    hs, ks = [], []
    for st, (ang, pk) in zip(straights, bends):
        ramp, flat, peak, sg = bend_parts(ang, pk)
        hs += [np.full(N_SUB, st / N_SUB), np.full(N_SUB, ramp / N_SUB), np.full(N_SUB, flat / N_SUB),
               np.full(N_SUB, ramp / N_SUB)]
        ks += [np.zeros(N_SUB), sg * peak * u, np.full(N_SUB, sg * peak), sg * peak * u[::-1]]
    h, k = np.concatenate(hs), np.concatenate(ks)
    k *= -2 * np.pi / np.sum(k * h)
    th = np.cumsum(k * h) - k * h / 2
    p = np.vstack([[0.0, 0.0], (np.c_[np.cos(th), np.sin(th)] * h[:, None]).cumsum(0)])
    return h, k, p


def uniform(h, k, p):
    """resample to DS steps: curvature and points (the last point = the first: dropped)"""
    s = np.r_[0, np.cumsum(h)]
    L = s[-1]
    n = int(round(L / DS))
    t = np.arange(n) * (L / n)
    sm = s[:-1] + h / 2
    ku = np.interp(t + L / n / 2, sm, k)
    pu = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]
    return ku, pu, L / n


def close_road(straights, bends, L_target):
    from scipy.optimize import least_squares
    n = len(straights)
    x0 = np.r_[np.log(straights), np.zeros(n)]

    def build(x):
        st = np.exp(x[:n])
        bd = [(a, min(pk * np.exp(x[n + i]), K_CAP)) for i, (a, pk) in enumerate(bends)]
        return assemble(st, bd)

    def res(x):
        h, k, p = build(x)
        return np.r_[(p[-1] - p[0]) * 20.0, (h.sum() - L_target) * 2.0, (x - x0) * 0.3]

    r = least_squares(res, x0, bounds=(np.r_[np.full(n, np.log(0.15)), np.full(n, -0.4)],
                                       np.r_[np.full(n, np.log(20.0)), np.full(n, 0.4)]), max_nfev=300)
    h, k, p = build(r.x)
    gap = float(np.hypot(*(p[-1] - p[0])))
    p[1:] -= np.linspace(0, 1, len(p) - 1)[:, None] * (p[-1] - p[0])  # the last mm of gap spread along the lap
    ku, pu, _ = uniform(h, k, p)
    return ku, pu, gap, abs(h.sum() - L_target)


def f_ds(p):
    q = np.vstack([p, p[:1]])
    return float(np.hypot(*np.diff(q, axis=0).T).mean())


def max_corr(k1, k2, n=512):
    a = np.interp(np.linspace(0, 1, n, endpoint=False), np.linspace(0, 1, len(k1), endpoint=False), k1)
    best = 0.0
    for b in (k2, -k2[::-1]):                                            # the track, and the track driven mirrored
        b = np.interp(np.linspace(0, 1, n, endpoint=False), np.linspace(0, 1, len(b), endpoint=False), b)
        a0, b0 = a - a.mean(), b - b.mean()
        cc = np.real(np.fft.ifft(np.fft.fft(a0) * np.conj(np.fft.fft(b0)))) / (np.linalg.norm(a0) * np.linalg.norm(b0))
        best = max(best, float(cc.max()))
    return best


def recipe(seed, P):
    """the random pieces of one candidate: straights, bends (angle rad, peak 1/m), target length"""
    rng = np.random.default_rng(seed)
    bends = [(a * rng.uniform(0.65, 1.35), pk * rng.uniform(0.75, 1.25)) for a, pk in P["bends"]]
    if rng.random() < 0.5 and len(bends) > 2:                            # one bend more or less
        if rng.random() < 0.5:
            bends.pop(rng.integers(len(bends)))
        else:
            bends.insert(rng.integers(len(bends)), bends[rng.integers(len(bends))])
    order = rng.permutation(len(bends))
    bends = [bends[i] for i in order]
    pool = np.array(P["straights"])
    straights = rng.choice(pool, len(bends)) * rng.uniform(0.3, 1.8, len(bends)) + 0.15
    L_t = P["length"] * rng.uniform(0.9, 1.1)
    return list(straights), bends, L_t


def candidate(args):
    fam, seed, P = args
    straights, bends, L_t = recipe(seed, P)
    try:
        k, p, gap, dl = close_road(straights, bends, L_t)
    except Exception:
        return None
    if gap > 0.02 or dl > 0.5 or np.abs(k).max() > K_CAP + 1e-6:
        return None
    f = features(p, k, f_ds(p))
    if f["clear"] < MIN_CLEAR or f["size"] > MAX_SIZE:
        return None
    corr = max_corr(k, P["k"])
    if corr > MAX_CORR:
        return None
    return dict(family=fam, seed=int(seed), score=score(f, P["feat"]), corr=corr, feat=f, k=k.tolist(),
                p=p.tolist())


# ---------------------------------------------------------------- outputs
def to_sim(p, k):
    """centre line (m) -> the simulator's points: right-lane nodes (OFFSET right of the centre), every 2 world units,
    first node at (50, 50) heading +z, start in the middle of the longest straight"""
    a = np.abs(np.asarray(k))
    st = a < 0.1
    best, cur, end = 0, 0, 0
    for i, v in enumerate(np.r_[st, st]):
        cur = cur + 1 if v else 0
        if cur > best and cur <= len(st):
            best, end = cur, i
    start = (end - best // 2) % len(st)
    p = np.roll(np.asarray(p), -start, 0)
    q = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    n = int(round(s[-1] / (STEP_W / SCALE)))
    t = np.linspace(0, s[-1], n, endpoint=False)
    c = np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]
    tan = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    tan /= np.hypot(*tan.T)[:, None]
    left = np.c_[-tan[:, 1], tan[:, 0]]
    nodes = c - OFFSET * left                                            # right lane
    rot = np.pi / 2 - np.arctan2(tan[0, 1], tan[0, 0])                   # first tangent -> +z
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    w = (nodes - nodes[0]) @ R.T * SCALE + np.array([50.0, 50.0])
    return w


def write(name, w):
    import loops
    os.makedirs(loops.LOOPS, exist_ok=True)
    with open(os.path.join(loops.LOOPS, f"{name}.txt"), "w", newline="\n") as f:
        for x, z in np.vstack([w, w[:1]]):
            f.write(f"{x:.3f},0.600,{z:.3f}\n")                          # the loader subtracts 0.1 from y
    np.savez(os.path.join(loops.DATA, f"nodes_{name}.npz"), nodes=w / SCALE)
    loops.register(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=N_TRY)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pieces = {t: track_pieces(t) for t in TRACKS}
    jobs = []
    for fam, P in pieces.items():
        Pj = dict(bends=P["bends"], straights=P["straights"], length=P["length"], k=P["k"], feat=P["feat"])
        n = a.tries * HARD.get(fam, 1)
        jobs += [(fam, 1_000_000 * (TRACKS.index(fam) + 1) + i, Pj) for i in range(n)]   # own seeds per family
    with Pool(12) as pool:
        res = [r for r in pool.imap_unordered(candidate, jobs, chunksize=20) if r is not None]
    best = {}
    summary = {}
    for fam in TRACKS:
        rs = sorted([r for r in res if r["family"] == fam], key=lambda r: r["score"])
        summary[fam] = dict(valid=len(rs), tries=a.tries * HARD.get(fam, 1), track=pieces[fam]["feat"],
                            top=[dict(seed=r["seed"], score=round(r["score"], 3), corr=round(r["corr"], 2),
                                      feat={k: round(v, 3) for k, v in r["feat"].items()}) for r in rs[:10]])
        if rs:
            best[fam] = rs[0]
        print(f"{fam}: {len(rs)} valid of {a.tries * HARD.get(fam, 1)}; best score {rs[0]['score']:.2f} (seed {rs[0]['seed']}, "
              f"corr {rs[0]['corr']:.2f})" if rs else f"{fam}: none valid", flush=True)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    json.dump({f: dict(seed=r["seed"], k=r["k"], p=r["p"]) for f, r in best.items()},
              open(os.path.join(OUT, "best.json"), "w"))
    if a.write:
        for fam, r in best.items():
            name = f"loop_v6_{SHORT[fam]}"
            write(name, to_sim(r["p"], r["k"]))
            print("written", name, flush=True)


if __name__ == "__main__":
    main()
