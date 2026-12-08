"""road_gen.py on the GPU: the SAME roads (same random recipes per seed, same construction, same objective, same checks
and score), but thousands of candidates are closed at once: a batched Levenberg-Marquardt solve in PyTorch (Jacobian
by forward-mode autodiff), and the spacing checks run batched on the GPU. Only the survivors go back to the CPU for
the exact measurements, the correlation check and the score (road_gen.features / max_corr / score).

Differences from road_gen.py (CPU), all small:
  - solver: projected Levenberg-Marquardt instead of scipy's trust-region-reflective (same residuals, same bounds);
  - the survivors are resampled to M_GPU points per lap instead of 0.05 m steps (~0.04-0.06 m on 28-69 m roads).
`--compare N` closes the first N seeds of each family both ways and prints the differences.

    py -3.13 project/v6/road_gen_gpu.py --tries 4000 [--write]
    py -3.13 project/v6/road_gen_gpu.py --compare 200
    py -3.13 project/v6/road_gen_gpu.py --mixed 20000 --pick 5 [--write]   -> loop_v6_mix1..5 (variety roads)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.func import jacfwd, vmap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import road_gen as G  # noqa: E402

DEV = torch.device("cuda")
DT = torch.float64
BATCH = 2048
M_GPU = 1200                  # uniform points per lap for the checks (0.024-0.06 m)
LM_ITERS = 200
LO = np.log(0.15), -0.4       # bounds as road_gen.close_road: log straight, log peak factor
HI = np.log(20.0), 0.4


# ---------------------------------------------------------------- one candidate, written for vmap / jacfwd
def assemble_one(x, st0_mask, ang, pk, nmax):
    """x (2n): log straights, log peak factors. Pieces beyond the candidate's count are masked (zero length)."""
    u = (torch.arange(G.N_SUB, dtype=DT, device=x.device) + 0.5) / G.N_SUB
    st = torch.exp(x[:nmax]) * st0_mask
    peak = torch.minimum(pk * torch.exp(x[nmax:]), torch.tensor(G.K_CAP, dtype=DT, device=x.device))
    A = ang.abs()
    peak = torch.minimum(peak, torch.sqrt(A * G.RATE + 1e-18))
    has = A > 0
    peak_s = torch.where(has, peak, torch.ones_like(peak))
    ramp = torch.where(has, peak / G.RATE, torch.zeros_like(peak))
    flat = torch.where(has, torch.clamp(A - peak_s * ramp, min=0.0) / peak_s, torch.zeros_like(peak))
    sg = torch.sign(ang)
    one = torch.ones(G.N_SUB, dtype=DT, device=x.device)
    h = torch.stack([st[:, None] * one, ramp[:, None] * one, flat[:, None] * one, ramp[:, None] * one], 1) / G.N_SUB
    k = torch.stack([0 * peak[:, None] * one, (sg * peak)[:, None] * u, (sg * peak)[:, None] * one,
                     (sg * peak)[:, None] * u.flip(0)], 1)
    h, k = h.reshape(-1), k.reshape(-1)
    k = k * (-2 * np.pi / torch.sum(k * h))
    th = torch.cumsum(k * h, 0) - k * h / 2
    p = torch.cumsum(torch.stack([torch.cos(th) * h, torch.sin(th) * h], 1), 0)
    return h, k, p


def residual_one(x, x0, st0_mask, ang, pk, L_t, nmax):
    h, k, p = assemble_one(x, st0_mask, ang, pk, nmax)
    m = torch.cat([st0_mask, (ang != 0).to(DT)])
    return torch.cat([p[-1] * 20.0, ((h.sum() - L_t) * 2.0)[None], (x - x0) * 0.3 * m])


def close_batch(st, ang, pk, L_t, nmax):
    """st, ang, pk (B, nmax) padded with 0; L_t (B,). Returns closed h, k, p and gap / length error per candidate."""
    st0_mask = (st > 0).to(DT)
    x0 = torch.cat([torch.log(torch.where(st > 0, st, torch.ones_like(st))), torch.zeros_like(pk)], 1)
    lo = torch.tensor([LO[0]] * nmax + [LO[1]] * nmax, dtype=DT, device=DEV)
    hi = torch.tensor([HI[0]] * nmax + [HI[1]] * nmax, dtype=DT, device=DEV)
    res = vmap(lambda x, a, b, c, d, e: residual_one(x, a, b, c, d, e, nmax))
    jac = vmap(jacfwd(lambda x, a, b, c, d, e: residual_one(x, a, b, c, d, e, nmax)))
    args = (x0, st0_mask, ang, pk, L_t)
    x = x0.clone()
    r = res(x, *args)
    cost = (r ** 2).sum(1)
    lam = torch.full_like(cost, 1e-2)
    eye = torch.eye(2 * nmax, dtype=DT, device=DEV)
    for _ in range(LM_ITERS):
        J = jac(x, *args)
        JtJ = J.transpose(1, 2) @ J
        g = (J.transpose(1, 2) @ r[..., None])[..., 0]
        A = JtJ + lam[:, None, None] * (torch.diagonal(JtJ, dim1=1, dim2=2)[:, :, None] * eye + eye)
        dx = -torch.linalg.solve(A, g)
        xn = torch.clamp(x + dx, lo, hi)
        rn = res(xn, *args)
        cn = (rn ** 2).sum(1)
        ok = cn < cost
        x = torch.where(ok[:, None], xn, x)
        r = torch.where(ok[:, None], rn, r)
        cost = torch.where(ok, cn, cost)
        lam = torch.where(ok, lam / 3, lam * 4).clamp(1e-9, 1e9)
    h, k, p = vmap(lambda x, b, c, d: assemble_one(x, b, c, d, nmax))(x, st0_mask, ang, pk)
    gap = torch.linalg.norm(p[:, -1], dim=1)
    dl = (h.sum(1) - L_t).abs()
    return h, k, p, gap, dl


def uniform_batch(h, k, p):
    """(B, S) steps -> (B, M_GPU) uniform points and curvature; the closing gap spread along the lap (as road_gen)"""
    B, S = h.shape
    p0 = torch.cat([torch.zeros(B, 1, 2, dtype=DT, device=DEV), p], 1)            # S+1 points, last ~ first
    w = torch.linspace(0, 1, S + 1, dtype=DT, device=DEV)
    p0 = p0 - w[None, :, None] * p0[:, -1:, :]
    s = torch.cat([torch.zeros(B, 1, dtype=DT, device=DEV), torch.cumsum(h, 1)], 1)
    L = s[:, -1:]
    t = torch.arange(M_GPU, dtype=DT, device=DEV)[None] * (L / M_GPU)

    def interp(tq, xs, ys):
        i = torch.searchsorted(xs.contiguous(), tq.contiguous()).clamp(1, xs.shape[1] - 1)
        x0, x1 = xs.gather(1, i - 1), xs.gather(1, i)
        y0, y1 = ys.gather(1, i - 1), ys.gather(1, i)
        f = ((tq - x0) / (x1 - x0).clamp(min=1e-12)).clamp(0, 1)
        return y0 + f * (y1 - y0)

    px = interp(t, s, p0[..., 0])
    py = interp(t, s, p0[..., 1])
    sm = s[:, :-1] + h / 2
    order = torch.argsort(sm, 1)
    ku = interp(t + L / M_GPU / 2, sm.gather(1, order), k.gather(1, order))
    return torch.stack([px, py], 2), ku, L[:, 0] / M_GPU


def gpu_checks(pu, ku, ds):
    """the cheap rejections on the GPU: curvature cap, footprint, closest approach (on a coarser subsample)"""
    sub = pu[:, ::4]
    m = sub.shape[1]
    i = torch.arange(m, device=DEV)
    g0 = (i[:, None] - i[None]).abs()
    g0 = torch.minimum(g0, m - g0)[None]
    clear = []
    for c in range(0, len(sub), 256):                                   # in chunks: the simulator shares the GPU
        d = torch.cdist(sub[c:c + 256], sub[c:c + 256])
        g = g0 * (ds[c:c + 256, None, None] * 4)
        clear.append(torch.where(g > 3.0, d, torch.full_like(d, 1e9)).amin((1, 2)))
    clear = torch.cat(clear)
    ext = pu.amax(1) - pu.amin(1)
    return ku.abs().amax(1), ext.amax(1), clear


# ---------------------------------------------------------------- families
def recipe_mixed(seed, P):
    """a 'mixed' road: 3..11 bends drawn from ALL 5 tracks' bends, straights from all their straights, wider changes;
    its turns must add up to roughly one clockwise turn (-200 .. -560 deg) before the exact scaling"""
    rng = np.random.default_rng(seed)
    for _ in range(100):
        nb = int(rng.integers(3, 12))
        idx = rng.integers(len(P["bends"]), size=nb)
        bends = [(P["bends"][i][0] * rng.uniform(0.6, 1.4), P["bends"][i][1] * rng.uniform(0.7, 1.3)) for i in idx]
        if -560 <= np.degrees(sum(a for a, _ in bends)) <= -200:
            break
    straights = rng.choice(np.array(P["straights"]), nb) * rng.uniform(0.3, 2.0, nb) + 0.15
    natural = straights.sum() + sum(abs(a) / min(pk, G.K_CAP) + min(pk, G.K_CAP) / G.RATE for a, pk in bends)
    return list(straights), bends, float(np.clip(natural * rng.uniform(0.9, 1.1), 28.0, 80.0))


def recipe_chain(seed, P):
    """consecutive sharp turns (roboracingleague_1's kind): 7..11 of its bends, peaks kept high (x1.0..1.2, capped),
    angles +-25 %, short straights only (its straights x0.2..0.9)"""
    rng = np.random.default_rng(seed)
    for _ in range(100):
        nb = int(rng.integers(7, 12))
        idx = rng.integers(len(P["bends"]), size=nb)
        bends = [(P["bends"][i][0] * rng.uniform(0.75, 1.25), min(P["bends"][i][1] * rng.uniform(1.0, 1.2), G.K_CAP))
                 for i in idx]
        if -500 <= np.degrees(sum(a for a, _ in bends)) <= -250:
            break
    order = rng.permutation(nb)
    bends = [bends[i] for i in order]
    straights = rng.choice(np.array(P["straights"]), nb) * rng.uniform(0.2, 0.9, nb) + 0.15
    natural = straights.sum() + sum(abs(a) / pk + pk / G.RATE for a, pk in bends)
    return list(straights), bends, float(natural * rng.uniform(0.95, 1.05))


SHOULDER = 0.128              # m from a white line's centre to the strip edge (generated_road's)


def width_fn_for(kind):
    """road width between the lines and shoulder per candidate (seeded): tight chains 1.0 m on a narrow strip (0.06 m
    shoulders: parts 1.15 m apart without the strips overlapping), warehouse-like 1.6 m (as warehouse), others 1.0 m
    in 6 of 10, else 1.2 / 1.4 / 1.6 / 1.8 m"""
    def f(seed):
        if kind == "tight":
            return 1.0, 0.06
        if kind == "warehouse":
            return 1.6, SHOULDER
        rng = np.random.default_rng(seed + 424242)
        return float(rng.choice([1.0] * 6 + [1.2, 1.4, 1.6, 1.8])), SHOULDER
    return f


def needed_clear(road_w, shoulder):
    """centre-to-centre room two road parts need: both strips + 3 cm, at least 1.15 m"""
    return max(1.15, road_w + 2 * shoulder + 0.03)


def run_family(fam, P, seeds, recipe_fn=None, ref_ks=None, width_fn=None):
    recipe_fn = recipe_fn or G.recipe
    ref_ks = ref_ks if ref_ks is not None else [P["k"]]
    recs = [recipe_fn(int(sd), P) for sd in seeds]
    widths = [width_fn(int(sd)) if width_fn else (1.0, SHOULDER) for sd in seeds]
    need_all = np.array([needed_clear(*w) if width_fn else G.MIN_CLEAR for w in widths])
    nmax = max(len(b) for _, b, _ in recs)
    out = []
    batch = max(128, int(BATCH * 6 / max(nmax, 6)))                    # solve memory grows with the piece count
    for c0 in range(0, len(recs), batch):
        chunk = recs[c0:c0 + batch]
        sd = seeds[c0:c0 + batch]
        B = len(chunk)
        st = np.zeros((B, nmax)); ang = np.zeros((B, nmax)); pk = np.zeros((B, nmax))
        for j, (s_, b_, _) in enumerate(chunk):
            st[j, :len(s_)] = s_
            ang[j, :len(b_)] = [a for a, _ in b_]
            pk[j, :len(b_)] = [q for _, q in b_]
        Lt = np.array([l for _, _, l in chunk])
        T = lambda a: torch.tensor(a, dtype=DT, device=DEV)  # noqa: E731
        h, k, p, gap, dl = close_batch(T(st), T(ang), T(pk), T(Lt), nmax)
        pu, ku, ds = uniform_batch(h, k, p)
        kmax, size, clear = gpu_checks(pu, ku, ds)
        need = T(need_all[c0:c0 + batch])
        ok = (gap <= 0.02) & (dl <= 0.5) & (kmax <= G.K_CAP + 1e-6) & (size <= G.MAX_SIZE) & (clear >= need - 0.05)
        idx = torch.nonzero(ok)[:, 0].cpu().numpy()
        pu_c, ku_c = pu[ok].cpu().numpy(), ku[ok].cpu().numpy()
        for j, i in enumerate(idx):
            pp, kk = pu_c[j], ku_c[j]
            f = G.features(pp, kk, G.f_ds(pp))
            if f["clear"] < need_all[c0 + i] or f["size"] > G.MAX_SIZE:
                continue
            corr = max(G.max_corr(kk, rk) for rk in ref_ks)
            if corr > G.MAX_CORR:
                continue
            rw, sh = widths[c0 + i]
            out.append(dict(family=fam, seed=int(sd[i]), score=G.score(f, P["feat"]) if "feat" in P else 0.0,
                            corr=corr, feat=f, road_w=rw, shoulder=sh,
                            k=kk.tolist(), p=pp.tolist()))
    return out


def compare(n):
    """the same seeds closed on the CPU (road_gen) and on the GPU: closing error and measurement differences"""
    pieces = {t: G.track_pieces(t) for t in G.TRACKS}
    for fam in G.TRACKS:
        P = pieces[fam]
        seeds = np.arange(n) + 1_000_000 * (G.TRACKS.index(fam) + 1)
        recs = [G.recipe(int(s), P) for s in seeds]
        t0 = time.perf_counter()
        cpu = []
        for st, b, L in recs:
            k, pp, gap, dl = G.close_road(st, b, L)
            cpu.append((gap, dl, G.features(pp, k, G.f_ds(pp)), np.abs(k).max()))
        tc = time.perf_counter() - t0
        nmax = max(len(b) for _, b, _ in recs)
        st = np.zeros((n, nmax)); ang = np.zeros((n, nmax)); pk = np.zeros((n, nmax))
        for j, (s_, b_, _) in enumerate(recs):
            st[j, :len(s_)] = s_; ang[j, :len(b_)] = [a for a, _ in b_]; pk[j, :len(b_)] = [q for _, q in b_]
        T = lambda a: torch.tensor(a, dtype=DT, device=DEV)  # noqa: E731
        torch.cuda.synchronize(); t0 = time.perf_counter()
        h, k, p, gap, dl = close_batch(T(st), T(ang), T(pk), T(np.array([l for _, _, l in recs])), nmax)
        pu, ku, ds = uniform_batch(h, k, p)
        torch.cuda.synchronize(); tg = time.perf_counter() - t0
        pu, ku, gap, dl = pu.cpu().numpy(), ku.cpu().numpy(), gap.cpu().numpy(), dl.cpu().numpy()
        both, dfeat = 0, {key: [] for key in ("length", "mean_k", "max_k", "straight", "clear")}
        for j in range(n):
            cg, cd, cf, _ = cpu[j]
            c_ok, g_ok = cg <= 0.02 and cd <= 0.5, gap[j] <= 0.02 and dl[j] <= 0.5
            if c_ok and g_ok:
                both += 1
                gf = G.features(pu[j], ku[j], G.f_ds(pu[j]))
                for key in dfeat:
                    dfeat[key].append(abs(gf[key] - cf[key]))
        c_ok = sum(c[0] <= 0.02 and c[1] <= 0.5 for c in cpu)
        g_ok = int(np.sum((gap <= 0.02) & (dl <= 0.5)))
        print(f"{fam}: closed CPU {c_ok}/{n} ({tc:.1f} s), GPU {g_ok}/{n} ({tg:.1f} s); on the {both} closed by both, "
              "median / max |difference|: " + ", ".join(f"{key} {np.median(v):.3f}/{np.max(v):.3f}"
                                                       for key, v in dfeat.items() if v), flush=True)


FEAT_SCALE = dict(length=70.0, mean_k=0.5, max_k=1.45, left=1.0, right=1.0, bends=10.0, biggest=250.0, hairpins=4.0,
                  straight=14.0, clear=3.0)


def fvec(f):
    return np.array([f[k] / s for k, s in FEAT_SCALE.items()])


def mixed(n_try, n_pick, out_dir, write, start=1, seed0=9_000_000):
    """the 'variety' roads: valid mixed roads, then the n_pick most different (farthest-point on the measurements)
    from each other and from the 5 track-like roads already made (out_dir/best.json)"""
    pieces = {t: G.track_pieces(t) for t in G.TRACKS}
    P = dict(bends=[b for t in G.TRACKS for b in pieces[t]["bends"]],
             straights=[s for t in G.TRACKS for s in pieces[t]["straights"]])
    seeds = np.arange(n_try) + seed0
    t0 = time.perf_counter()
    rs = run_family("mixed", P, seeds, recipe_mixed, [pieces[t]["k"] for t in G.TRACKS])
    print(f"mixed: {len(rs)} valid of {n_try} in {time.perf_counter() - t0:.0f} s", flush=True)
    close = list(json.load(open(os.path.join(out_dir, "best.json"))).values())
    for extra in ("mixed.json", "chain.json"):                          # roads already made: stay away from them
        f = os.path.join(out_dir, extra)
        if start > 1 and os.path.exists(f):
            close += json.load(open(f))
    ref = []
    for r in close:
        p, k = np.asarray(r["p"]), np.asarray(r["k"])
        ref.append(fvec(G.features(p, k, G.f_ds(p))))
    ref = np.array(ref)
    X = np.array([fvec(r["feat"]) for r in rs])
    d = np.linalg.norm(X[:, None] - ref[None], axis=2).min(1)
    picks = []
    for _ in range(n_pick):
        j = int(np.argmax(d))
        picks.append(rs[j])
        d = np.minimum(d, np.linalg.norm(X - X[j], axis=1))
    json.dump([dict(seed=r["seed"], k=r["k"], p=r["p"], feat=r["feat"], corr=r["corr"]) for r in picks],
              open(os.path.join(out_dir, "mixed.json" if start == 1 else f"mixed_from{start}.json"), "w"))
    for i, r in enumerate(picks, start - 1):
        f = r["feat"]
        print(f"loop_v6_mix{i + 1}: seed {r['seed']}, {f['length']:.1f} m, mean |k| {f['mean_k']:.2f}, sharpest "
              f"{f['max_k']:.2f}, bends {f['bends']}, hairpins {f['hairpins']}, longest straight {f['straight']:.1f} m, "
              f"closest {f['clear']:.2f} m, max corr with a track {r['corr']:.2f}", flush=True)
        if write:
            G.write(f"loop_v6_mix{i + 1}", G.to_sim(r["p"], r["k"]))


N_CHAIN = 3


def chain(n_try, out_dir, write):
    """one road of consecutive sharp turns: valid chains with sharpest >= 1.3 and mean |curvature| >= 0.5, the
    closest to roboracingleague_1's measurements"""
    P = G.track_pieces("roboracingleague_1")
    seeds = np.arange(n_try) + 8_000_000
    t0 = time.perf_counter()
    rs = run_family("chain", P, seeds, recipe_chain)
    sharp = sorted([r for r in rs if r["feat"]["max_k"] >= 1.3 and r["feat"]["mean_k"] >= 0.5],
                   key=lambda r: r["score"])
    print(f"chain: {len(rs)} valid of {n_try}, {len(sharp)} sharp enough, in {time.perf_counter() - t0:.0f} s",
          flush=True)
    picks = []                                                           # the best N_CHAIN, each a different shape
    for r in sharp:                                                      # from the ones already kept
        if all(G.max_corr(np.asarray(r["k"]), np.asarray(q["k"])) < G.MAX_CORR for q in picks):
            picks.append(r)
        if len(picks) == N_CHAIN:
            break
    json.dump([dict(seed=r["seed"], k=r["k"], p=r["p"], feat=r["feat"], corr=r["corr"]) for r in picks],
              open(os.path.join(out_dir, "chain.json"), "w"))
    for i, r in enumerate(picks):
        f = r["feat"]
        print(f"loop_v6_chain{i + 1}: seed {r['seed']}, score {r['score']:.2f}, {f['length']:.1f} m, mean |k| "
              f"{f['mean_k']:.2f}, sharpest {f['max_k']:.2f}, bends {f['bends']}, hairpins {f['hairpins']}, longest "
              f"straight {f['straight']:.1f} m, closest {f['clear']:.2f} m, corr {r['corr']:.2f}", flush=True)
        if write:
            G.write(f"loop_v6_chain{i + 1}", G.to_sim(r["p"], r["k"]))


def existing_ks(out_dir):
    """curvature profiles of every road already made (to stay a different shape)"""
    ks = []
    for f in ("best.json", "mixed.json", "mixed_from6.json", "chain.json", "more.json"):
        p = os.path.join(out_dir, f)
        if os.path.exists(p):
            d = json.load(open(p))
            ks += [np.asarray(r["k"]) for r in (d.values() if isinstance(d, dict) else d)]
    return ks


def write_road(name, r):
    G.write(name, G.to_sim(r["p"], r["k"]))
    json.dump(dict(road_w=r["road_w"], shoulder=r["shoulder"], seed=r["seed"], family=r["family"]),
              open(os.path.join(G.DRIVER, "simdata", "loops", f"{name}.road.json"), "w"), indent=1)


def more(a):
    """v6, second batch: per evaluation-track family a.per_family more roads (warehouse-like at 1.6 m), a.tight tight
    chains (roboracingleague_1's kind, parts down to 1.15 m), a.more_mixed variety roads (farthest-point); widths
    per width_fn_for; every road a different shape from every road already made (curvature correlation < MAX_CORR)"""
    os.makedirs(a.out, exist_ok=True)
    pieces = {t: G.track_pieces(t) for t in G.TRACKS}
    ks = existing_ks(a.out)
    made = []

    def distinct(r, picked):
        k = np.asarray(r["k"])
        return all(G.max_corr(k, q) < G.MAX_CORR for q in ks + [np.asarray(x["k"]) for x in picked])

    for fam in G.TRACKS:                                                 # track-like
        t0 = time.perf_counter()
        n = a.tries * G.HARD.get(fam, 1)
        seeds = np.arange(n) + 20_000_000 + 1_000_000 * G.TRACKS.index(fam)
        wf = width_fn_for("warehouse" if fam == "warehouse" else "track")
        rs = sorted(run_family(fam, pieces[fam], seeds, width_fn=wf), key=lambda r: r["score"])
        picks = []
        for r in rs:
            if distinct(r, picks):
                picks.append(r)
            if len(picks) == a.per_family:
                break
        print(f"{fam}: {len(rs)} valid of {n} in {time.perf_counter() - t0:.0f} s, kept {len(picks)}", flush=True)
        for i, r in enumerate(picks, 2):
            made.append((f"loop_v6_{G.SHORT[fam]}{i}", r))
        ks += [np.asarray(r["k"]) for r in picks]
    t0 = time.perf_counter()                                             # tight chains
    P = pieces["roboracingleague_1"]
    rs = run_family("tight", P, np.arange(a.tight_tries) + 30_000_000, recipe_chain, width_fn=width_fn_for("tight"))
    sharp = sorted([r for r in rs if r["feat"]["max_k"] >= 1.2 and r["feat"]["mean_k"] >= 0.45],
                   key=lambda r: r["score"])
    picks = []
    for r in sharp:
        if distinct(r, picks):
            picks.append(r)
        if len(picks) == a.tight:
            break
    print(f"tight: {len(rs)} valid, {len(sharp)} sharp, kept {len(picks)} in {time.perf_counter() - t0:.0f} s",
          flush=True)
    made += [(f"loop_v6_tight{i}", r) for i, r in enumerate(picks, 1)]
    ks += [np.asarray(r["k"]) for r in picks]
    t0 = time.perf_counter()                                             # variety, any width
    P = dict(bends=[b for t in G.TRACKS for b in pieces[t]["bends"]],
             straights=[s for t in G.TRACKS for s in pieces[t]["straights"]])
    rs = run_family("mixed", P, np.arange(a.mixed_tries) + 40_000_000, recipe_mixed,
                    [pieces[t]["k"] for t in G.TRACKS], width_fn=width_fn_for("mixed"))
    rs = [r for r in rs if distinct(r, [])]
    X = np.array([np.r_[fvec(r["feat"]), r["road_w"] / 1.8] for r in rs])
    old = [np.r_[fvec(G.features(np.asarray(r["p"]), np.asarray(r["k"]), G.f_ds(np.asarray(r["p"])))), 1.0 / 1.8]
           for _, r in made]
    d = np.linalg.norm(X[:, None] - np.array(old)[None], axis=2).min(1) if old else np.full(len(rs), 1e9)
    picks = []
    while len(picks) < a.more_mixed and len(rs):
        j = int(np.argmax(d))
        if d[j] <= 0:
            break
        if distinct(rs[j], picks):
            picks.append(rs[j])
        d = np.minimum(d, np.linalg.norm(X - X[j], axis=1))
        d[j] = -1
    print(f"mixed: {len(rs)} valid and distinct, kept {len(picks)} in {time.perf_counter() - t0:.0f} s", flush=True)
    made += [(f"loop_v6_mix{a.mix_start + i}", r) for i, r in enumerate(picks)]
    json.dump([dict(name=n, seed=r["seed"], k=r["k"], p=r["p"], feat=r["feat"], road_w=r["road_w"],
                    shoulder=r["shoulder"]) for n, r in made], open(os.path.join(a.out, "more.json"), "w"))
    for n, r in made:
        f = r["feat"]
        print(f"{n}: {r['road_w']:.1f} m wide, {f['length']:.1f} m, sharpest {f['max_k']:.2f}, bends {f['bends']}, "
              f"hairpins {f['hairpins']}, closest {f['clear']:.2f} m", flush=True)
        if a.write:
            write_road(n, r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--more", action="store_true", help="v6 second batch (widths, tight chains, more of each kind)")
    ap.add_argument("--per-family", type=int, default=3)
    ap.add_argument("--tight", type=int, default=10)
    ap.add_argument("--tight-tries", type=int, default=60000)
    ap.add_argument("--more-mixed", type=int, default=45)
    ap.add_argument("--mixed-tries", type=int, default=60000)
    ap.add_argument("--mix-start", type=int, default=28)
    ap.add_argument("--chain", type=int, default=0, help="make the consecutive-sharp-turns road from this many tries")
    ap.add_argument("--mixed", type=int, default=0, help="make the 'variety' roads from this many mixed candidates")
    ap.add_argument("--pick", type=int, default=5)
    ap.add_argument("--start", type=int, default=1, help="mixed: first road number (>1: also away from mix1.. chain)")
    ap.add_argument("--seed0", type=int, default=9_000_000)
    ap.add_argument("--tries", type=int, default=G.N_TRY)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--compare", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(G.OUT, "gpu"))
    a = ap.parse_args()
    if a.compare:
        compare(a.compare)
        return
    if a.more:
        more(a)
        return
    if a.chain:
        chain(a.chain, a.out, a.write)
        return
    if a.mixed:
        mixed(a.mixed, a.pick, a.out, a.write, a.start, a.seed0)
        return
    os.makedirs(a.out, exist_ok=True)
    pieces = {t: G.track_pieces(t) for t in G.TRACKS}
    best, summary = {}, {}
    for fam in G.TRACKS:
        t0 = time.perf_counter()
        n = a.tries * G.HARD.get(fam, 1)
        seeds = np.arange(n) + 1_000_000 * (G.TRACKS.index(fam) + 1)
        rs = sorted(run_family(fam, pieces[fam], seeds), key=lambda r: r["score"])
        summary[fam] = dict(valid=len(rs), tries=n, track=pieces[fam]["feat"],
                            top=[dict(seed=r["seed"], score=round(r["score"], 3), corr=round(r["corr"], 2),
                                      feat={k: round(v, 3) for k, v in r["feat"].items()}) for r in rs[:10]])
        if rs:
            best[fam] = rs[0]
        print(f"{fam}: {len(rs)} valid of {n} in {time.perf_counter() - t0:.0f} s; best score "
              f"{rs[0]['score']:.2f} (seed {rs[0]['seed']}, corr {rs[0]['corr']:.2f})" if rs else f"{fam}: none valid",
              flush=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    json.dump({f: dict(seed=r["seed"], k=r["k"], p=r["p"]) for f, r in best.items()},
              open(os.path.join(a.out, "best.json"), "w"))
    if a.write:
        for fam, r in best.items():
            name = f"loop_v6_{G.SHORT[fam]}"
            G.write(name, G.to_sim(r["p"], r["k"]))
            print("written", name, flush=True)


if __name__ == "__main__":
    main()
