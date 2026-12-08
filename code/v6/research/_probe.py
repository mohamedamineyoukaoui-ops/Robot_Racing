import sys, os, math, numpy as np, itertools
os.environ.setdefault("RL_DEVICE", "cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_limits_gpu as N, recovery_limits_gpu as G
road, ex, i, sig, dur, amp = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
tr, L, paint = G.load_combo(road, ex)
P = G.Pack([(road, ex, (tr, L, paint))])
rows = []
for e in (-0.05, -0.025, 0.0, 0.025, 0.05):
    for hd in (-2, -1, 0, 1, 2):
        for dv in (-0.15, 0.0, 0.15):
            n = L.n_off[i] + e; p = tr.c[i] + n * tr.nrm[i]; th = L.th[i] + math.radians(hd)
            rows.append(("noise", amp, 0, i, p[0], p[1], th, L.v[i] + dv, L.kappa[i], 0, f"{e:+.3f} {hd:+d} {dv:+.2f}",
                         sig * amp, dur, 0.0, 1.0, sig * 0.03, 0.05))
w, x, b = N.simulate(P, rows, [0] * len(rows), N.T_NOISE, N.MARGIN, G.NUM_TOL)
bad = [(r[10], int(w[k])) for k, r in enumerate(rows) if w[k] >= 3]
print(f"{road} {ex} i{i} sign{sig:+} dur{dur} amp{amp}: kappa {L.kappa[i]:.2f} n_off {L.n_off[i]:+.2f} hw {tr.hw}")
print(f"  {len(bad)} of {len(rows)} start states 3+ wheels (margin); table-worst start (e={-sig*0.05:+.2f}, hd={-sig*2:+.0f}, dv=+0.15)")
print("  bad:", bad[:12])
