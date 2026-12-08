"""Figures of the v6 roads (road_gen.py) next to their evaluation tracks, same scale, coloured by |curvature|, and the
measurement table (markdown) of both.

    py -3.13 project/v6/road_figures.py [run folder, default roads/gpu]
        -> project/docs/v6/img/v6_roads.png, v6_curvature.png, <run folder>/table.md
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import road_gen as G  # noqa: E402

IMG = os.path.join(os.path.dirname(HERE), "docs", "v6", "img")


def main():
    import sim_drive as S
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(G.OUT, "gpu")   # the run whose best roads to draw
    best = json.load(open(os.path.join(src, "best.json")))
    os.makedirs(IMG, exist_ok=True)
    fig, axs = plt.subplots(2, 5, figsize=(21, 9.4))
    rows = []
    curv = {}
    for j, t in enumerate(G.TRACKS):
        tr = S.load_track(t)
        c = np.asarray(tr.c); k = np.asarray(tr.kappa)
        ft = G.features(c, k, tr.length / len(k))
        b = best[t]
        p = np.asarray(b["p"]); kb = np.asarray(b["k"])
        fb = G.features(p, kb, G.f_ds(p))
        curv[t] = (k, tr.length, kb, fb["length"])
        for i, (pts, kk, ff, title) in enumerate(((c, k, ft, f"TEST: {t}"),
                                                    (p, kb, fb, f"v6 road loop_v6_{G.SHORT[t]}"))):
            ax = axs[i, j]
            q = pts - (pts.max(0) + pts.min(0)) / 2
            tan = np.roll(q, -1, 0) - np.roll(q, 1, 0); tan /= np.hypot(*tan.T)[:, None]
            nrm = np.c_[-tan[:, 1], tan[:, 0]]
            for sg in (1, -1):
                e = q + sg * 0.5 * nrm
                ax.plot(*np.r_[e, e[:1]].T, color="#666", lw=0.7)
            sc = ax.scatter(*q.T, c=np.clip(np.abs(kk), 0, 1.45), cmap="viridis", s=2, vmin=0, vmax=1.45)
            st0 = 0 if i == 0 else None
            ax.set_xlim(-11.5, 11.5); ax.set_ylim(-11.5, 11.5); ax.set_aspect("equal"); ax.grid(alpha=0.3)
            ax.set_title(f"{title}\n{ff['length']:.1f} m, sharpest {ff['max_k']:.2f}, closest {ff['clear']:.2f} m",
                         fontsize=9.5)
        rows.append((t, ft, fb, b["seed"]))
    fig.colorbar(sc, ax=axs, fraction=0.012, label="|curvature| 1/m (centre line)")
    fig.suptitle("Top: the 5 evaluation tracks. Bottom: the v6 road made for each (same scale, 23 x 23 m boxes, grid 5 m; "
                 "all clockwise; the outline = the painted lines at +-0.5 m)", fontsize=12)
    fig.savefig(os.path.join(IMG, "v6_roads.png"), dpi=85, bbox_inches="tight")
    plt.close(fig)
    # curvature along the lap
    fig, axs = plt.subplots(5, 1, figsize=(14, 13), sharex=False)
    for ax, t in zip(axs, G.TRACKS):
        k, L, kb, Lb = curv[t]
        ax.plot(np.linspace(0, L, len(k)), k, color="#444", lw=1.2, label=f"{t} (test)")
        ax.plot(np.linspace(0, Lb, len(kb)), kb, color="#d0582c", lw=1.2, label=f"loop_v6_{G.SHORT[t]} (v6)")
        ax.axhline(0, color="#aaa", lw=0.6); ax.set_ylim(-1.6, 1.6); ax.set_ylabel("curvature 1/m\n(+ left)")
        ax.legend(loc="upper right", fontsize=8.5); ax.grid(alpha=0.3)
    axs[-1].set_xlabel("distance along the lap (m)")
    fig.suptitle("Curvature along the lap: each test track and its v6 road (same kinds of bends, other order and values)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "v6_curvature.png"), dpi=85)
    plt.close(fig)
    # table
    keys = [("length", "Length (m)", "{:.1f}"), ("size", "Footprint, long side (m)", "{:.1f}"),
            ("mean_k", "Mean \\|curvature\\|", "{:.2f}"), ("p90_k", "90th pct \\|curvature\\|", "{:.2f}"),
            ("max_k", "Sharpest (1/m)", "{:.2f}"), ("left", "Share turning left", "{:.0%}"),
            ("right", "Share turning right", "{:.0%}"), ("bends", "Bends (> 0.3)", "{:d}"),
            ("biggest", "Biggest bend (deg)", "{:.0f}"), ("hairpins", "Hairpins (>= 150 deg)", "{:d}"),
            ("straight", "Longest straight (m)", "{:.1f}"), ("clear", "Closest approach (m)", "{:.2f}")]
    lines = ["| | " + " | ".join(f"{G.SHORT[t]} test / **v6**" for t in G.TRACKS) + " |",
             "|---|" + "---|" * len(G.TRACKS)]
    for key, lab, fmt in keys:
        cells = []
        for t, ft, fb, _ in rows:
            cells.append(f"{fmt.format(ft[key])} / **{fmt.format(fb[key])}**")
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    open(os.path.join(src, "table.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
