"""Figure for docs/research/v6_research.md: share of runs finished on the 5 trained tracks vs the v6 roads
(numbers copied from docs/v5/6_tests.md and docs/v6/v6_road_tests.md, 3-lap runs)."""
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "img", "v6_research_gap.png")

# (label, finished on the 5 trained tracks, of, finished on the v6 roads, of)
rows = [
    ("v4.6 pace 0.8", 3, 5, 2, 11),
    ("v5.1 at 3 %", 5, 5, 1, 11),
    ("v5.1 at 6 %", 5, 5, 1, 11),
    ("v5.6 at 3 %", 5, 5, 1, 11),
    ("v5.6 at 6 %", 5, 5, 2, 11),
]
lab = [r[0] for r in rows]
a = np.array([r[1] / r[2] for r in rows]) * 100
b = np.array([r[3] / r[4] for r in rows]) * 100
x = np.arange(len(rows))
fig, ax = plt.subplots(figsize=(8, 3.8), dpi=130)
ax.bar(x - 0.2, a, 0.38, color="#2a6fb0", label="the 5 tracks it trained on")
ax.bar(x + 0.2, b, 0.38, color="#d9822b", label="11 v6 roads (new looks; 5 of them shaped like the tracks)")
for i in range(len(rows)):
    ax.text(x[i] - 0.2, a[i] + 2, f"{rows[i][1]}/{rows[i][2]}", ha="center", fontsize=8)
    ax.text(x[i] + 0.2, b[i] + 2, f"{rows[i][3]}/{rows[i][4]}", ha="center", fontsize=8)
ax.set_xticks(x, lab)
ax.set_ylabel("runs that finished 3 laps (%)")
ax.set_ylim(0, 135)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
ax.set_title("v5 drives its own 5 tracks, not new roads", fontsize=10)
fig.tight_layout()
fig.savefig(OUT)
print(OUT)
