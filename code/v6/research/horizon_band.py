import sys, glob, numpy as np, cv2
sys.path.insert(0, r"project/v6")
import lines_v6 as L
# horizon row of the driving camera: a ground point 300 m straight ahead, car level
u, v = L.project(np.array([[300.0, 0.0]]), (0.0, 0.0, 0.0, 0.0, 0.0), max_dist=1e4)
print("horizon row (full picture):", float(v[0]))
H = int(round(float(v[0])))
def band(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    return float(np.median(g[H + 2:H + 10])), float(np.median(g[H - 8:H - 1]))
vals = []
for p in sorted(glob.glob("project/recordings_v5/generated_track/*/clean_000/images/*.png"))[::40]:
    vals.append(band(cv2.imread(p)))
a = np.array(vals); print("generated_track: far ground strip", np.median(a[:, 0]).round(1), " sky just above", np.median(a[:, 1]).round(1), " n", len(a))
