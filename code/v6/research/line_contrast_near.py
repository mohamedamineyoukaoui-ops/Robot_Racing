import os, sys
sys.path.insert(0, r"project/v6/research")
import numpy as np, pandas as pd
import look_gap as G, line_contrast as LC
sys.path.insert(0, os.path.join(G.DRIVER, "expert"))
rows = []
for t in G.TRACKS:
    rows += [r for r in G.known(t) if r["kind"] == "clean"]
rows += G.new_roads()
res = []
for r in rows:
    cls = r["cls"].copy(); cls[:150] = 0                       # near half of the cropped picture only
    c, cl, _ = LC.measure(r["img"], cls)
    res.append(dict(group="v6 roads" if r["kind"] == "v6" else r["where"], where=r["where"], contrast=c, clear=cl))
df = pd.DataFrame(res)
print(df.groupby("group")[["contrast", "clear"]].median().round(2).to_string())
v6 = df[df.group == "v6 roads"].groupby("where").contrast.median().dropna()
print("v6 roads with near lines measured:", len(v6), " below 60:", round(float((v6 < 60).mean()), 2), " below 30:", round(float((v6 < 30).mean()), 2))
df.to_csv(r"project/v6/research/line_contrast_near.csv", index=False)
