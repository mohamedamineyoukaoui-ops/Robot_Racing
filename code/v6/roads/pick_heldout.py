"""v6 held-out roads (2026-11-30: option B, 15 roads): never recorded, never trained on; the same list for
v6.1 / v6 / v6.2. Spread like the 98 training roads:
    mix 11 (one per difficulty band: 11 bands of the mix roads sorted by share of corners, then sharpest bend)
    track-like 3 (one each from 3 of the 5 families: gtrack / rrl / warren / warehouse / monaco)
    tight 1, chain 0 (only 2 chain roads)
Looks: the first seed (0, 1, ...) whose picks have 4-6 indoor halls and every outdoor light (day, overcast, golden hour).
    py -3.13 project/v6/roads/pick_heldout.py      -> heldout_roads.json (+ training_roads.json's "heldout")"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
import sim_drive as S                                                   # noqa: E402

roads = json.load(open(os.path.join(HERE, "training_roads.json")))["training"]
light = {}
for ln in open(os.path.join(HERE, "looks_gen4.log"), encoding="utf-8", errors="ignore"):
    m = re.match(r"^(loop_v6_\w+): .*light ([^,\n]+)", ln)
    if m:
        light[m.group(1)] = m.group(2).strip()                            # the last look written wins
fam = {r: re.sub(r"\d+$", "", r[8:]) for r in roads}
feat = {}
for r in roads:
    k = np.abs(S.load_track(r).kappa)
    feat[r] = (float((k > 0.3).mean()), float(k.max()))
mix = sorted([r for r in roads if fam[r] == "mix"], key=lambda r: feat[r])
bands = np.array_split(np.array(mix), 11)
track_like = ["gtrack", "rrl", "warren", "warehouse", "monaco"]

for seed in range(1000):
    rng = np.random.default_rng(seed)
    pick = [str(rng.choice(b)) for b in bands]
    for f in rng.choice(track_like, 3, replace=False):
        pick.append(str(rng.choice([r for r in roads if fam[r] == f])))
    pick.append(str(rng.choice([r for r in roads if fam[r] == "tight"])))
    looks = [light.get(r, "?") for r in pick]
    halls = sum(x.startswith("hall") for x in looks)
    if 4 <= halls <= 6 and {"day", "overcast", "golden hour"} <= set(looks):
        break
out = dict(note="v6 held-out roads (2026-11-30, option B): never recorded or trained on; the same for "
                "v6.1 / v6 / v6.2", seed=seed,
           heldout={r: dict(kind=fam[r], light=light.get(r, "?"), corner_share=round(feat[r][0], 2),
                            sharpest_bend=round(feat[r][1], 2)) for r in sorted(pick)})
json.dump(out, open(os.path.join(HERE, "heldout_roads.json"), "w"), indent=1)
for r, v in out["heldout"].items():
    print(f"{r:22s} {v['kind']:10s} {v['light']:18s} corners {100 * v['corner_share']:3.0f} %  sharpest {v['sharpest_bend']}")
print("seed", seed, "| halls", halls)
