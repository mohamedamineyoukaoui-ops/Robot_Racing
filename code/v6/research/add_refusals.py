"""add the unsafe setups of recovery_verify csv files to v6/roads/recovery_refused.json (2026-12-04; see that note)"""
import json, os, sys
import pandas as pd
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "roads", "recovery_refused.json")
j = json.load(open(P))
n = 0
for f in sys.argv[1:]:
    d = pd.read_csv(f)
    for _, q in d[~d.safe].iterrows():
        ang = int(str(q.tag).replace("edge", "")) if q.kind == "edge" else 0
        e = dict(expert=q.expert, kind=q.kind, angle=ang, point=int(q.point))
        lst = j["roads"].setdefault(q.road, [])
        if not any(all(x[k] == e[k] for k in e) for x in lst):
            lst.append(dict(e, found=f"{os.path.basename(f)}: size {q['size']:.3f}, {int(q.wheels)} wheels"))
            n += 1
json.dump(j, open(P, "w"), indent=1)
print(f"add_refusals: {n} new points refused")
