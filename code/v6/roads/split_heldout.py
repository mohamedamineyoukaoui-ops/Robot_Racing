"""Split the 15 held-out roads into VALIDATION (10) and TEST (5) (2026-12-03): validation must be
representative of the 83 training roads; the test 5 join the 5 real tracks at the very end (less important).
Every 10-of-15 choice (3003) is scored against the TRAINING roads on:
    road kind      (mix / track-like / tight / chain shares)          total-variation distance
    light          (hall vs each outdoor light)                       total-variation distance
    difficulty     (share of corners, sharpest bend)                  Kolmogorov-Smirnov distance, each
score = sum of the four (each 0..1); the lowest wins (ties: the first in sorted order). Nothing is recorded on
either part: both are DRIVING tests (validation chooses settings / checkpoints, 2026-11-30 decision).
    py -3.13 project/v6/roads/split_heldout.py   -> heldout_roads.json "validation" / "test" (+ training_roads.json)
"""
import itertools
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(DRIVER, "expert"))
import sim_drive as S                                                   # noqa: E402

TR = json.load(open(os.path.join(HERE, "training_roads.json")))
HO = json.load(open(os.path.join(HERE, "heldout_roads.json")))
train, held = TR["training"], sorted(TR["heldout"])
light = {}
for ln in open(os.path.join(HERE, "looks_gen4.log"), encoding="utf-8", errors="ignore"):
    m = re.match(r"^(loop_v6_\w+): .*light ([^,\n]+)", ln)
    if m:
        light[m.group(1)] = m.group(2).strip()
TRACK_LIKE = {"gtrack", "rrl", "warren", "warehouse", "monaco"}


def kind(r):
    f = re.sub(r"\d+$", "", r[8:])
    return "track-like" if f in TRACK_LIKE else f


def look(r):
    x = light.get(r, "?")
    return "hall" if x.startswith("hall") else x


feat = {}
for r in train + held:
    k = np.abs(S.load_track(r).kappa)
    feat[r] = (float((k > 0.3).mean()), float(k.max()))


def shares(rs, fn, cats):
    v = np.array([sum(fn(r) == c for r in rs) for c in cats], float)
    return v / v.sum()


def ks(a, b):
    xs = np.sort(np.concatenate([a, b]))
    return float(np.max(np.abs(np.searchsorted(np.sort(a), xs, "right") / len(a)
                               - np.searchsorted(np.sort(b), xs, "right") / len(b))))


kinds = sorted({kind(r) for r in train})
looks = sorted({look(r) for r in train})
tk, tl = shares(train, kind, kinds), shares(train, look, looks)
tc, tb = np.array([feat[r][0] for r in train]), np.array([feat[r][1] for r in train])


def score(rs):
    parts = (0.5 * np.abs(shares(rs, kind, kinds) - tk).sum(), 0.5 * np.abs(shares(rs, look, looks) - tl).sum(),
             ks(np.array([feat[r][0] for r in rs]), tc), ks(np.array([feat[r][1] for r in rs]), tb))
    return sum(parts), parts


best = min(itertools.combinations(held, 10), key=lambda c: score(c)[0])
val, test = sorted(best), sorted(set(held) - set(best))
s, parts = score(val)
note = ("validation (10): representative of the 83 training roads, chooses settings / checkpoints by driving; "
        "test (5): only at the very end, with the 5 real tracks (2026-12-03); "
        f"split_heldout.py score {s:.3f} (kind {parts[0]:.2f}, light {parts[1]:.2f}, corners KS {parts[2]:.2f}, "
        f"sharpest bend KS {parts[3]:.2f})")
HO["validation"], HO["test"], HO["split_note"] = val, test, note
json.dump(HO, open(os.path.join(HERE, "heldout_roads.json"), "w"), indent=1)
TR["validation"], TR["test"] = val, test
json.dump(TR, open(os.path.join(HERE, "training_roads.json"), "w"), indent=1)


def describe(name, rs):
    c = np.array([feat[r][0] for r in rs]); b = np.array([feat[r][1] for r in rs])
    k = ", ".join(f"{x} {100 * y:.0f} %" for x, y in zip(kinds, shares(rs, kind, kinds)))
    l = ", ".join(f"{x} {100 * y:.0f} %" for x, y in zip(looks, shares(rs, look, looks)))
    print(f"{name:11s} n={len(rs):2d} | {k} | {l} | corners median {100 * np.median(c):.0f} % "
          f"(IQR {100 * np.percentile(c, 25):.0f}-{100 * np.percentile(c, 75):.0f}) | sharpest bend median "
          f"{np.median(b):.2f} (IQR {np.percentile(b, 25):.2f}-{np.percentile(b, 75):.2f})")


describe("training", train)
describe("validation", val)
describe("test", test)
print("validation:", val)
print("test:", test)
print(note)
