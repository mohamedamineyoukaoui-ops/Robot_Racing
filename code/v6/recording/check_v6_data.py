"""Check v6 recordings for anything that would spoil training (2026-12-02). Read-only.
Per session (recordings_v6/<road>/<expert>/<kind>_<k>/): complete; kind column = folder kind; no simulator freeze
(record_v6 rule) and no dropped frame inside a stretch; no hit; clean: <= 2 wheels over; labels present (no NaN);
check_* (live check): numbers only, NO picture; every other kind: exactly one picture per row, every picture readable,
384x384, not blank; clean / noise: one stretch (one segment) of the planned size.
Per road: where the clean / noise stretches start along the lap (they must not all start at the same place).
    py -3.13 project/recording/check_v6_data.py [root] [--images] [--road NAME]   (--images: open every picture, slow)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("V6_DRY", "0")
import record_v6 as R6  # noqa: E402

LABELS = ["label_steer", "label_pedal", "sent_steer", "sent_pedal", "s", "speed"]


def check_session(d, open_images):
    bad = []
    if not os.path.exists(os.path.join(d, "session.json")):
        return [], None                                                  # still being recorded
    j = json.load(open(os.path.join(d, "session.json")))
    kind = os.path.basename(d).rsplit("_", 1)[0]
    if not j.get("complete"):
        return [], None                                                  # incomplete: not counted by anything
    f = pd.read_csv(os.path.join(d, "frames.csv"))
    if (f.kind != kind).any():
        bad.append(f"kind column {sorted(set(f.kind))} != {kind}")
    same = f.segment.diff().fillna(0).eq(0)
    frz = int(((f.t_rx.diff() > R6.FREEZE_GAP) & f.t.diff().between(1e-9, R6.FREEZE_DT) & same).sum())
    if frz:
        bad.append(f"{frz} freezes")
    if "dropped" in f and int(((f.dropped == 1) & same).sum()):
        bad.append(f"{int(((f.dropped == 1) & same).sum())} dropped")
    if "hit" in f and (f.hit != "none").any():
        bad.append("hit")
    if kind in ("clean", "check") and f.wheels_out.max() >= 3:
        bad.append(f"{f.wheels_out.max()} wheels out")
    nan = [c for c in LABELS if c in f and f[c].isna().any()]
    if nan:
        bad.append(f"NaN in {nan}")
    imgs = set(os.listdir(os.path.join(d, "images"))) if os.path.isdir(os.path.join(d, "images")) else set()
    if kind == "check":
        if imgs:
            bad.append(f"live check has {len(imgs)} pictures")
    elif not R6.DRY and not j.get("dry"):
        names = set(f.image)
        if names != imgs:
            bad.append(f"pictures vs rows: {len(names - imgs)} missing, {len(imgs - names)} extra")
        if open_images:
            import cv2
            for n in sorted(names & imgs):
                im = cv2.imread(os.path.join(d, "images", n))
                if im is None or im.shape[:2] != (384, 384) or im.std() < 3:
                    bad.append(f"bad picture {n}")
                    break
    if kind in ("clean", "noise"):
        if f.segment.nunique() != 1:
            bad.append(f"{f.segment.nunique()} segments")
        if j.get("quota") and len(f) != int(j["quota"]):
            bad.append(f"{len(f)} rows, quota {j['quota']}")
    return bad, (kind, float(f.s.iloc[0]))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = args[0] if args else R6.ROOT
    road = sys.argv[sys.argv.index("--road") + 1] if "--road" in sys.argv else "loop_v6_*"   # one road (night_v6)
    args = [x for x in args if x != road]
    root = args[0] if args else R6.ROOT
    sessions = sorted(glob.glob(os.path.join(root, road, "*", "*_[0-9][0-9][0-9]")))
    n_bad, starts = 0, {}
    for d in sessions:
        bad, st = check_session(d, "--images" in sys.argv)
        if bad:
            n_bad += 1
            print("BAD", os.path.relpath(d, root), "; ".join(bad))
        if st and st[0] in ("clean", "noise"):
            starts.setdefault(d.split(os.sep)[-3], []).append(st[1])
    for road, s in starts.items():
        s = np.array(s)
        print(f"{road}: {len(s)} clean/noise stretches start at s {np.percentile(s, [0, 25, 50, 75, 100]).round(1)}")
    print(f"{len(sessions)} sessions, {n_bad} with a problem")


if __name__ == "__main__":
    main()
