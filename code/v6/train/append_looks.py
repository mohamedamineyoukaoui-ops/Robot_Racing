"""Append the track-look roads (settings.LOOK_ROADS, recordings_v6_looks) to the built tables WITHOUT touching a single
existing row (the 19 picture bundles and the 3 mask packs address frames.pkl by row number):
    frames.pkl / labels.npy / kprof.npy   old rows unchanged, the new roads' rows after them
    samples.npz                           old samples unchanged (weights x (1 - LOOK_SHARE)), new samples after them
                                          (weights from build.sampling_weights over the new roads alone, x LOOK_SHARE)
    experts.json                          roads = settings.ROADS (old order + the new roads), their per-road entries
The new roads' tables come from build.road_tables (the same rules: never off road, labels = frames, 8-picture past,
kinds, margins), with their sessions read from recordings_v6_looks (src "looks").
The cache before is kept in cache_before_looks/ (the first run only); a second run refuses (already appended).
    py -3.13 project/v6/train/append_looks.py [--workers 8]
"""
import glob
import json
import os
import shutil
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as C  # noqa: E402
import build  # noqa: E402

LOOKS = os.path.join(C.PROJECT, "recordings_v6_looks")


def sessions_looks(road):
    up_p = os.path.join(LOOKS, "_uploaded.json")
    up = json.load(open(up_p)) if os.path.exists(up_p) else {}
    ds = f"{up[road]['owner']}/{up[road]['slug']}" if road in up else f"looks/{road}"
    out, cnt = [], Counter()
    for f in sorted(glob.glob(os.path.join(LOOKS, road, "*", "*", "frames.csv"))):
        ex, sn = f.split(os.sep)[-3:-1]
        sj = os.path.join(os.path.dirname(f), "session.json")
        if not os.path.exists(sj) or not json.load(open(sj)).get("complete"):
            cnt["sessions skipped: incomplete"] += 1
            continue
        out.append(("looks", f, ex, sn, ds))
    return out, cnt


def _init():
    build.sessions_of = sessions_looks
    build.C.REC = LOOKS                                                  # experts.json of the road


def _road(r):
    _init()
    return build._road(r)


def main():
    from multiprocessing import Pool
    a = sys.argv[1:]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 8
    new = list(C.LOOK_ROADS)
    if not new:
        raise SystemExit("no look roads in settings (training_roads.json 'looks')")
    ex = json.load(open(build.EXPERTS_F))
    old_roads = C.TRAIN_ROADS + C.VAL_ROADS
    if ex["roads"] != old_roads:
        raise SystemExit(f"experts.json roads are not the old {len(old_roads)} roads: already appended? (refused)")
    bak = os.path.join(os.path.dirname(build.TABLE), "..", "cache_before_looks")
    if not os.path.isdir(bak):
        shutil.copytree(os.path.dirname(build.TABLE), bak)
    t0 = time.time()
    res = {}
    with Pool(workers, initializer=_init, maxtasksperchild=1) as pool:
        for k, r in enumerate(pool.imap_unordered(_road, new)):
            res[r["road"]] = r
            print(f"[{k + 1}/{len(new)}] {r['road']}: {len(r.get('table', []))} frames, {len(r.get('rows', []))} samples, "
                  f"{len(r['errors'])} errors ({time.time() - t0:.0f} s)", flush=True)
    errors = [e for r in res.values() for e in r["errors"]]
    if errors:
        print("APPEND STOPPED: " + str(len(errors)) + " problems\n  " + "\n  ".join(errors[:50]))
        sys.exit(1)
    fr0 = pd.read_pickle(build.TABLE)
    lab0 = np.load(build.LABELS)
    kp0 = np.load(build.KPROF)
    sm0 = dict(np.load(build.SAMPLES))
    n0 = len(fr0)
    order = [r for r in new if "table" in res[r]]
    tables, labels, kprofs, rows, drv = [], [], [], [], []
    off = 0
    for r in order:
        x = res[r]
        tables.append(x["table"]); labels.append(x["labels"]); kprofs.append(x["kprof"])
        rows.append(x["rows"] + off); drv.append(x["drv"]); off += len(x["table"])
    frn = pd.concat(tables, ignore_index=True)
    labn = np.concatenate(labels)
    rowsn = np.concatenate(rows).astype(np.int32)
    drvn = np.concatenate(drv).astype(np.int8)
    road_idx = frn.road.map({r: k for k, r in enumerate(C.ROADS)}).to_numpy().astype(np.int16)
    t0r = rowsn[:, 0]
    splitn = frn.split.to_numpy().astype(str)[t0r]
    assert (splitn == "train").all()
    pn = build.sampling_weights(frn, labn, rowsn, drvn, splitn, road_idx[t0r])
    pn = pn / pn.sum() * C.LOOK_SHARE
    p0 = sm0["p"] / sm0["p"].sum() * (1 - C.LOOK_SHARE)
    fr = pd.concat([fr0, frn], ignore_index=True)
    assert fr.iloc[:n0].equals(fr0) if set(fr0.columns) == set(frn.columns) else False, "columns differ"
    np.savez(build.SAMPLES, rows=np.concatenate([sm0["rows"], rowsn + n0]).astype(np.int32),
             split=np.concatenate([sm0["split"], splitn]), road=np.concatenate([sm0["road"], road_idx[t0r]]),
             p=np.concatenate([p0, pn]), driver=np.concatenate([sm0["driver"], drvn]))
    np.save(build.LABELS, np.concatenate([lab0, labn]))
    np.save(build.KPROF, np.concatenate([kp0, np.concatenate(kprofs)]))
    fr.to_pickle(build.TABLE)
    ex["roads"] = C.ROADS
    for r in order:
        ex["per_road"][r] = dict(pct=res[r]["pct"], kept=res[r]["kept"], split=res[r]["split"])
    json.dump(ex, open(build.EXPERTS_F, "w"), indent=1)
    kind = frn.kind.to_numpy().astype(str)[t0r]
    lines = [f"\n--- track-look roads appended {time.strftime('%Y-%m-%d %H:%M')}: {len(order)} roads, {len(frn)} frames "
             f"(rows {n0}..{n0 + len(frn) - 1}), {len(rowsn)} samples, {100 * C.LOOK_SHARE:.0f} % of the draws",
             "  drawn per kind (new roads): " + ", ".join(f"{k} {100 * pn[kind == k].sum() / pn.sum():.1f} %"
                                                       for k in sorted(set(kind))),
             "  per road: " + ", ".join(f"{r} {len(res[r]['table'])}" for r in order)]
    open(build.REPORT, "a").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
