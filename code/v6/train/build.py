"""Build the v6 training tables from the recorded numbers (v5/build.py for the v6 roads; decisions:
docs/v6/v6_builder.md). Needs no pictures: every frame's picture stays on Kaggle and is found by its dataset + path.

    py -3.13 project/v6/train/build.py [--workers 10] [--roads r1,r2]
Output (settings.CACHE):
    frames.pkl    one row per frame of a used session: road, expert, kind, src (main / topup / extra), split (train /
                  val), val_group (heldout / moved), dataset (owner/slug on Kaggle), image (path inside the dataset),
                  car state and shared targets (as v5)
    labels.npy    (frames, 10, 21) every kept expert's command + plan labels (v6_labels.csv), fixed slots
                  (settings.EXPERTS: best, smooth1-8, safe), NaN = that expert is not kept on that road
    samples.npz   rows (samples, 8) history frame rows, split, road, p (sampling), driver slot
    kprof.npy     (frames, 41) road curvature 0..10 m ahead (safety loss A)
    experts.json  per road: % per slot (NaN = not kept), the safe slot (mode input 1)
    report.txt    counts and checks
Rules: every complete session of the training and validation roads (main + top-up + extra), minus
recordings_v6/excluded_sessions.json (217 noise sessions that sent the car off the road). "Never off road": a frame
with 3+ wheels over the line left in a used session STOPS the build (not dropped silently). A sample needs a real
8-picture past in its segment (a standing start may repeat its first picture), as v5. Frames touching an obstacle
(tel_hit) are refused (v6 roads have none: checked).
"""
import glob
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as C                                                     # noqa: E402

TABLE, LABELS, SAMPLES, EXPERTS_F, REPORT, KPROF = (os.path.join(C.CACHE, f) for f in
    ("frames.pkl", "labels.npy", "samples.npz", "experts.json", "report.txt", "kprof.npy"))
COLS = ["frame", "image", "t", "segment", "s", "n", "e_line", "xi", "wheels_out", "speed", "sent_steer", "tel_hit",
        "kappa_track_1.0"]


def margins(n, xi, line):
    """left / right wheel margins (m): + = every wheel on that side inside, - = a wheel over by that much (v5)"""
    c, s = np.cos(xi), np.sin(xi)
    lat = np.stack([n + dx * s + dy * c for dx in (-C.WHEEL_DX, C.WHEEL_DX) for dy in (-C.WHEEL_DY, C.WHEEL_DY)])
    return line - lat.max(0), line + lat.min(0)


def kappa_at(tr, s):
    return np.interp(np.mod(s, tr.length), np.r_[tr.s, tr.length], np.r_[tr.kappa, tr.kappa[0]])


def history(t, seg, speed, i):
    """8 past frame rows in the same segment (within GAP_TOL); before the segment start only while standing (v5)"""
    out = []
    same = np.flatnonzero(seg == seg[i])
    first = same[0]
    for gap in C.FRAME_GAPS:
        want = t[i] - gap * C.FRAME_DT
        if want < t[first] - C.GAP_TOL:
            if speed[first] > 0.1:
                return None
            out.append(first)
            continue
        cand = same[np.abs(t[same] - want) <= C.GAP_TOL]
        if len(cand) == 0:
            return None
        out.append(int(cand[np.argmin(np.abs(t[cand] - want))]))
    return out


def _uploads():
    main = json.load(open(os.path.join(C.REC, "_uploaded.json")))
    extra = json.load(open(os.path.join(C.REC_EXTRA, "_uploaded.json")))
    return main, extra


def sessions_of(road):
    """[(src, csv path, expert, session, dataset)] of the road's complete, not excluded sessions"""
    main, extra = _uploads()
    excl = {(e["road"], e["expert"], e["session"]) for e in
            json.load(open(os.path.join(C.REC, "excluded_sessions.json")))["sessions"]}
    runs = json.load(open(os.path.join(C.REC, "topup_runs.json")))
    top2 = set(main["_topup2"]["sessions"]) if "_topup2" in main else set()  # top-up sessions zipped too late
    out, cnt = [], Counter()
    for root, set_ in ((C.REC, "main"), (C.REC_EXTRA, "extra")):
        for f in sorted(glob.glob(os.path.join(root, road, "*", "*", "frames.csv"))):
            ses = os.path.dirname(f)
            ex, sn = f.split(os.sep)[-3:-1]
            sj = os.path.join(ses, "session.json")
            if not os.path.exists(sj) or not json.load(open(sj)).get("complete"):
                cnt["sessions skipped: incomplete"] += 1
                continue
            if set_ == "main" and (road, ex, sn) in excl:
                cnt["sessions skipped: excluded (off the road)"] += 1
                continue
            if set_ == "extra":
                src, ds = "extra", extra[road]
            elif f"{road}/{ex}/{sn}" in top2:                              # recording/topup2_v6.py
                src, ds = "topup", main["_topup2"]
            elif road in runs and os.path.getmtime(f) >= runs[road]:  # written by the top-up run (topup_v6.upload's rule)
                src, ds = "topup", main["_topup"]
            else:
                src, ds = "main", main[road]
            out.append((src, f, ex, sn, f"{ds['owner']}/{ds['slug']}"))
    return out, cnt


def road_tables(road):
    """everything of one road: table, labels, kprof, (history rows, driver slot) with LOCAL frame rows, report"""
    sys.path.insert(0, os.path.join(C.ROOT, "expert"))
    import sim_drive as S
    tr = S.load_track(road)
    g = S.geometry(road)
    paint = g.get("paint") or g["half_width"]
    line = paint - C.WHEEL_LINE_IN
    st = json.load(open(os.path.join(C.REC, road, "experts.json")))
    kept = [k for k, r in st.items() if r.get("state") == "kept"]
    pct = [float(st[k]["gap_pct"]) if k in kept else float("nan") for k in C.EXPERTS]
    split = "train" if road in C.TRAIN_ROADS or road in C.LOOK_ROADS else "val"
    vgroup = "" if split == "train" else ("moved" if road in C.VAL_MOVED else "heldout")
    ses, rep = sessions_of(road)
    tables, labels, kprofs, rows, drv, checks, errors = [], [], [], [], [], [], []
    offset = 0
    for src, f, ex, sn, ds in ses:
        if ex not in kept:
            errors.append(f"{road}/{ex}/{sn}: driven by an expert that is not kept")
            continue
        d = pd.read_csv(f, usecols=COLS)
        lb = pd.read_csv(os.path.join(os.path.dirname(f), "v6_labels.csv"))
        if not (len(lb) == len(d) and (lb.frame.to_numpy() == d.frame.to_numpy()).all()):
            errors.append(f"{road}/{ex}/{sn}: v6_labels.csv frames differ from frames.csv")
            continue
        w3 = int((d.wheels_out >= C.EXC_WHEELS).sum())
        if w3:
            errors.append(f"{src} {road}/{ex}/{sn}: {w3} frames with 3+ wheels over the line (never off road)")
            continue
        hit = d.tel_hit.astype(str).to_numpy() != "none"
        rep["frames refused: obstacle touched"] += int(hit.sum())
        seg = d.segment.to_numpy().astype(np.int64)
        s = d.s.to_numpy()
        kind = sn.rsplit("_", 1)[0]
        tb = pd.DataFrame({"session": f"{road}/{ex}/{sn}", "road": road, "expert": ex, "src": src, "frame": d.frame,
                           "kind": kind, "split": split, "val_group": vgroup, "dataset": ds,
                           "image": [f"{road}/{ex}/{sn}/images/{im}" for im in d.image],
                           "t": d.t, "segment": seg, "s": s, "lap_s": np.mod(s, tr.length), "n": d.n,
                           "speed": d.speed, "xi": d.xi, "e_line": d.e_line, "wheels_out": d.wheels_out})
        tb["margin_left"], tb["margin_right"] = margins(d.n.to_numpy(), d.xi.to_numpy(), line)
        tb["position_pct"] = 100 * d.n / paint
        tb["line"] = np.float32(line)
        ahead = np.arange(C.KAPPA_PROFILE_N) * C.KAPPA_PROFILE_DS
        kprofs.append(kappa_at(tr, s[:, None] + ahead[None]).astype(np.float32))
        for a in C.CURV_AHEAD:
            tb[f"kappa_{a}"] = kappa_at(tr, s + a)
        tb["corner_dist"], tb["corner_sharp"] = lb.corner_dist.to_numpy(), lb.corner_sharp.to_numpy()
        prev = d.sent_steer.to_numpy()
        tb["prev_steer1"] = np.r_[prev[:1], prev[:-1]]
        tb["prev_steer2"] = np.r_[prev[:2], prev[:-2]] if len(prev) > 1 else prev
        lab = np.full((len(d), C.MAX_EXPERTS, C.N_DRIVE), np.nan, np.float32)
        for k, nm in enumerate(C.EXPERTS):
            if nm in kept:
                lab[:, k] = lb[[f"{nm}_{c}" for c in C.DRIVE_COLS]].to_numpy(np.float32)
        checks.append(dict(kappa=float(np.abs(tb["kappa_1.0"] - d["kappa_track_1.0"]).max()) if len(d) else 0.0,
                           wheels=int(((tb.margin_left < 0) | (tb.margin_right < 0)).ne(d.wheels_out > 0).sum()),
                           frames=len(d)))
        t, sp = d.t.to_numpy(), d.speed.to_numpy()
        slot = C.EXPERTS.index(ex)
        for i in np.flatnonzero(~hit):
            h = history(t, seg, sp, i)
            if h is None:
                rep["frames refused: no real 8-picture past"] += 1
                continue
            rows.append(np.array(h) + offset)
            drv.append(slot)
        rep[f"frames: {src}"] += len(d)
        rep[f"sessions: {src}"] += 1
        tables.append(tb); labels.append(lab)
        offset += len(d)
    out = dict(road=road, split=split, pct=pct, kept=kept, rep=rep, checks=checks, errors=errors)
    if tables:
        out.update(table=pd.concat(tables, ignore_index=True), labels=np.concatenate(labels),
                   kprof=np.concatenate(kprofs), rows=np.stack(rows).astype(np.int32) if rows else np.zeros((0, 8), np.int32),
                   drv=np.array(drv, np.int8))
    return out


def _road(r):
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        return road_tables(r)
    except Exception as e:                                               # noqa: BLE001
        import traceback
        return dict(road=r, errors=[f"{r}: CRASH {traceback.format_exc()[-600:]}"], rep=Counter(), checks=[])


def sampling_weights(fr, lab, rows, drv, split, road):
    """Drawing weight of every training sample (sum 1). the operator, 2026-12-05: main, extra and top-up are ONE dataset,
    and what training draws must have the agreed kind shares (settings.KIND_SHARE: clean 30, noise 30, edge 15,
    start 10, fast 15 %). So, as v5 but per kind:
      - every training road the same total weight;
      - the kind shares hold overall; a road lacking a kind (6 have no fast pictures) gives that share to the
        roads that have it (the road x kind table is balanced so both the roads and the kinds come out right);
      - inside a road and kind, v5's rarity rule: a moment's cell = 1 m of lap x 0.2 m/s over the driver's planned
        speed, weight 1 / count ** BALANCE_POWER (rare situations drawn more).
    (Before: v5's rule over the whole road, which drew the standing starts 2.8x their share: 33 % for 12 % of samples.)"""
    t0r = rows[:, 0]
    plan = lab[t0r, drv, 2]
    over = fr.speed.to_numpy()[t0r] - plan
    cell = (fr.lap_s.to_numpy()[t0r] // C.CELL_S).astype(np.int64) * 1000 + np.clip(
        np.floor(np.nan_to_num(over) / C.CELL_OVER), -30, 30).astype(np.int64)
    kind = fr.kind.to_numpy().astype(str)[t0r]
    unknown = set(np.unique(kind[split == "train"])) - set(C.KIND_SHARE)
    assert not unknown, f"kinds without a share: {unknown}"
    p = np.zeros(len(rows))
    train_roads = np.unique(road[split == "train"])
    ks = list(C.KIND_SHARE)
    # road x kind masses: every road 1/n_roads, every kind its share overall. A few roads lack a kind (6 have no fast
    # pictures), so the kind's share is taken from the roads that have it: iterative proportional fitting of the
    # (road, kind) table, rows to 1/n_roads, columns to KIND_SHARE (zeros stay zero).
    have = np.array([[((split == "train") & (road == r) & (kind == k)).any() for k in ks] for r in train_roads], float)
    m = have * np.array([C.KIND_SHARE[k] for k in ks])[None]
    target_r = np.full(len(train_roads), 1.0 / len(train_roads))
    target_k = np.array([C.KIND_SHARE[k] for k in ks])
    for _ in range(2000):
        m *= (target_r / m.sum(1))[:, None]
        m *= (target_k / np.maximum(m.sum(0), 1e-300))[None]
        if np.abs(m.sum(1) - target_r).max() < 1e-12:
            break
    for i, r in enumerate(train_roads):
        for j, k in enumerate(ks):
            mk = (split == "train") & (road == r) & (kind == k)
            if not mk.any():
                continue
            _, inv, cnt = np.unique(cell[mk], return_inverse=True, return_counts=True)
            w = 1.0 / cnt[inv] ** C.BALANCE_POWER
            p[mk] = w / w.sum() * m[i, j]
    return p


def reweight():
    """recompute only the sampling weights from the existing cache (no rebuild): py -3.13 build.py --reweight"""
    fr = pd.read_pickle(TABLE)
    sm = dict(np.load(SAMPLES))
    lab = np.load(LABELS, mmap_mode="r")
    sm["p"] = sampling_weights(fr, lab, sm["rows"], sm["driver"].astype(np.int64), sm["split"], sm["road"])
    np.savez(SAMPLES, **sm)
    t = sm["split"] == "train"
    kind = fr.kind.to_numpy().astype(str)[sm["rows"][t, 0]]
    pt = sm["p"][t] / sm["p"][t].sum()
    print("drawn per kind: " + ", ".join(f"{k} {100 * pt[kind == k].sum():.1f} %" for k in C.KIND_SHARE))


def main():
    from multiprocessing import Pool
    a = sys.argv[1:]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 10
    roads = a[a.index("--roads") + 1].split(",") if "--roads" in a else C.ROADS
    os.makedirs(C.CACHE, exist_ok=True)
    t0 = time.time()
    res = {}
    with Pool(workers, maxtasksperchild=1) as pool:                      # a fresh process per road (as v6_labels)
        for k, r in enumerate(pool.imap_unordered(_road, roads)):
            res[r["road"]] = r
            print(f"[{k + 1}/{len(roads)}] {r['road']}: {len(r.get('table', [])) } frames, {len(r.get('rows', []))} samples, "
                  f"{len(r['errors'])} errors ({time.time() - t0:.0f} s)", flush=True)
    errors = [e for r in res.values() for e in r["errors"]]
    if errors:
        print("BUILD STOPPED: " + str(len(errors)) + " problems\n  " + "\n  ".join(errors[:50]))
        open(REPORT, "w").write("BUILD STOPPED\n" + "\n".join(errors))
        sys.exit(1)
    order = [r for r in roads if "table" in res[r]]
    tables, labels, kprofs, rows, drv, road_id = [], [], [], [], [], []
    offset = 0
    for k, r in enumerate(order):
        x = res[r]
        tables.append(x["table"]); labels.append(x["labels"]); kprofs.append(x["kprof"])
        rows.append(x["rows"] + offset); drv.append(x["drv"]); offset += len(x["table"])
    fr = pd.concat(tables, ignore_index=True)
    lab = np.concatenate(labels)
    rows = np.concatenate(rows).astype(np.int32)
    drv = np.concatenate(drv).astype(np.int8)
    t0r = rows[:, 0]
    road_idx = fr.road.map({r: k for k, r in enumerate(C.ROADS)}).to_numpy().astype(np.int16)
    split = fr.split.to_numpy().astype(str)[t0r]
    p = sampling_weights(fr, lab, rows, drv, split, road_idx[t0r])
    np.savez(SAMPLES, rows=rows, split=split, road=road_idx[t0r], p=p, driver=drv)
    np.save(LABELS, lab)
    np.save(KPROF, np.concatenate(kprofs))
    fr.to_pickle(TABLE)
    json.dump({"slots": C.EXPERTS, "safe_slot": C.SAFE_SLOT, "roads": C.ROADS,
               "per_road": {r: dict(pct=res[r]["pct"], kept=res[r]["kept"], split=res[r]["split"]) for r in order}},
              open(EXPERTS_F, "w"), indent=1)
    rep = Counter()
    for r in res.values():
        rep.update(r["rep"])
    ck = pd.DataFrame([c for r in res.values() for c in r["checks"]])
    lines = [f"{len(fr)} frames, {len(rows)} samples: " + ", ".join(f"{s} {int((split == s).sum())}" for s in ("train", "val")),
             f"roads: {n_train} training, {len(order) - n_train} validation",
             f"check: curvature lookup vs recorded kappa_track_1.0, max difference {ck.kappa.max():.5f}",
             f"check: margins vs recorded wheels_out, frames disagreeing {int(ck.wheels.sum())} of {int(ck.frames.sum())}",
             "samples per kind: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(fr.kind.to_numpy()[t0r]).items())),
             "samples per source: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(fr.src.to_numpy()[t0r]).items())),
             "samples per driving expert: " + ", ".join(f"{C.EXPERTS[k]} {v}" for k, v in sorted(Counter(drv.tolist()).items())),
             "validation samples per group: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(
                 fr.val_group.to_numpy()[t0r][split == "val"]).items())),
             f"training draws: {100 * p.sum():.1f} % over {n_train} roads, max road {100 * max(p[road_idx[t0r] == k].sum() for k in range(len(C.ROADS))):.2f} %",
             f"labels: NaN slots per road (not kept experts): {int(np.isnan(lab[:, :, 0]).all(0).sum())} slots never present overall"]
    lines += [f"  {k:55s} {v}" for k, v in sorted(rep.items())]
    open(REPORT, "w").write("\n".join(lines))
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f} s -> {C.CACHE}")


if __name__ == "__main__":
    if "--reweight" in sys.argv:
        reweight()
        sys.exit(0)
    main()
