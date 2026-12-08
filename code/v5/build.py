"""Build the v5 training tables from recordings_v5 (decisions: docs/v5/1_data.md, 2_targets.md).

    py -3.13 v5/build.py
Output (CACHE):
    frames.pkl    one row per kept-session frame: session, track, expert, kind, split, image, targets, car state
    labels.npy    (frames, MAX_EXPERTS, 21) every kept expert's command + plan labels (v5_labels.csv), NaN = none
    samples.npz   rows (samples, 8) history frame rows, split, track, p (sampling), driver slot
    experts.json  per track: slot -> name, % (measured live), held-out slot
    report.txt    counts and checks
Rules (no patching): excursions (3+ wheels out) are kept as a new segment, their lead-up removed (<= 3 s back to the
last on-line frame), or the whole episode removed when they can't be separated; a sample needs a real 8-picture past
in its segment (a standing start may repeat its first picture); frames touching an obstacle (tel_hit) are refused.
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

import settings as C

sys.path.insert(0, os.path.join(C.ROOT, "expert"))
TABLE, LABELS, SAMPLES, EXPERTS, REPORT, KPROF = (os.path.join(C.CACHE, f) for f in
    ("frames.pkl", "labels.npy", "samples.npz", "experts.json", "report.txt", "kprof.npy"))
COLS = ["frame", "image", "t", "segment", "s", "n", "e_line", "xi", "wheels_out", "speed", "sent_steer", "tel_hit",
        "kappa_track_1.0"]


def margins(n, xi, line):
    """left / right wheel margins (m): + = every wheel on that side inside, - = a wheel over by that much."""
    c, s = np.cos(xi), np.sin(xi)
    lat = np.stack([n + dx * s + dy * c for dx in (-C.WHEEL_DX, C.WHEEL_DX) for dy in (-C.WHEEL_DY, C.WHEEL_DY)])
    return line - lat.max(0), line + lat.min(0)


def kappa_at(tr, s):
    return np.interp(np.mod(s, tr.length), np.r_[tr.s, tr.length], np.r_[tr.kappa, tr.kappa[0]])


def clean_session(d):
    """-> (keep (bool per frame: may be a sample), seg (new segment ids, -1 = removed), counts)"""
    n = len(d)
    t, w, e, seg0 = d.t.to_numpy(), d.wheels_out.to_numpy(), d.e_line.abs().to_numpy(), d.segment.to_numpy()
    seg = seg0.astype(np.int64).copy()
    removed = np.zeros(n, bool)
    online = (e <= C.ONLINE_E) & (w <= C.ONLINE_WHEELS)
    cnt = Counter()
    exc = w >= C.EXC_WHEELS
    i, next_id = 0, int(seg.max()) + 1
    while i < n:
        if not exc[i]:
            i += 1
            continue
        a = i
        while i < n and exc[i] and seg0[i] == seg0[a]:
            i += 1
        z = i                                                            # excursion = a..z-1
        same = np.flatnonzero((seg0 == seg0[a]) & (np.arange(n) < a) & online & (t >= t[a] - C.LEADUP_S))
        if len(same):                                                    # lead-up removed, rest = a new segment
            j = same[-1]
            removed[j + 1:a] = True
            rest = (np.arange(n) >= a) & (seg0 == seg0[a])
            seg[rest] = next_id; next_id += 1
            cnt["excursions kept (lead-up removed)"] += 1
            cnt["frames removed: lead-up"] += a - j - 1
        else:                                                            # not separable: the whole episode goes
            st = np.flatnonzero((seg0 == seg0[a]) & (t >= t[a] - C.LEADUP_S))[0]
            back = np.flatnonzero((np.arange(n) >= z) & (seg0 == seg0[a]) & online)
            b = back[0] if len(back) else np.flatnonzero(seg0 == seg0[a])[-1] + 1
            removed[st:b] = True
            rest = (np.arange(n) >= b) & (seg0 == seg0[a])
            seg[rest] = next_id; next_id += 1
            cnt["excursions removed whole"] += 1
            cnt["frames removed: whole episode"] += b - st
            i = max(i, b)
    seg[removed] = -1
    hit = d.tel_hit.astype(str).to_numpy() != "none"
    cnt["frames refused: obstacle touched"] += int((hit & ~removed).sum())
    return ~removed & ~hit, seg, cnt


def history(t, seg, speed, i):
    """8 past frame rows in the same segment (within GAP_TOL); before the segment start only while standing."""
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


def lap_equiv(d, length):
    return float(np.clip(np.diff(d.s.to_numpy()), 0, 1.0).sum() / length)


def main():
    import sim_drive as S
    os.makedirs(C.CACHE, exist_ok=True)
    rng = np.random.default_rng(C.VAL_SEED)
    tables, labels, rows, drv_slot, rep, exp_info, checks, kprofs = [], [], [], [], Counter(), {}, [], []
    offset = 0
    for ti, scene in enumerate(C.TRACKS):
        tr = S.load_track(scene)
        g = S.geometry(scene)
        paint = g.get("paint") or g["half_width"]
        line = paint - C.WHEEL_LINE_IN
        st = json.load(open(os.path.join(C.REC, scene, "experts.json")))
        names = [k for k, r in st.items() if r.get("state") == "kept"]
        names = ["best"] + sorted([k for k in names if k != "best"], key=lambda k: int(k.replace("smooth", "")))
        assert len(names) <= C.MAX_EXPERTS
        gaps = [float(st[k]["gap_pct"]) for k in names]
        hold = 1 + (len(names) - 1) // 2                                 # a middle expert: held out (validation)
        exp_info[scene] = dict(names=names, pct=gaps, hold=hold, paint=paint)
        # ---- sessions, the smooth5 extra clean sessions and the lap budget (1_data.md)
        ses = sorted(glob.glob(os.path.join(C.REC, scene, "*", "*", "frames.csv")))
        ses = [f for f in ses if f.split(os.sep)[-3] in names]
        meta = []
        for f in ses:
            ex, sn = f.split(os.sep)[-3:-1]
            meta.append(dict(f=f, expert=ex, session=sn, kind=sn.rsplit("_", 1)[0]))
        m = pd.DataFrame(meta)
        extra = (m.expert == "smooth5") & (m.kind == "clean") & (scene == "roboracingleague_1")
        drop = set(m[extra].sort_values("session").f.iloc[2:])
        rep[f"{scene}: smooth5 extra clean sessions dropped"] += len(drop)
        m = m[~m.f.isin(drop)].reset_index(drop=True)
        m["laps"] = [lap_equiv(pd.read_csv(f, usecols=["s"]), tr.length) for f in m.f]
        total = m.laps.sum()
        if total > C.LAPS_MAX:                                          # trim: the same share of every expert x kind
            frac = C.LAPS_MAX / total
            keep = []
            for _, gr in m.groupby(["expert", "kind"]):
                gr = gr.sort_values("session")
                k = max(1, int(round(len(gr) * frac)))
                keep += list(gr.f.iloc[:k])
            rep[f"{scene}: sessions trimmed ({total:.0f} -> ~{C.LAPS_MAX} laps)"] += len(m) - len(keep)
            m = m[m.f.isin(keep)].reset_index(drop=True)
        rep[f"{scene}: lap-equivalents kept"] = int(round(m.laps.sum()))
        # ---- validation: every 5th session of each kind, in expert order from a seeded start (20%, balanced over
        # kinds and experts). The held-out expert: its LABELS (its %) are never trained on (data.py); its pictures are
        # used like the others, so no data is lost for the test.
        m["split"] = "train"
        step = int(round(1 / C.VAL_SHARE))
        for _, gr in m.groupby("kind"):
            gr = gr.sort_values(["expert", "session"])
            start = int(rng.integers(step))
            m.loc[gr.index.to_numpy()[start::step], "split"] = "val"
        for _, r in m.iterrows():
            d = pd.read_csv(r.f, usecols=COLS)
            lb = pd.read_csv(os.path.join(os.path.dirname(r.f), "v5_labels.csv"))
            assert (lb.frame.to_numpy() == d.frame.to_numpy()).all(), r.f
            keep, seg, cnt = clean_session(d)
            rep.update({f"{k}": v for k, v in cnt.items()}) if False else [rep.__setitem__(k, rep[k] + v)
                                                                            for k, v in cnt.items()]
            s = d.s.to_numpy()
            tb = pd.DataFrame({"session": f"{scene}/{r.expert}/{r.session}", "track": scene, "expert": r.expert,
                               "frame": d.frame,
                               "kind": r.kind, "split": r.split, "image": d.image, "mask_row": np.arange(len(d)),
                               "t": d.t, "segment": seg, "s": s, "lap_s": np.mod(s, tr.length), "n": d.n,
                               "speed": d.speed, "xi": d.xi, "e_line": d.e_line, "wheels_out": d.wheels_out})
            tb["margin_left"], tb["margin_right"] = margins(d.n.to_numpy(), d.xi.to_numpy(), line)
            tb["position_pct"] = 100 * d.n / paint
            tb["line"] = np.float32(line)                                # the painted line (m from the centre)
            ahead = np.arange(C.KAPPA_PROFILE_N) * C.KAPPA_PROFILE_DS     # safety A: track curvature 0..10 m ahead
            kprofs.append(kappa_at(tr, s[:, None] + ahead[None]).astype(np.float32))
            for a in C.CURV_AHEAD:
                tb[f"kappa_{a}"] = kappa_at(tr, s + a)
            tb["corner_dist"], tb["corner_sharp"] = lb.corner_dist.to_numpy(), lb.corner_sharp.to_numpy()
            prev = d.sent_steer.to_numpy()                               # the 2 commands already on their way
            tb["prev_steer1"] = np.r_[prev[:1], prev[:-1]]
            tb["prev_steer2"] = np.r_[prev[:2], prev[:-2]] if len(prev) > 1 else prev
            lab = np.full((len(d), C.MAX_EXPERTS, C.N_DRIVE), np.nan, np.float32)
            for k, nm in enumerate(names):
                lab[:, k] = lb[[f"{nm}_{c}" for c in C.DRIVE_COLS]].to_numpy(np.float32)
            checks.append(dict(kappa=float(np.abs(tb["kappa_1.0"] - d["kappa_track_1.0"]).max()),
                               wheels=int(((tb.margin_left < 0) | (tb.margin_right < 0)).ne(d.wheels_out > 0).sum())))
            t, sp = d.t.to_numpy(), d.speed.to_numpy()
            slot = names.index(r.expert)
            for i in np.flatnonzero(keep):
                h = history(t, seg, sp, i)
                if h is None:
                    rep["frames refused: no real 8-picture past"] += 1
                    continue
                rows.append(np.array(h) + offset)
                drv_slot.append(slot)
            rep["frames"] += len(d)
            tables.append(tb)
            labels.append(lab)
            offset += len(d)
        print(f"{scene}: {len(m)} sessions, experts {names} (held out {names[hold]})", flush=True)
    fr = pd.concat(tables, ignore_index=True)
    lab = np.concatenate(labels)
    rows = np.stack(rows).astype(np.int32)
    drv = np.array(drv_slot, np.int8)
    t0 = rows[:, 0]
    track_id = fr.track.map({t: k for k, t in enumerate(C.TRACKS)}).to_numpy()
    # sampling: tracks equal; inside a track v3's balancing (1 m of lap x 0.2 m/s over the driver's planned speed)
    plan = lab[t0, drv, 2]
    over = fr.speed.to_numpy()[t0] - plan
    cell = (fr.lap_s.to_numpy()[t0] // C.CELL_S).astype(np.int64) * 1000 + np.clip(
        np.floor(over / C.CELL_OVER), -30, 30).astype(np.int64)
    split = fr.split.to_numpy().astype(str)[t0]
    p = np.zeros(len(rows))
    for k in range(len(C.TRACKS)):
        mk = (split == "train") & (track_id[t0] == k)
        _, inv, cnt = np.unique(cell[mk], return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv] ** C.BALANCE_POWER
        p[mk] = w / w.sum() / len(C.TRACKS)
    np.savez(SAMPLES, rows=rows, split=split, track=track_id[t0], p=p, driver=drv)
    np.save(LABELS, lab)
    np.save(KPROF, np.concatenate(kprofs))
    fr.to_pickle(TABLE)
    json.dump(exp_info, open(EXPERTS, "w"), indent=1)
    ck = pd.DataFrame(checks)
    lines = [f"{len(fr)} frames, {len(rows)} samples: " + ", ".join(f"{s} {int((split == s).sum())}"
                                                                 for s in ("train", "val")),
             f"check: curvature lookup vs recorded kappa_track_1.0, max difference {ck.kappa.max():.5f}",
             f"check: margins vs recorded wheels_out, frames disagreeing {int(ck.wheels.sum())}",
             "samples per kind: " + ", ".join(f"{k} {v}" for k, v in Counter(fr.kind.to_numpy()[t0]).items()),
             "training draws per track: " + ", ".join(f"{t} {100 * p[track_id[t0] == k].sum():.1f} %"
                                                     for k, t in enumerate(C.TRACKS))]
    lines += [f"  {k:55s} {v}" for k, v in rep.items()]
    open(REPORT, "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
