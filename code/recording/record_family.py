"""v5 data (docs/decisions/1_data.md, Experts): every expert of the family drives its own sessions.

Experts of a track (only those that pass the rules):
    smooth<X>     smooth racer, X% slower than the best (expert/expert_family.py -> simdata/family_<track>_smooth<X>.npz)
    mincurv<X>    minimum-curvature line (natural gap, or slower with less grip), only if <= 6%
    hybrid        plans over the 5 m ahead, told only where the best lap path is at the end of them; only on the
                  tracks where it laps within 7% live (--hybrid)
Each one drives, on its own line and with the same follower as the recording expert (drive_sequence.Sequence):
    perfect_<name>   --laps laps from the start line, no noise; strict acceptance (no drop, never 3+ wheels out, no
                     hit), up to 3 tries; an expert that can't drive one is dropped for that track (logged)
    noise_<name>     --noise sessions of 1 lap with the DART noise (labels stay clean)
The per-frame label stays the best expert's command (as in v4); the driving expert's own clean command is logged
(drive_steer / drive_pedal); every family expert's labels for every frame: family_labels.py (offline).
    py -3.13 recording/record_family.py --scene warehouse --port 9091 [--hybrid]
-> recordings_v5/<scene>/<kind>_NNN, a log line per session in recordings_v5/<scene>/log.txt
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

import record_384 as Q
V, R, MC = Q.V, Q.R, Q.MC
from drive_sequence import Sequence                         # noqa: E402
from driver import Car, MPCDriver, wrap                     # noqa: E402
import sim_drive as S                                       # noqa: E402

ROOT = os.environ.get("V5_REC_ROOT", os.path.join(V.HERE, "recordings_v5"))
MAX_TRIES = 3
MAX_GAP = 6.5                                               # the families: 1..6 % (a measured 6.4 % still counts)
MAX_LIVE = 6.0                                              # extra lines (planned > 6 %): kept only if their live lap is
                                                            # < 6 % slower than the best expert's live lap


class FamilyLine:
    """a solved family line (expert_family.py npz) with the attributes Sequence uses"""
    def __init__(self, track, path, margin):
        z = np.load(path)
        for k in ("n_off", "xi", "v", "kappa", "delta", "a"):
            setattr(self, k, np.asarray(z[k], float))
        self.lap_time, self.margin, self.track = float(z["lap_time"]), margin, track
        self.th = wrap(track.th + self.xi)
        self.p = track.c + self.n_off[:, None] * track.nrm


class FamilySeq(Sequence):
    """the recording expert's follower (feed-forward + correction), on a family line"""
    def __init__(self, scene, path, name, gap):
        super().__init__(scene)
        self.L = FamilyLine(self.tr, path, self.margin)
        tr, L = self.tr, self.L
        self.rows, t = [], 0.0
        for i in range(tr.n):
            j = (i + 1) % tr.n
            steer, thr, brk = S.to_controls((np.arctan(L.kappa[i] * Car.L), L.a[i]), L.v[i])
            self.rows.append(dict(t=t, s=tr.s[i], x=L.p[i, 0], y=L.p[i, 1], v=L.v[i], steer=steer, throttle=thr, brake=brk))
            t += np.hypot(*(L.p[j] - L.p[i])) / ((L.v[i] + L.v[j]) / 2)
        self.lap_time = t
        self.settings = dict(expert=name, gap_pct=gap, line=os.path.basename(path))


class HybridSeq(Sequence):
    """the hybrid expert: MPC over the next 5 m with the best lap path's point at their end as its only lap knowledge"""
    stateful = True                                                       # model/record.py: plan only for acted frames
    def __init__(self, scene, gap):
        super().__init__(scene)
        self.mpc = MPCDriver(self.L, M=25, step=0.2, tau=S.TAU, dt=0.05, lead=0.03, max_time=0.045, fallback_K=256)
        self.mpc.act(np.array([*self.tr.c[0], self.tr.th[0], 1.0])); self.mpc.reset()
        self.settings = dict(expert="hybrid", gap_pct=gap)

    def command(self, x, dt=0.05):
        if self.i_last is None:                                          # teleport / recovery: forget the plan
            self.mpc.reset()
        s, n, _ = self.locate(x, dt)
        u = self.mpc.act(x)
        return S.to_controls(u, x[3]), s, n


def experts(scene, hybrid_gap):
    fam = json.load(open(os.path.join(S.DATA, f"family_{scene}.json")))
    out = []
    for X, r in sorted(fam["smooth"].items(), key=lambda kv: int(kv[0])):
        if r and r["ok"] and not r.get("dropped") and (r["gap_pct"] <= MAX_GAP or r.get("extra")):
            out.append((f"smooth{X}", os.path.join(S.DATA, f"family_{scene}_smooth{X}.npz"), r["gap_pct"]))
    for X, r in fam["mincurv"].items():
        if isinstance(r, dict) and r.get("ok") and r["gap_pct"] <= MAX_GAP:
            out.append((f"mincurv{X}", os.path.join(S.DATA, f"family_{scene}_mincurv{X}.npz"), r["gap_pct"]))
    if hybrid_gap is not None:
        out.append(("hybrid", None, hybrid_gap))
    return out


def accept(kind, k):
    import pandas as pd
    d = pd.read_csv(os.path.join(MC.RECORDINGS, f"{kind}_{k:03d}", "frames.csv"))
    why = []
    drops = int(((d.dropped == 1) & d.segment.diff().fillna(0).eq(0)).sum())
    if drops:
        why.append(f"{drops} dropped frames")
    if kind.startswith("perfect"):
        if d.wheels_out.max() >= 3:
            why.append(f"{int(d.wheels_out.max())} wheels out")
        if (d.hit != "none").any():
            why.append("hit " + ",".join(sorted(set(d.hit) - {"none"})))
    return not why, "; ".join(why)


def perfect_session(rec, link, kind, k, seq, laps):
    rec.drive_seq, rec.safe = seq, True
    rec.open(kind, k, dict(laps_target=laps, **seq.settings))
    R.start_line(rec, link)
    complete, limit = False, max(100.0, (laps + 2.5) * seq.lap_time + 30)
    try:
        t0 = time.time()
        while time.time() - t0 < limit:
            r = rec.step()
            if r is not None and len(rec.timer.laps) >= laps:
                complete = True
                break
    finally:
        rec.last_send = None
        rec.close(complete)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--port", type=int, default=9091)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--noise", type=int, default=2)
    ap.add_argument("--hybrid", type=float, default=None, help="the hybrid's measured gap (%) on this track, if kept")
    ap.add_argument("--only", default=None, help="comma list of expert names")
    args = ap.parse_args()
    MC.SCENE = args.scene
    MC.RECORDINGS = os.path.join(ROOT, args.scene)
    geo = S.geometry(args.scene)
    hw = geo.get("paint", geo["half_width"])
    R.PAINT = hw
    R.WHEEL_LINE, R.GUARD_N = hw - 0.01, 0.9 * hw
    os.makedirs(MC.RECORDINGS, exist_ok=True)
    logf = open(os.path.join(MC.RECORDINGS, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(time.strftime("%H:%M:%S ") + msg + chr(10)); logf.flush()
    Q.take_lock(args.port)
    S.SIM_CAR.update(geo.get("expert", {}))
    Car.configure(**S.SIM_CAR)
    real = Sequence(MC.SCENE)
    todo = experts(args.scene, args.hybrid)
    if args.only:
        todo = [e for e in todo if e[0] in args.only.split(",")]
    seqs = {}
    for name, path, gap in todo:
        seqs[name] = HybridSeq(args.scene, gap) if name == "hybrid" else FamilySeq(args.scene, path, name, gap)
    Car.configure(**S.SIM_CAR)
    lap = max(q.lap_time for q in seqs.values())
    R.MAX_SESSION = max(45.0, 2.5 * lap + 15)
    log(f"{args.scene}: experts {[(n, g) for n, _, g in todo]}")
    S.high_priority()
    link = R.Link("127.0.0.1", port=args.port, keep_images=False)
    link.send({"msg_type": "exit_scene"}); time.sleep(3)
    link.load_scene(MC.SCENE)
    link.send(MC.CAMERA)
    time.sleep(0.5)
    rec = R.Recorder(link, real, real, show=False)
    seed = sum(map(ord, args.scene))
    mgp = os.path.join(MC.RECORDINGS, "measured_gaps.json")
    live_gap = json.load(open(mgp))["best_live_lap"] if os.path.exists(mgp) else None
    try:
        for name, _, gap in todo:
            seq = seqs[name]
            kind = f"perfect_{name}"
            ok = Q.done(kind, 0)
            for attempt in range(MAX_TRIES if not ok else 0):
                perfect_session(rec, link, kind, 0, seq, args.laps)
                ok, why = accept(kind, 0) if Q.done(kind, 0) else (False, "incomplete")
                log(f"{kind}: try {attempt + 1} {'OK' if ok else 'REJECTED ' + why} | laps {[round(x, 2) for x in rec.timer.laps]}")
                if ok:
                    break
                if os.path.isdir(os.path.join(MC.RECORDINGS, f"{kind}_000")):
                    shutil.rmtree(os.path.join(MC.RECORDINGS, f"{kind}_000"))
            if not ok:
                log(f"DROPPED expert {name} on {args.scene}: no clean perfect session in {MAX_TRIES} tries")
                continue
            if live_gap is not None and gap > MAX_GAP:                   # an extra line: measured live, kept if < 6 %
                laps = json.load(open(os.path.join(MC.RECORDINGS, f"{kind}_000", "session.json"))).get("laps") or []
                lg = 100 * (np.mean(laps[1:]) / live_gap - 1) if len(laps) >= 2 else 99.0
                if lg >= MAX_LIVE:
                    log(f"DROPPED expert {name} on {args.scene}: live gap {lg:.2f}% (laps {laps}) >= {MAX_LIVE}%")
                    shutil.rmtree(os.path.join(MC.RECORDINGS, f"{kind}_000"))
                    continue
                log(f"KEPT expert {name} on {args.scene}: live gap {lg:.2f}% (laps {laps})")
                mg = os.path.join(MC.RECORDINGS, "measured_gaps.json")
                m = json.load(open(mg))
                m["experts"][name] = dict(laps=laps, gap_pct=round(float(lg), 2))
                json.dump(m, open(mg, "w"), indent=1)
            for k in range(args.noise):
                nk = f"noise_{name}"
                if Q.done(nk, k):
                    continue
                for attempt in range(MAX_TRIES):
                    rng = np.random.default_rng([seed, len(name), k, attempt])
                    rec.drive_seq, rec.safe = seq, True
                    R.lap_session(rec, link, nk, k, rng, noisy=True)
                    ok2, why = accept(nk, k) if Q.done(nk, k) else (False, "incomplete")
                    log(f"{nk}_{k:03d}: try {attempt + 1} {'OK' if ok2 else 'REJECTED ' + why}")
                    if ok2:
                        break
                    if os.path.isdir(os.path.join(MC.RECORDINGS, f"{nk}_{k:03d}")) and not os.environ.get("V5_KEEP_REJECTED"):
                        shutil.rmtree(os.path.join(MC.RECORDINGS, f"{nk}_{k:03d}"))
    except (KeyboardInterrupt, ConnectionError, TimeoutError) as e:
        log(f"stopped: {e or 'by user'}")
    finally:
        try:
            link.send({"msg_type": "exit_scene"}); time.sleep(2)
        except OSError:
            pass
        link.close()
        if Q.LOCK and os.path.exists(Q.LOCK):
            os.remove(Q.LOCK)
    log(f"frames recorded this run: {rec.total}")


if __name__ == "__main__":
    main()
