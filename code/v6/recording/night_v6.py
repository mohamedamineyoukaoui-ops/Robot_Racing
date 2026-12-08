"""Unattended v6 recording + Kaggle upload (2026-12-03 night: "as much v6 data as possible on my Kaggle by
the morning, shared with a teammate, a teammate and a teammate; don't get stuck").

Workers (one per simulator port) take the next training road nobody has done, run record_v6.py on it (resumes by
itself), and restart their simulator if it closes. The uploader packs every finished road (pictures + numbers, zip
without compression), creates a PRIVATE Kaggle dataset donkey-v6-<road> on the operator's account with the three
collaborators (writers), waits until Kaggle says ready and its size matches, then deletes the road's LOCAL pictures
(the operator's account; if it is full: a teammate's, shared with the operator and the others)
    py -3.13 project/recording/night_v6.py --ports 9091,9092 [--pin]      -> recordings_v6/_night.log
Stop: create recordings_v6/STOP (finishes the current roads) or kill the process.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
DRIVER = os.path.dirname(CM)
EXTRA = float(os.environ.get("V6_EXTRA", "0"))              # the extra data (the operator 2026-12-03, +70 GB): record_v6
ROOT = os.path.join(CM, "recordings_v6_extra" if EXTRA else "recordings_v6")   # --extra into its own folder, its own
if EXTRA:                                                   # datasets (donkey-v6x-<road>), on a teammate's account only
    os.environ["V6_REC_ROOT"] = ROOT                        # (the operator's is full; never a teammate's)
LOOKS = bool(os.environ.get("V6_LOOKS"))                  # 2026-12-06: roads with the test tracks' looks (clone_road +
if LOOKS:                                                   # track_looks): own folder, own list, datasets donkey-v6l-*,
    ROOT = os.path.join(CM, "recordings_v6_looks")          # pictures KEPT locally after upload (masks with the walls)
    os.environ["V6_REC_ROOT"] = ROOT
ROADS = os.path.join(CM, "v6", "roads", "training_roads.json")
V2 = os.path.join(CM, "v6", "roads", "recovery_limits_v2")         # tight-bend edge tables (2026-12-04)
SIM = r"C:\DonkeySim\sim\DonkeySimWin\donkey_sim.exe"
PY = sys.executable
HOME = os.path.expanduser("~")
ACCOUNTS = [("<kaggle-user>", os.path.join(HOME, ".kaggle")),   # (2026-12-03 08:40: a teammate's account
            ("<kaggle-user>", os.path.join(HOME, ".kaggle_team"))]        #  too, never a teammate's) one uploader each
VALID = bool(os.environ.get("V6_VALIDATION"))              # 2026-12-04: the 12 held-out VALIDATION roads, main folder
if EXTRA and VALID:                                         # recordings_v6, record_v6 --validation, donkey-v6-<road>
    raise SystemExit("V6_EXTRA and V6_VALIDATION: one at a time")
if EXTRA or VALID:                                          # on a teammate's account only (the operator's is full)
    ACCOUNTS = ACCOUNTS[1:]
if LOOKS:                                                   # a teammate's first, then a teammate's, then the operator's; never
    ACCOUNTS = [("<kaggle-user>", os.path.join(HOME, ".kaggle_team"))] + ACCOUNTS[::-1]   # a teammate's
TEAM = ["<kaggle-user>", "<kaggle-user>", "<kaggle-user>", "<kaggle-user>"]   # all writers ("authors")
POOL = [9091, 9095, 9097, 9099]                             # NOT 9092: the first simulator's private-API port (a second
                                                            # simulator on 9092 never listens: tested 2026-12-03)
PIN = {9091: [0, 1, 2, 3], 9095: [4, 5, 6, 7], 9097: [8, 9, 10, 11], 9099: [8, 9, 10, 11]}   # P 0-7, E 8-11
retire = {}                                                 # port -> True: finish the current road, then stop
MARGIN_GB = 12.0
UPLOADERS = 4                                               # one thread ~10 GB/h (measured 2026-12-03)
sys.path.insert(0, HERE)
from record_all_v6 import road_gb                            # noqa: E402

LOG_LOCK = threading.Lock()
CLAIM = threading.Lock()
claimed = set()


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with LOG_LOCK:
        print(line, flush=True)
        with open(os.path.join(ROOT, "_night.log"), "a") as f:
            f.write(line + "\n")


def free_gb():
    return shutil.disk_usage(DRIVER).free / 1e9


def done(road):
    return os.path.exists(os.path.join(ROOT, road, "complete.json"))


def uploaded():
    p = os.path.join(ROOT, "_uploaded.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def sim_proc(port):
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            if p.info["name"] == "donkey_sim.exe":
                cl = p.info["cmdline"] or []
                if (int(cl[cl.index("--port") + 1]) if "--port" in cl else 9091) == port:
                    return p
        except (psutil.Error, ValueError, IndexError):
            pass
    return None


def ensure_sim(port, pin):
    p = sim_proc(port)
    if p is None:
        log(f"[{port}] starting the simulator")
        subprocess.Popen([SIM, "--port", str(port), "-logFile", os.path.join(ROOT, f"_sim_{port}.log")])
        time.sleep(30)
        p = sim_proc(port)
        if p is None:
            return False
    try:
        p.nice(psutil.HIGH_PRIORITY_CLASS)
        if pin:
            p.cpu_affinity(PIN[port])
    except psutil.Error:
        pass
    return True


def worker(port, pin, roads):
    while not os.path.exists(os.path.join(ROOT, "STOP")) and not retire.get(port):
        with CLAIM:
            todo = [r for r in roads if not done(r) and r not in claimed]
            waiting = []
            if (EXTRA or VALID) and not os.path.exists(os.path.join(ROOT, "_tight_edge_verified" + ("_val" if VALID else ""))):   # roads with tight-bend edge
                waiting = [r for r in todo if os.path.exists(os.path.join(V2, f"{r}.npz"))]   # tables wait for their
                todo = [r for r in todo if r not in waiting]                                # acceptance test
            road = None
            for r in todo:
                if free_gb() >= road_gb(r) * (0.8 if EXTRA else 1.0 if VALID or LOOKS else 2) + MARGIN_GB:               # its pictures + its zip
                    road = r
                    break
            if road:
                claimed.add(road)
        if not todo and waiting:
            log(f"[{port}] only roads waiting for the tight-bend edge check left")
            time.sleep(120)
            continue
        if not todo:
            log(f"[{port}] no road left")
            return
        if road is None:
            log(f"[{port}] disk {free_gb():.0f} GB: waiting for uploads")
            time.sleep(120)
            continue
        for attempt in range(4):
            if not ensure_sim(port, pin):
                log(f"[{port}] simulator did not start"); time.sleep(60); continue
            log(f"[{port}] {road}: recording (try {attempt + 1})")
            con = open(os.path.join(ROOT, f"_console_{road}.txt"), "a")
            rc = subprocess.run([PY, "-u", os.path.join(HERE, "record_v6.py"), "--scene", road, "--port", str(port)]
                                + (["--extra", str(EXTRA)] if EXTRA else []) + (["--validation"] if VALID else [])
                                + (["--kinds", "clean,edge,start,fast"] if LOOKS else []),   # (noise retired 12-04)
                                cwd=DRIVER, stdout=con, stderr=subprocess.STDOUT).returncode
            con.close()
            if done(road):
                log(f"[{port}] {road}: done ({rc})")
                break
            log(f"[{port}] {road}: NOT done (rc {rc}); simulator alive: {sim_proc(port) is not None}")
            if sim_proc(port) is None:
                time.sleep(5)
            else:
                time.sleep(20)
        else:
            log(f"[{port}] {road}: given up after 4 tries (see _console_{road}.txt)")


def kaggle(cfg, *args, timeout=7200):
    env = dict(os.environ, KAGGLE_CONFIG_DIR=cfg)
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, env=env, timeout=timeout, errors="replace")
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def kaggle_size(cfg, owner, slug):
    """size Kaggle reports for owner/slug (0 while it is still processing; None if the dataset does not exist)"""
    for page in range(1, 50):                                            # (Kaggle lists at most 20 per page)
        rc, out = kaggle(cfg, "datasets", "list", "--mine", "-s", slug, "-p", str(page), "--csv", timeout=120)
        rows = [l.split(",") for l in out.splitlines()[1:] if "/" in l.split(",")[0]]
        for parts in rows:
            if parts[0] == f"{owner}/{slug}":
                return int(parts[2]) if parts[2].isdigit() else 0
        if len(rows) < 20:
            return None
    return None


def wait_size(cfg, owner, slug, local, minutes=30):
    """Kaggle shows size 0 for a while after "ready": wait until it reports >= 95 % of the local bytes"""
    t0, size = time.time(), None
    while time.time() - t0 < minutes * 60:
        size = kaggle_size(cfg, owner, slug)
        if size and size >= 0.95 * local:
            return size
        time.sleep(60)
    return size


def upload_road(road, first=0):
    src = os.path.join(ROOT, road)
    need = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(src) for f in fs) / 1e9
    up_dir = os.path.join(ROOT, "_upload")
    while free_gb() < need + 6 and os.path.isdir(up_dir) and [d for d in os.listdir(up_dir) if d != road]:
        time.sleep(60)                                                   # its zip must never fill the disk: wait while
                                                                         # other uploads hold zips (they free space)
    stage = os.path.join(ROOT, "_upload", road)
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    local = 0
    with zipfile.ZipFile(os.path.join(stage, f"{road}.zip"), "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for dp, _, fs in os.walk(src):
            for f in fs:
                p = os.path.join(dp, f)
                z.write(p, os.path.relpath(p, ROOT))
                local += os.path.getsize(p)
    slug = ("donkey-v6x-" if EXTRA else "donkey-v6l-" if LOOKS else "donkey-v6-") + road.replace("_", "-").lower()
    for owner, cfg in ACCOUNTS[first:] + ACCOUNTS[:first]:           # its own account first, the other if refused
        meta = dict(title=slug, id=f"{owner}/{slug}", licenses=[{"name": "other"}], isPrivate=True,
                    collaborators=[{"username": u, "role": "writer"} for u in TEAM if u != owner])
        json.dump(meta, open(os.path.join(stage, "dataset-metadata.json"), "w"))
        st = "ready"
        if kaggle_size(cfg, owner, slug) is None:                        # not there yet: create it
            rc, out = kaggle(cfg, "datasets", "create", "-p", stage, "-q")
            if rc != 0 or "error" in out.lower() and "being created" not in out.lower():
                log(f"[upload] {road} on {owner}: create failed: {out.strip()[-300:]}")
                if "already in use" in out:                              # exists after all: verify it below
                    pass
                else:
                    continue                                             # (e.g. account full): next account
            t0, st = time.time(), ""
            while time.time() - t0 < 3 * 3600:
                rc, st = kaggle(cfg, "datasets", "status", f"{owner}/{slug}", timeout=120)
                if "ready" in st:
                    break
                if time.time() - t0 > 15 * 60 and kaggle_size(cfg, owner, slug) is None:
                    break                                                # the create did not happen after all
                time.sleep(60)
            if "ready" not in st:
                log(f"[upload] {road} on {owner}: not created/ready; create said: {out.strip()[-300:]}")
                break                                                    # retry later (the uploader's next round)
        rc, out = kaggle(cfg, "datasets", "metadata", f"{owner}/{slug}", "--update", "-p", stage, timeout=300)
        if "successfully" not in out:                                    # the collaborators (writers)
            log(f"[upload] {road}: collaborators NOT set: {out.strip()[-200:]}")
        size = wait_size(cfg, owner, slug, local)
        if "ready" in st and size and size >= 0.95 * local:
            shutil.rmtree(stage, ignore_errors=True)
            n = 0
            for dp, ds, fs in ([] if LOOKS else os.walk(src)):              # LOOKS: pictures kept (masks)
                if os.path.basename(dp) == "images":
                    n += len(fs)
                    shutil.rmtree(dp, ignore_errors=True)
            with UP_LOCK:
                u = uploaded()
                u[road] = dict(owner=owner, slug=slug, bytes=local, kaggle_bytes=size, pictures_removed_locally=n,
                               t=time.strftime("%Y-%m-%d %H:%M:%S"))
                json.dump(u, open(os.path.join(ROOT, "_uploaded.json"), "w"), indent=1)
            log(f"[upload] {road}: on {owner}/{slug}, {local / 1e9:.2f} GB (Kaggle {size / 1e9:.2f}); local pictures removed")
            return True
        log(f"[upload] {road} on {owner}: not verified (status {st.strip()!r}, size {size}, local {local})")
        break                                                            # a real problem: retry later, same account
    shutil.rmtree(stage, ignore_errors=True)
    return False


UP_LOCK, UPLOADING, FAILS = threading.Lock(), set(), {}


def uploader(workers, first=0):
    fails = FAILS
    while True:
        with UP_LOCK:
            todo = [r for r in sorted(os.listdir(ROOT)) if done(r) and r not in uploaded() and fails.get(r, 0) < 3
                     and r not in UPLOADING]
            todo = todo[:1]
            UPLOADING.update(todo)                                       # (two uploader threads: never the same road)
        if not todo:
            if not any(w.is_alive() for w in list(workers.values())):
                log("[upload] nothing left, workers finished")
                return
            time.sleep(60)
            continue
        for road in todo:
            try:
                if not upload_road(road, first):
                    fails[road] = fails.get(road, 0) + 1
            except Exception as e:                                       # never let the uploader die
                fails[road] = fails.get(road, 0) + 1
                log(f"[upload] {road}: error {e!r}")
            finally:
                with UP_LOCK:
                    UPLOADING.discard(road)


def recent_quality(minutes):
    """the last `minutes` of recording, all simulators: simulator freezes (in the roads' logs: rejected stretches /
    windows), picture interval p99 and late pictures (frames.csv of the sessions saved in that time)"""
    import numpy as np
    import pandas as pd
    t_min = time.time() - minutes * 60
    gaps, late, freezes, n = [], 0, 0, 0
    for road in os.listdir(ROOT):
        rd = os.path.join(ROOT, road)
        if not os.path.isdir(rd) or road.startswith("_"):
            continue
        lg = os.path.join(rd, "log.txt")
        if os.path.exists(lg) and os.path.getmtime(lg) > t_min:
            now = time.localtime()
            for line in open(lg, errors="replace"):
                if "freeze" in line.lower() and line[:8].count(":") == 2:
                    h, m, s = (int(x) for x in line[:8].split(":"))
                    ts = time.mktime(now[:3] + (h, m, s) + now[6:])
                    if t_min <= ts <= time.time() + 60:
                        freezes += 1
        for dp, ds, fs in os.walk(rd):
            if "frames.csv" in fs and os.path.getmtime(os.path.join(dp, "frames.csv")) > t_min:
                try:
                    f = pd.read_csv(os.path.join(dp, "frames.csv"), usecols=["t_rx", "segment", "late"])
                except Exception:
                    continue
                g = f.t_rx.diff()[f.segment.diff() == 0].dropna().values
                gaps.append(g)
                late += int(f.late.sum())
                n += len(f)
    g = np.concatenate(gaps) if gaps else np.array([])
    return dict(pictures=n, freezes=freezes, late=late,
                p99_ms=float(1000 * np.percentile(g, 99)) if len(g) else None)


def machine_load():
    cpu = psutil.cpu_percent(interval=5)
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30).stdout.strip().split(",")
        return cpu, float(q[0]), float(q[1])
    except Exception:
        return cpu, None, None


# the reference = ONE simulator (2026-12-03, mix47, 4,785 pictures): 0 freezes, interval p99 61 ms, 0 late
P99_OK, P99_BAD = 68.0, 80.0
WINDOW_MIN = 30


def controller(pin, roads, workers, start):
    """adds a simulator while the data stays as good as with one simulator; removes the newest at the first sign of
    worse data (a freeze, late pictures, slower picture interval); never re-adds after a removal for 2 h"""
    active = list(POOL[:start])
    no_add_until = 0
    time.sleep(WINDOW_MIN * 60)
    while any(w.is_alive() for w in workers.values()):
        q = recent_quality(WINDOW_MIN)
        cpu, gpu, temp = machine_load()
        log(f"[control] {len(active)} sim(s) {active}: last {WINDOW_MIN} min {q}; CPU {cpu:.0f} %, GPU {gpu} %, "
            f"{temp} C, disk {free_gb():.0f} GB")
        late_ok = q["late"] <= q["pictures"] / 10000                     # 2026-12-04: ONE late picture in 24,285 (a
        # 0.1 s stutter, label still right: the command really running is logged) retired a simulator; last night 4 ran
        # for hours with 0. Overload shows as MANY late pictures or freezes; freezes stay at zero tolerance
        bad = q["pictures"] and (q["freezes"] > 0 or not late_ok or (q["p99_ms"] or 0) > P99_BAD)
        good = q["pictures"] > 2000 and q["freezes"] == 0 and late_ok and (q["p99_ms"] or 99) <= P99_OK
        if bad and len(active) > 1:
            port = active.pop()
            retire[port] = True
            no_add_until = time.time() + 2 * 3600
            log(f"[control] data worse with {len(active) + 1} simulators -> {port} stops after its road")
        elif (good and len(active) < len(POOL) and time.time() > no_add_until and cpu < 70
              and (gpu is None or gpu < 80) and (temp is None or temp < 85)
              and any(not done(r) and r not in claimed for r in roads)):
            port = POOL[len(active)]
            retire.pop(port, None)
            active.append(port)
            t = threading.Thread(target=worker, args=(port, pin, roads), daemon=True)
            t.start()
            workers[port] = t
            log(f"[control] data as good as with one simulator -> adding {port} ({len(active)} simulators)")
        time.sleep(WINDOW_MIN * 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2, help="simulators at the start (the controller adapts)")
    ap.add_argument("--pin", action="store_true")
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    lk = json.load(open(os.path.join(CM, "v6", "roads", "look_roads.json"))) if LOOKS else {}
    roads = (lk["roads"] + lk.get("new_roads", []) if LOOKS                 # (+ the new shapes nw*, 2026-12-06)
             else json.load(open(ROADS))["heldout" if VALID else "training"])   # (heldout = the 12 unrecorded validation roads)
    import random
    random.Random(6).shuffle(roads)                                      # any recorded part = a fair mix of road kinds
    roads.sort(key=lambda r: not os.path.isdir(os.path.join(ROOT, r)))  # (roads already started first)
    log(f"night start: {a.start} simulators (adaptive, pool {POOL}), pin {a.pin}, "
        f"{sum(not done(r) for r in roads)} roads to record, {free_gb():.0f} GB free")
    workers = {}
    for port in POOL[:a.start]:
        t = threading.Thread(target=worker, args=(port, a.pin, roads), daemon=True)
        t.start()
        workers[port] = t
        time.sleep(40)                                                   # scene loads one after the other
    ws = list(workers.values())
    threading.Thread(target=controller, args=(a.pin, roads, workers, a.start), daemon=True).start()
    ups = [threading.Thread(target=uploader, args=(workers, i % len(ACCOUNTS)), daemon=True)   # 2 per account:
           for i in range(0 if LOOKS else UPLOADERS)]                    # Kaggle processing, not the link, limits
    # (LOOKS: no per-road datasets; train/looks_bundles.py uploads the training bundles, pictures stay on the PC)
    for up in ups:
        up.start()
        time.sleep(5)
    while any(w.is_alive() for w in list(workers.values())):
        time.sleep(30)
    for up in ups:
        up.join()
    log("night end")


if __name__ == "__main__":
    main()
