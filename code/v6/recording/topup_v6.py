"""The fast top-up after the 83 roads (the operator 2026-11-30, option C; run 2026-12-03 after night_v6.py ended):
1. v6_shares.py --plan-topup -> recordings_v6/topup.json (the missing fast pictures, spread over roads that make fast)
2. record_v6.py --scene <road> --topup on the 4 simulator ports of night_v6 (one road per port at a time)
3. every file written since the start (the new fast sessions + the roads' updated shares.json / log.txt) -> ONE extra
   Kaggle dataset donkey-v6-topup (a dataset version replaces its whole content, so the road datasets stay as they
   are; paths inside are relative to recordings_v6, like the road zips) on a teammate's account (the operator's is full),
   writers = the team; verified, then the local pictures are removed
4. v6_shares.py again: the shares over the whole set.
    py -3.13 -u project/recording/topup_v6.py                     (all steps, after night_v6 ended)
    ... --plan | --record [--ports 9097,9099] [--roads a,b | --skip a,b] | --upload | --check   (one step)
(2026-12-03 13:05: the top-up started on the 2 free simulators while the last 2 roads were still recording; every
road's top-up start time -> recordings_v6/topup_runs.json, and only files written since then are uploaded.)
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
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import night_v6 as N  # noqa: E402

SLUG = "donkey-v6-topup"


RUNS = os.path.join(N.ROOT, "topup_runs.json")


def record(roads, ports):
    todo, lock = list(roads), threading.Lock()

    def run(port):
        while True:
            with lock:
                if not todo:
                    return
                road = todo.pop(0)
                runs = json.load(open(RUNS)) if os.path.exists(RUNS) else {}
                runs.setdefault(road, time.time())                        # the first start: files since then = top-up
                json.dump(runs, open(RUNS, "w"), indent=1)
            for attempt in range(3):
                if not N.ensure_sim(port, False):
                    N.log(f"[topup {port}] simulator did not start"); time.sleep(60); continue
                N.log(f"[topup {port}] {road}: recording fast top-up (try {attempt + 1})")
                with open(os.path.join(N.ROOT, f"_console_{road}.txt"), "a") as con:
                    rc = subprocess.run([N.PY, "-u", os.path.join(HERE, "record_v6.py"), "--scene", road, "--topup",
                                         "--port", str(port)], cwd=N.DRIVER, stdout=con, stderr=subprocess.STDOUT).returncode
                if rc == 0:
                    with lock:
                        runs = json.load(open(RUNS))
                        runs["_done"] = sorted(set(runs.get("_done", [])) | {road})
                        json.dump(runs, open(RUNS, "w"), indent=1)
                    N.log(f"[topup {port}] {road}: done")
                    break
                N.log(f"[topup {port}] {road}: rc {rc}")
            else:
                N.log(f"[topup {port}] {road}: given up after 3 tries")

    ts = []
    for port in ports:
        t = threading.Thread(target=run, args=(port,), daemon=True)
        t.start(); ts.append(t); time.sleep(40)
    for t in ts:
        t.join()


def upload():
    runs = json.load(open(RUNS))
    stage = os.path.join(N.ROOT, "_upload", "topup")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    local, files = 0, []
    for road in sorted(os.listdir(N.ROOT)):
        src = os.path.join(N.ROOT, road)
        if road not in runs or road.startswith("_") or not os.path.isdir(src):
            continue
        for dp, _, fs in os.walk(src):
            for f in fs:
                p = os.path.join(dp, f)
                if os.path.getmtime(p) >= runs[road]:
                    files.append(p)
    with zipfile.ZipFile(os.path.join(stage, "v6_topup.zip"), "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in files:
            z.write(p, os.path.relpath(p, N.ROOT))
            local += os.path.getsize(p)
    N.log(f"[topup] {len(files)} new files, {local / 1e9:.2f} GB")
    for owner, cfg in N.ACCOUNTS[1:] + N.ACCOUNTS[:1]:                   # a teammate first (the operator's account is full)
        meta = dict(title=SLUG, id=f"{owner}/{SLUG}", licenses=[{"name": "other"}], isPrivate=True,
                    collaborators=[{"username": u, "role": "writer"} for u in N.TEAM if u != owner])
        json.dump(meta, open(os.path.join(stage, "dataset-metadata.json"), "w"))
        if N.kaggle_team(cfg, owner, SLUG) is None:
            rc, out = N.kaggle(cfg, "datasets", "create", "-p", stage, "-q")
            if rc != 0 or "error" in out.lower() and "being created" not in out.lower():
                N.log(f"[topup] create on {owner} failed: {out.strip()[-300:]}")
                continue
        t0, st = time.time(), ""
        while time.time() - t0 < 3 * 3600 and "ready" not in st:
            rc, st = N.kaggle(cfg, "datasets", "status", f"{owner}/{SLUG}", timeout=120)
            if "ready" not in st:
                time.sleep(60)
        rc, out = N.kaggle(cfg, "datasets", "metadata", f"{owner}/{SLUG}", "--update", "-p", stage, timeout=300)
        if "successfully" not in out:
            N.log(f"[topup] collaborators NOT set: {out.strip()[-200:]}")
        size = N.wait_size(cfg, owner, SLUG, local)
        if size and size >= 0.95 * local:
            shutil.rmtree(stage, ignore_errors=True)
            n = 0
            for p in files:
                if os.path.basename(os.path.dirname(p)) == "images":
                    os.remove(p); n += 1
            with N.UP_LOCK:
                u = N.uploaded()
                u["_topup"] = dict(owner=owner, slug=SLUG, bytes=local, kaggle_bytes=size, pictures_removed_locally=n,
                                   t=time.strftime("%Y-%m-%d %H:%M:%S"))
                json.dump(u, open(os.path.join(N.ROOT, "_uploaded.json"), "w"), indent=1)
            N.log(f"[topup] on {owner}/{SLUG}, {local / 1e9:.2f} GB (Kaggle {size / 1e9:.2f}); local pictures removed")
            return True
        N.log(f"[topup] on {owner}: not verified (status {st.strip()!r}, size {size}, local {local})")
    return False


EVENT = 50                                                              # pictures one fast event keeps (measured)


def plan():
    """the missing fast pictures (fast / all = SHARE["fast"] over the whole set) in whole EVENTS: one event keeps ~50
    pictures, so a pair asked for 8-15 pictures records 50 (2026-12-03: the per-pair plan of v6_shares --plan-topup
    would have given ~26k instead of ~10.6k). One event per pair, spread round-robin over the roads and, within a
    road, over its experts that make fast (recorded fast > 0); topup.json = {road: {expert: 1}} (1 = one event:
    record_v6 --topup records until it has 1 picture more than now)."""
    import glob
    import v6_shares as V
    import record_v6 as R6
    roads = sorted(d for d in glob.glob(os.path.join(N.ROOT, "loop_v6_*")) if os.path.isdir(d))
    total, able = {}, {}
    for d in roads:
        got = V.recount(d)
        for e, kinds in got.items():
            for k, n in kinds.items():
                total[k] = total.get(k, 0) + n
        able[os.path.basename(d)] = sorted(e for e, kinds in got.items() if kinds.get("fast", 0) > 0)
    T, F = sum(total.values()), total.get("fast", 0)
    need = max(0.0, (R6.SHARE["fast"] * T - F) / (1 - R6.SHARE["fast"]))
    events = int(round(need / EVENT))
    path = os.path.join(N.ROOT, "topup.json")
    if os.path.exists(path):
        shutil.copy(path, os.path.join(N.ROOT, f"topup_before_{time.strftime('%H%M%S')}.json"))
    out, i, rr = {}, 0, [r for r in sorted(able) if able[r]]
    while i < events and rr:
        for r in rr:                                                     # one round: one event per road
            if i >= events:
                break
            done_here = len(out.get(r, {}))
            if done_here >= len(able[r]):
                continue
            off = zlib.crc32(r.encode()) % len(able[r])                     # each road starts at another expert
            out.setdefault(r, {})[able[r][(off + done_here) % len(able[r])]] = 1
            i += 1
        if all(len(out.get(r, {})) >= len(able[r]) for r in rr):
            break
    json.dump(out, open(path, "w"), indent=1)
    N.log(f"[topup] plan: {T} pictures, fast {F} ({100 * F / T:.1f} %); needs {need:.0f} more = {events} events of "
          f"~{EVENT}; {i} placed on {len(out)} roads -> {path}")


def check():
    out = subprocess.run([N.PY, os.path.join(HERE, "v6_shares.py")], cwd=HERE, capture_output=True, text=True).stdout
    N.log("[topup] shares now: " + out.replace("\n", " | "))


def main():
    ap = argparse.ArgumentParser()
    for a in ("plan", "record", "upload", "check"):
        ap.add_argument("--" + a, action="store_true")
    ap.add_argument("--ports", default=",".join(map(str, N.POOL)))
    ap.add_argument("--roads", default="")
    ap.add_argument("--skip", default="")
    a = ap.parse_args()
    every = not (a.plan or a.record or a.upload or a.check)
    if every or a.plan:
        plan()
    if every or a.record:
        todo = json.load(open(os.path.join(N.ROOT, "topup.json")))
        finished = set(json.load(open(RUNS)).get("_done", [])) if os.path.exists(RUNS) else set()
        roads = [r for r in sorted(todo) if (not a.roads or r in a.roads.split(",")) and r not in a.skip.split(",")
                 and r not in finished]
        record(roads, [int(p) for p in a.ports.split(",")])
    if every or a.upload:
        for attempt in range(3):
            if upload():
                break
            time.sleep(300)
    if every or a.check:
        check()
    N.log("topup end" if every or a.check else "[topup] step done")


if __name__ == "__main__":
    main()
