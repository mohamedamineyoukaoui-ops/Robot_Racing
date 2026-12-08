"""Automatic live tests of every new v6 checkpoint (2026-12-06): whenever the chain has downloaded a finished
session (mask_work/v6runs/<m>/s<k>/runs/<m>/best_val.pt, k >= 2, and chain.json has moved past it), that model's best
checkpoint is tested exactly like the s1 ones, on the 4 simulators at once (ports 9091/9095/9097/9099):
  1. the 16 validation roads: 3 %, then safe           -> drive_logs/live_val_s<k>*.jsonl, docs/v6/live_val_s<k>*.md
  2. the 5 original tracks: 0..8 %, then safe          -> drive_logs/tracks_s<k>*.jsonl, docs/v6/tracks_s<k>*.md
One checkpoint at a time, in landing order; waits while any other live test runs. State: drive_logs/auto_tests.json.
    py -3.13 project/v6/auto_tests.py        (runs until stopped; log drive_logs/auto_tests.log)
"""
import glob
import json
import os
import subprocess
import sys
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(os.path.dirname(HERE))
RUNS = r"C:\DonkeySim\mask_work\v6runs"
CHAIN = os.path.join(HERE, "train", "kaggle", "chain.json")
LOGS = os.path.join(HERE, "roads", "drive_logs")
STATE = os.path.join(LOGS, "auto_tests.json")
PORTS = [9091, 9095, 9097, 9099]
MODELS = ["v60", "v61", "v62", "v63"]
TRACK_PHASES = "p0,p1,p2,p3,p4,p5,p6,p7,p8,safe"


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    open(os.path.join(LOGS, "auto_tests.log"), "a", encoding="utf8").write(line + "\n")


def tests_running():
    return [p.pid for p in psutil.process_iter(["cmdline"])
            if any(k in c for c in (p.info["cmdline"] or []) for k in ("live_val_tests.py", "record_v6.py", "night_v6.py",
                                                                         "track_looks_check.py"))]   # recording first


def landed():
    """(model, k) of finished, fully downloaded sessions k >= 2"""
    st = json.load(open(CHAIN)) if os.path.exists(CHAIN) else {}
    out = []
    for m in MODELS:
        for d in glob.glob(os.path.join(RUNS, m, "s*")):
            k = os.path.basename(d)[1:]
            if not k.isdigit() or int(k) < 2:
                continue
            if not os.path.exists(os.path.join(d, "runs", m, "best_val.pt")):
                continue                                                 # a crashed session: no files
            s = st.get(m, {})
            if s.get("session", 0) > int(k) or s.get("status") in ("done", "held"):   # the chain has moved past it
                out.append((m, int(k), os.path.getmtime(os.path.join(d, "runs", m, "best_val.pt"))))
    return [(m, k) for m, k, _ in sorted(out, key=lambda x: x[2])]


def run_set(m, k, extra, name):
    procs = []
    for i, port in enumerate(PORTS):
        procs.append(subprocess.Popen(
            [sys.executable, os.path.join(HERE, "live_val_tests.py"), "--ckpts", f"s{k}", "--models", m,
             "--name", name, "--skip-done", "--port", str(port), "--shard", f"{i}/{len(PORTS)}"] + extra,
            cwd=DRIVER, stdout=subprocess.DEVNULL, stderr=open(os.path.join(LOGS, f"{name}_{port}.err"), "a")))
        time.sleep(2)
    for p in procs:
        p.wait()


def main():
    done = set(json.load(open(STATE))) if os.path.exists(STATE) else set()
    log("auto tests watching for new sessions")
    while True:
        todo = [(m, k) for m, k in landed() if f"{m}/s{k}" not in done]
        if not todo:
            time.sleep(300)
            continue
        m, k = todo[0]
        while tests_running():                                           # another live test is using the simulators
            time.sleep(60)
        ck = os.path.join(RUNS, m, f"s{k}", "runs", m, "best_val.pt")
        try:
            import torch
            step = torch.load(ck, map_location="cpu", weights_only=False).get("step")
        except Exception:                                                # noqa: BLE001
            step = "?"
        log(f"{m} session {k} landed (best checkpoint: step {step}): roads 3 % + safe, then tracks 0-8 % + safe")
        run_set(m, k, [], f"live_val_s{k}")
        log(f"{m} s{k}: validation roads done")
        run_set(m, k, ["--roads", "tracks", "--phase", TRACK_PHASES], f"tracks_s{k}")
        log(f"{m} s{k}: tracks done")
        for name in (f"live_val_s{k}", f"tracks_s{k}"):
            for script in ("live_val_table.py", "live_val_rank.py"):
                subprocess.run([sys.executable, os.path.join(HERE, script), "--ckpts", f"s{k}", "--name", name],
                               cwd=DRIVER, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        done.add(f"{m}/s{k}")
        json.dump(sorted(done), open(STATE, "w"), indent=1)
        log(f"{m} s{k}: ALL TESTS DONE -> docs/v6/live_val_s{k}_ranking.md, docs/v6/tracks_s{k}_ranking.md")


if __name__ == "__main__":
    main()
