"""Explainability of v6 (2026-12-07): drives that keep every camera picture, for the offline studies
(v6_explain.py). v6.0 and v6.1 at their best setting (safe + 6 %) on the 5 original tracks and the 16 validation roads;
v5.1 at 3 % on the 16 validation roads (its 5-track drives are drive_logs/video_v51). 2 laps each, 4 simulators in
parallel (ports 9091/9095/9097/9099). Finished drives are skipped when run again.
    py -3.13 project/v6/research/v6_explain_drives.py   -> v6/roads/explain_v6/<model>/<scene>.npz (+ _frames1)"""
import json, os, subprocess, sys, threading, queue, time
HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
CM = os.path.dirname(V6)
DRIVER = os.path.dirname(CM)
sys.path.insert(0, V6)
import live_val_tests as L                                                # ensure_sim (starts a simulator per port)

TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]
VAL = json.load(open(os.path.join(V6, "roads", "training_roads.json")))["validation"]
CK = {"v60": os.path.join(DRIVER, "livraison", "models", "v6", "v60_final_118000.pt"),
      "v61": os.path.join(DRIVER, "livraison", "models", "v6", "v61_final_118000.pt"),
      "v51": os.path.join(DRIVER, "donkey-v5", "v5", "checkpoints", "v51.pt")}
SET = {"v60": ["--mode", "1", "--keep-pct", "--pct", "6"], "v61": ["--mode", "1", "--keep-pct", "--pct", "6"],
       "v51": ["--pct", "3"]}
REL = "v6/roads/explain_v6"
PORTS = [9091, 9095, 9097, 9099]
LOG = os.path.join(CM, REL, "drives.log")
os.makedirs(os.path.join(CM, REL), exist_ok=True)


def log(m):
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    open(LOG, "a", encoding="utf8").write(line + "\n")


tasks = queue.Queue()
for m in ("v60", "v61"):
    for s in TRACKS + VAL:
        tasks.put((m, s))
for s in VAL:
    tasks.put(("v51", s))


def worker(port):
    L.ensure_sim(log, port)
    while True:
        try:
            m, s = tasks.get_nowait()
        except queue.Empty:
            return
        rel = f"{REL}/{m}/{s}.npz"
        os.makedirs(os.path.join(CM, REL, m), exist_ok=True)
        if os.path.exists(os.path.join(CM, rel.replace(".npz", ".json"))):
            continue
        cmd = [sys.executable, os.path.join(V6, "drive_v6.py"), "--ckpt", CK[m], "--scene", s, *SET[m], "--runs", "1",
               "--laps", "2", "--port", str(port), "--save", rel, "--save-frames", "2400"]
        for attempt in range(2):
            L.ensure_sim(log, port)
            r = subprocess.run(cmd, cwd=DRIVER, capture_output=True, text=True, errors="replace", timeout=600)
            summ = [ln for ln in r.stdout.splitlines() if ln.startswith("SUMMARY ")]
            if summ:
                run = json.loads(summ[-1][8:])["runs"][0]
                json.dump(run, open(os.path.join(CM, rel.replace(".npz", ".json")), "w"), indent=1)
                log(f"{m} {s} port {port}: {run['result']}, laps {run['laps_completed']}, over {run['seconds_with_3plus_out']} s")
                break
            log(f"{m} {s} port {port}: NO RESULT (try {attempt + 1}) {r.stderr[-300:]}")


th = [threading.Thread(target=worker, args=(p,)) for p in PORTS]
for t in th:
    t.start(); time.sleep(5)
for t in th:
    t.join()
log("ALL DRIVES DONE")
