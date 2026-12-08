"""When did a run lose a test track? (2026-12-06: v6.3's best checkpoint of session 2 (step 81,152) drives the
validation roads better than session 1's (30,253) but lost roboracingleague_1 (3 laps in 7/10 phases -> 0) and warren.)
Tests the saved validation checkpoints val_s<step>.pt on the given tracks, all track phases (p0-p8 + safe), 4 simulators,
when no other live test is running; results drive_logs/ckscan_<model>_s<step>.* + a summary.
    py -3.13 project/v6/research/ckpt_scan.py v63 roboracingleague_1,warren s2:040455 s2:060704 ...
"""
import json, os, subprocess, sys, time, glob
HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
sys.path.insert(0, V6)
import auto_tests as A                                                   # noqa: E402

m, roads, cks = sys.argv[1], sys.argv[2], sys.argv[3:]
while A.tests_running():                                                 # the PC's simulators are busy: wait
    time.sleep(60)
for ck in cks:
    sess, step = ck.split(":")
    name = f"ckscan_{m}_s{step}"
    A.log(f"ckpt scan {m} {sess} val_s{step}.pt on {roads}")
    procs = []
    for i, port in enumerate(A.PORTS):
        procs.append(subprocess.Popen(
            [sys.executable, os.path.join(V6, "live_val_tests.py"), "--ckpts", sess, "--file", f"val_s{step}.pt",
             "--models", m, "--name", name, "--skip-done", "--roads", roads, "--phase", A.TRACK_PHASES,
             "--port", str(port), "--shard", f"{i}/{len(A.PORTS)}"],
            cwd=A.DRIVER, stdout=subprocess.DEVNULL, stderr=open(os.path.join(A.LOGS, f"{name}_{port}.err"), "a")))
        time.sleep(2)
    for p in procs:
        p.wait()
    rows = [json.loads(l) for f in glob.glob(os.path.join(A.LOGS, f"{name}*.jsonl")) for l in open(f)]
    for r in roads.split(","):
        rr = [x for x in rows if x["road"] == r]
        A.log(f"  step {int(step)} {r}: laps {sum(x['laps_completed'] for x in rr)}/{3 * len(rr)}, "
              f"full {sum(x['laps_completed'] == 3 for x in rr)}/{len(rr)}")
A.log("ckpt scan done")
