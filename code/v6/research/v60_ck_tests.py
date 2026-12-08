"""User 2026-12-06 ~21:00: when v6.0's session 2 lands, test its step-60,704 checkpoint (val_s060704.pt) with the same
tests as every best checkpoint (validation roads 3 % + safe, tracks 0-8 % + safe), beside the best one that auto_tests
already tests. Bonus (cheap, for the ranking table): safe + 3 % on both v6.0 checkpoints.
Waits for "v60 s2: ALL TESTS DONE" in auto_tests.log (written after this script started), 4 simulators.
    py -3.13 project/v6/research/v60_ck_tests.py
"""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
sys.path.insert(0, V6)
import auto_tests as A                                                   # noqa: E402

LOG = os.path.join(A.LOGS, "auto_tests.log")
start = os.path.getsize(LOG)
while True:                                                              # v6.0 s2 landed and its normal tests ended
    with open(LOG, encoding="utf8", errors="replace") as f:
        f.seek(start)
        if "v60 s2: ALL TESTS DONE" in f.read():
            break
    time.sleep(60)
while A.tests_running():
    time.sleep(60)


def run(name, extra):
    A.log(f"v6.0 extra tests: {name}")
    procs = []
    for i, port in enumerate(A.PORTS):
        procs.append(subprocess.Popen(
            [sys.executable, os.path.join(V6, "live_val_tests.py"), "--ckpts", "s2", "--models", "v60", "--name", name,
             "--skip-done", "--port", str(port), "--shard", f"{i}/{len(A.PORTS)}"] + extra,
            cwd=A.DRIVER, stdout=subprocess.DEVNULL, stderr=open(os.path.join(A.LOGS, f"{name}_{port}.err"), "a")))
        time.sleep(2)
    for p in procs:
        p.wait()
    A.log(f"v6.0 extra tests: {name} done")


ck = ["--file", "val_s060704.pt"]
run("live_val_s2_v60ck060704", ck + ["--phase", "3pct,safe"])
run("tracks_s2_v60ck060704", ck + ["--roads", "tracks", "--phase", A.TRACK_PHASES])
run("safe3_s2_v60ck060704", ck + ["--phase", "safe3"])
run("safe3_tracks_s2_v60ck060704", ck + ["--roads", "tracks", "--phase", "safe3"])
run("safe3_s2", ["--phase", "safe3"])                                    # v6.0's best checkpoint, same files as v62/v63
run("safe3_tracks_s2", ["--roads", "tracks", "--phase", "safe3"])
A.log("v6.0 extra tests: ALL DONE")
