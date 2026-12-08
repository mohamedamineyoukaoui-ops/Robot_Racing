"""Final (session 3) v6.0: the same safe + 3 / 4 / 6 % set as s3_safemix_tests.py gave v6.1 / v6.2 / v6.3, on the 16
validation roads and the 5 tracks, after auto_tests.py has done its standard s3 set for v6.0 (roads 3 % + safe,
tracks 0-8 % + safe). Own file names per model (no --skip-done collisions, see v60_safemix_tests.py).
    py -3.13 project/v6/research/v60_s3_safemix_tests.py     (waits for v60/s3 in auto_tests.json)"""
import json, os, sys, subprocess, time
V6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, V6)
import auto_tests as A                                                   # noqa: E402

M = "v60"
while True:
    done = set(json.load(open(A.STATE))) if os.path.exists(A.STATE) else set()
    if f"{M}/s3" in done and not A.tests_running():
        break
    time.sleep(60)


def run(name, extra):
    A.log(f"s3 safe-mix: {name}")
    procs = []
    for i, port in enumerate(A.PORTS):
        procs.append(subprocess.Popen(
            [sys.executable, os.path.join(V6, "live_val_tests.py"), "--ckpts", "s3", "--models", M, "--name", name,
             "--skip-done", "--port", str(port), "--shard", f"{i}/{len(A.PORTS)}"] + extra,
            cwd=A.DRIVER, stdout=subprocess.DEVNULL, stderr=open(os.path.join(A.LOGS, f"{name}_{port}.err"), "a")))
        time.sleep(2)
    for p in procs:
        p.wait()
    A.log(f"s3 safe-mix: {name} done")


run(f"safemix_{M}_s3", ["--phase", "safe3,safe4,safe6"])
run(f"safemix_{M}_tracks_s3", ["--roads", "tracks", "--phase", "safe3,safe4,safe6"])
A.log("s3 safe-mix v60: ALL DONE")
