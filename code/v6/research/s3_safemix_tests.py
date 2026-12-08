"""Final (session 3, step 118,000) v6.1 / v6.2 / v6.3: safe + 3 / 4 / 6 % on the 16 validation roads and the 5 tracks,
after auto_tests.py has done its standard s3 set for all three. One file name per model (no --skip-done collisions,
see v60_safemix_tests.py)."""
import json, os, sys, subprocess, time
V6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, V6)
import auto_tests as A                                                   # noqa: E402

MODELS = ["v61", "v63", "v62"]                                           # the two leaders first
while True:
    done = set(json.load(open(A.STATE))) if os.path.exists(A.STATE) else set()
    if all(f"{m}/s3" in done for m in MODELS) and not A.tests_running():
        break
    time.sleep(60)


def run(m, name, extra):
    A.log(f"s3 safe-mix: {name}")
    procs = []
    for i, port in enumerate(A.PORTS):
        procs.append(subprocess.Popen(
            [sys.executable, os.path.join(V6, "live_val_tests.py"), "--ckpts", "s3", "--models", m, "--name", name,
             "--skip-done", "--port", str(port), "--shard", f"{i}/{len(A.PORTS)}"] + extra,
            cwd=A.DRIVER, stdout=subprocess.DEVNULL, stderr=open(os.path.join(A.LOGS, f"{name}_{port}.err"), "a")))
        time.sleep(2)
    for p in procs:
        p.wait()
    A.log(f"s3 safe-mix: {name} done")


for m in MODELS:
    run(m, f"safemix_{m}_s3", ["--phase", "safe3,safe4,safe6"])
    run(m, f"safemix_{m}_tracks_s3", ["--roads", "tracks", "--phase", "safe3,safe4,safe6"])
A.log("s3 safe-mix: ALL DONE")
