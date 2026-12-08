"""v6.0's best session-2 checkpoint (81,152) with safe + 3 / 4 / 6 %, on the 16 validation roads and the 5 tracks.
Own file names: v60_ck_tests.py's last two steps reused safe3_s2 / safe3_tracks_s2, whose --skip-done matched the
v6.2 / v6.3 rows already there, so v6.0 was never driven."""
import os, sys, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import auto_tests as A
V6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

while A.tests_running():
    time.sleep(30)


def run(name, extra):
    A.log(f"v6.0 safe-mix: {name}")
    procs = []
    for i, port in enumerate(A.PORTS):
        procs.append(subprocess.Popen(
            [sys.executable, os.path.join(V6, "live_val_tests.py"), "--ckpts", "s2", "--models", "v60", "--name", name,
             "--skip-done", "--port", str(port), "--shard", f"{i}/{len(A.PORTS)}"] + extra,
            cwd=A.DRIVER, stdout=subprocess.DEVNULL, stderr=open(os.path.join(A.LOGS, f"{name}_{port}.err"), "a")))
        time.sleep(2)
    for p in procs:
        p.wait()
    A.log(f"v6.0 safe-mix: {name} done")


run("safemix_v60_s2", ["--phase", "safe3,safe4,safe6"])
run("safemix_v60_tracks_s2", ["--roads", "tracks", "--phase", "safe3,safe4,safe6"])
A.log("v6.0 safe-mix: ALL DONE")
