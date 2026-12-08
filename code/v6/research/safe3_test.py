"""Experiment (2026-12-06): safe mode AND 3 % given together (an input pair never seen in training: the safe expert
was always trained with % 0) -> how does the model read it? v6.3 + v6.2 session-2 best checkpoints, the 16 validation
roads and the 5 tracks, after every scheduled live test (checkpoint scan included). Compare with the same checkpoints'
"3pct" and "safe" runs (live_val_s2 / tracks_s2). Results: drive_logs/safe3_s2*, safe3_tracks_s2*.
"""
import os, subprocess, sys, time
import psutil
V6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, V6)
import auto_tests as A                                                   # noqa: E402


def busy():
    return A.tests_running() or any("ckpt_scan.py" in " ".join(p.info["cmdline"] or [])
                                    for p in psutil.process_iter(["cmdline"]))


while busy():
    time.sleep(60)
for name, extra in (("safe3_s2", []), ("safe3_tracks_s2", ["--roads", "tracks"])):
    A.log(f"experiment {name}: safe + 3 % together, v62 + v63 (s2 best)")
    procs = [subprocess.Popen([sys.executable, os.path.join(V6, "live_val_tests.py"), "--ckpts", "s2", "--models", "v62,v63",
                               "--name", name, "--skip-done", "--phase", "safe3", "--port", str(port),
                               "--shard", f"{i}/{len(A.PORTS)}"] + extra, cwd=A.DRIVER, stdout=subprocess.DEVNULL,
                              stderr=open(os.path.join(A.LOGS, f"{name}_{port}.err"), "a"))
             for i, port in enumerate(A.PORTS)]
    for p in procs:
        p.wait()
    A.log(f"experiment {name}: done")
