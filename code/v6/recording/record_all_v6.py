"""Record v6 on every training road, one simulator (port 9091), then the fast top-up (2026-12-02).

Run ONLY when the operator says "record". Before it starts, it checks (and refuses to run if not):
  - the simulator is open, and is put at High priority (a throttled simulator freezes: docs/v6/v6_experts.md);
  - the screen never turns off on mains power (`powercfg /change monitor-timeout-ac 0`): the freezes come back
    whenever the display is off. KEEP THE LID OPEN; dimming the screen is fine;
  - free disk >= what the remaining roads need (road_gb: ~3 GB per road at ~220 KB per picture) + record_v6.MIN_FREE_GB.
Per road: record_v6.py --scene <road> (resumes by itself: finished sessions are kept). A road is done when its
shares.json exists. After all roads: v6_shares.py --plan-topup, record_v6.py --topup on the roads it names, and
v6_shares.py again (the final ledger).
    py -3.13 project/recording/record_all_v6.py            -> recordings_v6/_queue.log, _console_<road>.txt
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
DRIVER = os.path.dirname(CM)
ROOT = os.path.join(CM, "recordings_v6")
ROADS = os.path.join(CM, "v6", "roads", "training_roads.json")
SIMDATA = os.path.join(DRIVER, "simdata")


def road_gb(road):
    """the road's pictures under the operator's rule (2026-12-03, record_v6.CLEAN_LAPS): 2 clean laps of every expert
    (best + smooth + safe, planned lap times, 20 pictures/s) = 30 % of the road; x ~220 KB (+5 % numbers / masks)"""
    f = json.load(open(os.path.join(SIMDATA, f"family_{road}.json")))
    laps = [f["best_lap"]] + [r["lap"] for r in f["smooth"].values() if r and r.get("ok") and not r.get("dropped")]
    if (f.get("safe") or {}).get("ok"):
        laps.append(f["safe"]["lap"])
    return 2 * sum(laps) * 20 / 0.30 * 0.22e-3 * 1.05
MIN_FREE_GB = 10.0                                           # = record_v6.MIN_FREE_GB
PY = sys.executable


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(os.path.join(ROOT, "_queue.log"), "a") as f:
        f.write(line + "\n")


def ps(cmd):
    return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                          errors="replace").stdout or ""


def preflight(todo):
    out = ps("$p = Get-Process donkey_sim -ErrorAction SilentlyContinue; if ($p) { $p.PriorityClass = 'High'; "
             "$p.PriorityClass } else { 'NONE' }").strip()
    if "High" not in out:
        raise SystemExit(f"simulator not open (or not High priority: {out!r}): start donkey_sim.exe first")
    q = ps("powercfg /query SCHEME_CURRENT SUB_VIDEO VIDEOIDLE")
    ac = re.findall(r"0x[0-9a-fA-F]+", q)
    if not ac or int(ac[-2], 16) != 0:                                   # (AC, DC) current values: AC is the first
        raise SystemExit("the screen turns off on mains power: run  powercfg /change monitor-timeout-ac 0")
    free = shutil.disk_usage(DRIVER).free / 1e9
    need = sum(road_gb(r) for r in todo) + MIN_FREE_GB
    if free < need:
        raise SystemExit(f"disk: {free:.1f} GB free, {need:.1f} GB needed for {len(todo)} roads")
    log(f"preflight OK: simulator High, screen never off, {free:.1f} GB free (need {need:.1f})")


def record(road, *extra):
    con = open(os.path.join(ROOT, f"_console_{road}{'_topup' if extra else ''}.txt"), "a")
    rc = subprocess.run([PY, "-u", os.path.join(HERE, "record_v6.py"), "--scene", road, *extra], cwd=DRIVER,
                        stdout=con, stderr=subprocess.STDOUT).returncode
    con.close()
    return rc


def main():
    os.makedirs(ROOT, exist_ok=True)
    roads = json.load(open(ROADS))["training"]
    todo = [r for r in roads if not os.path.exists(os.path.join(ROOT, r, "complete.json"))]
    preflight(todo)
    log(f"{len(roads)} roads, {len(todo)} to record")
    for k, road in enumerate(todo):
        log(f"start {road} ({k + 1}/{len(todo)})")
        rc = record(road)
        done = os.path.exists(os.path.join(ROOT, road, "complete.json"))
        log(f"end {road}: rc {rc}, {'done' if done else 'NOT done'}")
        if rc != 0 and not done:
            raise SystemExit(f"{road} stopped (rc {rc}): see _console_{road}.txt; run this script again to resume")
    shares = [PY, os.path.join(HERE, "v6_shares.py")]
    subprocess.run(shares + ["--plan-topup"], cwd=HERE)
    topup = os.path.join(ROOT, "topup.json")
    for road in (json.load(open(topup)) if os.path.exists(topup) else {}):
        log(f"top-up {road}")
        record(road, "--topup")
    subprocess.run(shares, cwd=HERE)
    subprocess.run([PY, os.path.join(HERE, "check_v6_data.py"), ROOT], cwd=HERE)   # every session checked
    log("ALL DONE")


if __name__ == "__main__":
    main()
