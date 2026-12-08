"""Live drive tests of the v6 runs on the 16 validation roads (never trained on), the operator watching (2026-12-06):
every variant's best checkpoint, first at 3 % (mode 0), then in safe mode (mode 1, % 0). Per road the 4 variants one
after the other, so the same road is seen 4 times in a row. 3 laps per run (laps done of 3, lap time, seconds over
the line). the operator closes the simulator when a car leaves the road: it is relaunched and the tests go on.
    py -3.13 project/v6/live_val_tests.py --ckpts s1            (best_val.pt of mask_work/v6runs/<m>/s1)
    --phase 3pct|safe|both   --roads a,b   --models v60,v61   --skip-done
Results: v6/roads/drive_logs/live_val_<ckpts>.jsonl (one line per run) + live_val_<ckpts>.log (everything)
"""
import argparse
import json
import os
import subprocess
import sys
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
DRIVER = os.path.dirname(CM)
SIM = r"C:\DonkeySim\sim\DonkeySimWin\donkey_sim.exe"
RUNS = r"C:\DonkeySim\mask_work\v6runs"
LOGS = os.path.join(HERE, "roads", "drive_logs")
MODELS = ["v60", "v61", "v62", "v63"]
PHASES = {"3pct": dict(pct=3.0, mode=0), "safe": dict(pct=0.0, mode=1)}
PHASES.update({f"p{k}": dict(pct=float(k), mode=0) for k in range(9)})   # 0..8 %: v6's experts span 0-8.6 %
PHASES["safe3"] = dict(pct=3.0, mode=1, keep=True)        # experiment (2026-12-06): safe + 3 % together
PHASES.update({f"safe{k}": dict(pct=float(k), mode=1, keep=True) for k in range(1, 9) if k != 3})   # (2026-12-06
#   ~23:35: more safe + % combinations)
TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]   # the test set (v5 order)


def sim_up(port):
    """the simulator serving this port: the default one (no --port: 9091 + 9092) or the one started with --port"""
    for p in psutil.process_iter(["name", "cmdline"]):
        if not (p.info["name"] or "").lower().startswith("donkey_sim"):
            continue
        cl = p.info["cmdline"] or []
        own = cl[cl.index("--port") + 1] if "--port" in cl else None
        if (own is None and port == 9091) or own == str(port):
            return p
    return None


def set_title(port, text):
    """the simulator window's title shows what drives (no car label: car_config could change what the camera sees)"""
    import ctypes
    from ctypes import wintypes
    p = sim_up(port)
    if p is None:
        return
    u = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        pid = wintypes.DWORD()
        u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == p.pid and u.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True
    u.EnumWindows(each, 0)
    for h in found:
        u.SetWindowTextW(h, text)


def ensure_sim(log, port):
    p = sim_up(port)
    if p is None:
        log(f"simulator on {port} not running: starting it")
        extra = [] if port == 9091 else ["--port", str(port), "-logFile",
                                         os.path.join(os.environ["TEMP"], f"donkey_sim_{port}.log")]
        subprocess.Popen([SIM] + extra, cwd=os.path.dirname(SIM))
        for _ in range(60):
            time.sleep(1)
            p = sim_up(port)
            if p:
                break
        time.sleep(30)                                                   # let it open its port (night_v6: 30 s)
    try:
        p.nice(psutil.HIGH_PRIORITY_CLASS)                               # sim_performance_setup: High priority
    except Exception:                                                    # noqa: BLE001
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="s1")
    ap.add_argument("--ckpt-path", default=None, help="any checkpoint (relative to project/), e.g. v5's "
                    "v5/runs/v56/v56_final.pt (2026-12-06: v5.6 on the v6 validation roads); --models = its label")
    ap.add_argument("--file", default="best_val.pt", help="checkpoint file in runs/<m>/ (2026-12-06: val_s<step>.pt to test the earlier validation checkpoints)")
    ap.add_argument("--phase", default="both", help="3pct | safe | both | a list: p0,p1,...,p6,safe")
    ap.add_argument("--roads", default=None, help="a,b | tracks (the 5 original tracks) | default: the 16 validation roads")
    ap.add_argument("--name", default=None, help="results name (default live_val_<ckpts>)")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--port", type=int, default=9091, help="simulator port: 9091, 9095, 9097, 9099 as the recording "
                    "(night_v6.POOL; never 9092: the first simulator's)")
    ap.add_argument("--shard", default="0/1", help="k/n: this runner takes every n-th test, from the k-th")
    a = ap.parse_args()
    k_sh, n_sh = map(int, a.shard.split("/"))
    roads = (TRACKS if a.roads == "tracks" else a.roads.split(",")) if a.roads else \
        json.load(open(os.path.join(HERE, "roads", "training_roads.json")))["validation"]
    models = a.models.split(",")
    phases = ["3pct", "safe"] if a.phase == "both" else a.phase.split(",")
    name = a.name or f"live_val_{a.ckpts}"
    os.makedirs(LOGS, exist_ok=True)
    tag = "" if a.port == 9091 else f"_{a.port}"                          # one result / log file per simulator
    out = os.path.join(LOGS, f"{name}{tag}.jsonl")
    logf = open(os.path.join(LOGS, f"{name}{tag}.log"), "a", encoding="utf8")

    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    traces = os.path.join(LOGS, name)                                    # every frame of every run (drive_v6 --save)
    os.makedirs(traces, exist_ok=True)

    def trace(ph, road, m):
        return os.path.join(traces, f"{ph}_{road}_{m}.npz")

    done = set()
    if a.skip_done:
        import glob
        for f in glob.glob(os.path.join(LOGS, f"{name}*.jsonl")):          # every simulator's results
            for ln in open(f):
                j = json.loads(ln)
                done.add((j["phase"], j["road"], j["model"]))           # any result = done, never redone (the operator)
    tasks = [(ph, road, m) for ph in phases for road in roads for m in models]
    for i, (ph, road, m) in enumerate(tasks):
        if True:
            if True:
                if i % n_sh != k_sh or (ph, road, m) in done:
                    continue
                ck = os.path.join(CM, a.ckpt_path) if a.ckpt_path else os.path.join(RUNS, m, a.ckpts, "runs", m, a.file)
                ensure_sim(log, a.port)
                label = "SAFE + {:g} %".format(PHASES[ph]["pct"]) if PHASES[ph].get("keep") else "SAFE mode" if ph == "safe" else "{:g} %".format(PHASES[ph]["pct"])
                set_title(a.port, f"{m[:2]}.{m[2:]}  |  {label}  |  {road}  |  "
                                  f"sim {a.port}  |  test {i + 1}/{len(tasks)}")
                log(f"{ph} | {road} | {m}")
                cmd = [sys.executable, os.path.join(HERE, "drive_v6.py"), "--ckpt", ck, "--scene", road,
                       "--pct", str(PHASES[ph]["pct"]), "--mode", str(PHASES[ph]["mode"]), "--runs", "1",
                       *(["--keep-pct"] if PHASES[ph].get("keep") else []),
                       "--laps", str(a.laps), "--port", str(a.port), "--save", os.path.relpath(trace(ph, road, m), CM)]
                r = subprocess.run(cmd, cwd=DRIVER, capture_output=True, text=True)
                summ = [ln for ln in r.stdout.splitlines() if ln.startswith("SUMMARY ")]
                if not summ:
                    log(f"  NO RESULT (exit {r.returncode}): {(r.stderr or r.stdout)[-600:]}")
                    res = dict(result="error", laps_completed=0, lap_times=[], seconds_with_3plus_out=None)
                else:
                    res = json.loads(summ[-1][8:])["runs"][0]
                row = dict(phase=ph, road=road, model=m, ckpt_step=None, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                           trace=os.path.relpath(trace(ph, road, m), CM) if os.path.exists(trace(ph, road, m)) else None,
                           **res)
                try:
                    row["ckpt_step"] = json.loads(summ[-1][8:]).get("step")
                except Exception:                                        # noqa: BLE001
                    pass
                if row["trace"]:                                         # timing health of this run (4 simulators:
                    import numpy as np                                   # must match the 1-simulator reference:
                    tr_ = np.load(trace(ph, road, m))                    # delay ~15 ms, 0 gaps)
                    arr = tr_["run1"] if "run1" in tr_ else None
                    if arr is not None and len(arr) > 2:
                        dt = np.diff(arr[:, 0])
                        row.update(frames=len(arr), gaps_over_75ms=int((dt > 0.075).sum()),
                                   delay_p50=round(float(np.percentile(arr[:, 6], 50)), 1),
                                   delay_p99=round(float(np.percentile(arr[:, 6], 99)), 1))
                        row["timing_ok"] = row["gaps_over_75ms"] <= 1 and row["delay_p50"] <= 20
                open(out, "a").write(json.dumps(row) + "\n")
                log(f"  -> {res['result']}: {res['laps_completed']}/{a.laps} laps {res['lap_times']} | "
                    f"{res.get('seconds_with_3plus_out')} s over the line | {res.get('metres_driven')} m | delay "
                    f"{row.get('delay_p50')}/{row.get('delay_p99')} ms, gaps {row.get('gaps_over_75ms')}"
                    + ("" if row.get("timing_ok", True) else "  <<< TIMING WORSE THAN 1 SIMULATOR"))
                if res["result"] == "simulator closed":
                    time.sleep(3)                                        # the operator closed it: off the road
    log("ALL DONE")


if __name__ == "__main__":
    main()
