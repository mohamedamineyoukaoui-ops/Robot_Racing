"""Drive v5 models on the v6 roads (drive_v6.py), one series after another, and keep every result:
    roads/drive_logs/<model>_p<pct>_<laps>laps_<road>.log    the full log of each run
    roads/road_tests.json                                    every run's result line
    docs/v6/v6_road_tests.md                                 the tables (laps done, lap times, seconds over the line)
Waits first until no other drive_v6.py is running (two drivers = two cars in the simulator).

    py -3.13 project/v6/road_tests.py v51:3:3 v51:6:3 v56:3:3      (model:pct:laps; v46:0.8:3 = v4.6 at pace 0.8)
    py -3.13 project/v6/road_tests.py --table                       (only rebuild the md)
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
LOGS = os.path.join(HERE, "roads", "drive_logs")
RESULTS = os.path.join(HERE, "roads", "road_tests.json")
MD = os.path.join(CM, "docs", "v6", "v6_road_tests.md")
CKPT = {"v51": "v5/kaggle_out/v51/runs/v51/best_val_e033.pt", "v56": "v5/runs/v56/v56_final.pt",
        "v46": "v46/runs/v46/epoch_045.pt"}
LABEL = {"v51": "v5.1", "v56": "v5.6", "v46": "v4.6"}


def speed(model, pct):
    return f"pace {pct:g}" if model == "v46" else f"{pct:g} %"


def command(model, pct, laps, name):
    if model == "v46":                                                   # v4.6: no % input, a pace (its best: 0.8)
        return [sys.executable, os.path.join(HERE, "universal_drive_v6.py"), "--version", "v46", "--ckpt", CKPT[model],
                "--pace", str(pct), "--scene", name, "--runs", "1", "--laps", str(laps)]
    return [sys.executable, os.path.join(HERE, "drive_v6.py"), "--ckpt", CKPT[model], "--pct", str(pct),
            "--scene", name, "--runs", "1", "--laps", str(laps)]
ROADS = ["rrl", "gtrack", "warren", "warehouse", "monaco", "mix1", "mix2", "mix3", "mix4", "mix5", "chain1"]


def others_running():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object "
                          "{ $_.CommandLine -like '*drive_v6.py*' -or $_.CommandLine -like '*universal_drive_v6.py*' }).Count"], capture_output=True, text=True)
    try:
        return int(out.stdout.strip())                                   # empty answer = unknown: assume running
    except ValueError:
        return 1


def load():
    return json.load(open(RESULTS)) if os.path.exists(RESULTS) else []


def table():
    res = load()
    series = []
    for r in res:
        k = (r["model"], r["pct"], r["laps"])
        if k not in series:
            series.append(k)
    out = ["# v5 models on the v6 roads", "",
           "Each cell: laps completed of the laps asked, the lap times (s), seconds with 3+ wheels over the painted "
           "line, and how the run ended. Standing start on the start line, the model drives from the camera "
           "(`project/v6/drive_v6.py`, the v5 test with the v6 road and look installed). Roads and looks: "
           "[v6_roads.md](v6_roads.md). Results: `project/v6/roads/road_tests.json`, logs: "
           "`project/v6/roads/drive_logs/`.", ""]
    for m, pct, laps in series:
        rows = [r for r in res if (r["model"], r["pct"], r["laps"]) == (m, pct, laps)]
        done = sum(r["laps_completed"] == laps for r in rows)
        clean = sum(r["laps_completed"] == laps and r["seconds_with_3plus_out"] == 0 for r in rows)
        out += [f"## {LABEL.get(m, m)} at {speed(m, pct)}, {laps} laps: finished {done} of {len(rows)} roads, clean {clean}",
                "", "| Road | Laps | Lap times (s) | Seconds over | Metres before the first excursion | Ended | When |",
                "|---|---|---|---|---|---|---|"]
        for r in rows:
            out.append(f"| {r['road'].replace('loop_v6_', '')} | {r['laps_completed']}/{laps} | "
                       f"{' '.join(f'{t:.2f}' for t in r['lap_times']) or '-'} | {r['seconds_with_3plus_out']} | "
                       f"{r['metres_before_first_excursion']} | {r['result']} | {r['when']} |")
        out.append("")
    os.makedirs(os.path.dirname(MD), exist_ok=True)
    open(MD, "w", encoding="utf-8").write("\n".join(out))


def run(model, pct, laps):
    for road in ROADS:
        name = f"loop_v6_{road}"
        log = os.path.join(LOGS, f"{model}_p{pct}_{laps}laps_{name}.log")
        for attempt in range(3):                                         # a CUDA failure (the GPU is shared with
            with open(log, "w") as f:                                    # the road generator) is not the road's
                subprocess.run(command(model, pct, laps, name), cwd=CM, stdout=f, stderr=subprocess.STDOUT)
            text = open(log, errors="replace").read()
            if "ConnectionRefusedError" in text:                         # no simulator: wait for it, not a result
                print(f"  {name}: no simulator, waiting for it", flush=True)
                while "ConnectionRefusedError" in text:
                    time.sleep(30)
                    with open(log, "w") as f:
                        subprocess.run(command(model, pct, laps, name), cwd=CM, stdout=f, stderr=subprocess.STDOUT)
                    text = open(log, errors="replace").read()
            if any(ln.startswith("{") for ln in text.splitlines()) or "CUDA" not in text:
                break
            print(f"  {name}: CUDA error, retry {attempt + 1} in 30 s", flush=True)
            time.sleep(30)
        line = [ln for ln in open(log, errors="replace") if ln.startswith("{")]
        r = json.loads(line[-1]) if line else dict(result="no result (see the log)", laps_completed=0, lap_times=[],
                                                    seconds_with_3plus_out=None, metres_before_first_excursion=None)
        r.update(model=model, pct=pct, laps=laps, road=name, when=time.strftime("%Y-%m-%d %H:%M"))
        res = load()
        res.append(r)
        json.dump(res, open(RESULTS, "w"), indent=1)
        table()
        print(f"{LABEL[model]} {speed(model, pct)} {name}: {r['result']}, {r['laps_completed']}/{laps}, {r['lap_times']}, "
              f"over {r['seconds_with_3plus_out']} s", flush=True)


def import_first_runs():
    """the first 2-lap runs (logs <model>_p<pct>_loop_v6_<road>.log, before this script), once"""
    res = load()
    have = {(r["model"], r["pct"], r["laps"], r["road"]) for r in res}
    for f in sorted(os.listdir(LOGS)):
        if "laps_" in f or not f.endswith(".log") or "_loop_v6_" not in f:
            continue
        m, p = f.split("_")[0], int(f.split("_")[1][1:])
        road = f[f.index("loop_v6_"):-4]
        line = [ln for ln in open(os.path.join(LOGS, f), errors="replace") if ln.startswith("{")]
        if not line or (m, p, 2, road) in have:                          # stopped before a result: not a run
            continue
        r = json.loads(line[-1])
        r.update(model=m, pct=p, laps=2, road=road,
                 when=time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(os.path.join(LOGS, f)))))
        res.append(r)
    json.dump(res, open(RESULTS, "w"), indent=1)
    table()


def main():
    if sys.argv[1:] == ["--table"]:
        table()
        return
    os.makedirs(LOGS, exist_ok=True)
    while others_running():
        time.sleep(20)
    import_first_runs()
    for spec in sys.argv[1:]:
        m, p, l = spec.split(":")
        run(m, float(p) if m == "v46" else int(p), int(l))
    print("all series done", flush=True)


if __name__ == "__main__":
    main()
