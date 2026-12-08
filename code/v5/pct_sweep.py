"""Every fully trained v5 model at every speed setting 0..6% on the 5 tracks (3 laps each, v5/drive.py), all values
saved; then v5/pct_sweep.md (one table per model: tracks x %, laps / best lap / seconds over the line / result, and
the exits / stucks). Combinations already driven with the same checkpoint (logs/*.txt) are reused, not driven again.
    py -3.13 v5/pct_sweep.py            # drive the missing runs, then write the md
    py -3.13 v5/pct_sweep.py --md       # only rewrite the md from the logs
"""
import os
import subprocess
import sys
import time

from run_logs import driving_logs

ARCHIVED_CHECKPOINTS = {
    "v5/kaggle_out/v51/runs/v51/best_val_e033.pt": "v5/checkpoints/v51.pt",
    "v5/kaggle_out/v5/runs/v5/best_val_e035.pt": "v5/checkpoints/v5.pt",
    "v5/kaggle_out/v52_final/runs/v52/best_val_e035.pt": "v5/checkpoints/v52.pt",
    "v5/runs/v56/v56_final.pt": "v5/checkpoints/v56.pt",
    "v5/kaggle_out/v53_final/runs/v53/best_val_e032.pt": "v5/checkpoints/v53.pt"
}

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
LOGS = os.path.join(CM, "logs")
MODELS = [("v5.1", "v5/checkpoints/v51.pt"),                    # put the checkpoints in v5/checkpoints/
          ("v5.2", "v5/checkpoints/v52.pt"),                    # (see docs/12_testing.md)
          ("v5", "v5/checkpoints/v5.pt"),
          ("v5.6", "v5/checkpoints/v56.pt"),
          ("v5.3", "v5/checkpoints/v53.pt")]
MODELS = [m for m in MODELS if os.path.exists(os.path.join(CM, m[1]))]     # only the checkpoints present
TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]
PCTS = [0, 1, 2, 3, 4, 5, 6]
EXPERT_LAP = {"roboracingleague_1": 13.75, "generated_track": 6.75, "warren": 10.5, "warehouse": 9.75,
              "mini_monaco": 16.6}
OUT = os.path.join(CM, "docs", "results", "pct_sweep.md")


def done_runs():
    """(ckpt, track, pct) -> the latest run dict, from every v5/drive.py log"""
    out = {}
    for _, filename, summary in driving_logs():
        if summary and summary["runs"]:
            checkpoint = summary["ckpt"].replace("\\", "/")
            key = (ARCHIVED_CHECKPOINTS.get(checkpoint, checkpoint), summary["scene"], float(summary["pct"]))
            out[key] = dict(summary["runs"][0], log=filename)
    return out


def drive(ckpt, track, pct, tag):
    log = os.path.join(LOGS, f"sweep_{tag}_p{pct}_{track}.txt")
    os.makedirs(LOGS, exist_ok=True)
    with open(log, "w") as fo:
        subprocess.run([sys.executable, "-u", os.path.join(HERE, "drive.py"), "--ckpt", ckpt, "--scene", track,
                        "--runs", "1", "--laps", "3", "--pct", str(pct)], cwd=CM, stdout=fo, stderr=subprocess.STDOUT,
                       timeout=900)
    txt = open(log, encoding="utf-8", errors="replace").read()
    if "SUMMARY " not in txt:
        raise SystemExit(f"no result for {tag} {pct}% {track} (simulator closed?): see {log}")


def cell(r, track):
    if r is None:
        return "–"
    laps = r["laps_completed"]
    lt = r["lap_times"]
    best = min(lt[1:]) if len(lt) > 1 else (lt[0] if lt else None)
    res = {"finished": "", "stuck": " **stuck**", "off the road": " **off**", "time out": " **time out**",
           "simulator closed": " closed"}.get(r["result"], " " + r["result"])
    b = f", {best:.2f} s ({100 * (best / EXPERT_LAP[track] - 1):+.1f}%)" if best else ""
    so = r["seconds_with_3plus_out"]
    return f"{laps}/3{b}, {so:g} s over ({r['excursions']}x){res}"


def write_md(runs):
    if not runs or not MODELS:
        raise SystemExit("No local sweep runs or checkpoints available.")
    L = ["# v5 models at every speed setting (0-6%)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by v5/pct_sweep.py from the v5/drive.py logs (logs/). "
         "Each cell: laps completed of 3, best lap after the first (vs the best expert's live lap), seconds with 3+ "
         "wheels over the line (how many times), and how it ended when it did not finish (stuck / off the road).",
         "Expert laps: " + ", ".join(f"{t} {v} s" for t, v in EXPERT_LAP.items()) + ".", ""]
    summary = []
    for name, ckpt in MODELS:
        L += [f"## {name} ({os.path.basename(ckpt)})", "", "| % | " + " | ".join(TRACKS) + " | finished | clean |",
              "|---|" + "---|" * (len(TRACKS) + 2)]
        for p in PCTS:
            rs = [runs.get((ckpt, t, float(p))) for t in TRACKS]
            fin = sum(1 for r in rs if r and r["laps_completed"] == 3)
            clean = sum(1 for r in rs if r and r["laps_completed"] == 3 and r["seconds_with_3plus_out"] == 0)
            L.append(f"| {p} | " + " | ".join(cell(r, t) for r, t in zip(rs, TRACKS)) + f" | {fin}/5 | {clean}/5 |")
            summary.append((name, p, fin, clean, sum(1 for r in rs if r and r["result"] == "stuck"),
                            sum(1 for r in rs if r and r["result"] == "off the road")))
        L.append("")
    L += ["## Summary: tracks finished / clean / stuck / off the road, per model and %", "",
          "| model | % | finished | clean (0 s over) | stuck | off the road |", "|---|---|---|---|---|---|"]
    L += [f"| {n} | {p} | {f}/5 | {c}/5 | {s} | {o} |" for n, p, f, c, s, o in summary]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("->", OUT, flush=True)


def main():
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    if "--md" not in sys.argv:
        for name, ckpt in MODELS:
            if only and name != only:
                continue
            order = [int(x) for x in sys.argv[sys.argv.index("--pcts") + 1].split(",")] if "--pcts" in sys.argv else PCTS
            tracks = sys.argv[sys.argv.index("--tracks") + 1].split(",") if "--tracks" in sys.argv else TRACKS
            for p in order:                                              # e.g. --pcts 3,0,1,2,4,5,6 (user's order)
                for t in tracks:
                    have = done_runs()
                    if (ckpt, t, float(p)) in have:
                        continue
                    drive(ckpt, t, p, name.replace(".", ""))
                    r = done_runs()[(ckpt, t, float(p))]
                    print(f"{name} {p}% {t}: {r['result']}, {r['laps_completed']}/3, laps {r['lap_times']}, "
                          f"{r['seconds_with_3plus_out']} s over", flush=True)
                write_md(done_runs())                                    # the md grows as the sweep goes
    write_md(done_runs())


if __name__ == "__main__":
    main()
