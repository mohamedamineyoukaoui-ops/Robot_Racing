"""The full v5 pipeline on the PC EXACTLY as Kaggle runs it, on a one-track copy of the tables (the full raw pixels
don't fit the PC disk): run before every launch (memory: training-launch-rules).

    1. kaggle_prepare.py (decode into raw pixels; masks attached ready, V5_MASKFILES)
    2. kaggle_cpu_check.py on those raw pixels
    3. train.py from the raw pixels, torch.compile ON, deterministic, all 4 models (2 short epochs each)
    4. stop + resume: v5.3 1 epoch, stop, resume to 2 == 2 epochs straight (weights identical)
Needs: cache_pc/ (tables of one track, same frame order) and cache_pc/maskfiles/ (data.make_masks).
    py -3.13 v5/pc_full_test.py [--skip-prepare]      -> PASS / FAIL per step
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PC = os.path.join(HERE, "cache_pc")
ENV = dict(os.environ, V5_CACHE=PC, V5_MASKFILES=os.path.join(PC, "maskfiles"), V5_WORK=os.path.join(PC, "work"),
           V5_RUNS=os.path.join(PC, "runs"), V5_PROGRESS=os.path.join(PC, "prepare_progress.txt"))
RAW = os.path.join(PC, "raw")
LIMIT = 40


def run(name, args, ok_text, timeout=3600):
    r = subprocess.run([sys.executable, "-u", *args], capture_output=True, text=True, cwd=HERE, env=ENV, timeout=timeout)
    out = r.stdout + r.stderr
    ok = r.returncode == 0 and ok_text in out
    lines = [ln for ln in out.splitlines() if ln.startswith(("epoch ", "PREPARED", "CPU CHECK", "  batch", "  v5",
                                                             "resumed", "stopped"))]
    print(f"{'PASS' if ok else 'FAIL'}  {name}", flush=True)
    for ln in lines[-6:]:
        print("      " + ln[:180], flush=True)
    if not ok:
        print(out[-3000:], flush=True)
        raise SystemExit(f"FAILED at: {name}")
    return out


def main():
    if "--skip-prepare" not in sys.argv:
        run("prepare (Kaggle mode)", ["kaggle_prepare.py", "--images", os.path.dirname(HERE), "--out", RAW], "PREPARED")
    run("CPU check on the raw pixels", ["kaggle_cpu_check.py", RAW], "CPU CHECK PASSED")
    common = ["--source", "raw", "--raw-folder", RAW, "--workers", "2", "--limit", str(LIMIT)]
    for m in ("v5", "v51", "v52", "v53"):
        run(f"train {m} (compile on, deterministic)", ["train.py", "--model", m, "--epochs", "2", "--name", f"t_{m}",
                                                       *common], "done:")
    run("v53 straight 2 epochs", ["train.py", "--model", "v53", "--epochs", "2", "--name", "t_straight", *common], "done:")
    run("v53 1 epoch then stop", ["train.py", "--model", "v53", "--epochs", "2", "--stop-after", "1", "--name",
                                  "t_resume", *common], "stopped cleanly")
    run("v53 resume to 2 epochs", ["train.py", "--model", "v53", "--epochs", "2", "--resume", "--name", "t_resume",
                                   *common], "resumed after epoch 1")
    import torch
    a = torch.load(os.path.join(PC, "runs", "t_straight", "last.pt"), weights_only=False)["model"]
    b = torch.load(os.path.join(PC, "runs", "t_resume", "last.pt"), weights_only=False)["model"]
    diff = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
    print(f"{'PASS' if diff == 0 else 'FAIL'}  stop + resume vs straight: max weight difference {diff}", flush=True)
    if diff != 0:
        raise SystemExit("FAILED: resume is not bit-identical")
    print("ALL PASSED", flush=True)


if __name__ == "__main__":
    main()
