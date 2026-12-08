"""Publish the v5 trainings on Kaggle (docs/v5/5_training.md). Accounts: v5 + v5.2 on the operator's (default key),
v5.1 + v5.3 on a second account (its key in its own config folder). The 25 data parts (donkey-v5-data-NN: the recorded PNGs) are the
user's, shared with the friend; v5's own small datasets go to EACH account under its own key:
    donkey-v5-assets     tables (cache/: frames.pkl, labels.npy, samples.npz, kprof.npy, experts.json, report.txt)
                         + v5/assets (line_grow.npy, backgrounds, car cut-outs, 3,000 photos)
    donkey-v5-maskfiles  the masks made on the PC (data.make_masks): masks_line.npy, masks_grid.npy
    donkey-v5-code       the v5 folder only (self-contained)

    py -3.13 v5/kaggle_publish.py datasets [user|friend|both]
    py -3.13 v5/kaggle_publish.py code [user|friend|both]      # after any code change
    py -3.13 v5/kaggle_publish.py cputest [user|friend]        # free CPU check (prepare + kaggle_cpu_check)
    py -3.13 v5/kaggle_publish.py launch v5 v52 ...            # pushes AND STARTS those trainings
    py -3.13 v5/kaggle_publish.py status
A notebook resumes by itself when a previous run of the same model is attached as an input (runs/<model>/state.pt).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
ROOT = CM                                                                # repo root
# the Kaggle accounts live in v5/kaggle_accounts.json (NOT in git; copy kaggle_accounts.example.json): user names,
# which account trains which model, and the config folder of each extra account's API key
_ACC = json.load(open(os.path.join(HERE, "kaggle_accounts.json"))) if os.path.exists(
    os.path.join(HERE, "kaggle_accounts.json")) else json.load(open(os.path.join(HERE, "kaggle_accounts.example.json")))
USER, FRIEND, THIRD = _ACC["user"], _ACC["friend"], _ACC["third"]
FRIEND_CFG = os.path.join(os.path.expanduser("~"), _ACC["friend_config_dir"])
THIRD_CFG = os.path.join(os.path.expanduser("~"), _ACC["third_config_dir"])
ACCOUNT = _ACC["models"]                          # e.g. {"v5": "user", "v51": "friend"}: max 2 GPU sessions per account
DATA = [f"{USER}/donkey-v5-data-{k:02d}" for k in range(1, 26)]


def owner(acc):
    return {"user": USER, "friend": FRIEND, "third": THIRD}[acc]


def kaggle(acc, *args):
    env = dict(os.environ)
    if acc in ("friend", "third"):
        env["KAGGLE_CONFIG_DIR"] = FRIEND_CFG if acc == "friend" else THIRD_CFG
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True, env=env)
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0, out


def publish(acc, slug, files, compress=False):
    stage = os.path.join(CM, f"upload_tmp_{acc}_{slug}")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    with zipfile.ZipFile(os.path.join(stage, f"{slug}.zip"), "w", zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED, allowZip64=True) as z:
        for src, arc in files:
            z.write(src, arc)
    ref = f"{owner(acc)}/{slug}"
    json.dump({"title": slug, "id": ref, "licenses": [{"name": "CC0-1.0"}]},
              open(os.path.join(stage, "dataset-metadata.json"), "w"))
    exists = kaggle(acc, "datasets", "status", ref)[1].lower().endswith("ready")
    ok, out = kaggle(acc, *(["datasets", "version", "-m", "update"] if exists else ["datasets", "create"]),
                     "-p", stage, "--dir-mode", "skip")
    shutil.rmtree(stage, ignore_errors=True)
    print(f"{acc}: {slug} {'OK' if ok else 'FAILED ' + out[-300:]} ({len(files)} files)", flush=True)
    return ok


def accounts(arg):
    return ["user", "friend"] if arg in (None, "both") else [arg]                # "third" only when named


def datasets(arg=None):
    c = os.path.join(HERE, "cache")
    assets = [(os.path.join(c, n), f"cache/{n}") for n in
              ("frames.pkl", "labels.npy", "samples.npz", "kprof.npy", "experts.json", "report.txt")]
    for root, _, files in os.walk(os.path.join(HERE, "assets")):
        for f in files:
            p = os.path.join(root, f)
            assets.append((p, "assets/" + os.path.relpath(p, os.path.join(HERE, "assets")).replace(os.sep, "/")))
    mf = os.path.join(c, "masks5")
    masks = [(os.path.join(mf, f"masks_{k}.npy"), f"maskfiles/masks_{k}.npy") for k in ("line", "grid")]
    for acc in accounts(arg):
        publish(acc, "donkey-v5-assets", assets)
        publish(acc, "donkey-v5-maskfiles", masks, compress=True)


def code(arg=None):
    f = [(p, f"v5/{os.path.basename(p)}") for p in sorted(glob.glob(os.path.join(HERE, "*.py")))]
    for acc in accounts(arg):
        publish(acc, "donkey-v5-code", f)


NOTEBOOK = r'''
# %% [markdown]
# # donkey v5 training: MODEL_NAME
# docs/v5/5_training.md. Accelerator GPU T4 x2. Saves everything in
# /kaggle/working/runs/MODEL_NAME/ (Output). Stops cleanly before the 12 h limit (file STOPPED): to continue, attach
# this notebook's output (or a dataset holding runs/MODEL_NAME/) as an input and run it again: it resumes by itself,
# bit-identically.

# %%
import time
START = time.time()
MODEL = "MODEL_NAME"
EPOCHS = EPOCHS_VALUE
LIMIT = LIMIT_VALUE
HOURS = HOURS_VALUE                    # the session's own time budget (Kaggle stops at 12 h)

# %%
import glob, os, shutil, subprocess, sys
code = glob.glob("/kaggle/input/**/v5/train.py", recursive=True)
src = os.path.dirname(code[0])
if os.path.exists("/kaggle/working/v5"):
    shutil.rmtree("/kaggle/working/v5")
shutil.copytree(src, "/kaggle/working/v5")
assets = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cache/labels.npy", recursive=True)[0]))
maskfiles = os.path.dirname(glob.glob("/kaggle/input/**/maskfiles/masks_line.npy", recursive=True)[0])
os.environ.update(V5_CACHE=f"{assets}/cache", V5_ASSETS=f"{assets}/assets", V5_MASKFILES=maskfiles,
                  V5_RUNS="/kaggle/working/runs", V5_WORK="/tmp/v5work",
                  V5_PROGRESS="/kaggle/working/prepare_progress.txt")
V5 = "/kaggle/working/v5"
print("code:", src, "| assets:", assets, "| masks:", maskfiles)

# %%
if not os.path.exists("/tmp/v5raw/done.json"):
    !cd {V5} && python kaggle_prepare.py --images /kaggle/input --out /tmp/v5raw
print(open("/tmp/v5raw/done.json").read())
'''

TRAIN = r'''
# %%
prev = [p for p in glob.glob(f"/kaggle/input/**/runs/{MODEL}/state.pt", recursive=True)]
resume = ""
if prev:
    os.makedirs("/kaggle/working/runs", exist_ok=True)
    shutil.copytree(os.path.dirname(prev[0]), f"/kaggle/working/runs/{MODEL}", dirs_exist_ok=True)
    resume = "--resume"
    print("resuming from", prev[0])
deadline = START + HOURS * 3600
limit = f"--limit {LIMIT}" if LIMIT else ""
!nvidia-smi -L
!cd {V5} && torchrun --nproc_per_node 2 train.py --model {MODEL} --epochs {EPOCHS} --source raw --raw-folder /tmp/v5raw --deadline {deadline} {resume} {limit}

# %%
from IPython.display import Image, display
display(Image(f"/kaggle/working/runs/{MODEL}/curves.png"))
'''

CPU = r'''
# %%
!cd {V5} && python kaggle_cpu_check.py /tmp/v5raw
'''


def to_ipynb(src):
    cells = []
    for block in src.strip().split("# %%")[1:]:
        md = block.startswith(" [markdown]")
        body = block.split("\n", 1)[1].strip("\n") if "\n" in block else ""
        if md:
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body.splitlines()]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body})
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                        "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def push(acc, slug, src, gpu, extra_inputs=(), run=True):
    d = os.path.join(HERE, "kaggle_notebooks", f"{acc}_{slug}")
    os.makedirs(d, exist_ok=True)
    json.dump(to_ipynb(src), open(os.path.join(d, f"{slug}.ipynb"), "w"), indent=1)
    o = owner(acc)
    json.dump({"id": f"{o}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_internet": False,
               "dataset_sources": DATA + [f"{o}/donkey-v5-assets", f"{o}/donkey-v5-maskfiles",
                                          f"{o}/donkey-v5-code"] + list(extra_inputs),
               "competition_sources": [], "kernel_sources": []},
              open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    args = ["kernels", "push", "-p", d] + (["--accelerator", "NvidiaTeslaT4"] if gpu else [])
    if not run:
        print("written:", d)
        return True
    ok, out = kaggle(acc, *args)
    print(f"{acc}: {slug}: {out[-300:].replace(o, '<owner>')}", flush=True)
    return ok


def fill(src, model, epochs=35, limit="None", hours=11.4):
    return (src.replace("MODEL_NAME", model).replace("EPOCHS_VALUE", str(epochs)).replace("LIMIT_VALUE", str(limit))
            .replace("HOURS_VALUE", str(hours)))


def cputest(arg="user"):
    """free CPU session: the full preparation (decoding only) + kaggle_cpu_check, then the progress file"""
    tail = "\n# %%\n!cat /kaggle/working/prepare_progress.txt\n"
    push(arg, "donkey-v5-cputest", fill(NOTEBOOK, "v5") + CPU + tail, gpu=False)


def launch(*models):
    for m in models:
        push(ACCOUNT[m], f"donkey-{m}-train", fill(NOTEBOOK + TRAIN, m), gpu=True)


def status():
    for acc, slugs in (("user", ["donkey-v5-cputest", "donkey-v5-train", "donkey-v52-train"]),
                       ("friend", ["donkey-v5-cputest", "donkey-v51-train", "donkey-v53-train"]),
                       ("third", ["donkey-v52-train"])):
        for s in slugs:
            print(acc, s, kaggle(acc, "kernels", "status", f"{owner(acc)}/{s}")[1].replace(owner(acc), "<owner>")[-120:])


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"datasets": datasets, "code": code, "cputest": cputest, "launch": launch, "status": status}[cmd](*rest)
