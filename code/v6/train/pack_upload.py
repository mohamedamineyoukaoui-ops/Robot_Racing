"""Pack the masks chunk by chunk (pack_masks.py) as soon as every mask of a chunk exists, upload each chunk as its own
Kaggle dataset on a teammate's / a teammate's account (2026-12-04: "write it on another account we still have
a teammate and a teammate's accounts"), alternating, one upload per account at a time, shared with the team (writers) like
every v6 dataset; verified (every file listed with its size), then the local chunk is deleted (disk).
    py -3.13 project/v6/train/pack_upload.py            (resumable: v6/train/maskpack_uploaded.json)
Datasets: <owner>/donkey-v6-maskpack-<kk> = masks_line.npy, masks_grid.npy, index.npz of rows kk*CHUNK..
"""
import json, os, shutil, subprocess, sys, threading, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as C                                                     # noqa: E402
import build                                                             # noqa: E402
import pack_masks as P                                                   # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(C.ROOT)), "mask_work", "pack")
REC = os.path.join(HERE, "maskpack_uploaded.json")
ACC = [("<kaggle-user>", os.path.expanduser("~/.kaggle_team")), ("<kaggle-user>", os.path.expanduser("~/.kaggle_team"))]
TEAM = ["<kaggle-user>", "<kaggle-user>", "<kaggle-user>", "<kaggle-user>"]
MAX_LOCAL = 2
NO_UPLOAD = os.environ.get("PACK_NO_UPLOAD") == "1"                     # the operator, 2026-12-04: keep everything local
                                                                         # until validated: pack only, upload nothing
LOCK = threading.Lock()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def kag(cfg, *a, timeout=7200):
    r = subprocess.run(["kaggle", *a], capture_output=True, text=True, errors="replace", timeout=timeout,
                       env=dict(os.environ, KAGGLE_CONFIG_DIR=cfg))
    return r.returncode, r.stdout + r.stderr


def listed(cfg, ref):
    """{file name: size} of a dataset"""
    import csv
    _, out = kag(cfg, "datasets", "files", ref, "--csv", timeout=300)
    res = {}
    for row in csv.reader([l for l in out.splitlines() if l and not l.startswith("name,") and "Token" not in l]):
        if len(row) >= 2:
            res[row[0]] = row[1]
    return res


def upload(k, folder, owner, cfg):
    slug = f"donkey-v6-maskpack-{k:02d}"
    meta = dict(title=slug, id=f"{owner}/{slug}", licenses=[{"name": "other"}], isPrivate=True,
                collaborators=[{"username": u, "role": "writer"} for u in TEAM if u != owner])
    json.dump(meta, open(os.path.join(folder, "dataset-metadata.json"), "w"))
    t0 = time.time()
    rc, out = kag(cfg, "datasets", "create", "-p", folder, "-q")
    log(f"chunk {k} -> {owner}/{slug}: create rc {rc} {out.strip()[-200:]} ({time.time() - t0:.0f} s)")
    st = ""
    while time.time() - t0 < 4 * 3600 and "ready" not in st:
        _, st = kag(cfg, "datasets", "status", f"{owner}/{slug}", timeout=120)
        if "ready" not in st:
            time.sleep(30)
    _, out = kag(cfg, "datasets", "metadata", f"{owner}/{slug}", "--update", "-p", folder, timeout=300)
    files = listed(cfg, f"{owner}/{slug}")
    want = {f for f in os.listdir(folder) if f != "dataset-metadata.json"}
    ok = want <= set(files)
    log(f"chunk {k}: status {st.strip()[-40:]!r}, files on Kaggle {sorted(files)}, all there: {ok}, "
        f"collaborators: {'ok' if 'success' in out.lower() else out.strip()[-120:]}")
    if ok:
        with LOCK:
            rec = json.load(open(REC)) if os.path.exists(REC) else {}
            rec[str(k)] = dict(owner=owner, slug=slug, rows=list(map(int, np.load(os.path.join(folder, "index.npz"))["frame"].shape)),
                               first_row=int(np.load(os.path.join(folder, "index.npz"))["first_row"]),
                               bytes=sum(os.path.getsize(os.path.join(folder, f)) for f in want),
                               t=time.strftime("%Y-%m-%d %H:%M:%S"))
            json.dump(rec, open(REC, "w"), indent=1)
        shutil.rmtree(folder, ignore_errors=True)
    return ok


def ready(fr, a, b):
    part = fr.iloc[a:b]
    sets = np.where(part.src.to_numpy() == "extra", "extra", "main")
    for key in pd.unique(pd.Series(sets).str.cat(part.session.to_numpy(), sep="/")):
        if not os.path.exists(os.path.join(C.MASKS_REC, *key.split("/")) + ".npz"):
            return False
    return True


def main():
    import torch
    fr = pd.read_pickle(build.TABLE)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_ch = (len(fr) + P.CHUNK - 1) // P.CHUNK
    os.makedirs(OUT, exist_ok=True)
    busy = {o: None for o, _ in ACC}
    todo = list(range(n_ch))
    log(f"{len(fr)} frames, {n_ch} chunks")
    while True:
        rec = json.load(open(REC)) if os.path.exists(REC) else {}
        todo = [k for k in todo if str(k) not in rec]
        if not todo and all(t is None or not t.is_alive() for t in busy.values()):
            break
        if NO_UPLOAD and all(os.path.exists(os.path.join(OUT, f"chunk_{k:02d}", "index.npz")) for k in todo):
            log("ALL CHUNKS PACKED (not uploaded: PACK_NO_UPLOAD)")
            break
        local = [d for d in os.listdir(OUT) if d.startswith("chunk_")]
        local_done = [d for d in local if os.path.exists(os.path.join(OUT, d, "index.npz"))]   # (index.npz: written last)
        packed_waiting = [int(d[6:]) for d in local_done if str(int(d[6:])) not in rec]
        for owner, cfg in ACC:                                           # start uploads of packed chunks
            t = busy[owner]
            if (t is None or not t.is_alive()) and packed_waiting and not NO_UPLOAD:
                inflight = {getattr(x, "chunk", None) for x in busy.values() if x is not None and x.is_alive()}
                cand = [k for k in sorted(packed_waiting) if k not in inflight]
                if cand:
                    k = cand[0]
                    th = threading.Thread(target=upload, args=(k, os.path.join(OUT, f"chunk_{k:02d}"), owner, cfg), daemon=True)
                    th.chunk = k
                    th.start(); busy[owner] = th
                    packed_waiting.remove(k)
        if len(local) < MAX_LOCAL:                                       # pack the next chunk whose masks all exist
            for k in todo:
                if os.path.isdir(os.path.join(OUT, f"chunk_{k:02d}")):
                    continue
                a, b = k * P.CHUNK, min((k + 1) * P.CHUNK, len(fr))
                if ready(fr, a, b) and shutil.disk_usage(OUT).free > 22e9:
                    t0 = time.time()
                    P.pack(fr, a, b, os.path.join(OUT, f"chunk_{k:02d}"), dev)
                    log(f"packed chunk {k} (rows {a}:{b}) in {time.time() - t0:.0f} s, free {shutil.disk_usage(OUT).free / 1e9:.0f} GB")
                    break
        time.sleep(20)
    log("ALL CHUNKS UPLOADED")


if __name__ == "__main__":
    main()
