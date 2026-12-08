"""v6 picture masks for EVERY recorded frame (2026-12-04, the operator: "get the pictures from Kaggle, make the masks on the
PC, upload the results ... in batches so the disk doesn't get full").

Per Kaggle dataset (main road datasets, extra `donkey-v6x-*`, the top-up): download the zip (pictures are stored, not
compressed, so they are read straight from the zip: no extraction), compute every complete session's masks with
mix.mixed (geometry + the picture's paint edges) on all CPU cores, save them, delete the zip. Downloads run ahead
of the computing, at most MAX_ZIPS zips on disk and never below MIN_FREE_GB free.

Output (resumable: a session whose file exists is skipped):
    masks_v6/<main|extra>/<road>/<expert>/<session>.npz
        masks  uint8 (N, 294, 384)   classes 0 outside, 1 road, 2 left line, 3 right line, 4 yellow (cropped rows 90+)
        frame  int32 (N,)            frames.csv's frame number
        lines  int8  (N, 3)          per line 2 / 3 / 4: -1 not in view, 0 geometry kept, 1 corrected from the picture
    masks_v6/_sessions.csv           one row per session: frames, missing pictures, corrected share, seconds
    mask_work/checks/<slug>.png      visual check: 4 random frames of the dataset (geometry red, mixed green)
    py -3.13 project/v6/masks/run_all.py [--workers 11] [--only slug,...]
"""
import json, os, subprocess, sys, time, zipfile, shutil, threading, queue
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
OUT = os.path.join(CM, "masks_v6")
WORK = os.path.join(os.path.dirname(os.path.dirname(CM)), "mask_work")         # C:/DonkeySim/mask_work
DL, CHECKS = os.path.join(WORK, "dl"), os.path.join(WORK, "checks")
LOG = os.path.join(WORK, "run_all.log")
CFG = {"<kaggle-user>": os.path.expanduser("~/.kaggle"), "<kaggle-user>": os.path.expanduser("~/.kaggle_team")}
MAX_ZIPS, MIN_FREE_GB, N_DL = 5, 12.0, 3                       # zips on disk, GB kept free, parallel downloads


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def jobs():
    """[(owner, slug, set, local root, kaggle bytes)]: main roads, the top-up, the extra roads"""
    out = []
    for set_, root in (("main", "recordings_v6"), ("extra", "recordings_v6_extra")):
        up = json.load(open(os.path.join(CM, root, "_uploaded.json")))
        for k, v in sorted(up.items()):
            out.append((v["owner"], v["slug"], set_, os.path.join(CM, root), v["kaggle_bytes"]))
    return out


# ---------------------------------------------------------------- worker (one session)
_G = {}


def _init():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # below normal
    import cv2
    cv2.setNumThreads(1)


def session_task(a):
    zpath, rel, local_root, set_ = a                                     # rel = road/expert/session
    import cv2, mix as MX, lines_v6 as L
    t0 = time.time()
    road = rel.split("/")[0]
    g = _G.get(road) or _G.setdefault(road, L.road(road))
    d = pd.read_csv(os.path.join(local_root, *rel.split("/"), "frames.csv"))
    out = os.path.join(OUT, set_, *rel.split("/")) + ".npz"
    masks = np.zeros((len(d), 294, 384), np.uint8); lines = np.full((len(d), 3), -1, np.int8)
    keep = np.ones(len(d), bool); missing = 0
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        for k, r in enumerate(d.itertuples(index=False)):
            m = f"{rel}/images/{r.image}"
            if m not in names:
                missing += 1; keep[k] = False
                continue
            bgr = cv2.imdecode(np.frombuffer(z.read(m), np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (384, 384):
                missing += 1; keep[k] = False
                continue
            ps0 = L.pose_from_tel(dict(pos_x=r.tel_pos_x, pos_z=r.tel_pos_z, yaw=r.tel_yaw, pitch=r.tel_pitch, roll=r.tel_roll))
            cls, info = MX.mixed(bgr[L.CROP:, :, ::-1].copy(), g, ps0)
            masks[k] = cls
            for j, c in enumerate((2, 3, 4)):
                if c in info:
                    lines[k, j] = 1 if info[c].get("applied") else 0
    if missing == len(d):
        return dict(rel=rel, set=set_, frames=len(d), missing=missing, saved=False, s=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, masks=masks[keep], frame=d.frame.to_numpy(np.int32)[keep], lines=lines[keep])
    os.replace(tmp, out)
    seen = lines[keep] >= 0
    return dict(rel=rel, set=set_, frames=int(keep.sum()), missing=missing, saved=True,
                corrected=round(float((lines[keep] == 1).sum() / max(seen.sum(), 1)), 3),
                kb=round(os.path.getsize(out) / 1024, 1), s=round(time.time() - t0, 1))


# ---------------------------------------------------------------- driver
def sessions_in(zpath, local_root, set_):
    with zipfile.ZipFile(zpath) as z:
        rels = sorted({n.rsplit("/", 1)[0] for n in z.namelist() if n.endswith("/frames.csv")})
    todo, complete = [], []
    for rel in rels:
        sj = os.path.join(local_root, *rel.split("/"), "session.json")
        if not os.path.exists(sj) or not json.load(open(sj)).get("complete"):
            continue                                                     # (incomplete sessions are never used)
        if not os.path.exists(os.path.join(local_root, *rel.split("/"), "frames.csv")):
            log("NO LOCAL frames.csv", rel); continue
        complete.append(rel)
        if os.path.exists(os.path.join(OUT, set_, *rel.split("/")) + ".npz"):
            continue
        todo.append((zpath, rel, local_root, set_))
    return todo, complete


def download(owner, slug):
    d = os.path.join(DL, slug); os.makedirs(d, exist_ok=True)
    z = os.path.join(d, slug + ".zip")
    env = dict(os.environ, KAGGLE_CONFIG_DIR=CFG[owner])
    for attempt in range(6):
        if os.path.exists(z):
            try:
                zipfile.ZipFile(z).close()
                return z
            except zipfile.BadZipFile:
                os.remove(z)
        r = subprocess.run(["kaggle", "datasets", "download", f"{owner}/{slug}", "-p", d, "-q"], capture_output=True,
                           text=True, env=env, errors="replace", timeout=3600)
        if not os.path.exists(z):
            log("download retry", slug, attempt, (r.stdout + r.stderr)[-300:].replace("\n", " "))
            time.sleep(60 * (attempt + 1))
    raise RuntimeError("download failed " + slug)


def free_gb():
    return shutil.disk_usage(WORK).free / 1e9


def visual(zpath, rel_list, set_, local_root, slug):
    """4 random frames of the dataset: picture, geometry (red) and mixed (green) outlines"""
    import cv2, lines_v6 as L, mix as MX, visual_check as VC
    rng = np.random.default_rng(abs(hash(slug)) % 2**32)
    tiles = []
    with zipfile.ZipFile(zpath) as z:
        for rel in rng.choice(rel_list, min(4, len(rel_list)), replace=False):
            f = os.path.join(OUT, set_, *rel.split("/")) + ".npz"
            if not os.path.exists(f):
                continue
            n = np.load(f); k = int(rng.integers(len(n["frame"])))
            d = pd.read_csv(os.path.join(local_root, *rel.split("/"), "frames.csv"))
            r = d[d.frame == n["frame"][k]].iloc[0]
            bgr = cv2.imdecode(np.frombuffer(z.read(f"{rel}/images/{r.image}"), np.uint8), cv2.IMREAD_COLOR)[L.CROP:]
            ps0 = L.pose_from_tel(dict(pos_x=r.tel_pos_x, pos_z=r.tel_pos_z, yaw=r.tel_yaw, pitch=r.tel_pitch, roll=r.tel_roll))
            geo = MX.geo_mask(L.road(rel.split("/")[0]), MX.base_pose(ps0))
            tiles.append(VC.tile(bgr, geo, n["masks"][k], f"{rel[8:]} f{int(n['frame'][k])}"))
    if tiles:
        os.makedirs(CHECKS, exist_ok=True)
        cv2.imwrite(os.path.join(CHECKS, slug + ".png"), np.concatenate(tiles, 1))


def main():
    from multiprocessing import Pool
    args = sys.argv[1:]
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 11
    only = args[args.index("--only") + 1].split(",") if "--only" in args else None
    os.makedirs(DL, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    js = [j for j in jobs() if only is None or j[1] in only]
    done_f = os.path.join(OUT, "_done_datasets.json")
    done = set(json.load(open(done_f))) if os.path.exists(done_f) else set()
    js = [j for j in js if j[1] not in done]
    log(f"START {len(js)} datasets, {sum(j[4] for j in js) / 1e9:.1f} GB, {workers} workers, free {free_gb():.1f} GB")
    ready = queue.Queue()

    jq = queue.Queue()
    for j in js:
        jq.put(j)
    lock = threading.Lock()
    reserved = {}                                                        # slug -> GB being downloaded
    left = [N_DL]

    def downloader():
        while True:
            try:
                j = jq.get_nowait()
            except queue.Empty:
                break
            while True:
                with lock:
                    on_disk = sum(1 for s in os.listdir(DL) if os.path.isdir(os.path.join(DL, s)) and os.listdir(os.path.join(DL, s)))
                    on_disk += sum(1 for s in reserved if not os.path.isdir(os.path.join(DL, s)))
                    need = j[4] / 1e9 + sum(reserved.values())
                    if on_disk < MAX_ZIPS and free_gb() - need > MIN_FREE_GB:
                        reserved[j[1]] = j[4] / 1e9
                        break
                time.sleep(10)
            t = time.time()
            try:
                z = download(j[0], j[1])
                log(f"downloaded {j[1]} {j[4] / 1e9:.2f} GB in {time.time() - t:.0f} s (free {free_gb():.1f} GB)")
                ready.put((j, z))
            except Exception as e:                                       # noqa: BLE001
                log("DOWNLOAD FAILED", j[1], repr(e)); ready.put((j, None))
            with lock:
                reserved.pop(j[1], None)
        with lock:
            left[0] -= 1
            if left[0] == 0:
                ready.put(None)

    for _ in range(N_DL):
        threading.Thread(target=downloader, daemon=True).start()
    rows_f = os.path.join(OUT, "_sessions.csv")
    pool = Pool(workers, initializer=_init)
    pending = {}                                                         # slug -> [job, zip, async results, rels]
    t0, nfr = time.time(), 0
    finished_dl = False
    while True:
        if not finished_dl:
            try:
                item = ready.get(timeout=2)
                if item is None:
                    finished_dl = True
                else:
                    j, z = item
                    if z is not None:
                        todo, complete = sessions_in(z, j[3], j[2])
                        log(f"computing {j[1]}: {len(todo)} sessions to do of {len(complete)} complete")
                        pending[j[1]] = [j, z, [pool.apply_async(session_task, (a,)) for a in todo], complete, time.time()]
            except queue.Empty:
                pass
        elif not pending:
            break
        else:
            time.sleep(2)
        for slug in list(pending):
            j, z, res, rels, ts = pending[slug]
            if not all(r.ready() for r in res):
                continue
            rows, bad = [], 0
            for r in res:
                try:
                    rows.append(r.get())
                except Exception as e:                                   # noqa: BLE001
                    bad += 1; log("SESSION FAILED", slug, repr(e)[:300])
            if rows:
                df = pd.DataFrame(rows)
                df.to_csv(rows_f, mode="a", header=not os.path.exists(rows_f), index=False)
                nfr += int(df.frames.sum())
                miss = int(df.missing.sum())
            else:
                miss = 0
            try:
                visual(z, rels, j[2], j[3], slug) if rels else None
            except Exception as e:                                       # noqa: BLE001
                log("visual failed", slug, repr(e)[:200])
            have = sum(os.path.exists(os.path.join(OUT, j[2], *rel.split("/")) + ".npz") for rel in rels)
            if bad == 0 and rels and have == len(rels):                  # every complete session has its masks
                done.add(slug)
                json.dump(sorted(done), open(done_f, "w"))
                shutil.rmtree(os.path.dirname(z), ignore_errors=True)
            el = time.time() - t0
            if not (rels and have == len(rels)):
                log(f"NOT COMPLETE {slug}: {have} of {len(rels)} sessions have masks; zip kept")
            log(f"DONE {slug}: {sum(r['frames'] for r in rows)} frames, {miss} missing pictures, {bad} failed sessions, "
                f"{time.time() - ts:.0f} s | total {nfr} frames, {nfr / max(el, 1):.0f} fr/s, free {free_gb():.1f} GB")
            del pending[slug]
    pool.close(); pool.join()
    log(f"ALL DONE {nfr} frames in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
