"""The track-look roads on Kaggle for training (2026-12-06), after append_looks.py:
  1. picture bundles lk00..lkNN (~3 GB each, whole sessions shuffled, seed 6): mixpics_<name>.zip (stored, the PNGs
     unchanged) + mixindex_<name>.npz (row of frames.pkl, byte offset of the PNG in the zip, size), the format of
     bundles/mix_template.py that data.Pictures reads; every picture's bytes are read back from the zip and compared
  2. the mask pack of the new rows (pack_masks.pack, one chunk starting at the first new row)
  3. uploaded as private datasets shared with the team, ONE DATASET PER BUNDLE (donkey-v6-looks-<name>, accounts in
     turn) + donkey-v6-looks-maskpack; 3 uploads at a time; each bundle's local copy is deleted once Kaggle reports it
     ready (2026-12-06: ~34 GB of pictures, 22 GB free on the PC); progress in looks_upload/_done.json (a rerun skips
     what is uploaded); kaggle/looks_datasets.json is written only when every upload is ready
    py -3.13 project/v6/train/looks_bundles.py [--size-gb 3] [--no-upload]
"""
import json
import os
import shutil
import struct
import sys
import time
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "kaggle")]
import settings as C  # noqa: E402
import build  # noqa: E402

LOOKS = os.path.join(C.PROJECT, "recordings_v6_looks")
OUT = os.path.join(os.path.dirname(os.path.dirname(C.PROJECT)), "mask_work", "looks_upload")
OWNERS = ["<kaggle-user>", "<kaggle-user>", "<kaggle-user>"]      # (mohamedamine: no private storage left)
UPLOADS = 3
MASK_DS = ("<kaggle-user>", "donkey-v6-looks-maskpack")


def data_offset(fh, header_offset):
    fh.seek(header_offset)
    h = fh.read(30)
    assert h[:4] == b"PK\x03\x04"
    n, m = struct.unpack("<HH", h[26:30])
    return header_offset + 30 + n + m


def plan(fr, n0, size_gb):
    """-> paths, sizes, list of row-index arrays (one per bundle): whole sessions, shuffled (seed 6), lightest first"""
    new = fr.iloc[n0:]
    assert (new.src == "looks").all() and (fr.iloc[:n0].src != "looks").all()
    paths = np.array([os.path.join(LOOKS, *im.split("/")) for im in new.image])   # image = path from the root
    sizes = np.array([os.path.getsize(p) for p in paths])
    uniq, inv = np.unique(new.session.to_numpy(), return_inverse=True)
    ses_bytes = np.bincount(inv, weights=sizes)
    k = max(1, int(round(ses_bytes.sum() / (size_gb * 1e9))))
    load, which = np.zeros(k), np.empty(len(uniq), int)
    for s_ in np.random.default_rng(6).permutation(len(uniq)):          # each session to the lightest bundle
        b = int(np.argmin(load)); which[s_] = b; load[b] += ses_bytes[s_]
    return paths, sizes, [np.flatnonzero(which[inv] == b) for b in range(k)]


def build_one(name, sel, paths, sizes, n0, d):
    """bundle `name` = the rows n0 + sel (frames.pkl order) -> d/mixpics_<name>.bin + d/mixindex_<name>.npz"""
    os.makedirs(d, exist_ok=True)
    zp = os.path.join(d, f"mixpics_{name}.bin")                         # .bin: Kaggle unpacks uploaded .zip files
    with zipfile.ZipFile(zp + ".part", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for i in sel:
            z.write(paths[i], f"{n0 + i}.png")
        infos = {zi.filename: zi.header_offset for zi in z.infolist()}
    off = np.zeros(len(sel), np.int64)
    with open(zp + ".part", "rb") as fh:
        for j, i in enumerate(sel):
            off[j] = data_offset(fh, infos[f"{n0 + i}.png"])
            fh.seek(off[j])
            if fh.read(int(sizes[i])) != open(paths[i], "rb").read():
                raise SystemExit(f"STOP: bundle {name}: row {n0 + i} bytes differ")
    os.replace(zp + ".part", zp)
    np.savez(os.path.join(d, f"mixindex_{name}.npz"), row=(n0 + sel).astype(np.int64), offset=off,
             size=sizes[sel].astype(np.int32))
    print(f"{name}: {len(sel)} pictures, {sizes[sel].sum() / 1e9:.2f} GB -> {d}", flush=True)


def main():
    a = sys.argv[1:]
    size_gb = float(a[a.index("--size-gb") + 1]) if "--size-gb" in a else 3.0
    upload = "--no-upload" not in a
    fr = pd.read_pickle(build.TABLE)
    n0 = int((fr.src != "looks").sum())
    assert (fr.src.iloc[n0:] == "looks").all(), "look rows must come last"
    os.makedirs(OUT, exist_ok=True)
    prog_p = os.path.join(OUT, "_done.json")
    prog = json.load(open(prog_p)) if os.path.exists(prog_p) else {}
    if prog and (prog.get("first_row"), prog.get("rows")) != (n0, len(fr) - n0):
        raise SystemExit("STOP: _done.json is from other tables")
    prog.update(first_row=n0, rows=len(fr) - n0)
    prog.setdefault("done", {})
    paths, sizes, bundles = plan(fr, n0, size_gb)
    jobs = [(f"lk{b:02d}", sel, OWNERS[b % len(OWNERS)]) for b, sel in enumerate(bundles)]
    print(f"{len(jobs)} bundles of ~{size_gb} GB, {sizes.sum() / 1e9:.1f} GB in all", flush=True)
    import launch_v6 as LV
    from concurrent.futures import ThreadPoolExecutor
    import threading
    lock = threading.Lock()

    def ship(slug, owner, d):
        ok = LV.upload_dataset(owner, slug, d, new_version=False)
        with lock:
            if ok:
                prog["done"][slug] = owner
                json.dump(prog, open(prog_p, "w"), indent=1)
                shutil.rmtree(d, ignore_errors=True)                     # Kaggle has it: free the PC disk
            print(f"[upload] {owner}/{slug}: {'ready, local copy deleted' if ok else 'FAILED'}", flush=True)
        return ok

    futs = []
    with ThreadPoolExecutor(UPLOADS) as pool:
        for name, sel, owner in jobs:
            slug = f"donkey-v6-looks-{name}"
            if slug in prog["done"]:
                continue
            while upload and sum(not f.done() for f in futs) >= UPLOADS:   # at most UPLOADS bundles on the disk
                time.sleep(5)
            d = os.path.join(OUT, slug)
            build_one(name, sel, paths, sizes, n0, d)
            if upload:
                futs.append(pool.submit(ship, slug, owner, d))
        md = os.path.join(OUT, MASK_DS[1])                               # top level (the CLI skips folders)
        if MASK_DS[1] not in prog["done"]:
            import torch
            import pack_masks as PM
            PM.pack(fr, n0, len(fr), md, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            print(f"mask pack: rows {n0}..{len(fr) - 1} -> {md}", flush=True)
            if upload:
                futs.append(pool.submit(ship, MASK_DS[1], MASK_DS[0], md))
    if not upload:
        return
    if not all(f.result() for f in futs):
        raise SystemExit("an upload failed: looks_datasets.json NOT written (rerun: uploaded parts are skipped)")
    ds = [f"{prog['done'][f'donkey-v6-looks-{n}']}/donkey-v6-looks-{n}" for n, _, _ in jobs] + [f"{MASK_DS[0]}/{MASK_DS[1]}"]
    json.dump(dict(datasets=ds, bundles=[n for n, _, _ in jobs], first_row=n0, rows=len(fr) - n0,
                   t=time.strftime("%Y-%m-%d %H:%M")), open(LV.LOOKS_JSON, "w"), indent=1)
    print(f"uploaded; kaggle/looks_datasets.json written ({len(ds)} datasets)", flush=True)


if __name__ == "__main__":
    main()
