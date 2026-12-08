"""v6 training data: v5/data.py (the v5.1 loader) adapted to v6 (docs/v6/v6_builder.md, step 4).

    worker (CPU)  one whole batch: which frames, decoded straight from the attached recording datasets (PNG); the line
                  masks; box placements. Random choices from (seed, epoch, batch, GPU) as v5.
    main (GPU)    targets, augmentation, mirroring, the model.

v6 changes:
  - pictures: no prepared raw-pixel file (1.65 M frames would be ~560 GB). Every frame's picture is read from its
    dataset: frames.pkl `dataset` (owner/slug) + `image` (path inside it). PNG decode ~2.2 ms per picture on one core,
    a batch needs ~224 different pictures -> ~0.12 s on Kaggle's 4 CPUs, below the GPU's step (measured 2026-12-04).
    Where the datasets are: V6_INPUT (Kaggle: /kaggle/input), each found once at the start (Picture roots below).
    On the PC without V6_INPUT: recordings_v6 / recordings_v6_extra (only sessions whose pictures are still local).
  - masks: the packs made by pack_masks.py (3 chunks of 550 k frames, one Kaggle dataset each,
    donkey-v6-maskpack-<kk>); every chunk's index.npz is checked against frames.pkl at the start.
  - road instead of track (samples.npz `road` = index in settings.ROADS); fixed expert slots (settings.EXPERTS).
  - the safe expert (slot 9) is outside the % scale: it is only its own neighbour and never a neighbour of the others;
    its target carries mode 1 (the 0 / 1 mode input, docs/v6/v6_builder.md decision 5).
  - held-out expert: settings.HOLD_SLOT (None = none held out; open decision).
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

import build
import settings as C

MASK_FILES = ("line", "grid")
DRIVE_FLIP = np.array([c == "steer" or c.endswith("_steer") for c in C.DRIVE_COLS])
SHARED_FLIP = np.array([c in ("position_pct", "xi") or c.startswith("kappa") for c in C.SHARED_COLS])
SHARED_SWAP = [0, 2, 1] + list(range(3, C.N_SHARED))                    # margins left <-> right
BOX_MIN, BOX_MAX = 30, 90


# ---------------------------------------------------------------- pictures
def picture_roots(fr):
    """{dataset (owner/slug): folder} such that folder/<image> is the picture. Kaggle mounts a dataset as
    <input>/<slug> (older) or <input>/datasets/<owner>/<slug> (newer); both are tried, then a search. Every dataset of
    the table must be found and its first picture must exist, else STOP (a missing input is never skipped)."""
    inp = os.environ.get("V6_INPUT")
    first = fr.groupby("dataset", sort=False).image.first()
    roots, missing = {}, []
    for ds, img in first.items():
        owner, slug = ds.split("/")
        if inp:
            cand = [os.path.join(inp, slug), os.path.join(inp, "datasets", owner, slug)] + \
                   glob.glob(os.path.join(inp, "**", slug), recursive=True)
        else:                                                            # PC: the local recordings
            cand = [C.REC_EXTRA if "-v6x-" in slug else C.REC]
        hit = next((c for c in cand if os.path.exists(os.path.join(c, *img.split("/")))), None)
        if hit is None:
            missing.append(ds)
        else:
            roots[ds] = hit
    return roots, missing


def decode(path):
    """one recorded frame: cropped RGB (H, W, 3)"""
    import cv2
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"picture unreadable: {path}")
    return np.ascontiguousarray(im[C.CROP_TOP:, :, ::-1])


def decode_bytes(b, what):
    import cv2
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"picture unreadable: {what}")
    return np.ascontiguousarray(im[C.CROP_TOP:, :, ::-1])


class Pictures:
    """The pictures, from the MIXED picture bundles (bundles/make_mixed.py -> mix_template.py; option 2 decided by the
    user 2026-12-05): notebook outputs donkey-v6-mix-<name> of the training account, each = mixpics_<name>.zip (stored
    zip, ~17 GB) + mixindex_<name>.npz (row of frames.pkl, byte offset, size of its PNG). Names 00..16 = training
    bundles (whole sessions drawn at random from all training roads), v0 / v1 = the validation sessions.
    Why rotation: reading pictures at random straight from an attached input is far too slow (131 pictures/s with 64
    threads, 2026-12-05), and a Kaggle session is killed when it keeps more than ~81-120 GB on its local disk (it may
    write more in total if it deletes). So the pictures are read from copies on the local disk (V6_PICS_TMP), and only
    some bundles are there at a time: the training window (Data.stream: 1 bundle + the next one being
    copied), and v0 + v1 only while validating: with the mask packs (~30 GB, also local) at most ~68 GB.
    Only the first process of a machine copies / deletes; the others wait for its markers.
    Checks at the start (else STOP): every frame of the table in exactly one bundle, every bundle's zip present.
    Without bundles (PC tests): the pictures from the recording folders (picture_roots), as before."""

    def __init__(self, fr, only_local=False, rank=0):
        inp = os.environ.get("V6_PICS") or os.environ.get("V6_INPUT")
        idx = sorted(glob.glob(os.path.join(inp, "**", "mixindex_*.npz"), recursive=True)) if inp else []
        self.mode = "mixed" if idx else "files"
        self.rank = rank
        n = len(fr)
        if self.mode == "files":
            roots, missing = picture_roots(fr)
            if missing and not only_local:
                raise SystemExit(f"no picture bundles and {len(missing)} recording datasets not found, e.g. {missing[:3]}")
            root = fr.dataset.map(roots).to_numpy()
            self.paths = np.array([os.path.join(r, *i.split("/")) if isinstance(r, str) else "" for r, i in
                                   zip(root, fr.image)], dtype=object)
            self.have = np.array([bool(p) and os.path.exists(p) for p in self.paths]) if only_local else np.ones(n, bool)
            return
        self.tmp = os.environ.get("V6_PICS_TMP", "/tmp/v6pics")
        os.makedirs(self.tmp, exist_ok=True)
        self.names = [os.path.basename(f)[9:-4] for f in idx]          # mixindex_<name>.npz
        self.src = {}
        self.bundle = np.full(n, -1, np.int16)
        self.off = np.zeros(n, np.int64)
        self.size = np.zeros(n, np.int32)
        for code, (f, name) in enumerate(zip(idx, self.names)):
            z = os.path.join(os.path.dirname(f), f"mixpics_{name}.zip")
            if not os.path.exists(z) and os.path.exists(z[:-4] + ".bin"):   # uploaded datasets (track looks): .bin, as
                z = z[:-4] + ".bin"                                         # Kaggle unpacks an uploaded .zip
            if not os.path.exists(z):
                raise SystemExit(f"STOP: bundle {name}: {z} missing")
            self.src[code] = z
            ix = np.load(f)
            r = ix["row"].astype(np.int64)
            if (self.bundle[r] >= 0).any():
                raise SystemExit(f"STOP: frames in two bundles ({name})")
            self.bundle[r], self.off[r], self.size[r] = code, ix["offset"], ix["size"]
        if not only_local and (self.bundle < 0).any():
            raise SystemExit(f"STOP: {(self.bundle < 0).sum()} frames are in no bundle (missing bundle outputs?)")
        self.have = self.bundle >= 0
        self.val_codes = [c for c, nm in enumerate(self.names) if nm.startswith("v")]
        self.look_codes = [c for c, nm in enumerate(self.names) if nm.startswith("lk")]   # 2026-12-06: track-look
        self.train_codes = [c for c, nm in enumerate(self.names)                         # roads, small bundles that
                            if not nm.startswith("v") and not nm.startswith("lk")]        # join every phase
        self._fh = {}
        self._copy = None
        print(f"pictures: {len(self.train_codes)} training + {len(self.val_codes)} validation bundles, local copies in "
              f"{self.tmp}", flush=True)

    def local(self, code):
        return os.path.join(self.tmp, f"mixpics_{self.names[code]}.zip")

    def _copy_one(self, code):
        import shutil
        dst = self.local(code)
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(self.src[code]):
            return
        with open(self.src[code], "rb") as a, open(dst + ".part", "wb") as b:
            shutil.copyfileobj(a, b, 64 << 20)
        if os.path.getsize(dst + ".part") != os.path.getsize(self.src[code]):
            raise SystemExit(f"STOP: copy of bundle {self.names[code]} is short")
        os.replace(dst + ".part", dst)

    def ensure(self, codes, prefetch=(), tag="", val=False):
        """make the local disk hold exactly `codes` (+ the validation bundles), copying what is missing (now) and
        deleting the rest; then copy `prefetch` in the background. First process only; the others wait for
        <tmp>/READY_<tag>. Every reader must have closed the bundles to delete (Data.stream: one DataLoader per phase)."""
        import threading, time
        want = set(codes) | (set(self.val_codes) if val else set())     # v0 / v1 only for a validation (disk)
        self.close()
        if self.rank != 0:
            while not os.path.exists(os.path.join(self.tmp, f"READY_{tag}")):
                time.sleep(2)
            return
        if self._copy is not None:
            self._copy.join()
            self._copy = None
        for f in os.listdir(self.tmp):
            if f.startswith("READY_"):
                os.remove(os.path.join(self.tmp, f))
        for code in range(len(self.names)):                              # delete first: room for the new ones
            if code not in want and code not in prefetch:
                for x in (self.local(code), self.local(code) + ".part"):
                    if os.path.exists(x):
                        os.remove(x)
        t0 = time.time()
        for code in sorted(want):
            self._copy_one(code)
        if time.time() - t0 > 5:
            print(f"  pictures: waited {time.time() - t0:.0f} s for bundles {[self.names[c] for c in sorted(want)]}",
                  flush=True)
        open(os.path.join(self.tmp, f"READY_{tag}"), "w").write("ok")
        if prefetch:
            self._copy = threading.Thread(target=lambda: [self._copy_one(c) for c in prefetch], daemon=True)
            self._copy.start()

    def close(self):
        for fh in self._fh.values():
            fh.close()
        self._fh = {}

    def __getstate__(self):                                              # to a worker: no open files, no thread
        st = dict(self.__dict__)
        st["_fh"] = {}
        st["_copy"] = None
        return st

    def get(self, r):
        """frame row r: cropped RGB (H, W, 3)"""
        if self.mode == "files":
            return decode(self.paths[r])
        b = int(self.bundle[r])
        fh = self._fh.get(b)
        if fh is None:
            fh = self._fh[b] = open(self.local(b), "rb")
        fh.seek(int(self.off[r]))
        return decode_bytes(fh.read(int(self.size[r])), f"row {r} (bundle {self.names[b]})")


# ---------------------------------------------------------------- masks
def mask_chunks():
    """the chunk folders (masks_line.npy, masks_grid.npy, index.npz): V6_MASKPACK (folder holding chunk_* folders, or
    on Kaggle the input folder: every folder with an index.npz under it)"""
    root = os.environ.get("V6_MASKPACK") or os.environ.get("V6_INPUT") or os.path.join(C.WORK, "maskpack")
    return sorted({os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", "index.npz"), recursive=True)
                   if os.path.exists(os.path.join(os.path.dirname(p), "masks_line.npy"))})


def local_masks(folders, rank=0):
    """Random reads from an attached Kaggle input are slow (measured 2026-12-05 on a Kaggle CPU: line masks 1.17 s and
    grid masks 1.06 s per batch, vs 0.01 s from a local disk), so with V6_MASK_TMP set the mask packs (~30 GB) are
    copied there once (sequential, ~3 min); the first process copies, the others wait for its marker."""
    tmp = os.environ.get("V6_MASK_TMP")
    if not tmp:
        return folders
    import shutil, time
    out = [os.path.join(tmp, f"chunk_{i:02d}") for i in range(len(folders))]
    done = os.path.join(tmp, "MASKS_READY")
    if rank == 0 and not os.path.exists(done):
        t0 = time.time()
        for src, dst in zip(folders, out):
            os.makedirs(dst, exist_ok=True)
            for f in ("index.npz", "masks_line.npy", "masks_grid.npy"):
                a, b = os.path.join(src, f), os.path.join(dst, f)
                if not (os.path.exists(b) and os.path.getsize(b) == os.path.getsize(a)):
                    shutil.copyfile(a, b + ".part")
                    os.replace(b + ".part", b)
        open(done, "w").write("ok")
        print(f"masks: {len(folders)} packs copied to {tmp} in {time.time() - t0:.0f} s", flush=True)
    while not os.path.exists(done):
        time.sleep(2)
    return out


class Masks:
    """the packed masks of every frame of frames.pkl, over several chunk folders (row -> chunk by first_row)"""

    def __init__(self, folders, fr=None, partial=False):
        """partial (PC tests only): packs of some row ranges; self.covered says which frames have a mask"""
        self.folders = list(folders)
        if not self.folders:
            raise SystemExit("no mask packs found (V6_MASKPACK / V6_INPUT): attach donkey-v6-maskpack-*")
        self._open()
        if fr is not None:
            self.covered = self.check(fr, partial)

    def _open(self):
        firsts, self.line_, self.grid_ = [], [], []
        for f in self.folders:
            firsts.append(int(np.load(os.path.join(f, "index.npz"))["first_row"]))
        order = np.argsort(firsts)
        self.folders = [self.folders[i] for i in order]
        self.first = np.array(sorted(firsts), np.int64)
        for f in self.folders:
            self.line_.append(np.load(os.path.join(f, "masks_line.npy"), mmap_mode="r"))
            self.grid_.append(np.load(os.path.join(f, "masks_grid.npy"), mmap_mode="r"))
        self.n = np.array([len(a) for a in self.line_], np.int64)

    def check(self, fr, partial=False):
        """every frame of the table covered exactly once, in order, same session + frame number; else STOP"""
        end = 0
        covered = np.zeros(len(fr), bool)
        for f, a, n in zip(self.folders, self.first, self.n):
            if a < end or (a != end and not partial):
                raise SystemExit(f"mask packs: rows {end}:{a} missing or overlapping (next pack {f})")
            covered[a:a + n] = True
            ix = np.load(os.path.join(f, "index.npz"))
            part = fr.iloc[a:a + n]
            if len(part) != n or len(ix["frame"]) != n or \
                    not (ix["frame"] == part.frame.to_numpy()).all() or \
                    not (ix["session"] == part.session.to_numpy().astype(str)).all():
                raise SystemExit(f"mask pack {f} does not match frames.pkl rows {a}:{a + n}")
            end = a + n
        assert all(x.shape[1:] == (C.H, C.W // 8) for x in self.line_)
        assert all(x.shape[1:] == (C.GRID[0] * C.GRID[1], C.N_CLASSES) for x in self.grid_)
        if end != len(fr) and not partial:
            raise SystemExit(f"mask packs cover {end} of {len(fr)} frames")
        return covered

    def __len__(self):
        return int(self.n.sum())

    def __getstate__(self):                                              # to a worker: the folders only
        return {"folders": self.folders}

    def __setstate__(self, st):
        self.folders = st["folders"]
        self._open()

    def _take(self, arrs, rows):
        rows = np.asarray(rows)
        flat = rows.reshape(-1)
        k = np.searchsorted(self.first, flat, side="right") - 1
        out = np.empty((len(flat),) + arrs[0].shape[1:], np.uint8)
        for c in np.unique(k):
            sel = np.flatnonzero(k == c)
            loc = flat[sel] - self.first[c]
            o = np.argsort(loc)                                          # memmap reads in increasing order
            out[sel[o]] = arrs[c][loc[o]]
        return out.reshape(rows.shape + arrs[0].shape[1:])

    def line(self, rows):
        return self._take(self.line_, rows)

    def grid(self, rows):
        return self._take(self.grid_, rows)

    def line_bool(self, rows):
        return np.unpackbits(self.line(rows), axis=-1).astype(bool)


def _worker_init(_):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def _identity(x):
    return x


def place_boxes(fr_rows, masks, cars, rng):
    """(v5/data.py, unchanged) fr_rows: (b, 8) frame rows -> per sample a list of (y0, x0, h, w, fill, car). Kinds:
    anywhere / avoiding the lines / covering part of one line / an opponent car."""
    import augment as A
    import cv2
    out = []
    b = len(fr_rows)
    kinds = rng.choice(4, b, p=A.BOX_P)
    on = rng.random(b) < A.P_BOXES_LIGHT
    lo = A.CUT
    for i in range(b):
        if not on[i]:
            out.append([])
            continue
        k = kinds[i]
        boxes = []
        if k == 3:
            if not cars:
                raise RuntimeError("opponent-car cut-outs missing (assets/cars)")
            c = int(rng.integers(len(cars)))
            h, w, y0 = cars[c]
            x0 = int(rng.integers(0, C.W - w + 1))
            out.append([(y0, x0, h, w, "car", c)])
            continue
        Li = masks.line_bool(fr_rows[i]) if k in (1, 2) else None
        union = cv2.dilate(Li.any(0).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) if k == 1 else None
        if k == 2:
            n, lab, st, _ = cv2.connectedComponentsWithStats(Li[0].astype(np.uint8), connectivity=8)
            big = [j for j in range(1, n) if st[j, cv2.CC_STAT_AREA] >= 100]
            for _ in range(30 if big else 0):
                j = big[int(rng.integers(len(big)))]
                ys, xs = np.nonzero(lab == j)
                q = int(rng.integers(len(ys)))
                h, w = (int(v) for v in rng.integers(BOX_MIN, BOX_MAX + 1, 2))
                y0 = int(np.clip(ys[q] - rng.integers(0, h), lo, C.H - h))
                x0 = int(np.clip(xs[q] - rng.integers(0, w), 0, C.W - w))
                win = lab[y0:y0 + h, x0:x0 + w]
                cover = (win == j).sum() / st[j, cv2.CC_STAT_AREA]
                others = set(np.unique(win)) - {0, j}
                if 0.1 <= cover <= 0.7 and not (others & set(big)):
                    boxes.append((y0, x0, h, w))
                    break
        else:
            for _ in range(int(rng.integers(1, 4))):
                for _ in range(30 if k == 1 else 1):
                    h, w = (int(v) for v in rng.integers(BOX_MIN, BOX_MAX + 1, 2))
                    y0 = int(rng.integers(lo, C.H - h + 1)); x0 = int(rng.integers(0, C.W - w + 1))
                    if k == 0 or not union[y0:y0 + h, x0:x0 + w].any():
                        boxes.append((y0, x0, h, w))
                        break
        res = []
        for (y0, x0, h, w) in boxes:
            if rng.random() < 0.5:
                res.append((y0, x0, h, w, "grey", None))
            elif rng.random() < 0.5:
                res.append((y0, x0, h, w, "noise", None))
            else:
                j = int(rng.integers(b))
                yy = int(rng.integers(lo, C.H - h + 1)); xx = int(rng.integers(0, C.W - w + 1))
                res.append((y0, x0, h, w, (j, yy, xx), None))
        out.append(res)
    return out


class Batches(torch.utils.data.Dataset):
    """one item = one whole batch, built in a worker process"""

    def __init__(self, batches, augment, seed, rows, pics, masks, cars, rank, hide, start=0):
        self.batches, self.augment, self.seed, self.rank, self.hide = batches, augment, seed, rank, hide
        self.start = start                                               # index of the first batch in the epoch
        self.rows, self.pics, self.masks, self.cars = rows, pics, masks, cars

    def __len__(self):
        return len(self.batches)

    def _frames(self, rows):
        out = np.empty((len(rows), 3, C.H, C.W), np.uint8)
        for i, r in enumerate(rows):
            out[i] = self.pics.get(int(r)).transpose(2, 0, 1)
        return out

    def __getitem__(self, i):
        s = self.batches[i]
        rng = np.random.default_rng([C.SEED, self.seed, i + self.start, self.rank])
        fr_rows = self.rows[s]
        b = len(s)
        if self.augment:
            on = rng.random(b) < C.P_AUG
            hide = (rng.random(b) < C.P_HIDE) if self.hide else np.zeros(b, bool)
        else:
            on = hide = np.zeros(b, bool)
        bu = np.unique(fr_rows)
        m = dict(samples=s, on=on, hide=hide, frames=torch.from_numpy(self._frames(bu)), pos=np.searchsorted(bu, fr_rows),
                 lines=torch.from_numpy(self.masks.line(bu)),
                 grid=torch.from_numpy(self.masks.grid(fr_rows[:, 0])))
        if self.augment:
            m["boxes"] = place_boxes(fr_rows[np.flatnonzero(on)], self.masks, self.cars, rng)
        return m


def _stats(a, flip):
    """(as v4/v5) mean / std per column; sided columns keep 0 at 0: mean 0, scale = rms"""
    mean, std = a.mean(0), a.std(0) + 1e-6
    rms = np.sqrt((a ** 2).mean(0)) + 1e-6
    return np.where(flip, 0.0, mean).astype(np.float32), np.where(flip, rms, std).astype(np.float32)


class Data:
    def __init__(self, device, rank=0, world=1, cars=None, workers=None, hide=False, only_local=False):
        """only_local (PC tests): keep only the samples whose 8 pictures exist on this machine"""
        self.dev, self.rank, self.world = device, rank, world
        self.workers = workers if workers is not None else max(1, min(9, (os.cpu_count() or 2) - 1))
        self.hide = hide
        fr = pd.read_pickle(build.TABLE)
        sm = np.load(build.SAMPLES)
        self.fr = fr
        self.rows, self.split, self.road, self.p, self.driver = sm["rows"], sm["split"], sm["road"].astype(np.int64), \
            sm["p"], sm["driver"].astype(np.int64)
        # ---- pictures
        self.pics = Pictures(fr, only_local, rank)
        keep = np.ones(len(self.rows), bool)
        if only_local:
            keep = self.pics.have[self.rows].all(1)
        self.sbundle = None
        if self.pics.mode == "mixed":                                    # a sample's 8 frames: one session, one bundle
            sb = self.pics.bundle[self.rows]
            same = (sb == sb[:, :1]).all(1)
            if not only_local and not same.all():
                raise SystemExit(f"STOP: {(~same).sum()} samples have frames in two bundles")
            keep &= same
            self.sbundle = sb[:, 0].astype(np.int64)
        self.masks = Masks(local_masks(mask_chunks(), rank), fr, partial=only_local)   # (every frame; PC tests: some)
        if only_local:
            keep &= self.masks.covered[self.rows].all(1)
        only = os.environ.get("V6_ONLY_ROAD")
        if only:
            keep &= self.road == C.ROADS.index(only)
        self.idx = {s: np.flatnonzero((self.split == s) & keep) for s in ("train", "val")}
        # ---- experts: % per road and slot; safe = its own scale (mode input); held-out slot (settings.HOLD_SLOT)
        ex = json.load(open(build.EXPERTS_F))
        assert ex["slots"] == C.EXPERTS and ex["roads"] == C.ROADS, "experts.json made with other settings"
        self.pct = np.full((len(C.ROADS), C.MAX_EXPERTS), np.nan, np.float32)
        for k, r in enumerate(C.ROADS):
            self.pct[k, :len(ex["per_road"][r]["pct"])] = ex["per_road"][r]["pct"]
        hold = getattr(C, "HOLD_SLOT", None)
        n = len(self.rows)
        pc = self.pct[self.road]
        pd_ = pc[np.arange(n), self.driver][:, None]
        near = (np.abs(pc - pd_) <= C.NEAR_PCT + 1e-6) & ~np.isnan(pc)
        safe_drv = self.driver == C.SAFE_SLOT
        near[:, C.SAFE_SLOT] = safe_drv                                  # safe: only its own neighbour
        near[safe_drv] = False
        near[safe_drv, C.SAFE_SLOT] = True
        self.near_val = near.copy()
        self.is_hold = np.zeros_like(near)
        if hold is not None:
            hs = C.EXPERTS.index(hold)
            near[:, hs] = False                                          # training: never the held-out expert
            self.is_hold[:, hs] = True
        self.near = near
        self.mode = (np.arange(C.MAX_EXPERTS) == C.SAFE_SLOT).astype(np.float32)   # per slot: 1 = safe
        self.idx["train"] = self.idx["train"][near[self.idx["train"]].any(1)]
        tr0 = self.rows[self.idx["train"], 0] if len(self.idx["train"]) else self.rows[:1, 0]
        # ---- labels (frames, 10, 21), normalised with the training frames' driver labels
        lab = np.load(build.LABELS, mmap_mode="r")
        drv_lab = lab[tr0, self.driver[self.idx["train"]] if len(self.idx["train"]) else self.driver[:1]]
        drv_lab = drv_lab[~np.isnan(drv_lab).any(1)]
        self.d_mean, self.d_std = _stats(drv_lab, DRIVE_FLIP)
        self.d_mean[:2], self.d_std[:2] = 0.0, 1.0
        self.lab_raw = lab
        self.drive = np.nan_to_num((np.asarray(lab) - self.d_mean) / self.d_std).astype(np.float32)
        # ---- frame weights per expert: braking 3x, the 0.5 s before 2x, fast kind x W_FAST (1), safe output x W_SAFE (1)
        ped = np.nan_to_num(lab[..., 1])
        before = (np.nan_to_num(lab[..., C.DRIVE_COLS.index("plan_0.25_pedal")]) < 0) | \
                 (np.nan_to_num(lab[..., C.DRIVE_COLS.index("plan_0.5_pedal")]) < 0)
        w = np.where(ped < 0, C.W_BRAKE, np.where(before, C.W_BEFORE, 1.0))
        w *= np.where(fr.kind.to_numpy() == "fast", C.W_FAST, 1.0)[:, None]
        w[:, C.SAFE_SLOT] *= C.W_SAFE                                    # 1.0: the safe output already gets ~10 % of the signal
        self.w = w.astype(np.float32)
        # ---- shared targets
        sh = fr[C.SHARED_COLS].to_numpy(np.float32)
        self.s_mean, self.s_std = _stats(sh[tr0], SHARED_FLIP)
        both = np.r_[sh[tr0, 1], sh[tr0, 2]]
        self.s_mean[1:3], self.s_std[1:3] = both.mean(), both.std() + 1e-6
        self.shared = (sh - self.s_mean) / self.s_std
        # ---- car state and track ahead for the safety losses
        self.kprof = np.load(build.KPROF)
        self.line = fr.line.to_numpy(np.float32)
        self.state = fr[["n", "xi", "speed", "prev_steer1", "prev_steer2", "margin_left", "margin_right"]].to_numpy(np.float32)
        self.cars = cars
        self.car_shapes = [(int(c[0].shape[-2]), int(c[0].shape[-1]), int(c[3])) for c in (cars or [])]
        # ---- pixel statistics (600 training frames, fixed pick; mixed bundles: from the first 2 training bundles, each a
        # random mix of all training roads)
        pool = tr0
        if self.pics.mode == "mixed":
            first = self.pics.train_codes[:1]
            self.pics.ensure(first, tag="init")
            pool = tr0[np.isin(self.pics.bundle[tr0], first)]
        pick = np.sort(np.random.default_rng(0).choice(pool, min(600, len(pool)), replace=False))
        s1, s2, cnt = np.zeros(3), np.zeros(3), 0
        for r in pick:
            v = self.pics.get(int(r)).reshape(-1, 3).astype(np.float64) / 255
            s1 += v.sum(0); s2 += (v * v).sum(0); cnt += len(v)
        self.pix_mean = s1 / cnt
        self.pix_std = np.sqrt(s2 / cnt - self.pix_mean ** 2)

    def freeze_stats(self, st):
        """a resumed run keeps the normalisation it started with (2026-12-06: roads added mid-run would otherwise move
        every target's mean / scale under the trained network): drive + shared means / scales from its checkpoint"""
        assert st["drive"][2] == C.DRIVE_COLS and st["shared"][2] == C.SHARED_COLS
        self.d_mean, self.d_std = np.array(st["drive"][0], np.float32), np.array(st["drive"][1], np.float32)
        self.s_mean, self.s_std = np.array(st["shared"][0], np.float32), np.array(st["shared"][1], np.float32)
        self.drive = np.nan_to_num((np.asarray(self.lab_raw) - self.d_mean) / self.d_std).astype(np.float32)
        self.shared = (self.fr[C.SHARED_COLS].to_numpy(np.float32) - self.s_mean) / self.s_std

    def stats(self):
        return dict(drive=[self.d_mean.tolist(), self.d_std.tolist(), C.DRIVE_COLS],
                    shared=[self.s_mean.tolist(), self.s_std.tolist(), C.SHARED_COLS],
                    pix=[self.pix_mean.tolist(), self.pix_std.tolist()], pct_scale=C.PCT_SCALE)

    def plan(self, split, part=1, seed=None):
        """(as v5) training: weighted runs of RUN consecutive samples, 16 runs per batch, the same plan on every GPU,
        each GPU its slice. Validation: in order, every `part`-th batch.
        Mixed picture bundles: the training batches of the epoch, phase after phase (_phases)."""
        if split == "train" and self.sbundle is not None:
            return [x for _, bs in self._phases(seed) for x in bs]
        idx = self.idx[split]
        if split != "train":
            b = [idx[i:i + C.BATCH] for i in range(0, len(idx), C.BATCH)][::part]
        else:
            rng = np.random.default_rng(seed)
            p = self.p[idx] / self.p[idx].sum()
            n_runs = len(idx) // C.RUN
            a = np.minimum(rng.choice(len(idx), n_runs, replace=True, p=p), len(idx) - C.RUN)
            runs = idx[a[:, None] + np.arange(C.RUN)[None]]
            per = C.BATCH // C.RUN
            b = [runs[i:i + per].reshape(-1) for i in range(0, len(runs) - per + 1, per)]
        return self._slice(b)

    def _slice(self, b):
        if self.world > 1:
            b = [x[self.rank * len(x) // self.world:(self.rank + 1) * len(x) // self.world] for x in b]
        return b

    def _phases(self, seed):
        """Training epoch with mixed picture bundles (2026-12-05): only a few bundles fit on the local disk, so the
        epoch is K phases (K = training bundles). The runs are drawn exactly as without bundles (weights p); a run whose
        samples are in two bundles is dropped (a run crossing two sessions). The bundles are put in a random order
        perm; phase j trains on bundle perm[j] alone (each bundle is a random mix of whole sessions of 79-82 of the 82
        training roads, so one bundle looks like the whole set; one bundle + the next being copied + the local mask
        packs fit the disk, 2026-12-05). Every run is used once. Inside a phase the runs are shuffled, 16 per batch.
        -> [(window codes, batches), ...]"""
        if getattr(self, "_ph_seed", "none") == seed:
            return self._ph
        idx = self.idx["train"]
        rng = np.random.default_rng(seed)
        p = self.p[idx] / self.p[idx].sum()
        n_runs = len(idx) // C.RUN
        a = np.minimum(rng.choice(len(idx), n_runs, replace=True, p=p), len(idx) - C.RUN)
        runs = idx[a[:, None] + np.arange(C.RUN)[None]]
        rb = self.sbundle[runs]
        ok = (rb == rb[:, :1]).all(1)
        runs, rb = runs[ok], rb[ok, 0]
        looks = sorted(set(getattr(self.pics, "look_codes", [])) & set(np.unique(rb).tolist()))
        is_look = np.isin(rb, looks)
        perm = rng.permutation(np.unique(rb[~is_look]))
        k = len(perm)
        pos = np.empty(int(rb.max()) + 1, np.int64)
        pos[perm] = np.arange(k)
        ph = np.where(is_look, -1, pos[rb])                              # one bundle per phase (disk, 2026-12-05)
        # track-look roads (2026-12-06): phase j also holds the small look bundle looks[j % L]; that bundle's runs are
        # spread at random over the phases that hold it (so every batch mixes them in at their drawing share)
        if looks:
            if len(looks) > k:
                raise SystemExit(f"STOP: {len(looks)} look bundles for {k} phases")
            for li, code in enumerate(looks):
                sel = np.flatnonzero(rb == code)
                own = np.arange(li, k, len(looks))
                ph[sel] = own[rng.integers(0, len(own), len(sel))]
        per = C.BATCH // C.RUN
        out = []
        for j in range(k):
            r = runs[ph == j]
            r = r[rng.permutation(len(r))]
            bs = [r[i:i + per].reshape(-1) for i in range(0, len(r) - per + 1, per)]
            out.append(([int(perm[j])] + ([int(looks[j % len(looks)])] if looks else []), self._slice(bs)))
        self._ph_seed, self._ph = seed, out
        return out

    def _dataset(self, batches, augment, seed, start=0):
        return Batches(batches, augment, seed if seed is not None else 0, self.rows, self.pics, self.masks,
                       self.car_shapes, self.rank, self.hide and augment, start)

    def _loader(self, batches, augment, seed, start=0):
        ds = self._dataset(batches, augment, seed, start)
        dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=self.workers,
                                         collate_fn=_identity, prefetch_factor=2 if self.workers else None,
                                         worker_init_fn=_worker_init if self.workers else None,
                                         persistent_workers=False,
                                         multiprocessing_context="spawn" if self.workers else None,
                                         timeout=300 if self.workers else 0)
        for attempt in range(3):                                         # Windows: starting the workers can fail
            try:
                return iter(dl)
            except OSError:
                if attempt == 2:
                    raise
                import gc
                import time
                gc.collect()
                time.sleep(5)

    def stream(self, split, augment, part=1, seed=None, limit=None, skip=0):
        """skip: batches of this epoch already trained (resume); with mixed bundles the last batch of every phase
        carries m["phase_end"] = True (the trainer saves there)"""
        if split == "train" and self.sbundle is not None:
            yield from self._stream_phases(augment, seed, limit, skip)
            return
        bs = self.plan(split, part, seed)[:limit]
        for i, m in enumerate(self._loader(bs[skip:], augment, seed, start=skip)):
            m["phase_end"] = split == "train" and skip + i + 1 == len(bs)
            yield m["frames"].to(self.dev), m["lines"].to(self.dev), m

    def _stream_phases(self, augment, seed, limit, skip=0):
        """one DataLoader per phase: its workers end with the phase, so no reader holds a bundle that is deleted next.
        Before a phase every process waits for the others (DDP barrier), the first copies what the window lacks and
        deletes what it no longer needs, and starts copying the next phase's new bundle in the background."""
        import torch.distributed as dist
        phases = self._phases(seed)
        done = 0
        for j, (win, bs) in enumerate(phases):
            if limit is not None:
                bs = bs[:max(0, limit - done)]
            if not bs:
                break
            if done + len(bs) <= skip:                                   # resume: this phase was already trained
                done += len(bs)
                continue
            first = max(0, skip - done)
            nxt = phases[j + 1][0] if j + 1 < len(phases) else []
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            self.pics.ensure(win, prefetch=[c for c in nxt if c not in win], tag=f"{seed}_{j}")
            self._keep = list(nxt) or list(win)                          # what a validation in between keeps
            # the last batch of the phase is held back until the loader is exhausted (its workers have exited and closed
            # the bundle files): when the trainer sees phase_end, the bundle can be deleted (a validation) and its space
            # is really free (on Linux an open deleted file keeps its space)
            prev = None
            for m in self._loader(bs[first:], augment, seed, start=done + first):
                if prev is not None:
                    prev["phase_end"] = False
                    yield prev["frames"].to(self.dev), prev["lines"].to(self.dev), prev
                prev = m
            if prev is not None:
                prev["phase_end"] = True
                yield prev["frames"].to(self.dev), prev["lines"].to(self.dev), prev
            done += len(bs)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    def prepare_val(self, tag):
        """before a validation (at a phase end): keep the next phase's bundle, bring v0 + v1 (the next phase start
        deletes them again)"""
        import torch.distributed as dist
        if self.sbundle is None:
            return
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        keep = [c for c in getattr(self, "_keep", []) if c not in getattr(self.pics, "look_codes", [])]
        self.pics.ensure(keep, tag=f"val_{tag}", val=True)                # (disk: no look bundle while validating)

    def get(self, frames, lines, m, aug=None, train=False):
        dev = self.dev
        s = m["samples"]
        b = len(s)
        pos = torch.from_numpy(m["pos"]).to(dev)
        x = frames[pos].half()                                           # (b, 8, 3, H, W)
        lp = lines[pos]
        bits = (lp[..., None] >> torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)) & 1
        L = bits.reshape(b, C.N_FRAMES, C.H, C.W).bool()
        if m["hide"].any():
            hide = torch.from_numpy(m["hide"]).to(dev)
            x = torch.where(hide.view(b, 1, 1, 1, 1), x[:, :1].expand_as(x), x)
            L = torch.where(hide.view(b, 1, 1, 1), L[:, :1].expand_as(L), L)
        road = torch.from_numpy(self.road[s]).to(dev)
        t0 = self.rows[s, 0]
        tc = self.rows[s, C.FRAME_GAPS.index(C.CHANGE_GAP)]
        drv = torch.from_numpy(self.drive[t0]).to(dev)                  # (b, 10, 21)
        near = torch.from_numpy((self.near if train else self.near_val)[s]).to(dev)
        is_hold = torch.from_numpy(self.is_hold[s]).to(dev)
        pct_in = np.nan_to_num(self.pct[self.road[s]])
        pct_in[:, C.SAFE_SLOT] = 0.0                                     # the operator 2026-12-05: safe mode has no %: one setting
        pct = torch.from_numpy(pct_in / C.PCT_SCALE).to(dev)
        mode = torch.from_numpy(np.broadcast_to(self.mode, (b, C.MAX_EXPERTS)).copy()).to(dev)
        w = torch.from_numpy(self.w[t0]).to(dev)
        lr = self.lab_raw
        change = torch.from_numpy(np.nan_to_num(np.abs(lr[t0, :, :2] - lr[tc, :, :2]))).to(dev)
        shared = torch.from_numpy(self.shared[t0]).to(dev)
        st = torch.from_numpy(self.state[t0]).to(dev)
        kprof = torch.from_numpy(self.kprof[t0]).to(dev)
        line = torch.from_numpy(self.line[t0]).to(dev)
        grid = m["grid"].to(dev).float() / 255.0                        # (b, 800, 5)
        info = {}
        if aug is not None:
            on = torch.from_numpy(np.flatnonzero(m["on"])).to(dev)
            if len(on):
                xa, info = aug(x[on], L[on], road[on], [(i, *bx) for i, bxs in enumerate(m["boxes"]) for bx in bxs],
                               self.cars, torch.ones(len(on), dtype=torch.bool, device=dev))
                x = x.clone()
                x[on] = xa.to(x.dtype)
            flip = torch.rand(b, device=dev) < C.P_MIRROR
            x = torch.where(flip.view(b, 1, 1, 1, 1), x.flip(-1), x)
            sgn_d = torch.where(torch.from_numpy(DRIVE_FLIP).to(dev), -1.0, 1.0)
            drv = torch.where(flip.view(b, 1, 1), drv * sgn_d, drv)
            sgn_s = torch.where(torch.from_numpy(SHARED_FLIP).to(dev), -1.0, 1.0)
            shared = torch.where(flip.view(b, 1), (shared * sgn_s)[:, SHARED_SWAP], shared)
            sgn_st = torch.tensor([-1, -1, 1, -1, -1, 1, 1], device=dev, dtype=st.dtype)
            st = torch.where(flip.view(b, 1), (st * sgn_st)[:, [0, 1, 2, 3, 4, 6, 5]], st)
            kprof = torch.where(flip.view(b, 1), -kprof, kprof)
            gh, gw = C.GRID
            gf = grid.view(b, gh, gw, C.N_CLASSES).flip(2)[..., [0, 1, 3, 2, 4]].reshape(b, gh * gw, C.N_CLASSES)
            grid = torch.where(flip.view(b, 1, 1), gf, grid)
            info["mirror"] = flip
        x = x.reshape(b, C.N_FRAMES * 3, C.H, C.W).contiguous(memory_format=torch.channels_last)
        return dict(x=x, drive=drv, near=near, is_hold=is_hold, pct=pct, mode=mode, w=w, change=change, shared=shared,
                    state=st, kprof=kprof, line=line, grid=grid, track=road, info=info)
