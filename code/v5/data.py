"""v5 training data (self-contained; the loader design copied from v4/data.py and adapted):

    worker (CPU)  one whole batch: which frames, decoded (PNG on the PC, prepared raw pixels on Kaggle); the line
                  masks; box placements. Random choices from (seed, epoch, batch, GPU): the result doesn't depend on
                  which worker builds which batch.
    main (GPU)    targets, augmentation (augment.py), mirroring, the model.

  - masks (masks5.npz -> memory-mapped files, made ONCE by make_masks() on the PC and uploaded): line bits (left +
    right edge lines: the augmentation and the boxes keep them real) and the target per image token (800 x 5 class
    shares: outside, road, left line, right line, yellow)
  - every expert within +-2% of the driver as a target at once, its % an input (docs/v5/4_model.md)
  - half the samples untouched, the other half augmented at half strength (docs/v5/3_images.md); the yellow line is
    never removed (3_images.md, 2026-11-23)
  - copycat cure 2 (v5, v5.2): past pictures replaced by the current one for P_HIDE of the samples
  - the car state and track ahead the safety losses need (build.py's tables), mirrored with the picture
"""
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
BOX_MIN, BOX_MAX = 30, 90                                                # box sizes (px), as v3 / v4


def mask_folder():
    """the prepared mask files: an uploaded folder (Kaggle: V5_MASKFILES) or the local work folder"""
    return os.environ.get("V5_MASKFILES") or os.path.join(C.WORK, "masks5")


def make_masks(fr, folder):
    """masks5.npz of every session -> masks_line.npy (frames, H, W/8) bits, masks_grid.npy (frames, 800, 5) uint8"""
    import torch.nn.functional as F
    os.makedirs(folder, exist_ok=True)
    n = len(fr)
    gh, gw = C.GRID
    mm = {k: np.lib.format.open_memmap(os.path.join(folder, f"masks_{k}.tmp.npy"), "w+", np.uint8, shp)
          for k, shp in (("line", (n, C.H, C.W // 8)), ("grid", (n, gh * gw, C.N_CLASSES)))}
    for j, (ses, idx) in enumerate(fr.groupby("session", sort=False).indices.items()):
        m = np.load(os.path.join(C.MASKS_REC, *ses.split("/"), "masks5.npz"))
        rows = fr.mask_row.to_numpy()[idx]
        assert (m["frame"][rows] == fr.frame.to_numpy()[idx]).all(), ses
        cls = m["cls"][rows]
        assert cls.shape[1:] == (C.H, C.W), cls.shape
        mm["line"][idx] = np.packbits((cls == 2) | (cls == 3), axis=-1)
        g = F.adaptive_avg_pool2d(F.one_hot(torch.from_numpy(cls).long(), C.N_CLASSES).permute(0, 3, 1, 2).float(),
                                  C.GRID)
        mm["grid"][idx] = (g.flatten(2).transpose(1, 2) * 255).round().byte().numpy()
        if j % 50 == 0:
            for v in mm.values():
                v.flush()
            print(f"  masks: {j} sessions", flush=True)
    for key in list(mm):
        mm[key].flush()
        mm[key]._mmap.close()
    del mm
    for key in MASK_FILES:
        os.replace(os.path.join(folder, f"masks_{key}.tmp.npy"), os.path.join(folder, f"masks_{key}.npy"))


def extend_masks(old_fr, old_folder, fr, folder):
    """the mask files of a bigger table `fr` (e.g. + DAgger sessions): every frame already in `old_fr` / `old_folder`
    is copied (matched by session + frame number), the new ones are made from their masks5.npz"""
    import torch.nn.functional as F
    os.makedirs(folder, exist_ok=True)
    old = Masks(old_folder)
    key = {(s, int(f)): i for i, (s, f) in enumerate(zip(old_fr.session, old_fr.frame))}
    n, (gh, gw) = len(fr), C.GRID
    mm = {k: np.lib.format.open_memmap(os.path.join(folder, f"masks_{k}.tmp.npy"), "w+", np.uint8, shp)
          for k, shp in (("line", (n, C.H, C.W // 8)), ("grid", (n, gh * gw, C.N_CLASSES)))}
    new = 0
    for ses, idx in fr.groupby("session", sort=False).indices.items():
        src = [key.get((ses, int(f))) for f in fr.frame.to_numpy()[idx]]
        if all(s is not None for s in src):
            src = np.array(src)
            mm["line"][idx], mm["grid"][idx] = old.line[src], old.grid[src]
            continue
        m = np.load(os.path.join(C.MASKS_REC, *ses.split("/"), "masks5.npz"))
        rows = fr.mask_row.to_numpy()[idx]
        assert (m["frame"][rows] == fr.frame.to_numpy()[idx]).all(), ses
        cls = m["cls"][rows]
        mm["line"][idx] = np.packbits((cls == 2) | (cls == 3), axis=-1)
        g = F.adaptive_avg_pool2d(F.one_hot(torch.from_numpy(cls).long(), C.N_CLASSES).permute(0, 3, 1, 2).float(),
                                  C.GRID)
        mm["grid"][idx] = (g.flatten(2).transpose(1, 2) * 255).round().byte().numpy()
        new += len(idx)
    for key_ in list(mm):
        mm[key_].flush()
        mm[key_]._mmap.close()
    del mm
    for k in MASK_FILES:
        os.replace(os.path.join(folder, f"masks_{k}.tmp.npy"), os.path.join(folder, f"masks_{k}.npy"))
    print(f"masks: {n - new} frames copied, {new} new", flush=True)


class Masks:
    def __init__(self, folder):
        self.folder = folder
        missing = [k for k in MASK_FILES if not os.path.exists(os.path.join(folder, f"masks_{k}.npy"))]
        if missing:
            raise SystemExit(f"mask files {missing} missing in {folder}: run data.make_masks (PC) / attach them")
        self._open()

    def _open(self):
        for k in MASK_FILES:
            setattr(self, k, np.load(os.path.join(self.folder, f"masks_{k}.npy"), mmap_mode="r"))

    def __getstate__(self):                                              # to a worker: the folder only
        return {"folder": self.folder}

    def __setstate__(self, st):
        self.folder = st["folder"]
        self._open()

    def line_bool(self, rows):
        return np.unpackbits(self.line[rows], axis=-1).astype(bool)


def decode(path):
    """one recorded frame: cropped RGB (H, W, 3)"""
    import cv2
    return np.ascontiguousarray(cv2.imread(path, cv2.IMREAD_COLOR)[C.CROP_TOP:, :, ::-1])


def _worker_init(_):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def _identity(x):
    return x


def place_boxes(fr_rows, masks, cars, rng):
    """(copied from v4/data.py, adapted: every augmented sample uses the light settings) fr_rows: (b, 8) frame rows
    -> per sample a list of (y0, x0, h, w, fill, car). Kinds: anywhere / avoiding the lines / covering part of one
    line / an opponent car (cut-outs from the sim, at the row they were captured at)."""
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
                if 0.1 <= cover <= 0.7 and not (others & set(big)):      # part of one line, never all, never both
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
        for (y0, x0, h, w) in boxes:                                     # fill: half grey, half random content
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

    def __init__(self, batches, augment, seed, rows, paths, masks, source, raw_folder, cars, rank, hide):
        self.batches, self.augment, self.seed, self.rank, self.hide = batches, augment, seed, rank, hide
        self.rows, self.paths, self.masks = rows, paths, masks
        self.source, self.raw_folder, self.cars = source, raw_folder, cars
        self.raw = None

    def __len__(self):
        return len(self.batches)

    def _frames(self, rows):
        out = np.empty((len(rows), 3, C.H, C.W), np.uint8)
        if self.source == "raw" and self.raw is None:                    # opened in the worker, not pickled
            self.raw = np.memmap(os.path.join(self.raw_folder, "frames.u8"), np.uint8, "r",
                                 shape=(len(self.paths), C.H, C.W, 3))
        for i, r in enumerate(rows):
            im = self.raw[int(r)] if self.source == "raw" else decode(self.paths[int(r)])
            out[i] = np.asarray(im).transpose(2, 0, 1)
        return out

    def __getitem__(self, i):
        s = self.batches[i]
        rng = np.random.default_rng([C.SEED, self.seed, i, self.rank])
        fr_rows = self.rows[s]
        b = len(s)
        if self.augment:
            on = rng.random(b) < C.P_AUG                                  # half the samples untouched
            hide = (rng.random(b) < C.P_HIDE) if self.hide else np.zeros(b, bool)
        else:
            on = hide = np.zeros(b, bool)
        bu = np.unique(fr_rows)
        m = dict(samples=s, on=on, hide=hide, frames=torch.from_numpy(self._frames(bu)), pos=np.searchsorted(bu, fr_rows),
                 lines=torch.from_numpy(np.ascontiguousarray(self.masks.line[bu])),
                 grid=torch.from_numpy(np.ascontiguousarray(self.masks.grid[fr_rows[:, 0]])))
        if self.augment:
            m["boxes"] = place_boxes(fr_rows[np.flatnonzero(on)], self.masks, self.cars, rng)
        return m


def _stats(a, flip):
    """(as v4) mean / std per column; sided columns (flip with the mirror) keep 0 at 0: mean 0, scale = rms"""
    mean, std = a.mean(0), a.std(0) + 1e-6
    rms = np.sqrt((a ** 2).mean(0)) + 1e-6
    return np.where(flip, 0.0, mean).astype(np.float32), np.where(flip, rms, std).astype(np.float32)


class Data:
    def __init__(self, device, source="png", raw_folder=None, rank=0, world=1, cars=None, workers=None, hide=False):
        self.dev, self.rank, self.world, self.source, self.raw_folder = device, rank, world, source, raw_folder
        self.workers = workers if workers is not None else (9 if source == "png" else 2)
        self.hide = hide
        fr = pd.read_pickle(build.TABLE)
        sm = np.load(build.SAMPLES)
        self.fr = fr
        self.rows, self.split, self.track, self.p, self.driver = sm["rows"], sm["split"], sm["track"], sm["p"], sm["driver"]
        only = os.environ.get("V5_ONLY_TRACK")
        keep = (self.track == C.TRACKS.index(only)) if only else np.ones(len(self.track), bool)
        self.idx = {s: np.flatnonzero((self.split == s) & keep) for s in ("train", "val")}
        # ---- experts: % per track and slot, held-out slot
        ex = json.load(open(build.EXPERTS))
        self.pct = np.full((len(C.TRACKS), C.MAX_EXPERTS), np.nan, np.float32)
        self.hold = np.zeros(len(C.TRACKS), np.int64)
        for k, t in enumerate(C.TRACKS):
            self.pct[k, :len(ex[t]["pct"])] = ex[t]["pct"]
            self.hold[k] = ex[t]["hold"]
        # neighbours per sample: experts within +-2% of the driver (training: never the held-out one)
        pc = self.pct[self.track]
        pd_ = pc[np.arange(len(pc)), self.driver][:, None]
        near = (np.abs(pc - pd_) <= C.NEAR_PCT + 1e-6) & ~np.isnan(pc)
        self.near_val = near.copy()                                      # validation: the held-out % too
        near[np.arange(len(near)), self.hold[self.track]] = False        # training: never the held-out %
        self.near = near
        self.is_hold = np.zeros_like(near)
        self.is_hold[np.arange(len(near)), self.hold[self.track]] = True
        self.idx["train"] = self.idx["train"][near[self.idx["train"]].any(1)]
        tr0 = self.rows[self.idx["train"], 0]
        # ---- labels (frames, 10, 21), normalised with the training frames' driver labels
        lab = np.load(build.LABELS)
        drv_lab = lab[tr0, self.driver[self.idx["train"]]]
        drv_lab = drv_lab[~np.isnan(drv_lab).any(1)]
        self.d_mean, self.d_std = _stats(drv_lab, DRIVE_FLIP)
        self.d_mean[:2], self.d_std[:2] = 0.0, 1.0                     # steer, pedal: raw (scaled tanh outputs)
        self.lab_raw = lab
        self.drive = np.nan_to_num((lab - self.d_mean) / self.d_std).astype(np.float32)
        # ---- frame weights per expert: braking (3x braking, 2x the 0.5 s before), too-fast recoveries 2x
        ped = np.nan_to_num(lab[..., 1])
        before = (np.nan_to_num(lab[..., C.DRIVE_COLS.index("plan_0.25_pedal")]) < 0) | \
                 (np.nan_to_num(lab[..., C.DRIVE_COLS.index("plan_0.5_pedal")]) < 0)
        w = np.where(ped < 0, C.W_BRAKE, np.where(before, C.W_BEFORE, 1.0))
        w *= np.where(fr.kind.to_numpy() == "fast", C.W_FAST, 1.0)[:, None]
        self.w = w.astype(np.float32)
        # ---- shared targets
        sh = fr[C.SHARED_COLS].to_numpy(np.float32)
        self.s_mean, self.s_std = _stats(sh[tr0], SHARED_FLIP)
        both = np.r_[sh[tr0, 1], sh[tr0, 2]]
        self.s_mean[1:3], self.s_std[1:3] = both.mean(), both.std() + 1e-6
        self.shared = (sh - self.s_mean) / self.s_std
        # ---- car state and track ahead for the safety losses (raw; build.py)
        self.kprof = np.load(build.KPROF)
        self.line = fr.line.to_numpy(np.float32)
        self.state = fr[["n", "xi", "speed", "prev_steer1", "prev_steer2", "margin_left", "margin_right"]].to_numpy(np.float32)
        # ---- images, masks
        self.paths = np.array([os.path.join(C.REC, *s.split("/"), "images", i) for s, i in zip(fr.session, fr.image)])
        self.masks = Masks(mask_folder())
        assert len(self.masks.line) == len(fr), (len(self.masks.line), len(fr))
        self.cars = cars
        self.car_shapes = [(int(c[0].shape[-2]), int(c[0].shape[-1]), int(c[3])) for c in (cars or [])]
        pick = np.sort(np.random.default_rng(0).choice(tr0, 600, replace=False))
        tmp = self._dataset([pick], augment=False, seed=0)
        s1, s2, cnt = np.zeros(3), np.zeros(3), 0
        for im in tmp._frames(pick):
            v = im.reshape(3, -1).T.astype(np.float64) / 255
            s1 += v.sum(0); s2 += (v * v).sum(0); cnt += len(v)
        self.pix_mean = s1 / cnt
        self.pix_std = np.sqrt(s2 / cnt - self.pix_mean ** 2)

    def stats(self):
        return dict(drive=[self.d_mean.tolist(), self.d_std.tolist(), C.DRIVE_COLS],
                    shared=[self.s_mean.tolist(), self.s_std.tolist(), C.SHARED_COLS],
                    pix=[self.pix_mean.tolist(), self.pix_std.tolist()], pct_scale=C.PCT_SCALE)

    def plan(self, split, part=1, seed=None):
        """training: balanced runs of RUN consecutive samples (shared history), 16 runs per batch, the same plan on
        every GPU (same seed), each GPU its slice. Validation: in order, every `part`-th batch."""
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
        if self.world > 1:
            b = [x[self.rank * len(x) // self.world:(self.rank + 1) * len(x) // self.world] for x in b]
        return b

    def _dataset(self, batches, augment, seed):
        return Batches(batches, augment, seed if seed is not None else 0, self.rows, self.paths, self.masks,
                       self.source, self.raw_folder, self.car_shapes, self.rank, self.hide and augment)

    def stream(self, split, augment, part=1, seed=None, limit=None):
        ds = self._dataset(self.plan(split, part, seed)[:limit], augment, seed)
        dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=self.workers,
                                         collate_fn=_identity, prefetch_factor=2 if self.workers else None,
                                         worker_init_fn=_worker_init if self.workers else None,
                                         persistent_workers=False,
                                         multiprocessing_context="spawn" if self.workers else None,
                                         timeout=300 if self.workers else 0)
        for attempt in range(3):                                         # Windows: starting the workers can fail
            try:                                                         # ("Invalid argument" on the pipe, 2026-11-24)
                it = iter(dl)
                break
            except OSError:
                if attempt == 2:
                    raise
                import gc
                import time
                gc.collect()
                time.sleep(5)
        for m in it:
            yield m["frames"].to(self.dev), m["lines"].to(self.dev), m

    def get(self, frames, lines, m, aug=None, train=False):
        dev = self.dev
        s = m["samples"]
        b = len(s)
        pos = torch.from_numpy(m["pos"]).to(dev)
        x = frames[pos].half()                                           # (b, 8, 3, H, W)
        lp = lines[pos]
        bits = (lp[..., None] >> torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)) & 1
        L = bits.reshape(b, C.N_FRAMES, C.H, C.W).bool()
        if m["hide"].any():                                              # cure 2: no past pictures
            hide = torch.from_numpy(m["hide"]).to(dev)
            x = torch.where(hide.view(b, 1, 1, 1, 1), x[:, :1].expand_as(x), x)
            L = torch.where(hide.view(b, 1, 1, 1), L[:, :1].expand_as(L), L)
        track = torch.from_numpy(self.track[s]).to(dev)
        t0 = self.rows[s, 0]
        tc = self.rows[s, C.FRAME_GAPS.index(C.CHANGE_GAP)]
        drv = torch.from_numpy(self.drive[t0]).to(dev)                  # (b, 10, 21)
        near = torch.from_numpy((self.near if train else self.near_val)[s]).to(dev)
        is_hold = torch.from_numpy(self.is_hold[s]).to(dev)
        pct = torch.from_numpy(np.nan_to_num(self.pct[self.track[s]]) / C.PCT_SCALE).to(dev)
        w = torch.from_numpy(self.w[t0]).to(dev)
        lr = self.lab_raw
        change = torch.from_numpy(np.nan_to_num(np.abs(lr[t0, :, :2] - lr[tc, :, :2]))).to(dev)   # over 0.2 s
        shared = torch.from_numpy(self.shared[t0]).to(dev)
        st = torch.from_numpy(self.state[t0]).to(dev)
        kprof = torch.from_numpy(self.kprof[t0]).to(dev)
        line = torch.from_numpy(self.line[t0]).to(dev)
        grid = m["grid"].to(dev).float() / 255.0                        # (b, 800, 5)
        info = {}
        if aug is not None:
            on = torch.from_numpy(np.flatnonzero(m["on"])).to(dev)
            if len(on):
                xa, info = aug(x[on], L[on], track[on], [(i, *bx) for i, bxs in enumerate(m["boxes"]) for bx in bxs],
                               self.cars, torch.ones(len(on), dtype=torch.bool, device=dev))
                x = x.clone()
                x[on] = xa.to(x.dtype)
            flip = torch.rand(b, device=dev) < C.P_MIRROR                # mirror: picture, targets, state together
            x = torch.where(flip.view(b, 1, 1, 1, 1), x.flip(-1), x)
            sgn_d = torch.where(torch.from_numpy(DRIVE_FLIP).to(dev), -1.0, 1.0)
            drv = torch.where(flip.view(b, 1, 1), drv * sgn_d, drv)
            sgn_s = torch.where(torch.from_numpy(SHARED_FLIP).to(dev), -1.0, 1.0)
            shared = torch.where(flip.view(b, 1), (shared * sgn_s)[:, SHARED_SWAP], shared)
            sgn_st = torch.tensor([-1, -1, 1, -1, -1, 1, 1], device=dev, dtype=st.dtype)
            st = torch.where(flip.view(b, 1), (st * sgn_st)[:, [0, 1, 2, 3, 4, 6, 5]], st)
            kprof = torch.where(flip.view(b, 1), -kprof, kprof)
            gh, gw = C.GRID                                              # mask target: columns mirrored, left <-> right
            gf = grid.view(b, gh, gw, C.N_CLASSES).flip(2)[..., [0, 1, 3, 2, 4]].reshape(b, gh * gw, C.N_CLASSES)
            grid = torch.where(flip.view(b, 1, 1), gf, grid)
            info["mirror"] = flip
        x = x.reshape(b, C.N_FRAMES * 3, C.H, C.W).contiguous(memory_format=torch.channels_last)
        return dict(x=x, drive=drv, near=near, is_hold=is_hold, pct=pct, w=w, change=change, shared=shared, state=st,
                    kprof=kprof, line=line, grid=grid, track=track, info=info)
