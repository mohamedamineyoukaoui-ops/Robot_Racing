"""Pack the v6 picture masks into the files the training loader reads directly (v5/data.make_masks' format), in the
frame order of build.py's frames.pkl, in chunks of CHUNK frames (2026-12-04, the operator: "write it on another account
... make the training as fast as possible"):
    chunk_<k>/masks_line.npy   (rows, 294, 48) uint8   bits of (left line | right line), per pixel (np.packbits on W)
    chunk_<k>/masks_grid.npy   (rows, 800, 5)  uint8   per image token (25 x 32) the share of each class x 255
    chunk_<k>/index.npz        first row, session (str), frame (int): the loader checks it against frames.pkl
The token shares are made on the GPU (one-hot + adaptive average pooling, exactly v5's code).
Masks come from masks_v6/<main|extra>/<road>/<expert>/<session>.npz (v6/masks: run_all.py, kaggle/, local_masks.py);
a frame without its mask STOPS the packing.
    py -3.13 project/v6/train/pack_masks.py --out <folder> [--chunks 0,1] [--rows a:b (test)]
"""
import os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as C                                                     # noqa: E402
import build                                                             # noqa: E402

CHUNK = 550_000                                                          # 3 chunks of ~9 GB (the operator: bigger uploads)


def grid_shares(cls, dev, bs=1024):
    import torch, torch.nn.functional as F
    out = []
    for i in range(0, len(cls), bs):                                     # (bs: GPU memory only, same result)
        x = torch.from_numpy(cls[i:i + bs]).to(dev).long()
        g = F.adaptive_avg_pool2d(F.one_hot(x, C.N_CLASSES).permute(0, 3, 1, 2).float(), C.GRID)
        out.append((g.flatten(2).transpose(1, 2) * 255).round().byte().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, C.GRID[0] * C.GRID[1], C.N_CLASSES), np.uint8)


def pack(fr, a, b, folder, dev):
    a, b = int(a), int(b)                                                # (numpy ints would break the .npy header)
    os.makedirs(folder, exist_ok=True)
    n = b - a
    line = np.lib.format.open_memmap(os.path.join(folder, "masks_line.tmp.npy"), "w+", np.uint8, (n, C.H, C.W // 8))
    grid = np.lib.format.open_memmap(os.path.join(folder, "masks_grid.tmp.npy"), "w+", np.uint8,
                                     (n, C.GRID[0] * C.GRID[1], C.N_CLASSES))
    part = fr.iloc[a:b]
    src = part.src.to_numpy()
    sets = np.where(src == "extra", "extra", np.where(src == "looks", "looks", "main"))
    key = pd.Series(sets).str.cat(part.session.to_numpy(), sep="/").to_numpy()
    starts = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, n]
    for s0, s1 in zip(starts[:-1], starts[1:]):
        f = os.path.join(C.MASKS_REC, *key[s0].split("/")) + ".npz"
        if not os.path.exists(f):
            raise SystemExit(f"mask file missing: {f}")
        m = np.load(f)
        pos = np.searchsorted(m["frame"], part.frame.to_numpy()[s0:s1])
        ok = (pos < len(m["frame"])) & (m["frame"][np.minimum(pos, len(m["frame"]) - 1)] == part.frame.to_numpy()[s0:s1])
        if not ok.all():
            raise SystemExit(f"{f}: {int((~ok).sum())} frames of the table have no mask")
        cls = m["masks"][pos]
        assert cls.shape[1:] == (C.H, C.W), cls.shape
        line[s0:s1] = np.packbits((cls == 2) | (cls == 3), axis=-1)
        grid[s0:s1] = grid_shares(cls, dev)
    line.flush(); grid.flush()
    del line, grid
    os.replace(os.path.join(folder, "masks_line.tmp.npy"), os.path.join(folder, "masks_line.npy"))
    os.replace(os.path.join(folder, "masks_grid.tmp.npy"), os.path.join(folder, "masks_grid.npy"))
    np.savez(os.path.join(folder, "index.npz"), first_row=a, session=part.session.to_numpy().astype(str),
             frame=part.frame.to_numpy().astype(np.int32))


def main():
    import torch
    a = sys.argv[1:]
    out = a[a.index("--out") + 1]
    fr = pd.read_pickle(build.TABLE)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if "--rows" in a:
        r0, r1 = (int(x) for x in a[a.index("--rows") + 1].split(":"))
        jobs = [(r0, r1, os.path.join(out, f"rows_{r0}_{r1}"))]
    else:
        n_ch = (len(fr) + CHUNK - 1) // CHUNK
        ks = [int(x) for x in a[a.index("--chunks") + 1].split(",")] if "--chunks" in a else range(n_ch)
        jobs = [(k * CHUNK, min((k + 1) * CHUNK, len(fr)), os.path.join(out, f"chunk_{k:02d}")) for k in ks]
    for r0, r1, folder in jobs:
        t0 = time.time()
        pack(fr, r0, r1, folder, dev)
        print(f"packed rows {r0}:{r1} -> {folder} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
