"""Check a packed mask chunk (pack_masks.py) against the mask files, every row: the index equals frames.pkl's rows, the
line bits equal (left | right line) of the mask, the token shares equal the pooled classes (same GPU code). Written
2026-12-04 because the masks of 8 datasets were rewritten (identical content) while chunk 0 was being packed.
    py -3.13 project/v6/train/verify_pack.py <chunk folder> [...]
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as C                                                     # noqa: E402
import build                                                             # noqa: E402
import pack_masks as P                                                   # noqa: E402


def verify(folder, fr, dev):
    ix = np.load(os.path.join(folder, "index.npz"))
    a = int(ix["first_row"]); n = len(ix["frame"])
    part = fr.iloc[a:a + n]
    assert (ix["frame"] == part.frame.to_numpy()).all() and (ix["session"] == part.session.to_numpy().astype(str)).all()
    line = np.load(os.path.join(folder, "masks_line.npy"), mmap_mode="r")
    grid = np.load(os.path.join(folder, "masks_grid.npy"), mmap_mode="r")
    assert len(line) == len(grid) == n
    sets = np.where(part.src.to_numpy() == "extra", "extra", "main")
    key = pd.Series(sets).str.cat(part.session.to_numpy(), sep="/").to_numpy()
    starts = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, n]
    bad = []
    for s0, s1 in zip(starts[:-1], starts[1:]):
        m = np.load(os.path.join(C.MASKS_REC, *key[s0].split("/")) + ".npz")
        pos = np.searchsorted(m["frame"], part.frame.to_numpy()[s0:s1])
        cls = m["masks"][pos]
        ok_l = (np.packbits((cls == 2) | (cls == 3), axis=-1) == line[s0:s1]).all()
        ok_g = (P.grid_shares(cls, dev, bs=128) == grid[s0:s1]).all()
        if not (ok_l and ok_g):
            bad.append(key[s0])
    print(f"{folder}: rows {a}:{a + n}, {len(starts) - 1} sessions, {'ALL EQUAL' if not bad else f'{len(bad)} DIFFER: {bad[:5]}'}",
          flush=True)
    return not bad


if __name__ == "__main__":
    import torch
    fr = pd.read_pickle(build.TABLE)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ok = all([verify(f, fr, dev) for f in sys.argv[1:]])
    sys.exit(0 if ok else 1)
