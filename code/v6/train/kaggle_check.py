"""Kaggle CPU check of the v6 data path (run by the training notebook in mode "check"; no GPU, no training): every
input found, the tables and mask packs agree, the mixed bundles copy to the local disk and rotate, real training
batches decode, the validation stream works, the assets load. Ends with "DATA CHECK OK"."""
import os, time
import numpy as np
import torch
import settings as C
import augment as A
from data import Data
from trainer import load_cars



def main():
    t0 = time.time()
    dev = torch.device("cpu")
    print("profile", A.PROFILE, "| P_AUG", C.P_AUG, flush=True)
    cars = load_cars(dev)
    print("cars", len(cars or []), flush=True)
    aug = A.Augment(dev, seed=0)
    print("backgrounds", len(aug.bgs), "photos", len(aug.photo_files), flush=True)
    d = Data(dev, workers=3, cars=cars, only_local=bool(os.environ.get('CHECK_LOCAL')))
    print(f"data ready in {time.time() - t0:.0f} s: {len(d.idx['train'])} training / {len(d.idx['val'])} validation samples, "
          f"{len(d.plan('train', seed=0))} batches per epoch, {len(d.pics.train_codes)} training bundles", flush=True)
    ph = d._phases(1)
    print("phases", len(ph), "| windows", [w for w, _ in ph][:4], "...", flush=True)
    if C.LOOK_ROADS:                                                     # 2026-12-06: the track-look roads' share
        look_ids = [C.ROADS.index(r) for r in C.LOOK_ROADS]
        allb = np.concatenate([np.concatenate(bs) for _, bs in ph if bs])
        share = np.isin(d.road[allb], look_ids).mean()
        print(f"LOOK ROADS: {len(C.LOOK_ROADS)} roads, {len(d.pics.look_codes)} bundles, share of the epoch's draws "
              f"{100 * share:.1f} % (target {100 * C.LOOK_SHARE:.0f} %), in every phase: "
              f"{all(np.isin(d.road[np.concatenate(bs)], look_ids).any() for _, bs in ph if bs)}", flush=True)
    t1, nb, npics = time.time(), 0, 0
    for frames, lines, m in d.stream("train", augment=True, seed=1, limit=60):
        nb += 1; npics += frames.shape[0]
        assert frames.dtype == torch.uint8 and frames.shape[1:] == (3, C.H, C.W), frames.shape
        if nb in (1, 20, 40, 60):
            print(f"  batch {nb}: {frames.shape[0]} pictures, phase end {m['phase_end']}, {time.time() - t1:.0f} s", flush=True)
    dt = time.time() - t1
    print(f"TRAIN STREAM: {nb} batches, {npics} pictures in {dt:.0f} s = {npics / dt:.0f} pictures/s, {dt / nb:.2f} s per batch "
          f"(3 CPU workers, incl. bundle copies)", flush=True)
    d.prepare_val("check")                                               # as the trainer does before validating
    t2, nv = time.time(), 0
    for frames, lines, m in d.stream("val", augment=False, limit=10):
        nv += 1
    print(f"VAL STREAM: {nv} batches in {time.time() - t2:.0f} s", flush=True)
    print("local disk:", sorted(os.listdir(d.pics.tmp)), flush=True)
    print(f"DATA CHECK OK ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
