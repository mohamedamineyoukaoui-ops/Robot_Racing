import os, sys, time, numpy as np, torch
import data as D, settings as C
from trainer import load_cars
def main():
    d = D.Data(torch.device("cpu"), workers=0, only_local=bool(os.environ.get("CHECK_LOCAL")), cars=load_cars(torch.device("cpu")))
    ph = d._phases(1); win, bs = ph[0]
    d.pics.ensure(win)
    ds = d._dataset(bs, True, 1)
    T = dict(decode=0.0, lines=0.0, grid=0.0, boxes=0.0)
    n = 0; npic = 0
    import cv2; print("cv2 threads", cv2.getNumThreads(), "cpus", os.cpu_count(), flush=True)
    for i in range(min(12, len(bs))):
        s = ds.batches[i]; fr_rows = ds.rows[s]; bu = np.unique(fr_rows)
        t = time.perf_counter(); f = ds._frames(bu); T["decode"] += time.perf_counter() - t
        t = time.perf_counter(); ds.masks.line(bu); T["lines"] += time.perf_counter() - t
        t = time.perf_counter(); ds.masks.grid(fr_rows[:, 0]); T["grid"] += time.perf_counter() - t
        rng = np.random.default_rng(i); on = rng.random(len(s)) < C.P_AUG
        t = time.perf_counter(); D.place_boxes(fr_rows[np.flatnonzero(on)], ds.masks, ds.cars, rng); T["boxes"] += time.perf_counter() - t
        n += 1; npic += len(bu)
    print(f"{n} batches, {npic / n:.0f} pictures per batch; seconds per batch (one process):",
          {k: round(v / n, 3) for k, v in T.items()}, "| per picture decode ms", round(1000 * T["decode"] / npic, 2))
if __name__ == "__main__":
    main()
