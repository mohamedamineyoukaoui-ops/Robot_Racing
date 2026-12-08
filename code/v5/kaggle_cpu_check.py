"""Free CPU session check (no GPU quota) after kaggle_prepare.py: the v5 loader on Linux with the prepared raw frames
and masks, the four networks and their losses on real batches (no augmentation: it needs the GPU), values finite,
safety A's check on the experts' own labels (~0.7% expected).
    python kaggle_cpu_check.py /tmp/v5raw
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE in sys.path:
    sys.path.remove(HERE)
sys.path.insert(0, HERE)

import time

import numpy as np
import torch

import loss as Lo
import settings as C
from data import Data
from model import Net
from trainer import MODELS


def main(raw):
    t0 = time.time()
    dev = torch.device("cpu")
    from trainer import load_cars
    cars = load_cars(dev)
    assert cars, "opponent-car cut-outs missing (assets/cars)"
    data = Data(dev, "png" if raw == "png" else "raw", None if raw == "png" else raw, cars=cars, workers=2, hide=True)
    print(f"data: {len(data.idx['train'])} train / {len(data.idx['val'])} val samples, {time.time() - t0:.0f} s", flush=True)
    dstats = (torch.tensor(data.d_mean), torch.tensor(data.d_std))
    n = 0
    for frames, lines, m in data.stream("train", augment=True, seed=1, limit=3):
        b = data.get(frames, lines, m, None, train=True)
        assert b["x"].shape == (C.BATCH, 3 * C.N_FRAMES, C.H, C.W), b["x"].shape
        assert b["near"].any(1).all(), "a training sample without any nearby expert"
        assert torch.isfinite(b["drive"]).all() and torch.isfinite(b["shared"]).all()
        assert abs(float(b["grid"].sum(-1).mean()) - 1) < 0.01, "mask class shares must sum to 1"
        # safety A on the experts' own labels (should almost never leave the road)
        raw_lab = Lo.denorm(b["drive"], dstats)
        _, worst = Lo.rollout(raw_lab[..., Lo.STEER_K], torch.cat([b["state"][:, 2, None, None].expand(-1, C.MAX_EXPERTS, 1),
                                                                 raw_lab[..., Lo.V_K]], -1), b["state"], b["kprof"], b["line"])
        nr = b["near"].float()
        print(f"  batch {n}: experts' own commands leaving the road (0.5 s): "
              f"{100 * float(((worst > 0).float() * nr).sum() / nr.sum()):.2f}%", flush=True)
        for name, cfg in MODELS.items():
            net = Net(split=cfg["split"])
            net.set_pixel_stats(data.pix_mean, data.pix_std)
            k = 8                                                         # a few samples: CPU
            sub = {key: (v[:k] if torch.is_tensor(v) and v.dim() and v.shape[0] == C.BATCH else v) for key, v in b.items()}
            out = net(sub["x"].float(), sub["pct"])
            tot, parts, _ = Lo.compute(out, sub, cfg, dstats)
            tot.backward()
            assert torch.isfinite(tot), (name, parts)
            g = sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
            assert g > 0 and np.isfinite(g), name
            if n == 0:
                print(f"  {name}: loss {tot.item():.3f} " + " ".join(f"{a} {v.item():.3f}" for a, v in parts.items()),
                      flush=True)
        n += 1
    for frames, lines, m in data.stream("val", augment=False, limit=1):
        b = data.get(frames, lines, m)
        assert b["is_hold"].any(), "no held-out expert in validation"
    print(f"CPU CHECK PASSED in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
