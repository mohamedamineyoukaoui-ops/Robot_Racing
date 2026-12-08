"""v5 training (docs/v5/5_training.md), the same code on the PC and on Kaggle; started through train.py. the training loop copied
from v4/trainer.py and adapted (channels_last, fused AdamW, torch.compile, fp16 + loss scaling on the T4, 2 GPUs = 32 + 32 of every batch of 64,
deterministic kernels: a stop + resume is bit-identical) with
  --model v5 | v51 | v52 | v53                     the four models (table in 5_training.md)
  --deadline <unix time>                           stop cleanly after an epoch when the next one might not finish
                                                   before it (Kaggle's 12 h session); resume elsewhere with --resume
Saved in runs/<name>/: epoch_XXX.pt (EMA), best_val_eXXX.pt, last.pt, log.csv, curves.png, settings.json, state.pt +
rng_rank*.pt (exact resume), STOPPED (written when it stopped for time: continue in a new session).
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist

import loss as Lo
import settings as C
from augment import Augment
from data import Data
from model import Net, param_groups

MODELS = {"v5": dict(split=False, cures=True, safety="B"), "v51": dict(split=True, cures=False, safety=None),
          "v52": dict(split=False, cures=True, safety="A"), "v53": dict(split=True, cures=False, safety="A"),
          "v56": dict(split=True, cures=False, safety=None)}            # v5.1 + DAgger (fine-tuned from v5.1)
PARTS = ["steer", "pedal", "plan_speed", "plan", "speed", "position", "curvature", "corner", "mask", "safety_a",
         "offroad"]


def setup_ddp():
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if world > 1:
        import datetime
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=10))
        torch.cuda.set_device(rank)
    return rank, world, torch.device("cuda", rank)


def evaluate(model, data, amp, cfg, dstats, limit=None, part=1):
    """validation: every nearby expert incl. the held-out %; MAE of steer / pedal / pedal when braking, and of the
    held-out % alone (the dial test)"""
    model.eval()
    sums, n = {}, 0
    acc = torch.zeros(8, device=dstats[0].device, dtype=torch.float64)
    with torch.no_grad(), torch.autocast("cuda", amp):
        for frames, lines, m in data.stream("val", augment=False, part=part, limit=limit):
            b = data.get(frames, lines, m)
            out = model(b["x"], b["pct"])
            _, parts, ex = Lo.compute(out, b, cfg, dstats)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(b["x"])
            n += len(b["x"])
            cmd = out[0][..., :2].float().clamp(-1, 1)
            e = (cmd - b["drive"][..., :2]).abs()                        # (B, K, 2)
            nr = b["near"].float()
            brk = nr * (b["drive"][..., 1] < 0).float()
            hd = b["near"].float() * b["is_hold"].float()
            acc += torch.stack([(e[..., 0] * nr).sum(), (e[..., 1] * nr).sum(), nr.sum(), (e[..., 1] * brk).sum(),
                                brk.sum(), (e[..., 0] * hd).sum(), (e[..., 1] * hd).sum(), hd.sum()]).double()
    if dist.is_initialized():
        t = torch.tensor([sums[k] for k in sorted(sums)] + [n], device=acc.device, dtype=torch.float64)
        dist.all_reduce(t); dist.all_reduce(acc)
        sums = dict(zip(sorted(sums), t[:-1].tolist())); n = int(t[-1].item())
    a = acc.tolist()
    res = {f"val_{k}": v / n for k, v in sums.items()}
    res.update(val_mae_steer=a[0] / max(a[2], 1), val_mae_pedal=a[1] / max(a[2], 1), val_mae_brake=a[3] / max(a[4], 1),
               val_hold_mae_steer=a[5] / max(a[7], 1), val_hold_mae_pedal=a[6] / max(a[7], 1))
    return res


def curves(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.DataFrame(log)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    ax[0].plot(df.epoch, df.train_drive, label="train", color="#2a78d6")
    ax[0].plot(df.epoch, df.val_drive, label="validation (EMA)", color="#eb6834", lw=2)
    ax[0].set_yscale("log"); ax[0].set_title("driving loss (steer + pedal)"); ax[0].legend()
    for k, col in (("val_mae_steer", "#2a78d6"), ("val_mae_pedal", "#1baf7a"), ("val_mae_brake", "#eb6834"),
                   ("val_hold_mae_steer", "#7a4bd6")):
        ax[1].plot(df.epoch, df[k], color=col, label=k[4:])
    ax[1].set_title("validation mean absolute error"); ax[1].legend(fontsize=8)
    for k in PARTS[2:]:
        ax[2].plot(df.epoch, df[f"val_{k}"], label=k)
    ax[2].set_yscale("log"); ax[2].set_title("validation: other parts"); ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3); a.set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--source", choices=["png", "raw"], default="png")
    ap.add_argument("--raw-folder", default=None)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="batches per epoch (quick checks only)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--allow-no-cars", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--stop-after", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=0, help="unix time: stop after an epoch if the next one might "
                    "not finish before it (+15 min of margin)")
    ap.add_argument("--fast", action="store_true", help="non-deterministic kernels (a resume is NOT bit-identical)")
    ap.add_argument("--init", default=None, help="start from this checkpoint's weights (fine-tuning, e.g. DAgger)")
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--warmup-steps", type=int, default=None, help="default: WARMUP_EPOCHS epochs")
    ap.add_argument("--dagger-share", type=float, default=0.0, help="share of the training draws from kind 'dagger'")
    ap.add_argument("--dagger-focus", default=None, help="worst tracks, comma list: per speed %% half the DAgger draws on them, half on the others")
    args = ap.parse_args()
    cfg = MODELS[args.model]
    name = args.name or args.model
    import torch._inductor.config as inductor_config
    inductor_config.compile_threads = 1
    if not args.fast:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        if hasattr(inductor_config, "deterministic_algorithms"):
            inductor_config.deterministic_algorithms = True
    rank, world, dev = setup_ddp()
    main_rank = rank == 0
    import random
    random.seed(C.SEED + rank); torch.manual_seed(C.SEED + rank); np.random.seed(C.SEED + rank)
    torch.backends.cudnn.benchmark = args.fast
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    amp = torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
    out = os.path.join(C.RUNS, name)
    os.makedirs(out, exist_ok=True)
    cars = load_cars(dev)
    if not cars and not args.allow_no_cars:
        raise SystemExit("opponent-car cut-outs missing (assets/cars): needed by the boxes")
    data = Data(dev, args.source, args.raw_folder, rank, world, cars, args.workers, hide=cfg["cures"])
    if args.dagger_share:                                                # DAgger frames: this share of the draws
        tr = data.idx["train"]
        dag = data.fr.kind.to_numpy()[data.rows[tr, 0]] == "dagger"
        p = data.p.copy()
        p[tr[dag]] *= args.dagger_share / p[tr[dag]].sum()
        if args.dagger_focus:                                            # per speed %: half on these tracks, half on
            worst = set(args.dagger_focus.split(","))                    # the others (user, 2026-11-24)
            import json
            ses_pct = {}
            for ses in set(data.fr.session.to_numpy()[data.rows[tr[dag], 0]]):
                drv = json.load(open(os.path.join(C.REC, *ses.split("/"), "session.json"))).get("driver", "")
                ses_pct[ses] = drv.rsplit(" ", 1)[-1]                    # "... v5 2.0%" -> "2.0%"
            row0 = data.rows[tr, 0]
            pct_of = np.array([ses_pct.get(x, "") for x in data.fr.session.to_numpy()[row0]])
            in_w = np.isin(data.fr.track.to_numpy()[row0], list(worst))
            pcts = sorted(set(pct_of[dag]))
            for pc in pcts:
                for grp in (in_w, ~in_w):
                    sel = tr[dag & (pct_of == pc) & grp]
                    if len(sel):
                        p[sel] *= args.dagger_share / len(pcts) / 2 / p[sel].sum()
            if main_rank:
                print(f"DAgger draws: {len(pcts)} speed settings {pcts}, each half on {sorted(worst)}, half on the "
                      f"other tracks", flush=True)
        p[tr[~dag]] *= (1 - args.dagger_share) / p[tr[~dag]].sum()
        data.p = p
        if main_rank:
            print(f"DAgger samples {int(dag.sum())} of {len(tr)}: {args.dagger_share:.0%} of the draws", flush=True)
    if args.allow_no_cars and not cars:
        import augment as A
        A.BOX_P = (A.BOX_P[0] + A.BOX_P[3], A.BOX_P[1], A.BOX_P[2], 0.0)
    aug = Augment(dev, seed=C.SEED + rank)
    if not args.no_compile:
        import augment as A
        A.compile_ops()
    dstats = (torch.tensor(data.d_mean, device=dev), torch.tensor(data.d_std, device=dev))
    model = Net(split=cfg["split"]).to(dev).to(memory_format=torch.channels_last)
    model.set_pixel_stats(data.pix_mean, data.pix_std)
    if args.init:                                                        # fine-tuning: start from those weights
        model.load_state_dict(torch.load(os.path.join(C.PROJECT, args.init), map_location=dev, weights_only=False)["model"])
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(param_groups(model), lr=args.lr, fused=True)
    scaler = torch.amp.GradScaler(enabled=amp == torch.float16)
    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank]) if world > 1 else model
    fwd = net if args.no_compile else torch.compile(net)
    spe = len(data.plan("train", seed=0))
    total = args.epochs * (args.limit or spe)
    warm = args.warmup_steps if args.warmup_steps is not None else C.WARMUP_EPOCHS * spe
    if main_rank:
        print(f"{args.model} {cfg}: {sum(p.numel() for p in model.parameters()):,} weights | {world} GPU(s) | {amp} | "
              f"{spe} batches per epoch | source {args.source}", flush=True)
        json.dump(dict(model=args.model, cfg=cfg, world=world, amp=str(amp), source=args.source,
                       settings={k: v for k, v in vars(C).items() if k.isupper()}),
                  open(os.path.join(out, "settings.json"), "w"), indent=1, default=str)

    def save(path, epoch):
        if main_rank:
            torch.save({"model": ema.state_dict(), "model_name": args.model, "cfg": cfg, "epoch": epoch,
                        "stats": data.stats()}, path)

    log, best_val, step, first = [], float("inf"), 0, 1
    state = os.path.join(out, "state.pt")
    if args.resume and os.path.exists(state):
        st = torch.load(state, map_location=dev, weights_only=False)
        set_rng(torch.load(os.path.join(out, f"rng_rank{rank}.pt"), weights_only=False), aug)
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        log, best_val, step, first = st["log"], st["best_val"], st["step"], st["epoch"] + 1
        if main_rank:
            print(f"resumed after epoch {st['epoch']}", flush=True)
    if main_rank and os.path.exists(os.path.join(out, "STOPPED")):
        os.remove(os.path.join(out, "STOPPED"))
    for epoch in range(first, args.epochs + 1):
        t0, sums, n = time.time(), {}, 0
        t_last = t0
        model.train()
        for frames, lines, m in data.stream("train", augment=True, seed=C.SEED * 1000 + epoch, limit=args.limit):
            lr = args.lr * (step + 1) / max(warm, 1) if step < warm else \
                args.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))
            for g in opt.param_groups:
                g["lr"] = lr
            b = data.get(frames, lines, m, aug, train=True)
            with torch.autocast("cuda", amp):
                o = fwd(b["x"], b["pct"])
            tot, parts, _ = Lo.compute(o, b, cfg, dstats)
            opt.zero_grad(set_to_none=True)
            scaler.scale(tot).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.CLIP)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(C.EMA).add_(pm.detach(), alpha=1 - C.EMA)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            step += 1
            if main_rank and step % 100 == 0:
                now = time.time()
                print(f"  epoch {epoch} batch {step - (epoch - 1) * spe}/{args.limit or spe} | last 100: "
                      f"{(now - t_last) / 100:.3f} s per batch | loss {tot.item():.4f}", flush=True)
                t_last = now
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(b["x"])
            n += len(b["x"])
        if main_rank:                                                    # the trained weights first: a crash in the
            save(os.path.join(out, "last.pt"), epoch)                    # validation then loses nothing (2026-11-24)
        row = {"epoch": epoch, "lr": lr, **{f"train_{k}": v / n for k, v in sums.items()},
               **evaluate(ema, data, amp, cfg, dstats, args.limit, part=4)}
        row["sec"] = time.time() - t0
        row["gpu_gb"] = torch.cuda.max_memory_reserved(dev) / 1e9
        torch.cuda.reset_peak_memory_stats(dev)
        log.append(row)
        if main_rank:
            import pandas as pd
            pd.DataFrame(log).to_csv(os.path.join(out, "log.csv"), index=False)
            curves(log, os.path.join(out, "curves.png"))
            if row["val_drive"] < best_val:
                best_val = row["val_drive"]
                save(os.path.join(out, f"best_val_e{epoch:03d}.pt"), epoch)
            if epoch % args.save_every == 0 or epoch == args.epochs:
                save(os.path.join(out, f"epoch_{epoch:03d}.pt"), epoch)
            save(os.path.join(out, "last.pt"), epoch)
            print(f"epoch {epoch:3d} | train drive {row['train_drive']:.4f} | val drive {row['val_drive']:.4f} | "
                  f"steer mae {row['val_mae_steer']:.3f} (held-out % {row['val_hold_mae_steer']:.3f}) | brake mae "
                  f"{row['val_mae_brake']:.3f} | off-road {100 * row['val_offroad']:.2f}% | {row['sec']:.0f} s | "
                  f"gpu {row['gpu_gb']:.1f} GB", flush=True)
            torch.save({"epoch": epoch, "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "step": step, "log": log, "best_val": best_val},
                       state + ".tmp")
            os.replace(state + ".tmp", state)
        rp = os.path.join(out, f"rng_rank{rank}.pt")
        torch.save(rng_state(aug), rp + ".tmp")
        os.replace(rp + ".tmp", rp)
        stop = torch.tensor([0.0], device=dev)
        if main_rank and args.deadline and epoch < args.epochs:
            secs = [r["sec"] for r in log[-3:]]
            if time.time() + 1.15 * max(secs) + 15 * 60 > args.deadline:
                stop[0] = 1.0
        if world > 1:
            dist.all_reduce(stop)
            dist.barrier()
        if stop.item() > 0:
            if main_rank:
                open(os.path.join(out, "STOPPED"), "w").write(f"after epoch {epoch}: the next might not fit before "
                                                              f"the session limit; continue with --resume")
                print(f"stopped cleanly after epoch {epoch} (time limit): continue with --resume", flush=True)
            break
        if args.stop_after and epoch >= args.stop_after:
            if main_rank:
                print(f"stopped cleanly after epoch {epoch} (--stop-after)", flush=True)
            break
    if world > 1:
        dist.destroy_process_group()
    if main_rank:
        print("done:", out, flush=True)


def rng_state(aug):
    """(copied from v4/trainer.py) every random generator the training uses, to continue bit-identically"""
    import random
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), numpy=np.random.get_state(),
                python=random.getstate(), aug_gen=aug.gen.get_state(), aug_rng=aug.rng.bit_generator.state)


def set_rng(st, aug):
    import random
    torch.set_rng_state(st["torch"]); torch.cuda.set_rng_state(st["cuda"]); np.random.set_state(st["numpy"])
    random.setstate(st["python"]); aug.gen.set_state(st["aug_gen"]); aug.rng.bit_generator.state = st["aug_rng"]


def load_cars(dev):
    """(copied from v4/trainer.py) opponent-car cut-outs (assets/cars): car_*.png with alpha + its shadow, and the
    image row each was captured at (cars.json): (rgb, body alpha, shadow factor, row)"""
    from PIL import Image
    meta = os.path.join(C.ASSETS, "cars", "cars.json")
    if not os.path.exists(meta):
        return []
    out = []
    for m in json.load(open(meta)):
        d = os.path.dirname(meta)
        a = np.asarray(Image.open(os.path.join(d, m["file"])).convert("RGBA")).astype(np.float32)
        sh = np.asarray(Image.open(os.path.join(d, m["file"][:-4] + "_shadow.png"))).astype(np.float32) / 255.0
        t = torch.from_numpy(a).permute(2, 0, 1).to(dev)
        out.append((t[:3], t[3:] / 255.0, torch.from_numpy(sh)[None].to(dev), int(m["y0"])))
    return out


if __name__ == "__main__":
    main()
