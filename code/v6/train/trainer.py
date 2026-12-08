"""v6 training (docs/v6/v6_training_plan.md; v5/trainer.py adapted):
  --model v60 | v61 | v62 | v63   the operator's variants, 2026-12-05, all from scratch:
      v60 = the wider CNN; v61 = v5.1's network; v62 = wider + layer-1 side head + token dropout + speed weight 1.0 +
      anti-place penalty; v63 = wider + side head + token dropout, with v5's picture changes (train.py picks the
      picture-change profile per model)
  all: split heads, no cures, no safety loss, the % + mode inputs (safe mode: % 0); the pictures from the mixed bundles
  rotated on the local disk (data.py), masks from the mask packs.
  Schedule (topic 1): --steps 192,000 (plan B), warm-up 5,000, constant, cosine fall over the last 10 %; full validation
  at the first phase end after every 10,000 steps, the best checkpoint by every validation road counting the same; a save at every phase end
  (~10 min) so a new 12 h session continues exactly (--resume; --deadline stops at a phase end in time).
  Determinism: deterministic kernels, every random choice from (seed, epoch, batch): a stop + resume is bit-identical.
Saved in runs/<name>/: val_sXXXXXX.pt (EMA, every validation point), best_val.pt, pre_decay.pt, last.pt, log.csv,
curves.png, settings.json, state.pt (every phase end; state_pre_decay.pt kept) +
rng_rank*.pt (exact resume), STOPPED (written when it stopped for time: continue in a new session).
"""
import argparse
import copy
import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist

import loss as Lo
import settings as C
from augment import Augment
from data import Data
from model import Net, param_groups

PARTS = ["steer", "pedal", "plan_speed", "plan", "speed", "position", "curvature", "corner", "mask", "safety_a",
         "offroad", "side", "place"]                                     # v5's list + v6.2 / v6.3's parts

MODELS = {   # the operator, 2026-12-05 (docs/v6/v6_training_plan.md, topic 2); all from scratch, split heads, no cures / safety
    "v60": dict(split=True, wide=True, cures=False, safety=None, init=None, side=False, token_drop=0.0, place=False,
                speed_w=None),                                            # wider CNN
    "v61": dict(split=True, wide=False, cures=False, safety=None, init=None, side=False, token_drop=0.0, place=False,
                speed_w=None),                                            # v5.1's network
    "v62": dict(split=True, wide=True, cures=False, safety=None, init=None, side=True, token_drop=C.TOKEN_DROP,
                place=True, speed_w=C.W_SPEED_V62),                       # wider + layer-1 side head, token dropout,
                                                                          # speed weight 1.0, anti-place penalty
    "v63": dict(split=True, wide=True, cures=False, safety=None, init=None, side=True, token_drop=C.TOKEN_DROP,
                place=False, speed_w=None),                               # wider + side head, token dropout; v5's
}                                                                         # picture changes (train.py)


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
    grp = torch.zeros(3, 3, device=dstats[0].device, dtype=torch.float64)   # (held-out roads, moved, safe) x (steer, pedal, n)
    # the operator, 2026-12-05: the checkpoint is picked with EVERY validation road counting the same (val_drive_roads):
    # per road, the loss's own steer / pedal Huber with the loss's weights (each sample averaged over its nearby
    # experts, frame weights), summed per road, then the mean over the roads
    per_road = torch.zeros(len(C.ROADS), 4, device=dstats[0].device, dtype=torch.float64)   # steer sum, w, pedal sum, w
    moved = data.fr.val_group.to_numpy() == "moved"
    with torch.no_grad(), torch.autocast("cuda", amp):
        for frames, lines, m in data.stream("val", augment=False, part=part, limit=limit):
            b = data.get(frames, lines, m)
            out = model(b["x"], b["pct"], b["mode"])
            _, parts, ex = Lo.compute(out, b, cfg, dstats)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(b["x"])
            assert not cfg["cures"] and cfg["safety"] != "B", "val_drive_roads repeats the plain loss only"
            hub = torch.nn.functional.huber_loss(out[0][..., :2].float(), b["drive"][..., :2], delta=C.HUBER_DELTA,
                                                 reduction="none")                       # (B, K, 2)
            nr_ = b["near"].float()
            wk = nr_ / nr_.sum(1, keepdim=True).clamp(min=1) * b["w"]
            per_road.index_add_(0, b["track"], torch.stack([(hub[..., 0] * wk).sum(1), wk.sum(1),
                                                            (hub[..., 1] * wk).sum(1), wk.sum(1)], 1).double())
            n += len(b["x"])
            cmd = out[0][..., :2].float().clamp(-1, 1)
            e = (cmd - b["drive"][..., :2]).abs()                        # (B, K, 2)
            nr = b["near"].float()
            brk = nr * (b["drive"][..., 1] < 0).float()
            hd = b["near"].float() * b["is_hold"].float()
            g0 = torch.from_numpy(moved[data.rows[m["samples"], 0]]).to(nr.device)
            for gi, sel in enumerate((~g0, g0)):
                w_ = nr * sel[:, None].float()
                grp[gi] += torch.stack([(e[..., 0] * w_).sum(), (e[..., 1] * w_).sum(), w_.sum()]).double()
            w_ = nr * b["mode"]
            grp[2] += torch.stack([(e[..., 0] * w_).sum(), (e[..., 1] * w_).sum(), w_.sum()]).double()
            acc += torch.stack([(e[..., 0] * nr).sum(), (e[..., 1] * nr).sum(), nr.sum(), (e[..., 1] * brk).sum(),
                                brk.sum(), (e[..., 0] * hd).sum(), (e[..., 1] * hd).sum(), hd.sum()]).double()
    if dist.is_initialized():
        t = torch.tensor([sums[k] for k in sorted(sums)] + [n], device=acc.device, dtype=torch.float64)
        dist.all_reduce(t); dist.all_reduce(acc); dist.all_reduce(grp); dist.all_reduce(per_road)
        sums = dict(zip(sorted(sums), t[:-1].tolist())); n = int(t[-1].item())
    a = acc.tolist()
    res = {f"val_{k}": v / n for k, v in sums.items()}
    res.update(val_mae_steer=a[0] / max(a[2], 1), val_mae_pedal=a[1] / max(a[2], 1), val_mae_brake=a[3] / max(a[4], 1),
               val_hold_mae_steer=a[5] / max(a[7], 1), val_hold_mae_pedal=a[6] / max(a[7], 1))
    pr = per_road[per_road[:, 1] > 0]
    res["val_drive_roads"] = float(((pr[:, 0] / pr[:, 1] + pr[:, 2] / pr[:, 3]) / 2).mean())
    res["val_roads"] = int(len(pr))
    g = grp.tolist()
    for gi, nm in enumerate(("heldout", "moved", "safe")):
        res[f"val_{nm}_mae_steer"] = g[gi][0] / max(g[gi][2], 1)
        res[f"val_{nm}_mae_pedal"] = g[gi][1] / max(g[gi][2], 1)
    return res


def curves(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.DataFrame(log)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    ax[0].plot(df.step, df.train_drive, label="train", color="#2a78d6")
    ax[0].plot(df.step, df.val_drive, label="validation (EMA)", color="#eb6834", lw=2)
    ax[0].plot(df.step, df.val_drive_roads, label="validation, roads equal (picks)", color="#c43c8a", lw=2, ls="--")
    ax[0].set_yscale("log"); ax[0].set_title("driving loss (steer + pedal)"); ax[0].legend()
    for k, col in (("val_mae_steer", "#2a78d6"), ("val_mae_pedal", "#1baf7a"), ("val_mae_brake", "#eb6834"),
                   ("val_heldout_mae_steer", "#7a4bd6"), ("val_moved_mae_steer", "#999999"),
                   ("val_safe_mae_steer", "#c43c8a")):
        ax[1].plot(df.step, df[k], color=col, label=k[4:])
    ax[1].set_title("validation mean absolute error"); ax[1].legend(fontsize=8)
    for k in PARTS[2:]:
        if f"val_{k}" in df:
            ax[2].plot(df.step, df[f"val_{k}"], label=k)
    ax[2].set_yscale("log"); ax[2].set_title("validation: other parts"); ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3); a.set_xlabel("step")
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--steps", type=int, default=C.STEPS, help="the step budget (plan B: 192,000)")
    ap.add_argument("--val-every", type=int, default=C.VAL_EVERY)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="batches per epoch (quick checks only)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--allow-no-cars", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--only-local", action="store_true", help="PC tests: only samples whose pictures and masks are here")
    ap.add_argument("--stop-after", type=int, default=0, help="stop cleanly at the first phase end after this step")
    ap.add_argument("--deadline", type=float, default=0, help="unix time: stop at a phase end when the next phase (and "
                    "a validation if one falls in it) might not finish before it (+15 min of margin)")
    ap.add_argument("--fast", action="store_true", help="non-deterministic kernels (a resume is NOT bit-identical)")
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--warmup-steps", type=int, default=C.WARMUP_STEPS)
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
    data = Data(dev, rank, world, cars, args.workers, hide=cfg["cures"], only_local=args.only_local)
    if args.allow_no_cars and not cars:
        import augment as A
        A.BOX_P = (A.BOX_P[0] + A.BOX_P[3], A.BOX_P[1], A.BOX_P[2], 0.0)
    aug = Augment(dev, seed=C.SEED + rank)
    if not args.no_compile:
        import augment as A
        A.compile_ops()
    if args.resume:                                                      # the run's own normalisation (roads may
        import glob as _g                                                # have been added since it started)
        cks = [p for p in [os.path.join(out, "best_val.pt"), os.path.join(out, "last.pt")] +
               sorted(_g.glob(os.path.join(out, "val_s*.pt"))) if os.path.exists(p)]
        if cks:
            data.freeze_stats(torch.load(cks[0], map_location="cpu", weights_only=False)["stats"])
            if main_rank:
                print(f"normalisation kept from {os.path.basename(cks[0])}", flush=True)
    dstats = (torch.tensor(data.d_mean, device=dev), torch.tensor(data.d_std, device=dev))
    model = Net(split=cfg["split"], wide=cfg["wide"], side=cfg["side"], token_drop=cfg["token_drop"],
                place=cfg["place"])
    if cfg["init"] == "v51":                                             # v6.2: v5.1's weights, then v6's own pixel
        from model import init_from_v51                                  # statistics (v5.1's were measured on v5's
        widened = init_from_v51(model, torch.load(V51, map_location="cpu", weights_only=False)["model"])   # tracks)
        if main_rank:
            print(f"started from v5.1 ({V51}): {len(widened)} tensors widened", flush=True)
    model = model.to(dev).to(memory_format=torch.channels_last)
    model.set_pixel_stats(data.pix_mean, data.pix_std)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(param_groups(model), lr=args.lr, fused=True)
    scaler = torch.amp.GradScaler(enabled=amp == torch.float16)
    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank]) if world > 1 else model
    fwd = net if args.no_compile else torch.compile(net)
    spe = len(data.plan("train", seed=0))
    total, warm = args.steps, args.warmup_steps
    decay_at = int(round(total * (1 - C.DECAY_FRAC)))

    def lr_at(step):
        """warm-up, constant, cosine fall over the last DECAY_FRAC of the budget (topic 1)"""
        if step < warm:
            return args.lr * (step + 1) / max(warm, 1)
        if step < decay_at:
            return args.lr
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - decay_at) / max(total - decay_at, 1))))

    def place_at(step):
        """anti-place strength: 0 -> PLACE_MAX with the usual ramp 2 / (1 + e^-10p) - 1 (Ganin & Lempitsky 2015)"""
        return C.PLACE_MAX * (2.0 / (1.0 + math.exp(-10.0 * step / max(total, 1))) - 1.0)

    if main_rank:
        print(f"{args.model} {cfg}: {sum(p.numel() for p in model.parameters()):,} weights | {world} GPU(s) | {amp} | "
              f"{spe} batches per epoch | {len(data.idx['train'])} training samples | {total} steps (warm-up {warm}, "
              f"fall from {decay_at}) | validation every {args.val_every}", flush=True)
        json.dump(dict(model=args.model, cfg=cfg, world=world, amp=str(amp), steps=total, warmup=warm,
                       decay_at=decay_at, val_every=args.val_every, aug_profile=os.environ.get("V6_AUG_PROFILE"),
                       settings={k: v for k, v in vars(C).items() if k.isupper()}),
                  open(os.path.join(out, "settings.json"), "w"), indent=1, default=str)

    def save(path, step):
        if main_rank:
            torch.save({"model": ema.state_dict(), "model_name": args.model, "cfg": cfg, "step": step,
                        "stats": data.stats()}, path)

    log, best_val, step, epoch, skip = [], float("inf"), 0, 1, 0
    sums, n = {}, 0
    state = os.path.join(out, "state.pt")

    def save_state(tag=""):
        """everything to continue bit-identically from this phase end (and the rng of every process)"""
        if main_rank:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "step": step, "epoch": epoch, "skip": skip, "log": log,
                        "best_val": best_val, "sums": sums, "n": n}, state + ".tmp")
            os.replace(state + ".tmp", state)
            if tag:
                shutil.copyfile(state, os.path.join(out, f"state_{tag}.pt"))
        rp = os.path.join(out, f"rng_rank{rank}.pt")
        torch.save(rng_state(aug), rp + ".tmp")
        os.replace(rp + ".tmp", rp)
        if tag:
            shutil.copyfile(rp, os.path.join(out, f"rng_rank{rank}_{tag}.pt"))

    if args.resume and os.path.exists(state):
        st = torch.load(state, map_location=dev, weights_only=False)
        set_rng(torch.load(os.path.join(out, f"rng_rank{rank}.pt"), weights_only=False), aug)
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        log, best_val, step, epoch, skip = st["log"], st["best_val"], st["step"], st["epoch"], st["skip"]
        sums, n = st["sums"], st["n"]
        if main_rank:
            print(f"resumed at step {step} (epoch {epoch}, {skip} batches of it done)", flush=True)
    if main_rank and os.path.exists(os.path.join(out, "STOPPED")):
        os.remove(os.path.join(out, "STOPPED"))

    def validate():
        nonlocal best_val, sums, n
        row = {"step": step, "epoch": epoch, "lr": lr_at(step - 1), **{f"train_{k}": v / max(n, 1) for k, v in sums.items()},
               **evaluate(ema, data, amp, cfg, dstats, args.limit and 2 * args.limit, part=1)}
        row["sec"] = time.time() - t_val[0]
        row["gpu_gb"] = torch.cuda.max_memory_reserved(dev) / 1e9
        torch.cuda.reset_peak_memory_stats(dev)
        log.append(row)
        sums, n = {}, 0
        if main_rank:
            import pandas as pd
            pd.DataFrame(log).to_csv(os.path.join(out, "log.csv"), index=False)
            curves(log, os.path.join(out, "curves.png"))
            save(os.path.join(out, f"val_s{step:06d}.pt"), step)            # every point kept (checkpoint averaging)
            if row["val_drive_roads"] < best_val:                         # every validation road the same weight
                best_val = row["val_drive_roads"]
                save(os.path.join(out, "best_val.pt"), step)
            print(f"step {step} | train drive {row.get('train_drive', float('nan')):.4f} | val drive "
                  f"{row['val_drive']:.4f} (roads equal {row['val_drive_roads']:.4f}, {row['val_roads']} roads) | "
                  f"steer mae {row['val_mae_steer']:.3f} (held-out roads {row['val_heldout_mae_steer']:.3f}, moved "
                  f"{row['val_moved_mae_steer']:.3f}, safe {row['val_safe_mae_steer']:.3f}) | brake mae "
                  f"{row['val_mae_brake']:.3f} | off-road {100 * row['val_offroad']:.2f}% | place acc "
                  f"{row.get('train_place_acc', float('nan')):.3f} | {row['sec']:.0f} s | gpu {row['gpu_gb']:.1f} GB",
                  flush=True)
        t_val[0] = time.time()

    t_val = [time.time()]
    phase_secs, phase_steps, phase_start, val_secs = [], [], [step], []
    t_phase = time.time()
    stopped = False
    while step < total and not stopped:
        model.train()
        t_last = time.time()
        for frames, lines, m in data.stream("train", augment=True, seed=C.SEED * 1000 + epoch, limit=args.limit,
                                            skip=skip):
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            model.place_lambda.fill_(place_at(step))                       # a tensor: no recompilation
            b = data.get(frames, lines, m, aug, train=True)
            with torch.autocast("cuda", amp):
                o = fwd(b["x"], b["pct"], b["mode"])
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
            skip += 1
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(b["x"])
            n += len(b["x"])
            if main_rank and step % 100 == 0:
                now = time.time()
                print(f"  step {step}/{total} (epoch {epoch}) | last 100: {(now - t_last) / 100:.3f} s per step | "
                      f"loss {tot.item():.4f} | lr {lr:.2e}", flush=True)
                t_last = now
            if step == decay_at:                                        # the winner continues from here later
                save(os.path.join(out, "pre_decay.pt"), step)
                save_state("pre_decay")
            if m["phase_end"] or step == total:
                # validation at the first phase end after each val_every steps, and at the very end (the validation
                # bundles are brought to the local disk only then: disk, 2026-12-05)
                last_block = (log[-1]["step"] // args.val_every) if log else 0
                if step // args.val_every > last_block or step == total:
                    t_v = time.time()
                    data.prepare_val(step)
                    validate()
                    model.train()
                    val_secs.append(time.time() - t_v)
                save_state()
                phase_secs.append(time.time() - t_phase)
                phase_steps.append(step - phase_start[0])
                t_phase, phase_start[0] = time.time(), step
                stop = torch.tensor([0.0], device=dev)
                if main_rank and args.deadline:                          # will the next phase (+ a validation) fit?
                    need = 1.2 * max(phase_secs[-3:]) + 15 * 60
                    if (step + max(phase_steps[-3:])) // args.val_every > step // args.val_every:
                        # the validation itself (~9 min measured on Kaggle), NOT row["sec"] = the whole time since the
                        # previous validation (~2.3 h): that stopped v6.3 session 1 2.2 h early (2026-12-06)
                        need += 1.2 * max(val_secs or [15 * 60])
                    if time.time() + need > args.deadline:
                        stop[0] = 1.0
                if args.stop_after and step >= args.stop_after:
                    stop[0] = 1.0
                if world > 1:
                    dist.all_reduce(stop)
                if stop.item() > 0 or step == total:
                    if stop.item() > 0 and step < total:
                        if main_rank:
                            open(os.path.join(out, "STOPPED"), "w").write(
                                f"at step {step}: the next phase might not fit before the session limit; "
                                f"continue with --resume")
                            print(f"stopped cleanly at step {step} (phase end): continue with --resume", flush=True)
                        stopped = True
                    break
        else:                                                            # the epoch is over
            epoch += 1
            skip = 0
            save_state()
            continue
        if step >= total:
            break
    if main_rank and step >= total:
        save(os.path.join(out, "last.pt"), step)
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
