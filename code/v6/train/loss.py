"""v6 loss = v5/loss.py unchanged (v5.1 settings; the safe expert is just another slot here: its rows of `near` are
set by data.py). v5 loss (docs/v5/2_targets.md, 5_training.md).

Per sample, every nearby expert k (within +-2% of the driver; training never the held-out %), averaged per sample:
    steer, pedal     Huber d=0.2 x braking weight (3 braking, 2 in the 0.5 s before) x 2 for too-fast recoveries
                     [cures: x (1 + 2 min(|command change over 0.2 s| / 0.3, 1))]
                     [safety B: near an edge (< 0.15 m), a steering error towards it x3]
    planned speed    Huber d=1   0.5        plan (18)   Huber d=1   0.25
Shared: speed 0.5 | position (margins, %, heading) 0.25 | curvatures 0.25 | next corner (distance, sharpness) 0.25
Mask: 5-class cross-entropy per image token against its class shares, 0.2
Safety A: the model's own commands (steer now + the 1.5 s plan) driven forward with the fitted car model
(docs/car_model.md: steering map, 0.1 s command delay, slip-reduced turning) from the frame's real car state, along the
real track curvature; zero while at most 2 wheels are over the painted line, (over / 0.05 m)^2 once a 3rd wheel would cross
(the racing line often runs 1-2 wheels over: those are not leaving the road).
Its check (share of frames whose commands would leave the road within 1.5 s) is reported for every model.
"""
import torch
import torch.nn.functional as F

import settings as C

POSITION, CURV, CORNER = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10]
STEER_K = [C.DRIVE_COLS.index("steer")] + [C.DRIVE_COLS.index(f"plan_{h}_steer") for h in C.HORIZONS]
V_K = [C.DRIVE_COLS.index(f"plan_{h}_v") for h in C.HORIZONS]
DELAY_STEPS = 2                                                          # 0.1 s (fit: docs/car_model.md)

_W = None


def _interp_matrix(dev):
    """(steps, 7) linear interpolation from the knots t = 0, 0.25, ..., 1.5 s to the rollout steps"""
    global _W
    if _W is None or _W.device != dev:
        knots = torch.tensor((0.0,) + tuple(C.HORIZONS))
        t = torch.arange(int(round(C.SAFE_A_T / C.SAFE_A_DT))) * C.SAFE_A_DT
        j = torch.clamp(torch.searchsorted(knots, t, right=True) - 1, 0, len(knots) - 2)
        f = (t - knots[j]) / (knots[j + 1] - knots[j])
        W = torch.zeros(len(t), len(knots))
        W[torch.arange(len(t)), j] = 1 - f
        W[torch.arange(len(t)), j + 1] = f
        _W = W.to(dev)
    return _W


def steer_to_kappa(s):
    a = s.abs()
    k = torch.where(a <= C.STEER_KNEE, a * C.K_STEER,
                    C.KAPPA_KNEE + (a - C.STEER_KNEE) * (C.KAPPA_LOCK - C.KAPPA_KNEE) / (1 - C.STEER_KNEE))
    return torch.sign(s) * k


def rollout(steer, v, state, kprof, line, cmd=None):
    """The fitted car model (sysid/closed_loop_sim.py, docs/car_model.md): the car travels along nose + SLIP_B * lateral
    accel, turns at v * curvature (the steering map, clipped by grip 7.11 m/s^2), each command acting 0.1 s later
    (D_STEER 0.125 s ~ 2 frames; TAU 0.02 s neglected), along the real track curvature.
    steer, v: (B, K, 7) knots (now, 0.25 .. 1.5 s) raw; state (B, 7) raw; kprof (B, 41); line (B,);
    cmd: optional (B, K, steps) commands instead of the knots (checks).
    -> penalty (B, K): mean over steps of (over / 0.05)^2, over = how far a 3rd wheel is past the line;
       worst (B, K): the largest such overshoot (m)."""
    W = _interp_matrix(steer.device)
    if cmd is None:
        cmd = steer @ W.T                                                # (B, K, steps)
    vel = (v @ W.T).clamp(min=0.0)
    B, K, T = cmd.shape
    n = state[:, 0, None].expand(B, K).clone()
    nose = state[:, 1, None].expand(B, K)
    prev = [state[:, 4, None].expand(B, K), state[:, 3, None].expand(B, K)]   # sent 0.1 s and 0.05 s ago

    def k_eff(st, vi):
        lim = C.GRIP_MAX / vi.clamp(min=0.3) ** 2
        return torch.maximum(torch.minimum(-steer_to_kappa(st), lim), -lim)
    k0 = k_eff(prev[0], vel[..., 0])
    th = nose + C.SLIP_B * vel[..., 0] ** 2 * k0                         # travel direction (relative to the track)
    s = torch.zeros_like(n)
    ln = line[:, None]
    pen = torch.zeros_like(n)
    worst = torch.zeros_like(n)
    for i in range(T):
        eff = prev[i] if i < DELAY_STEPS else cmd[..., i - DELAY_STEPS]
        vi = vel[..., i]
        ke = k_eff(eff, vi)
        f = (s / C.KAPPA_PROFILE_DS).clamp(0, C.KAPPA_PROFILE_N - 1.001)
        j = f.floor().long()
        kt = torch.gather(kprof, 1, j) * (1 - (f - j)) + torch.gather(kprof, 1, j + 1) * (f - j)
        xi = th - C.SLIP_B * vi ** 2 * ke                                # the nose (the wheels follow it)
        cx, sx = torch.cos(xi), torch.sin(xi)
        lat = torch.stack([n + dx * sx + dy * cx for dx in (-C.WHEEL_DX, C.WHEEL_DX) for dy in (-C.WHEEL_DY, C.WHEEL_DY)])
        srt = lat.sort(0).values                                         # 3+ wheels out = off the road (1_data.md)
        over = F.relu(srt[4 - C.EXC_WHEELS] - ln) + F.relu(-srt[C.EXC_WHEELS - 1] - ln)
        pen = pen + (over / C.SAFE_A_SCALE) ** 2
        worst = torch.maximum(worst, over)
        sdot = vi * torch.cos(th) / (1 - n * kt).clamp(min=0.2)
        n = n + vi * torch.sin(th) * C.SAFE_A_DT
        th = th + (vi * ke - kt * sdot) * C.SAFE_A_DT
        s = s + sdot * C.SAFE_A_DT
    rollout.last = (n, th)                                               # end state (checks)
    return pen / T, worst


def denorm(d, stats):
    mean, std = stats
    return d * std + mean


def compute(out, b, model_cfg, dstats):
    """out = model(x, pct); b = Data.get(...); model_cfg: dict(cures, safety in {None, 'A', 'B'});
    dstats = (mean, std) tensors of the drive columns."""
    d, s, m = out[:3]
    extra = out[3] if len(out) > 3 else {}
    d = d.float()
    t = b["drive"]
    near = b["near"].float()
    per = near / near.sum(1, keepdim=True).clamp(min=1)                  # each sample's nearby experts average
    w = b["w"]
    hub = F.huber_loss(d[..., :2], t[..., :2], delta=C.HUBER_DELTA, reduction="none")      # (B, K, 2)
    ws, wp = per * w, per * w
    if model_cfg["cures"]:
        cw = 1 + C.CHANGE_K * torch.clamp(b["change"] / C.CHANGE_SCALE, max=C.CHANGE_MAX)
        ws, wp = ws * cw[..., 0], wp * cw[..., 1]
    if model_cfg["safety"] == "B":
        e = (d[..., 0] - t[..., 0]).detach()                             # + steer = clockwise (right)
        ml, mr = b["state"][:, 5, None], b["state"][:, 6, None]
        towards = ((ml < C.SAFE_B_NEAR) & (e < 0)) | ((mr < C.SAFE_B_NEAR) & (e > 0))
        ws = ws * torch.where(towards, C.SAFE_B_K, 1.0)
    parts = {"steer": (hub[..., 0] * ws).sum() / ws.sum().clamp(min=1e-6),
             "pedal": (hub[..., 1] * wp).sum() / wp.sum().clamp(min=1e-6)}
    h1 = F.huber_loss(d[..., 2:], t[..., 2:], delta=1.0, reduction="none")
    nb = per.sum().clamp(min=1e-6)
    parts["plan_speed"] = (h1[..., 0] * per).sum() / nb
    parts["plan"] = (h1[..., 1:].mean(-1) * per).sum() / nb
    hs = F.huber_loss(s.float(), b["shared"], delta=1.0, reduction="none").mean(0)
    parts["speed"] = hs[0]
    parts["position"] = hs[POSITION].mean()
    parts["curvature"] = hs[CURV].mean()
    parts["corner"] = hs[CORNER].mean()
    parts["mask"] = -(b["grid"] * F.log_softmax(m.float(), -1)).sum(-1).mean()
    # safety A (trained only in v5.2 / v5.3; the check is reported for all)
    raw = denorm(d, dstats)
    pen, worst = rollout(raw[..., STEER_K], torch.cat([b["state"][:, 2, None, None].expand(-1, d.shape[1], 1),
                                                       raw[..., V_K]], -1), b["state"], b["kprof"], b["line"])
    parts["safety_a"] = (pen * per).sum() / nb
    wts = dict(C.WEIGHTS)
    if model_cfg.get("speed_w") is not None:                           # v6.2: the speed target counts more (17.4c)
        wts["speed"] = model_cfg["speed_w"]
    total = sum(wts[k] * parts[k] for k in wts)
    if "side" in extra:                                                 # v6.2 / v6.3: position + heading from layer 1
        tgt = b["shared"][:, [C.SHARED_COLS.index("position_pct"), C.SHARED_COLS.index("xi")]]
        parts["side"] = F.huber_loss(extra["side"].float(), tgt, delta=1.0)
        total = total + C.W_SIDE * parts["side"]
    if "place" in extra:                                                # v6.2: which training road (reversed gradient)
        road = b["track"]
        ok = road < len(C.TRAIN_ROADS)
        if ok.any():
            lg = extra["place"].float()[ok]
            parts["place"] = F.cross_entropy(lg, road[ok])
            parts["place_acc"] = (lg.argmax(1) == road[ok]).float().mean()
            total = total + parts["place"]
    if model_cfg["safety"] == "A":
        total = total + C.W_SAFE_A * parts["safety_a"]
    parts["drive"] = (parts["steer"] + parts["pedal"]) / 2
    parts["offroad"] = ((worst > 0).float() * per).sum() / nb             # share leaving the road within 1.5 s
    parts["total"] = total
    return total, parts, dict(worst=worst.detach(), near=near)
