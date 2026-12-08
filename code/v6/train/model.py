"""v6 network = v5/model.py with v6's changes (docs/v6/v6_design_inputs.md, decided 2026-11-29):
  - the three variants, all with v5.1's split (steering from the current picture, the motion encoder over all 8):
      v61  exactly v5.1's network, from scratch
      v6   the image CNN 1.5x wider: its last two layers 128 -> 192 channels, then a 1x1 projection back to the
           128-wide tokens (the neck and heads stay v5.1's), from scratch
      v62  the v6 network started from v5.1's weights (init_from_v51): every v5.1 weight copied, the new channels
           added so that the network computes EXACTLY v5.1 at the start (new channels random, their way into the old
           ones and into the projection zero: the network starts as v5.1 and the new channels can learn)
  - the 0 / 1 mode input next to the % (1 = the safe expert): the % head's input layer takes (pct, mode)

v5 network (docs/v5/4_model.md): v4 P2's design (residual conv backbone -> attention neck with a summary token ->
shared layer -> heads), with
  - the % input entering late, in the heads: the picture part runs once per frame, the driving heads once per nearby
    expert (pct = the expert's measured % / 7.1, added to the head input through a small layer)
  - split=False (v5, v5.2): one backbone over all 8 pictures, as v4
    split=True (v5.1, v5.3): the 4.6 split: steering outputs, position, curvatures, corner and the mask from the
    CURRENT picture only; pedal, speeds and speed now also get the motion encoder over all 8 pictures (4.6's)
Outputs: drive (B, K, 21): steer, pedal (scaled tanh), planned speed, the 1.5 s plan (v, steer, pedal) x 6, for each
of the K experts asked; shared (B, 11); mask (B, 800, 5) class logits per image token.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import settings as C

MOTION_GRID = (2, 2)                            # the motion vector keeps a coarse left/right, near/far split


BACKBONE_WIDE = C.BACKBONE[:-2] + [(k, s, 192) for k, s, _ in C.BACKBONE[-2:]]      # v6 / v6.2


class Backbone(nn.Module):
    """(copied from v46/model.py) the residual conv backbone; wide: the last two layers 192 channels + a 1x1
    projection to C.D"""
    def __init__(self, c_in, wide=False):
        super().__init__()
        self.convs, self.norms, self.res = nn.ModuleList(), nn.ModuleList(), []
        for k, s, c in (BACKBONE_WIDE if wide else C.BACKBONE):
            self.convs.append(nn.Conv2d(c_in, c, k, s, k // 2, bias=False))
            self.norms.append(nn.BatchNorm2d(c))
            self.res.append(s == 1 and c_in == c)
            c_in = c
        self.act = nn.LeakyReLU(0.01)
        self.proj = nn.Conv2d(c_in, C.D, 1, bias=False) if c_in != C.D else None

    def forward(self, x):
        for conv, norm, res in zip(self.convs, self.norms, self.res):
            y = norm(conv(x))
            x = self.act(x + y if res else y)
        return x if self.proj is None else self.proj(x)


class Motion(nn.Module):
    """(copied from v46/model.py) all frames at half resolution -> a motion vector of C.D numbers (how fast the
    picture moves = speed); the road shape comes from the road part"""
    LAYERS = [(5, 2, 32), (3, 2, 64), (3, 2, 96), (3, 2, 128)]

    def __init__(self, c_in):
        super().__init__()
        layers = []
        for k, s, c in self.LAYERS:
            layers += [nn.Conv2d(c_in, c, k, s, k // 2, bias=False), nn.BatchNorm2d(c), nn.LeakyReLU(0.01)]
            c_in = c
        self.convs = nn.Sequential(*layers)
        self.out = nn.Sequential(nn.Linear(c_in * MOTION_GRID[0] * MOTION_GRID[1], C.D), nn.GELU())

    def forward(self, x):
        x = self.convs(F.avg_pool2d(x, 2))                               # (B, 128, 10, 12)
        b, c, h, w = x.shape
        gh, gw = MOTION_GRID                                             # mean per cell by reshaping: deterministic
        assert h % gh == 0 and w % gw == 0, (h, w)                      # (adaptive pooling's backward isn't)
        x = x.reshape(b, c, gh, h // gh, gw, w // gw).mean((3, 5))
        return self.out(x.flatten(1))


ROAD_DRIVE = [j for j, c in enumerate(C.DRIVE_COLS) if c == "steer" or c.endswith("_steer")]     # 7
MOTION_DRIVE = [j for j in range(C.N_DRIVE) if j not in ROAD_DRIVE]                              # 14


def branch(n_out, n_in=C.D):
    return nn.Sequential(nn.Linear(n_in, 64), nn.GELU(), nn.Dropout(C.DROP_HEAD), nn.Linear(64, n_out))


class PctHead(nn.Module):
    """h (B, D) + the expert % (B, K) and mode (B, K: 1 = safe) -> (B, K, n_out)"""
    def __init__(self, n_out):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, C.D))
        self.out = branch(n_out)

    def forward(self, h, pct, mode):
        return self.out(h[:, None] + self.emb(torch.stack([pct, mode], -1).to(h.dtype)))


class _Reverse(torch.autograd.Function):
    """gradient reversal (Ganin & Lempitsky 2015): identity forward, gradient x -lam backward"""
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam.to(g.dtype) * g, None


class Net(nn.Module):
    def __init__(self, split=True, wide=False, side=False, token_drop=0.0, place=False):
        """side: a head on attention layer 1's summary predicting position_pct and xi (v6.2, v6.3; 17.4d: layer 1's
        reading of the position transfers to new roads, layer 2's mixing of context does not); token_drop: share of
        the 800 picture tokens hidden from the attention during training (v6.2, v6.3); place: the anti-place penalty
        (v6.2; study 6): a road classifier on the shared features behind a gradient reversal, so the shared features
        are pushed to NOT tell which road it is (its strength self.place_lambda is set by the trainer)"""
        super().__init__()
        self.split, self.wide = split, wide
        self.side_on, self.token_drop, self.place_on = side, token_drop, place
        self.register_buffer("place_lambda", torch.zeros(()), persistent=False)
        ch = 3 * C.N_FRAMES
        self.register_buffer("pix_mean", torch.zeros(1, ch, 1, 1))
        self.register_buffer("pix_std", torch.ones(1, ch, 1, 1))
        self.backbone = Backbone(3 if split else ch, wide)
        gh, gw = C.GRID
        self.summary = nn.Parameter(torch.zeros(1, 1, C.D))
        self.pos_summary = nn.Parameter(torch.zeros(1, 1, C.D))
        self.pos_row = nn.Parameter(torch.randn(gh, 1, C.D // 2) * 0.02)
        self.pos_col = nn.Parameter(torch.randn(1, gw, C.D // 2) * 0.02)
        layer = nn.TransformerEncoderLayer(C.D, C.HEADS, C.MLP, C.DROP_NECK, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.neck = nn.TransformerEncoder(layer, C.LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(C.D)
        self.shared = nn.Sequential(nn.Linear(C.D, C.D), nn.GELU(), nn.Dropout(C.DROP_HEAD))
        self.mask_head = nn.Linear(C.D, C.N_CLASSES)
        if side:
            self.side_head = branch(2)                                       # position_pct, xi (normalised shared)
        if place:
            self.place_head = nn.Sequential(nn.Linear(C.D, 64), nn.GELU(), nn.Linear(64, len(C.TRAIN_ROADS)))
        if split:
            self.motion = Motion(ch)
            self.shared_motion = nn.Sequential(nn.Linear(2 * C.D, C.D), nn.GELU(), nn.Dropout(C.DROP_HEAD))
            self.road_head = PctHead(len(ROAD_DRIVE))
            self.motion_head = PctHead(len(MOTION_DRIVE))
            self.speed_head = branch(1)
            self.road_shared_head = branch(C.N_SHARED - 1)
            order = torch.empty(C.N_DRIVE, dtype=torch.long)
            order[ROAD_DRIVE] = torch.arange(len(ROAD_DRIVE))
            order[MOTION_DRIVE] = torch.arange(len(MOTION_DRIVE)) + len(ROAD_DRIVE)
            self.register_buffer("order", order, persistent=False)
        else:
            self.drive_head = PctHead(C.N_DRIVE)
            self.shared_head = branch(C.N_SHARED)

    def set_pixel_stats(self, mean_rgb, std_rgb):
        self.pix_mean.copy_(torch.tensor(list(mean_rgb) * C.N_FRAMES, dtype=torch.float32).view(1, -1, 1, 1))
        self.pix_std.copy_(torch.tensor(list(std_rgb) * C.N_FRAMES, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, x, pct, mode):
        """x: (B, 24, H, W) 0..255 (channels 0-2 = the current picture); pct: (B, K) = expert % / 7.1; mode (B, K)"""
        x = (x.float() / 255.0 - self.pix_mean) / self.pix_std
        tok = self.backbone(x[:, :3] if self.split else x).flatten(2).transpose(1, 2)
        gh, gw = C.GRID
        pos = torch.cat([self.pos_row.expand(gh, gw, -1), self.pos_col.expand(gh, gw, -1)], -1)
        tok = tok + pos.reshape(1, gh * gw, C.D)
        first = (self.summary + self.pos_summary).expand(len(tok), -1, -1)
        z = torch.cat([first, tok], 1)
        extra = {}
        if self.side_on or self.token_drop > 0:
            kpm = None
            if self.training and self.token_drop > 0:                        # hide a share of the picture tokens
                kpm = torch.rand(z.shape[0], z.shape[1], device=z.device) < self.token_drop
                kpm[:, 0] = False                                            # never the summary token
            for i, layer in enumerate(self.neck.layers):
                z = layer(z, src_key_padding_mask=kpm)
                if i == 0 and self.side_on:
                    extra["side"] = self.side_head(z[:, 0])
            tok = self.norm(z)
        else:
            tok = self.norm(self.neck(z))
        h = self.shared(tok[:, 0])
        if self.place_on:
            extra["place"] = self.place_head(_Reverse.apply(h, self.place_lambda))
        if self.split:
            hm = self.shared_motion(torch.cat([h, self.motion(x)], 1))
            d = torch.cat([self.road_head(h, pct, mode), self.motion_head(hm, pct, mode)], -1)[..., self.order]
            s = torch.cat([self.speed_head(hm), self.road_shared_head(h)], 1)
        else:
            d = self.drive_head(h, pct, mode)
            s = self.shared_head(h)
        d = torch.cat([1.7159 * torch.tanh(d[..., :2] * (2.0 / 3.0)), d[..., 2:]], -1)
        return d, s, self.mask_head(tok[:, 1:]), extra


def param_groups(model):
    decay, no = [], []
    for name, p in model.named_parameters():
        (no if p.ndim <= 1 or name.startswith(("pos_", "summary")) else decay).append(p)
    return [{"params": decay, "weight_decay": C.WEIGHT_DECAY}, {"params": no, "weight_decay": 0.0}]


def init_from_v51(model, sd):
    """v6.2: v5.1's weights (state dict `sd`) into the wide v6 network so that it computes exactly v5.1 at the start.
    Per tensor: v5.1's values in the leading block. New conv channels: random (as a fresh layer), except the weights
    from new input channels into OLD output channels = 0; new BatchNorm channels: weight 1, bias 0, running stats 0 / 1;
    the projection: identity on the 128 old channels, 0 on the new ones; the % layer's new mode column: 0.
    Returns the list of tensors that were widened (for the report)."""
    own = model.state_dict()
    widened = []
    with torch.no_grad():
        for k, v in sd.items():
            if k not in own:
                raise KeyError(f"v5.1 weight {k} has no place in the v6 network")
            t = own[k]
            if t.shape == v.shape:
                t.copy_(v)
                continue
            widened.append(k)
            if k.endswith("emb.0.weight"):                               # (32, 1) -> (32, 2): mode column 0
                t.zero_(); t[:, :1] = v
            elif k.startswith("backbone.convs."):                         # (out, in, k, k)
                o, i = v.shape[:2]
                t[:o, :i] = v
                t[:o, i:] = 0                                            # new inputs into old outputs: nothing
            elif k.startswith("backbone.norms."):
                n = v.shape[0]
                t[:n] = v
                if k.endswith("running_var") or k.endswith("weight"):
                    t[n:] = 1.0
                elif not k.endswith("num_batches_tracked"):
                    t[n:] = 0.0
            else:
                raise ValueError(f"{k}: v5.1 {tuple(v.shape)} vs v6 {tuple(t.shape)}, no rule")
        missing = [k for k in own if k not in sd]
        for k in missing:
            if k == "backbone.proj.weight":
                own[k].zero_()
                n = own[k].shape[0]
                own[k][:, :n, 0, 0] = torch.eye(n)
            else:
                raise KeyError(f"v6 weight {k} not in v5.1 and no rule for it")
    model.load_state_dict(own)
    return widened
