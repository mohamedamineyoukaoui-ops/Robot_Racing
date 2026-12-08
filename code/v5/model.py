"""v5 network (docs/v5/4_model.md): v4 P2's design (residual conv backbone -> attention neck with a summary token ->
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


class Backbone(nn.Module):
    """(copied from v46/model.py) the residual conv backbone"""
    def __init__(self, c_in):
        super().__init__()
        self.convs, self.norms, self.res = nn.ModuleList(), nn.ModuleList(), []
        for k, s, c in C.BACKBONE:
            self.convs.append(nn.Conv2d(c_in, c, k, s, k // 2, bias=False))
            self.norms.append(nn.BatchNorm2d(c))
            self.res.append(s == 1 and c_in == c)
            c_in = c
        self.act = nn.LeakyReLU(0.01)

    def forward(self, x):
        for conv, norm, res in zip(self.convs, self.norms, self.res):
            y = norm(conv(x))
            x = self.act(x + y if res else y)
        return x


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
    """h (B, D) + the expert % (B, K) -> (B, K, n_out)"""
    def __init__(self, n_out):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, C.D))
        self.out = branch(n_out)

    def forward(self, h, pct):
        return self.out(h[:, None] + self.emb(pct[..., None].to(h.dtype)))


class Net(nn.Module):
    def __init__(self, split=False):
        super().__init__()
        self.split = split
        ch = 3 * C.N_FRAMES
        self.register_buffer("pix_mean", torch.zeros(1, ch, 1, 1))
        self.register_buffer("pix_std", torch.ones(1, ch, 1, 1))
        self.backbone = Backbone(3 if split else ch)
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

    def forward(self, x, pct):
        """x: (B, 24, H, W) 0..255 (channels 0-2 = the current picture); pct: (B, K) = expert % / 7.1"""
        x = (x.float() / 255.0 - self.pix_mean) / self.pix_std
        tok = self.backbone(x[:, :3] if self.split else x).flatten(2).transpose(1, 2)
        gh, gw = C.GRID
        pos = torch.cat([self.pos_row.expand(gh, gw, -1), self.pos_col.expand(gh, gw, -1)], -1)
        tok = tok + pos.reshape(1, gh * gw, C.D)
        first = (self.summary + self.pos_summary).expand(len(tok), -1, -1)
        tok = self.norm(self.neck(torch.cat([first, tok], 1)))
        h = self.shared(tok[:, 0])
        if self.split:
            hm = self.shared_motion(torch.cat([h, self.motion(x)], 1))
            d = torch.cat([self.road_head(h, pct), self.motion_head(hm, pct)], -1)[..., self.order]
            s = torch.cat([self.speed_head(hm), self.road_shared_head(h)], 1)
        else:
            d = self.drive_head(h, pct)
            s = self.shared_head(h)
        d = torch.cat([1.7159 * torch.tanh(d[..., :2] * (2.0 / 3.0)), d[..., 2:]], -1)
        return d, s, self.mask_head(tok[:, 1:])


def param_groups(model):
    decay, no = [], []
    for name, p in model.named_parameters():
        (no if p.ndim <= 1 or name.startswith(("pos_", "summary")) else decay).append(p)
    return [{"params": decay, "weight_decay": C.WEIGHT_DECAY}, {"params": no, "weight_decay": 0.0}]
