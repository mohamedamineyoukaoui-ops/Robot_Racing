"""v6 image augmentation: v5/augment.py unchanged except that `track` is now the ROAD index (settings.ROADS) and the
line growth table is per road (v6/train/make_assets.py: each road's own white-line width). "Another track" background
= a sample of another road in the same batch.

v5 image augmentation (docs/v5/3_images.md): copied from v4/augment.py and adapted (self-contained); every augmented sample uses the LIGHT settings = v4's kinds
at half the strength, the replacing changes half as often. Half the samples are not augmented at all (data.py).

v4 image augmentation on the GPU (decisions: docs/v4/v4_image_pipeline.md, sections 2-6). Training only.
Every change is drawn per SAMPLE and applied the same way to its 8 frames (the motion between frames stays real).

    x      (B, F, 3, H, W) float, 0..255   the 8 frames (yellow already removed on the CPU when drawn, section 7)
    lines  (B, F, H, W) bool               the white-line target of each frame (precomputed, masks.npz)
    track  (B,) long                       track index (settings.TRACKS)
Order: floor (2) -> background (3) -> boxes (4) -> colour (5); mirroring (6) is in data.py with the targets.
"""
import glob
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

import settings as C

CUT = 78                                     # section 3: background = rows 0..77 (horizon 76 + 2 rows margin)
FLOOR_P = (0.25, 0.25, 0.25, 0.15, 0.10)     # clean, blur, floor colour, noise 40, lines on a generated background
BG_P = (0.28, 0.10, 0.20, 0.10, 0.10, 0.10, 0.12)  # none, light blur, photo, other track, generated, noise, strong
P_BOXES, BOX_P = 0.40, (0.32, 0.26, 0.32, 0.10)    # anywhere, avoiding lines, partial cover, opponent car
P_COLOUR, P_RANDCONV = 0.50, 0.10
# LIGHT augmentation: the perfect laps (2026-11-20, docs/v4/v4_image_pipeline.md section 8): each change about half as
# often, and milder
# v6 (2026-12-05): every changed sample uses one PROFILE of these "light" values (docs/v6/v6_training_plan.md,
# "Picture changes"). "v5" = v5's exact settings (v6.3, the control); "v6" = about halfway from v5 towards v4's full
# strength, with the background band changed more (the real horizon in 60 % of all samples instead of 76 %).
# Chosen with the environment variable V6_AUG_PROFILE (inherited by the data workers); default "v6".
PROFILES = {
    "v5": dict(p_aug=0.50, floor_p=(0.30, 0.25, 0.25, 0.15, 0.05), floor_blur=(1.5, 4.0), floor_hue=(10, 80),
               floor_sat=(0.8, 1.0), floor_noise=20.0, bg_p=(0.53, 0.10, 0.10, 0.05, 0.05, 0.05, 0.12),
               bg_blur=(1.0, 1.5), bg_strong=(4.0, 12.0), p_boxes=0.20, p_colour=0.50, bcs=(0.85, 1.15),
               cast=(0.925, 1.075), gamma=(0.9, 1.1), hue=(-5.0, 5.0), p_randconv=0.05),
    "v6": dict(p_aug=0.60, floor_p=(0.27, 0.25, 0.25, 0.15, 0.08), floor_blur=(2.0, 5.0), floor_hue=(15, 120),
               floor_sat=(0.7, 0.95), floor_noise=30.0, bg_p=(0.33, 0.10, 0.23, 0.08, 0.08, 0.06, 0.12),
               bg_blur=(1.0, 1.5), bg_strong=(6.0, 18.0), p_boxes=0.25, p_colour=0.50, bcs=(0.8, 1.2),
               cast=(0.9, 1.1), gamma=(0.85, 1.18), hue=(-7.0, 7.0), p_randconv=0.07),
}
PROFILE = os.environ.get("V6_AUG_PROFILE", "v6")
LP = PROFILES[PROFILE]
for _k, _v in LP.items():
    assert not isinstance(_v, tuple) or len(_v) != 7 or abs(sum(_v) - 1) < 1e-9, (_k, _v)
assert abs(sum(LP["floor_p"]) - 1) < 1e-9 and abs(sum(LP["bg_p"]) - 1) < 1e-9
FLOOR_P_LIGHT, BG_P_LIGHT = LP["floor_p"], LP["bg_p"]
P_BOXES_LIGHT, P_COLOUR_LIGHT, P_RANDCONV_LIGHT = LP["p_boxes"], LP["p_colour"], LP["p_randconv"]


def _mix(a, xs, new, keep_new):
    """Lines stay real (a = protect alpha); outside floor rows / non-whole samples the frame is unchanged."""
    return torch.where(keep_new, a * xs + (1 - a) * new, xs)


def _bcs(y, w, sat, con, bri):
    """Brightness, contrast, saturation (section 5), in one pass."""
    gray = (y * w).sum(2, keepdim=True)
    mean = gray.mean((1, 2, 3, 4), keepdim=True)
    return ((gray + (y - gray) * sat - mean) * con + mean) * bri


def compile_ops():
    """Fuse the elementwise chains into single GPU passes (torch.compile; on Windows the training launcher loads the
    compiler first). Same results, fewer passes over the 0.7 GB batch."""
    global _mix, _bcs, recolour
    _mix = torch.compile(_mix, dynamic=True)
    _bcs = torch.compile(_bcs, dynamic=True)
    recolour = torch.compile(recolour, dynamic=True)


def _pick2(probs, probs_light, light, gen):
    """One choice per sample, from `probs` or (light samples) `probs_light`."""
    n = len(light)
    u = torch.rand(n, generator=gen).to(light.device)
    cum = torch.cumsum(torch.tensor(probs, device=light.device), 0)
    cum_l = torch.cumsum(torch.tensor(probs_light, device=light.device), 0)
    c = torch.where(light[:, None], cum_l[None], cum[None])
    return torch.clamp((u[:, None] >= c).sum(1), max=len(probs) - 1)


def _u(light, lo, hi, lo_l, hi_l):
    """Uniform per sample in [lo, hi], or [lo_l, hi_l] for light samples."""
    r = torch.rand(len(light), device=light.device)
    return torch.where(light, lo_l + (hi_l - lo_l) * r, lo + (hi - lo) * r)


def _pick(probs, n, gen):
    return torch.multinomial(torch.tensor(probs), n, replacement=True, generator=gen)


class Augment:
    def __init__(self, device, seed=0, n_photos=2000):
        from PIL import Image
        self.dev = device
        self.gen = torch.Generator().manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        # per track and row: how far the line target is grown before pasting / protecting (1/10 of the line width,
        # 1..3 px, the halo-free rule of the pasted backgrounds) -> ellipse dilation per row band
        self.grow = torch.from_numpy(np.load(os.path.join(C.ASSETS, "line_grow.npy"))).long().to(device)  # (tracks, H)
        # (made once by make_assets.py from the camera model and each track's painted line width)
        self.kern = {r: self._ellipse(r) for r in (1, 2, 3)}
        bgs = sorted(glob.glob(os.path.join(C.ASSETS, "backgrounds", "bg_*.png")))
        self.bgs = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"))) for p in bgs]
                               ).permute(0, 3, 1, 2).half().to(device)                       # (10, 3, H, W)
        assert self.bgs.shape[-2:] == (C.H, C.W), self.bgs.shape
        self.photo_files = sorted(glob.glob(os.path.join(C.ASSETS, "places365", "images", "*.jpg")))
        self.n_photos = n_photos
        self.refresh_photos()

    def _ellipse(self, r):
        import cv2
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return torch.from_numpy(k).float().view(1, 1, 2 * r + 1, 2 * r + 1).to(self.dev)

    def refresh_photos(self):
        """A random pool of Places365 photos, cropped to the background band (same photo on all 8 frames)."""
        import cv2
        pick = self.rng.choice(len(self.photo_files), min(self.n_photos, len(self.photo_files)), replace=False)
        out = []
        for i in pick:
            im = cv2.imread(self.photo_files[i], cv2.IMREAD_COLOR)[:, :, ::-1]
            h, w = im.shape[:2]
            s = max(C.W / w, CUT / h)
            im = cv2.resize(im, (math.ceil(w * s), math.ceil(h * s)), interpolation=cv2.INTER_AREA)
            y0 = self.rng.integers(0, im.shape[0] - CUT + 1)
            x0 = self.rng.integers(0, im.shape[1] - C.W + 1)
            out.append(np.ascontiguousarray(im[y0:y0 + CUT, x0:x0 + C.W]))
        self.photos = torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).half().to(self.dev)

    # ---------------- helpers
    def protect(self, lines, track):
        """Line target grown per row (ellipse 1..3 px) -> soft alpha (1 px feather): the pixels kept real.
        Each band of rows (same radius on that track) is dilated with its own radius only."""
        b, f, h, w = lines.shape
        m = lines.view(b * f, 1, h, w).half()
        g = self.grow[track].repeat_interleave(f, 0)                       # (B*F, H) radius per row
        out = torch.zeros_like(m)
        for r, k in self.kern.items():
            rows = torch.nonzero((g == r).any(0)).flatten()
            if not len(rows):
                continue
            a, z = int(rows.min()), int(rows.max()) + 1
            lo, hi = max(a - r, 0), min(z + r, h)
            d = F.conv2d(m[:, :, lo:hi], k.half(), padding=r)                 # rows lo..hi, zero-padded by r
            d = (d[:, :, a - lo:a - lo + (z - a)] > 0).half()
            sel = (g[:, a:z] == r).view(b * f, 1, z - a, 1)
            out[:, :, a:z] = torch.where(sel, d, out[:, :, a:z])
        return _gauss1d(_gauss1d(out.float(), 1.0, 3), 1.0, 2).view(b, f, 1, h, w)

    # ---------------- 2. floor
    def floor(self, x, lines, track, light):
        """Section 2. Only the samples that change are touched; their lines stay real (soft protect alpha)."""
        kind = _pick2(FLOOR_P, FLOOR_P_LIGHT, light, self.gen)
        chg = torch.nonzero(kind > 0).flatten()
        if not len(chg):
            return x, kind
        xs = x[chg]
        k = kind[chg]
        lt = light[chg]
        a = self.protect(lines[chg], track[chg]).to(x.dtype)
        new = xs.clone()
        s = torch.nonzero(k == 1).flatten()
        if len(s):
            new[s] = blur_frames(xs[s], _u(lt[s], 3, 8, *LP["floor_blur"]))
        s = torch.nonzero(k == 2).flatten()
        if len(s):
            dh = torch.where(lt[s], torch.randint(LP["floor_hue"][0], LP["floor_hue"][1] + 1, (len(s),), generator=self.gen).to(self.dev), torch.randint(20, 161, (len(s),), generator=self.gen).to(self.dev)).float() * 2.0  # cv2 hue units
            new[s] = recolour(xs[s], dh, _u(lt[s], 0.6, 0.9, *LP["floor_sat"])).to(x.dtype)
        s = torch.nonzero(k == 3).flatten()
        if len(s):
            amp = torch.where(lt[s], LP["floor_noise"], 40.0).to(x.dtype).view(-1, 1, 1, 1, 1)
            new[s] = xs[s] + torch.randn((len(s), 1, 3, C.H, C.W), device=self.dev, dtype=x.dtype) * amp
        s = torch.nonzero(k == 4).flatten()
        if len(s):
            i = torch.randint(0, len(self.bgs), (len(s),), generator=self.gen).to(self.dev)
            new[s] = self.bgs[i][:, None].to(x.dtype)
        whole = (k == 4).view(-1, 1, 1, 1, 1)                               # generated background: whole image
        floor_rows = torch.zeros(1, 1, 1, C.H, 1, device=self.dev, dtype=torch.bool)
        floor_rows[..., CUT:, :] = True
        x[chg] = _mix(a, xs, new, whole | floor_rows)                       # the lines stay real
        return x, kind

    # ---------------- 3. background (rows 0..77)
    def background(self, x, track, floor_kind, light):
        b, f = x.shape[:2]
        kind = _pick2(BG_P, BG_P_LIGHT, light, self.gen)
        kind[floor_kind == 4] = 0                                           # already a generated background
        top = x[:, :, :, :CUT].clone()
        for k in range(1, 7):
            s = kind == k
            if not s.any():
                continue
            n = int(s.sum())
            if k == 1:
                top[s] = blur_band(x[s], _u(light[s], 2, 3, *LP["bg_blur"]))
            elif k == 2:
                i = torch.randint(0, len(self.photos), (n,), generator=self.gen).to(self.dev)
                top[s] = self.photos[i][:, None].expand(-1, f, -1, -1, -1)
            elif k == 3:
                idx = torch.nonzero(s).flatten()
                for j in idx.tolist():                                      # a sample of ANOTHER track, same batch
                    other = torch.nonzero(track != track[j]).flatten()
                    if len(other) == 0:                                     # (single-track batch: a photo instead)
                        top[j] = self.photos[int(torch.randint(0, len(self.photos), (1,), generator=self.gen))]
                    else:
                        o = other[torch.randint(0, len(other), (1,), generator=self.gen)].item()
                        top[j] = x[o, :, :, :CUT]
            elif k == 4:
                i = torch.randint(0, len(self.bgs), (n,), generator=self.gen).to(self.dev)
                top[s] = self.bgs[i][:, None, :, :CUT].expand(-1, f, -1, -1, -1)
            elif k == 5:
                top[s] = (torch.rand((n, 1, 3, CUT, C.W), device=self.dev, dtype=x.dtype) * 255).expand(-1, f, -1, -1, -1)
            else:                                                           # strong blur or the average colour
                flat = torch.rand(n, device=self.dev) < 0.5
                sb = blur_band(x[s], _u(light[s], 8, 25, *LP["bg_strong"]))
                avg = x[s][:, :, :, :CUT].mean((3, 4), keepdim=True).expand_as(sb)
                top[s] = torch.where(flat.view(-1, 1, 1, 1, 1), avg, sb)
        return torch.cat([top, x[:, :, :, CUT:]], 3), kind

    # ---------------- 4. boxes (placed on the CPU by data.py: (sample, y0, x0, h, w, fill kind, car index))
    def boxes(self, x, boxes, cars=None):
        f = x.shape[1]
        for (i, y0, x0, h, w, fill, car) in boxes:
            if fill == "car":
                rgb, alpha, shade, _ = cars[car]                           # (3,h,w), (1,h,w), (1,h,w), captured size
                reg = x[i, :, :, y0:y0 + h, x0:x0 + w].float() * shade     # its shadow darkens THIS floor
                x[i, :, :, y0:y0 + h, x0:x0 + w] = (alpha * rgb + (1 - alpha) * reg).to(x.dtype)
            elif fill == "grey":
                x[i, :, :, y0:y0 + h, x0:x0 + w] = 128.0
            elif fill == "noise":
                x[i, :, :, y0:y0 + h, x0:x0 + w] = (torch.rand((1, 3, h, w), device=self.dev, dtype=x.dtype) * 255).expand(f, -1, -1, -1)
            else:                                                           # a patch of another sample's image
                j, yy, xx = fill
                x[i, :, :, y0:y0 + h, x0:x0 + w] = x[j, 0:1, :, yy:yy + h, xx:xx + w].expand(f, -1, -1, -1).clone()
        return x

    # ---------------- 5. colour
    def colour(self, x, light):
        """Section 5, computed only on the samples drawn for each part (memory: a batch is 0.7 GB in float)."""
        b, dev, dt = x.shape[0], self.dev, x.dtype
        x = x / 255.0
        on = torch.nonzero(torch.rand(b, device=dev) < torch.where(light, P_COLOUR_LIGHT, P_COLOUR)).flatten()
        if len(on):
            y = x[on]
            n = len(on)
            lo = light[on]

            def u(a, z, a_l, z_l):                                       # per sample (light: the milder range)
                return _u(lo, a, z, a_l, z_l).to(dt).view(n, 1, 1, 1, 1)
            w = torch.tensor([0.299, 0.587, 0.114], device=dev, dtype=dt).view(1, 1, 3, 1, 1)
            y = _bcs(y, w, u(0.7, 1.3, *LP["bcs"]), u(0.7, 1.3, *LP["bcs"]), u(0.7, 1.3, *LP["bcs"]))
            for p, op in ((0.5, "cast"), (1 / 3, "gamma"), (0.25, "hue")):
                k = torch.nonzero(torch.rand(n, device=dev) < p).flatten()
                if not len(k):
                    continue
                m = len(k)
                lk = lo[k]
                if op == "cast":
                    c = torch.stack([_u(lk, 0.85, 1.15, *LP["cast"]) for _ in range(3)], 1).to(dt)
                    y[k] = y[k] * c.view(m, 1, 3, 1, 1)
                elif op == "gamma":
                    y[k] = y[k].clamp(0, 1) ** _u(lk, 0.8, 1.25, *LP["gamma"]).to(dt).view(m, 1, 1, 1, 1)
                else:
                    y[k] = (recolour(y[k].clamp(0, 1) * 255, _u(lk, -10, 10, *LP["hue"]),
                                     torch.ones(m, device=dev)) / 255).to(dt)
            x[on] = y
            del y
        rc = torch.nonzero(torch.rand(b, device=dev) < torch.where(light, P_RANDCONV_LIGHT, P_RANDCONV)).flatten()
        self.last_colour = dict(colour=on.cpu(), randconv=rc.cpu())     # for the pipeline check
        for i in rc.tolist():                                               # random convolution (Lee et al. 2020)
            k = int(self.rng.choice([1, 3, 5, 7]))
            wgt = (torch.randn(3, 3, k, k, device=dev) * math.sqrt(1.0 / (3 * k * k))).to(dt)   # Xavier-normal
            out = F.conv2d(x[i], wgt, padding=k // 2)                       # same kernel on all 8 frames
            lo = out.amin((0, 2, 3), keepdim=True); hi = out.amax((0, 2, 3), keepdim=True)
            x[i] = (out - lo) / (hi - lo + 1e-6)
        return (x * 255).clamp_(0, 255)

    def __call__(self, x, lines, track, boxes=(), cars=None, light=None):
        """light (B,) bool: the perfect laps, augmented about half as often and more mildly."""
        if light is None:
            light = torch.zeros(len(x), dtype=torch.bool, device=self.dev)
        x, fk = self.floor(x, lines, track, light)
        x, bk = self.background(x, track, fk, light)
        x = self.boxes(x.clamp(0, 255), boxes, cars)
        return self.colour(x, light), dict(floor=fk, background=bk)


# ---------------- image ops
def _gauss1d(m, sg, axis):
    """Same 1-D Gaussian on every image of m (N, C, H, W), reflect padding, one shared kernel (fast path)."""
    r = max(1, int(math.ceil(3 * sg)))
    t = torch.arange(-r, r + 1, device=m.device, dtype=m.dtype)
    k = torch.exp(-0.5 * (t / sg) ** 2)
    k = (k / k.sum()).view(1, 1, *((1, -1) if axis == 3 else (-1, 1)))
    n, c, h, w = m.shape
    z = m.reshape(n * c, 1, h, w)
    pad = (r, r, 0, 0) if axis == 3 else (0, 0, r, r)
    return F.conv2d(F.pad(z, pad, mode="reflect"), k).view(n, c, h, w)


def blur(m, sigma):
    """Gaussian blur of (N, C, H, W), one sigma per image. Images are grouped by sigma (rounded to 0.25) and share
    one kernel. Strong blurs run on a 2x / 4x smaller image (fine detail is gone anyway), then are scaled back up;
    the reduction's own blur (a box of f pixels, variance (f^2 - 1) / 12) is taken out of sigma, so the total is the
    sigma asked for."""
    out = torch.empty_like(m)
    sq = torch.round(sigma * 4) / 4
    for sv in torch.unique(sq).tolist():
        idx = torch.nonzero(sq == sv).flatten()
        sub = m[idx]
        f = 1
        while sv / (2 * f) >= 1.5 and f < 8:
            f *= 2
        if f > 1:
            h, w = sub.shape[-2:]
            small = F.avg_pool2d(sub, f, f, ceil_mode=True)
            s_small = math.sqrt(max(sv ** 2 - (f * f - 1) / 12.0, 0.25)) / f
            small = _gauss1d(_gauss1d(small, s_small, 3), s_small, 2)
            out[idx] = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
        else:
            out[idx] = _gauss1d(_gauss1d(sub, sv, 3), sv, 2)
    return out


def blur_band(x, sigma):
    """The background band (rows 0..CUT-1) blurred, using the rows below it as context like a full-image blur would
    (up to 3 sigma), without blurring the whole image."""
    n, f = x.shape[:2]
    ext = min(C.H, CUT + int(math.ceil(3 * float(sigma.max()))))
    band = x[:, :, :, :ext].reshape(n * f, 3, ext, C.W)
    return blur(band, sigma.repeat_interleave(f)).view(n, f, 3, ext, C.W)[:, :, :, :CUT]


def blur_frames(x, sigma):
    """x (n, F, 3, H, W), one sigma per sample for all its frames."""
    n, f = x.shape[:2]
    return blur(x.reshape(n * f, 3, C.H, C.W), sigma.repeat_interleave(f)).view(n, f, 3, C.H, C.W)


def recolour(x, dh_deg, v_scale):
    """Hue shift (degrees) and value scale per sample, in HSV (as cv2 in lines/aug_options.recolour). x 0..255,
    (n, ..., 3, H, W). The compact HSV -> RGB form: channel n = v - v s max(0, min(k, 4 - k, 1)), k = (n + h/60) mod 6."""
    n, dt = x.shape[0], x.dtype
    shape = (n,) + (1,) * (x.dim() - 1)
    y = x / 255.0                                                           # 16-bit: hue steps of 0.25 deg
    mx, _ = y.max(-3, keepdim=True)
    mn, _ = y.min(-3, keepdim=True)
    d = mx - mn
    r, g, b = y.unbind(-3)
    r, g, b = r.unsqueeze(-3), g.unsqueeze(-3), b.unsqueeze(-3)
    safe = d + 1e-12
    h = torch.where(mx == r, ((g - b) / safe) % 6, torch.where(mx == g, (b - r) / safe + 2, (r - g) / safe + 4))
    h = torch.where(d > 1e-6, h, torch.zeros_like(h)) * 60.0
    s = torch.where(mx > 1e-6, d / (mx + 1e-12), torch.zeros_like(mx))
    del y, r, g, b, d, mn, safe
    h = (h + dh_deg.view(shape)) % 360
    v = (mx * v_scale.view(shape)).clamp(0, 1)
    out = []
    for c in (5.0, 3.0, 1.0):                                               # R, G, B
        k = (c + h / 60.0) % 6
        out.append(v - v * s * torch.clamp(torch.minimum(torch.minimum(k, 4 - k), torch.ones_like(k)), min=0))
    return (torch.cat(out, -3) * 255.0).to(dt)
