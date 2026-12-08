"""White (and yellow) painted-line detector from the image alone, with per-track settings.

A painted line is a THIN BRIGHT RIDGE: brighter than the road ON BOTH SIDES, at a distance equal to the line's
width at that row (the camera model gives it: ~2 px near the horizon, ~50 px at the bottom of the image).
  - channel: the darkest of R, G, B. High for white / cream lines; low for yellow, grass, beige or grey floors.
  - ridge contrast: pixel minus the BRIGHTER of its two side samples, best over 4 directions (lines at any angle).
    A sun patch or a shadow edge has a bright side -> rejected; a wall or the sky is bright on both sides ->
    rejected; fine texture is smoothed away first.
  - floor only: rows above the horizon (walls, signs, tents, sky) are ignored.
  - colour: white / cream = low saturation; yellow lines are found the same way in a "yellow-ness" channel.
All images are the CROPPED 294 x 384 ones (top 90 rows removed).
"""
import cv2
import numpy as np

import camera as K

DEFAULT = dict(
    horizon=76,          # first floor row (camera horizon ~ row 72 of the cropped image, + margin for pitch)
    line_w=0.06,         # painted line width (m): sets the side distance per row
    blur=1.5,            # smoothing (px) before the ridge test: removes texture grain
    contrast=40,         # min ridge contrast (grey levels) of the darkest channel
    rel=0.25,            # ... and at least this share of the side level (shade: low light, low contrast)
    sat_max=0.35,        # white / cream: (max - min) / max below this
    min_area=12,         # drop specks smaller than this (px)
    min_len=2.5,         # a piece must be at least this many line widths long (at its row) ...
    min_elong=2.0,       # ... and this many times longer than wide
    pre=None,            # transform before detecting: None, "clahe" (local contrast), "sharpen" (unsharp mask), or both
    clahe_clip=3.0,      # CLAHE strength
    sharpen=1.5,         # unsharp-mask amount (blur radius 4 px)
    guide_factor=0.6,    # inside the geometry search band: contrast and relative thresholds x this
    guide_sat=0.45,      # ... saturation limit there (lines in shade are blue-grey)
    guide_len=2.5,       # ... the same shape test as outside: long ...
    guide_elong=3.0,     # ... and clearly elongated (blobs of texture or sun specks are not)
    green_max=None,      # grass tracks: reject pixels whose green exceeds both red and blue by more than this
    red_max=None,        # cones: reject pixels whose red exceeds both green and blue by more than this
    y_contrast=45,       # yellow ridge contrast in the yellow-ness channel
    y_line_w=None,       # yellow line width for the ridge test (m); None = line_w
    y_channel="yellow",  # "yellow": min(R, G) - B; "sat": saturation (warehouse: dashes and floor are both yellowish)
    y_rg_max=None,       # reject pixels with R - G above this (orange / red cones)
    y_min_len=1.2,       # yellow dashes are short: looser shape test than white lines
    y_min_elong=1.5,
    y_sat_min=0.35,      # yellow must be clearly saturated: cream / blue-grey white lines are below this
    y_grow=0.33,
    y_avoid_whiteish=False,   # warehouse: also never touch / copy from anything that LOOKS like white paint
    y_skip_geometry_off=False,  # warehouse: no removal in frames where the geometry band misses the white lines         # removal mask grown by this share of the line width (blurred tracks: more)
)
TRACKS = {                                   # tune.py (F1 vs the geometry referee); warehouse by eye
    "roboracingleague_1": dict(contrast=45, rel=0.2, blur=0.8, sat_max=0.45),   # very bright lines, grainy floor
    "generated_track": dict(contrast=20, rel=0.1, blur=0.8, sat_max=0.30, green_max=4),  # lines in tree shade
    "warren": dict(contrast=28, rel=0.3, blur=1.2, sat_max=0.45, red_max=30, y_contrast=30, y_line_w=[0.06, 0.14], y_rg_max=40),        # cones: reddish
    "warehouse": dict(contrast=30, rel=0.15, blur=1.2, sat_max=0.45, line_w=0.12, pre="sharpen", y_contrast=28, y_line_w=[0.06, 0.2], y_grow=0.6,
                      y_avoid_whiteish=True, y_skip_geometry_off=True),  # blurred cream lines: see as wider + sharpen
    "mini_monaco": dict(contrast=36, rel=0.2, blur=0.8, sat_max=0.45),
}
_side = {}


def params(scene):
    return dict(DEFAULT, **TRACKS.get(scene, {}))


def side_distance(line_w):
    """Per cropped row: the line's width in px there (from the camera model) + 2, at least 3 px."""
    if line_w not in _side:
        c = K.CAM
        f = (K.SIZE / 2) / np.tan(np.radians(c["fov"] / 2))
        v = np.arange(K.CROP, K.SIZE) + 0.5
        phi = np.radians(c["tilt"]) + np.arctan((v - c["cy"]) / f)      # ray angle below horizontal
        dist = c["h"] / np.maximum(np.sin(phi), 1e-3)                     # range to the ground along the ray
        z = dist * np.cos(np.arctan((v - c["cy"]) / f))                   # depth along the optical axis
        w = f * line_w / np.maximum(z, 1e-3)
        w[phi <= 0.01] = 0                                                # above the horizon
        _side[line_w] = np.clip(np.round(w + 2), 3, 80).astype(int)
    return _side[line_w]


def ridge(ch, d_rows):
    """Ridge contrast: ch minus the brighter side sample, max over 4 directions; side distance per row."""
    h, w = ch.shape
    best = np.full((h, w), -255.0, np.float32)
    pad = int(d_rows.max()) + 1
    p = cv2.copyMakeBorder(ch, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    rows = np.arange(h)[:, None] + pad
    cols = np.arange(w)[None, :] + pad
    d = d_rows[:, None]
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        k = np.where((dy == 1) & (dx != 0), np.round(d / np.sqrt(2)).astype(int), d)
        a = p[rows + dy * k, cols + dx * k]
        b = p[rows - dy * k, cols - dx * k]
        best = np.maximum(best, ch - np.maximum(a, b))
    return best


def _clean(m, min_area, d_rows=None, min_len=2.5, min_elong=2.0):
    """Drop specks, and (d_rows given) pieces that are not line-shaped: a painted line, even broken up by shade,
    is LONG compared with its width at that row and clearly elongated; sun patches and texture streaks are not."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    if d_rows is not None and n > 1:
        ys, xs = np.nonzero(lab)
        L = lab[ys, xs]
        cnt = np.bincount(L, minlength=n).astype(float) + 1e-9
        my, mx = np.bincount(L, ys, n) / cnt, np.bincount(L, xs, n) / cnt
        syy = np.bincount(L, ys * ys, n) / cnt - my ** 2
        sxx = np.bincount(L, xs * xs, n) / cnt - mx ** 2
        sxy = np.bincount(L, xs * ys, n) / cnt - mx * my
        tr, det = sxx + syy, sxx * syy - sxy ** 2
        l1 = tr / 2 + np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
        l2 = np.maximum(tr - l1, 1e-6)
        length, width = 4 * np.sqrt(l1), 4 * np.sqrt(l2)
        w_line = np.maximum(d_rows[np.clip(np.round(my).astype(int), 0, len(d_rows) - 1)] - 2, 1)
        keep &= (length >= np.maximum(min_len * w_line, 10)) & (length >= min_elong * width)
    return keep[lab]


def pretransform(mn, p):
    """Blurry tracks (warehouse): make the lines stand out before the ridge test, on the darkest-channel image."""
    pre = p["pre"] or ""
    if "sharpen" in pre:
        mn = np.clip(mn + p["sharpen"] * (mn - cv2.GaussianBlur(mn, (0, 0), 4)), 0, 255)
    if "clahe" in pre:
        cl = cv2.createCLAHE(clipLimit=p["clahe_clip"], tileGridSize=(4, 6))
        mn = cl.apply(np.clip(mn, 0, 255).astype(np.uint8)).astype(np.float32)
    return mn


def white(rgb, scene, debug=False):
    """rgb: (294, 384, 3) uint8 -> bool mask of white / cream line pixels."""
    p = params(scene)
    a = cv2.GaussianBlur(rgb, (0, 0), p["blur"]).astype(np.float32)
    mn, mx = a.min(2), a.max(2)
    sat = (mx - mn) / np.maximum(mx, 1)
    mn = pretransform(mn, p)
    r = ridge(mn, side_distance(p["line_w"]))
    side = mn - r                                                         # level of the brighter side
    m = (r > p["contrast"]) & (r > p["rel"] * side) & (sat < p["sat_max"])
    if p["green_max"] is not None:                                        # sunlit grass is green, a line is not
        m &= a[..., 1] - np.maximum(a[..., 0], a[..., 2]) <= p["green_max"]
    if p["red_max"] is not None:                                          # sunlit cones are red, a line is not
        m &= a[..., 0] - np.maximum(a[..., 1], a[..., 2]) <= p["red_max"]
    m[:p["horizon"]] = False
    m = _clean(m, p["min_area"], side_distance(p["line_w"]), p["min_len"], p["min_elong"])
    return (m, dict(ridge=r, sat=sat, mn=mn)) if debug else m


def yellow(rgb, scene):
    p = params(scene)
    a = cv2.GaussianBlur(rgb, (0, 0), p["blur"]).astype(np.float32)
    if p["y_channel"] == "sat":
        mx, mn = a.max(2), a.min(2)
        yl = 255 * (mx - mn) / np.maximum(mx, 1)
        yl = np.where((a[..., 0] >= a[..., 2]) & (a[..., 1] >= a[..., 2]), yl, 0)      # yellow side of the hue circle
    else:
        yl = np.clip(np.minimum(a[..., 0], a[..., 1]) - a[..., 2], 0, 255)
    widths = p["y_line_w"] or p["line_w"]
    widths = widths if isinstance(widths, (list, tuple)) else [widths]       # several widths: union (thin far
    m = np.zeros(yl.shape, bool)                                             # dashes AND wide blurred near ones)
    for yw in widths:
        m |= ridge(yl.astype(np.float32), side_distance(yw)) > p["y_contrast"]
    m &= a[..., 0] > 110
    mxc, mnc = a.max(2), a.min(2)
    m &= (mxc - mnc) / np.maximum(mxc, 1) > p["y_sat_min"]               # "really yellow", never a white line
    yw = min(widths)
    p = dict(p, min_len=p["y_min_len"], min_elong=p["y_min_elong"])
    if p["y_rg_max"] is not None:
        m &= a[..., 0] - a[..., 1] <= p["y_rg_max"]
    m[:p["horizon"]] = False
    return _clean(m, p["min_area"], side_distance(yw), p["min_len"], p["min_elong"])


def search_band(scene, ps):
    """Where the geometry says a white line is: the projected line strips, widened by a margin that grows toward the
    car (the projection is a few cm off there, which the 150 deg lens magnifies): ~3 px far, up to ~25 px near."""
    p = params(scene)
    band = K.line_mask(scene, ps, "white", width=0.04).astype(np.uint8)
    d = side_distance(p["line_w"])
    grow = np.clip(np.round(0.5 * (d - 2) + 3), 3, 25).astype(int)
    out = np.zeros_like(band)
    for g in np.unique(grow):
        rows = grow == g
        out[rows] = cv2.dilate(band, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))[rows]
    return out.astype(bool)


def white_guided(rgb, scene, ps, debug=False):
    """white() + fainter stripes accepted INSIDE the geometry search band (lines in shade, faint far lines, soft
    edges). Every pixel still comes from the image: still a ridge, still line-shaped, so the position is the image's
    own and a hidden line stays empty. ps: the car pose (camera.pose_at)."""
    p = params(scene)
    base, info = white(rgb, scene, debug=True)
    band = search_band(scene, ps)
    a = cv2.GaussianBlur(rgb, (0, 0), p["blur"]).astype(np.float32)
    mn, r, sat = info["mn"], info["ridge"], info["sat"]
    side = mn - r
    k = p["guide_factor"]
    m = band & (r > k * p["contrast"]) & (r > k * p["rel"] * side) & (sat < max(p["guide_sat"], p["sat_max"]))
    if p["red_max"] is not None:
        m &= a[..., 0] - np.maximum(a[..., 1], a[..., 2]) <= p["red_max"]
    m[:p["horizon"]] = False
    m = _clean(m & ~base, p["min_area"], side_distance(p["line_w"]), p["guide_len"], p["guide_elong"])
    out = base | m
    return (out, dict(base=base, added=m & ~base, band=band)) if debug else out


def _by_rows(mask, radius_rows, op):
    """Apply op(mask, r) with a radius that depends on the row (bands of rows sharing the same radius)."""
    out = np.zeros_like(mask)
    for r in np.unique(radius_rows):
        rows = radius_rows == r
        out[rows] = op(mask, int(r))[rows]
    return out


def smooth(mask, scene):
    """Fluid lines: close small gaps along a line, fill holes inside it, then round off jagged edges.
    Every amount scales with the line's width at that row, so far lines stay thin and near lines get smooth."""
    p = params(scene)
    w = np.maximum(side_distance(p["line_w"]) - 2, 1).astype(float)
    m = mask.astype(np.uint8)
    close_r = np.clip(np.round(0.35 * w), 1, 10).astype(int)
    m = _by_rows(m, close_r, lambda x, r: cv2.morphologyEx(
        x, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))))
    inv = (m == 0).astype(np.uint8)                                      # fill holes: background not reachable
    n, lab = cv2.connectedComponents(inv, connectivity=4)                 # from the image border
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    holes = (inv == 1) & ~np.isin(lab, border)
    m[holes] = 1
    sig = np.clip(0.2 * w, 0.6, 4.0)
    sig = np.round(sig * 2) / 2
    soft = _by_rows(m.astype(np.float32), sig, lambda x, s: cv2.GaussianBlur(x, (0, 0), s / 1.0 if s else 0.6))
    return soft > 0.5


def line_target(rgb, scene, ps, debug=False):
    """The white-line training target: guided detection, pieces that touch no geometry band removed (a painted
    line is always near one), then smoothed."""
    m, info = white_guided(rgb, scene, ps, debug=True)
    wide = cv2.dilate(info["band"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    near = np.bincount(lab[wide & m], minlength=n)
    size = np.bincount(lab.ravel(), minlength=n)
    # only FAR pieces are judged by the band: far away the geometry is accurate and stray patches live there; near the
    # car the detector is strong and the geometry weakest (and wrong where the track model is distorted: warehouse)
    ys = np.nonzero(lab)[0]
    rowsum = np.bincount(lab[lab > 0], ys, minlength=n)
    crow = np.clip(np.round(rowsum / np.maximum(size, 1)).astype(int), 0, len(side_distance(params(scene)["line_w"])) - 1)
    far = side_distance(params(scene)["line_w"])[crow] - 2 < 10
    keep = np.zeros(n, bool)
    keep[1:] = (near[1:] >= 0.3 * size[1:]) | ~far[1:]
    kept = keep[lab]
    out = smooth(kept, scene)
    return (out, dict(info, removed=m & ~kept, raw=m)) if debug else out


def yellow_mask(rgb, scene, ps, wt=None):
    """Yellow paint to remove: yellow() grown by y_grow x the line width (its soft edges), never touching the white
    line target (grown 2 px). Returns (mask, white) - pass white as `avoid` to remove_yellow.
    wt: the line target of this frame if already computed (same result, computed once)."""
    p = params(scene)
    if wt is None:
        wt = line_target(rgb, scene, ps)
    y = yellow(rgb, scene).astype(np.uint8)
    grow = np.clip(np.round(p["y_grow"] * side_distance(p["line_w"])), 2, 20).astype(int)
    y = _by_rows(y, grow, lambda x, r: cv2.dilate(x, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)))
    white = cv2.dilate(wt.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    band = search_band(scene, ps)
    avoid = white | band                                # second safety net: where the GEOMETRY says a white line is,
                                                        # detected or not: never removed, never copied from
    if p["y_avoid_whiteish"]:                           # third net (warehouse): whatever LOOKS like white paint
        a = rgb.astype(np.float32)
        mx, mn = a.max(2), a.min(2)
        wl = ((mn > 150) & ((mx - mn) / np.maximum(mx, 1) < 0.3)).astype(np.uint8)
        avoid |= cv2.dilate(wl, np.ones((7, 7), np.uint8)).astype(bool)
    if p["y_skip_geometry_off"]:                        # when in doubt, don't: the track model is distorted here
        if wt.sum() > 200 and (wt & band).sum() / wt.sum() < 0.5:
            return np.zeros_like(avoid), avoid
    return y.astype(bool) & ~avoid, avoid


from yellow_fill import remove_yellow  # noqa: E402,F401  (moved, unchanged)
