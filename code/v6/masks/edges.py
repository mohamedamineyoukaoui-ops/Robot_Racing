"""Edge-based measure of a line mask against the picture (2026-12-04): for every row of a predicted white line
(one band), the paint's own left edge = strongest rise in brightness within +-R px of the band's left edge, its
right edge = strongest fall near the band's right edge (smoothed grey, 1 px). Counted only where both edges are
clear (|gradient| >= G). -> per row: centre error and width error (px)."""
import numpy as np, cv2
R, G = 6, 6.0


def edge_rows(grey, cls, c, rows=None):
    gs = cv2.GaussianBlur(grey, (0, 0), 0.8)
    gx = np.zeros_like(gs); gx[:, 1:-1] = 0.5 * (gs[:, 2:] - gs[:, :-2])
    out = []
    for y in (rows if rows is not None else range(cls.shape[0])):
        cols = np.flatnonzero(cls[y] == c)
        if len(cols) < 2 or cols.max() - cols.min() + 1 != len(cols):
            continue
        a, b = cols[0], cols[-1]
        if a - R < 1 or b + R > grey.shape[1] - 2:
            continue
        lo = np.arange(a - R, min(a + R, b) + 1)                      # left edge: a rise
        hi = np.arange(max(b - R, a), b + R + 1)                      # right edge: a fall
        el, er = lo[np.argmax(gx[y, lo])], hi[np.argmin(gx[y, hi])]
        if gx[y, el] < G or -gx[y, er] < G or er <= el:
            continue
        # edge = between the two pixels with the steepest change: + 0.5 to compare with the band's outer pixel edges
        out.append((y, 0.5 * (el + er) - 0.5 * (a + b), (er - el) - (b - a), b - a + 1))
    return out
