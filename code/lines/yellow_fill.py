"""Yellow-line removal (docs/v4/v4_image_pipeline.md, section 7), on its own so loader worker processes can use it
without importing the camera model, the expert and its solver. detect.py re-exports it unchanged."""
import cv2
import numpy as np


def remove_yellow(rgb, mask, avoid=None):
    """Replace the masked pixels with real road texture from beside them: each masked run of a row is filled with the
    pixels just left (or right) of it, then the edge is blended over 1 px. No smudge: the texture is real."""
    out = rgb.copy()
    h, w = mask.shape
    bad = mask if avoid is None else (mask | avoid)                       # never copy from paint (yellow or white)
    for r in np.flatnonzero(mask.any(1)):
        row, brow = mask[r], bad[r]
        idx = np.flatnonzero(row)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        for run in runs:
            a, b = run[0], run[-1] + 1
            n = b - a
            if a - n - 2 >= 0 and not brow[a - n - 2:a - 2].any():         # texture from the left
                out[r, a:b] = rgb[r, a - n - 2:a - 2]
            elif b + n + 2 <= w and not brow[b + 2:b + n + 2].any():        # ... or from the right
                out[r, a:b] = rgb[r, b + 2:b + n + 2]
            else:                                                           # no clean neighbour: average of the
                ok = ~brow                                                  # row's road pixels
                out[r, a:b] = rgb[r, ok].mean(0) if ok.any() else rgb[r, a:b]
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    if avoid is not None:
        alpha[avoid & ~mask] = 0                                            # the edge blend never touches white paint
    alpha = alpha[..., None]
    return (alpha * out + (1 - alpha) * rgb).astype(np.uint8)
