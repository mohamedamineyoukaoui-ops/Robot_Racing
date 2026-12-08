"""Mean attention maps of the summary token from an attention_video.py run (v5/videos/<name>_maps.npz), on a black
background. Each frame's attention sums to 100 % over the 800 image patches, so a mean is the average share of attention
each patch gets. The road is drawn from the REAL pictures of the same frames: the white-line target (lines/detect.py,
as used for training) and the yellow line, averaged over the frames of each map (brighter = a line was there more
often) - nothing synthetic.

    py -3.13 v5/mean_map.py v51_p3 "v5.1 at 3 %"
-> v5/videos/<name>_mean_attention_black.png      all frames, black, with colour bars (raw % per patch)
   v5/videos/<name>_mean_attention.png            all frames, attention only (same style as the maps with lines)
   v5/videos/<name>_mean_attention_synthetic_lines.png   all frames, with a SYNTHETIC straight road drawn in
   v5/videos/<name>_mean_attention_real_lines.png all frames, with the real line density
   v5/videos/<name>_by_situation.png              straights / left bends / right bends / braking / full throttle
   v5/videos/<name>_by_track.png                  each track
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
H, W, GH, GW = 294, 384, 25, 32
name = sys.argv[1] if len(sys.argv) > 1 else "v51_p3"
label = sys.argv[2] if len(sys.argv) > 2 else name
z = np.load(os.path.join(HERE, "videos", f"{name}_maps.npz"))
tracks = [k for k in z.files if "__" not in k]
att = np.concatenate([z[t] for t in tracks], 0) * 100                   # (frames, 2, 25, 32), % per patch
track_of = np.concatenate([[t] * len(z[t]) for t in tracks])
has_lines = all(f"{t}__white" in z.files for t in tracks)
if has_lines:
    unpack = lambda a: np.unpackbits(a, axis=1)[:, :H * W].reshape(len(a), H, W).astype(np.float32)
    white = np.concatenate([unpack(z[f"{t}__white"]) for t in tracks], 0)
    yellow = np.concatenate([unpack(z[f"{t}__yellow"]) for t in tracks], 0)
    meta = np.concatenate([z[f"{t}__meta"] for t in tracks], 0)         # kappa 1 m ahead (+ left), steer, pedal, v, s
n = len(att)


def strength(d, floor=0.30, power=2.0):
    """line density (share of frames) -> brightness 0..1: below `floor` x the peak nothing, then rising steeply"""
    d = d / max(d.max(), 1e-6)
    return np.clip((d - floor) / (1 - floor), 0, 1) ** power


def panel(ax, sel, layer, title, lines=True, vmax=None):
    """the real lines as a dim base (their true average density), the attention on top (alpha grows with it)"""
    import cv2
    m = att[sel, layer].mean(0)
    vmax = vmax or m.max()
    base = np.zeros((H, W, 3), np.float32)
    if lines and has_lines:
        wd = white[sel].mean(0)                                          # share of these frames with a white line there
        yd = yellow[sel].mean(0)
        # where a line was rarely: dropped (below 30 % of the most frequent spot), the rest steeply graded, so the
        # places the lines were most often dominate
        base += strength(wd)[..., None] * 0.70 * np.array([1.0, 1.0, 1.0])
        base += strength(yd)[..., None] * 0.50 * np.array([1.0, 0.85, 0.25])
    a = cv2.resize(np.clip(m / vmax, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    col = plt.get_cmap("inferno")(0.25 + 0.75 * a)[..., :3]
    alpha = (a ** 0.8)[..., None]
    img = np.clip(base * (1 - alpha) + col * alpha, 0, 1)
    ax.imshow(img, extent=(0, W, H, 0))
    ax.set_facecolor("black")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#444444")
    r, c = np.unravel_index(m.argmax(), m.shape)
    ax.set_title(title, color="white", fontsize=10)
    ax.text(4, H - 6, f"peak {m.max():.1f} % (row {r + 1}, col {c + 1})", color="#bbbbbb", fontsize=7.5)
    return m.max()


def save(fig, path):
    try:
        fig.savefig(path, dpi=105, facecolor="black")
        print("->", path, flush=True)
    except OSError:                                                      # open in a viewer (locked): left as it is
        print("kept (file in use):", path, flush=True)
    plt.close(fig)


def colorbar_note(fig):
    fig.text(0.5, 0.01, "colour = share of the summary token's attention per patch (each panel scaled to its own peak); "
             "grey / yellow = where the painted lines really were in these frames (average of the detected lines, from the pictures)",
             color="#aaaaaa", ha="center", fontsize=9)


# 1-2: all frames, without and with the real lines
for lines, suffix in ((False, "mean_attention"), (True, "mean_attention_real_lines")):
    if lines and not has_lines:
        continue
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), facecolor="black")
    for li in (0, 1):
        panel(axs[li], np.ones(n, bool), li, f"attention layer {li + 1}", lines=lines)
    fig.suptitle(f"{label}: mean attention over all {n} frames of {len(tracks)} flying laps ({', '.join(tracks)})",
                 color="white", fontsize=12)
    colorbar_note(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, os.path.join(HERE, "videos", f"{name}_{suffix}.png"))

# 0: the first style: black, both layers with colour bars (the raw share in %)
fig, axs = plt.subplots(1, 2, figsize=(15, 6.4), facecolor="black")
mean = att.mean(0)
for li, ax in enumerate(axs):
    m = mean[li]
    im = ax.imshow(m, cmap="inferno", vmin=0, vmax=m.max(), extent=(0, W, H, 0), interpolation="bicubic")
    ax.set_facecolor("black")
    ax.set_title(f"attention layer {li + 1}", color="white", fontsize=13)
    ax.tick_params(colors="#888888", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#444444")
    r, c = np.unravel_index(m.argmax(), m.shape)
    top = np.sort(m.ravel())[::-1]
    ax.set_xlabel(f"peak {top[0]:.2f} % at row {r + 1}/25, column {c + 1}/32;  top 10 patches hold {top[:10].sum():.0f} %",
                  color="#cccccc", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("% of attention per patch", color="white")
    cb.ax.tick_params(colors="white")
fig.suptitle(f"{label}: mean attention of the summary token over all {n} frames of {len(tracks)} flying laps "
             f"({', '.join(tracks)})", color="white", fontsize=12)
fig.tight_layout()
save(fig, os.path.join(HERE, "videos", f"{name}_mean_attention_black.png"))

# 0b: the same with SYNTHETIC lines (an idealised straight road, car centred, lines at +-0.5 m, projected with the fitted
# camera model, lines/camera.py): only to help imagine the road; the real-line maps below use the real pictures
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lines"))
import camera as K                                                       # noqa: E402
cam = dict(K.CAM, yaw=0.0, lat=0.0)
ahead = np.linspace(0.05, 8.0, 400)
proj = {}
for side in (0.5, -0.5):
    u, v, _ = K.project(np.stack([ahead, np.full_like(ahead, side)], 1), (0.0, 0.0, 0.0, 0.0, 0.0), cam=cam, max_dist=50)
    proj[side] = (u, v - K.CROP)
marks = {}
for d in (0.5, 1.0, 2.0, 4.0):
    u, v, _ = K.project(np.array([[d, -0.5], [d, 0.5]]), (0.0, 0.0, 0.0, 0.0, 0.0), cam=cam, max_dist=50)
    marks[d] = (u, v - K.CROP)
fig, axs = plt.subplots(1, 2, figsize=(15, 6.4), facecolor="black")
for li, ax in enumerate(axs):
    m = mean[li]
    im = ax.imshow(m, cmap="inferno", vmin=0, vmax=m.max(), extent=(0, W, H, 0), interpolation="bicubic")
    for side, (u, v) in proj.items():
        ok = (u > -50) & (u < W + 50) & (v > 0)
        ax.plot(u[ok], v[ok], color="white", lw=2.2, alpha=0.55, solid_capstyle="round")
    for d, (u, v) in marks.items():
        ax.plot(u, v, color="white", lw=0.8, alpha=0.35, ls=":")
        ax.text(u[0] + 8, v[0], f"{d:g} m", color="white", alpha=0.7, fontsize=8, va="center")
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_facecolor("black")
    ax.set_title(f"attention layer {li + 1}", color="white", fontsize=13)
    ax.tick_params(colors="#888888", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#444444")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("% of attention per patch", color="white")
    cb.ax.tick_params(colors="white")
    ax.set_xlabel("synthetic lines: illustration only (a straight road, car centred, lines at ±0.5 m, through the fitted "
                  "camera model)", color="#aaaaaa", fontsize=9)
fig.suptitle(f"{label}: mean attention over all {n} frames, with a synthetic road drawn in", color="white", fontsize=12)
fig.tight_layout()
save(fig, os.path.join(HERE, "videos", f"{name}_mean_attention_synthetic_lines.png"))

if has_lines:
    k, pedal = meta[:, 0], meta[:, 2]
    groups = [("all frames", np.ones(n, bool)),
              ("straights\n|curvature 1 m ahead| < 0.15", np.abs(k) < 0.15),
              ("left bends\ncurvature 1 m ahead > 0.5", k > 0.5),
              ("right bends\ncurvature 1 m ahead < -0.5", k < -0.5),
              ("braking\npedal < -0.05", pedal < -0.05),
              ("full throttle\npedal > 0.95", pedal > 0.95)]
    # 3: by situation (all tracks together)
    fig, axs = plt.subplots(2, len(groups), figsize=(4.0 * len(groups), 7.4), facecolor="black")
    for j, (g, sel) in enumerate(groups):
        for li in (0, 1):
            panel(axs[li, j], sel, li, f"{g} ({sel.sum()} frames)" if li == 0 else f"layer 2")
    axs[0, 0].text(-30, H / 2, "layer 1", color="white", rotation=90, va="center", fontsize=11)
    axs[1, 0].text(-30, H / 2, "layer 2", color="white", rotation=90, va="center", fontsize=11)
    fig.suptitle(f"{label}: mean attention by situation, all 5 tracks (top: layer 1, bottom: layer 2)",
                 color="white", fontsize=13)
    colorbar_note(fig)
    fig.tight_layout(rect=(0.01, 0.03, 1, 0.96))
    save(fig, os.path.join(HERE, "videos", f"{name}_by_situation.png"))
    # 4: by track
    fig, axs = plt.subplots(2, len(tracks), figsize=(4.0 * len(tracks), 7.4), facecolor="black")
    for j, t in enumerate(tracks):
        sel = track_of == t
        for li in (0, 1):
            panel(axs[li, j], sel, li, f"{t} ({sel.sum()} frames)" if li == 0 else "layer 2")
    axs[0, 0].text(-30, H / 2, "layer 1", color="white", rotation=90, va="center", fontsize=11)
    axs[1, 0].text(-30, H / 2, "layer 2", color="white", rotation=90, va="center", fontsize=11)
    fig.suptitle(f"{label}: mean attention by track, one flying lap each (top: layer 1, bottom: layer 2)",
                 color="white", fontsize=13)
    colorbar_note(fig)
    fig.tight_layout(rect=(0.01, 0.03, 1, 0.96))
    save(fig, os.path.join(HERE, "videos", f"{name}_by_track.png"))
