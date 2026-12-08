"""v5.1 at 3 % on its 5 training tracks, 3 laps each, keeping the car camera's pictures (drive_v6.py --save-frames),
then one MP4 made from those pictures only (nothing else from the screen): title card per track + the drive.
    py -3.13 project/v6/research/v51_video_frames.py   -> livraison/docs/media/v51_3pct_circuits.mp4
"""
import os, subprocess, sys, json
import cv2
import numpy as np

DRIVER = r"C:\DonkeySim\driver"
CM = os.path.join(DRIVER, "project")
CK = os.path.join(DRIVER, "donkey-v5", "v5", "checkpoints", "v51.pt")
TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]
REL = "v6/roads/drive_logs/video_v51"
OUT = os.path.join(DRIVER, "livraison", "docs", "media", "v51_3pct_circuits.mp4")
os.makedirs(os.path.join(CM, REL), exist_ok=True)

res = {}
for t in TRACKS:
    r = subprocess.run([sys.executable, os.path.join(CM, "v6", "drive_v6.py"), "--ckpt", CK, "--scene", t, "--pct", "3",
                        "--runs", "1", "--laps", "3", "--save-frames", "3000", "--save", f"{REL}/{t}.npz"],
                       cwd=DRIVER, capture_output=True, text=True)
    s = [ln for ln in r.stdout.splitlines() if ln.startswith("SUMMARY ")]
    run = json.loads(s[-1][8:])["runs"][0] if s else None
    res[t] = run
    print(t, {k: run[k] for k in ("result", "laps_completed", "lap_times", "seconds_with_3plus_out")} if run else r.stderr[-500:], flush=True)

W, H, FPS = 384, 294, 20
vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H + 40))
for t in TRACKS:
    p = os.path.join(CM, REL, f"{t}_frames1.npz")
    if not os.path.exists(p):
        continue
    fr = np.load(p)["frames"]
    run = res.get(t) or {}
    laps = " / ".join(f"{x:.2f} s" for x in run.get("lap_times", []))
    card = np.zeros((H + 40, W, 3), np.uint8)
    cv2.putText(card, "v5.1, consigne 3 %", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(card, t, (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 120), 2)
    cv2.putText(card, "tours : " + laps, (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    for _ in range(int(2 * FPS)):
        vw.write(card)
    for f in fr:
        img = np.zeros((H + 40, W, 3), np.uint8)
        img[:H] = f[:, :, ::-1]                                       # RGB -> BGR
        cv2.putText(img, f"v5.1 | 3 % | {t} | camera du vehicule", (8, H + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        vw.write(img)
vw.release()
print("video:", OUT, round(os.path.getsize(OUT) / 1e6, 1), "MB")
