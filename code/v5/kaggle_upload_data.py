"""Upload the v5 recordings (recordings_v5/) to a Kaggle account (default key ~/.kaggle; another account:
KAGGLE_CONFIG_DIR + V5_UPLOAD_STATE + V5_UPLOAD_STAGE) as
PRIVATE datasets donkey-v5-data-NN, in parts of ~2 GB of finished sessions, while the recording goes on.
Each part: packed (zip, no compression), uploaded, its local zip deleted (needs ~2 GB of free disk).
Kaggle unzips it into recordings_v5/<track>/<expert>/<session>/{images/*.png, frames.csv, session.json}.
Resumable: logs/kaggle_parts_v5.json lists every uploaded session. Runs in Windows background mode (low CPU / disk
priority) so the recorders always come first.

    py -3.13 v5/kaggle_upload_data.py plan      # what would go now
    py -3.13 v5/kaggle_upload_data.py follow    # keep uploading finished sessions; ends after 40 min idle
    py -3.13 v5/kaggle_upload_data.py flush     # send everything finished now, then stop
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
REC = os.environ.get("V5_REC", os.path.join(CM, "recordings_v5"))
STAGE = os.path.join(CM, "upload_tmp_v5")
STATE = os.environ.get("V5_UPLOAD_STATE", os.path.join(CM, "logs", "kaggle_parts_v5.json"))   # one file per account
STAGE = os.environ.get("V5_UPLOAD_STAGE", STAGE)
PART_BYTES = 2.0e9
MIN_AGE_S = 120                                                          # a session finished at least 2 min ago


def background():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00100000)


def username():
    out = subprocess.run([sys.executable, "-m", "kaggle", "config", "view"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "username" in line:
            return line.split(":", 1)[1].strip()
    raise RuntimeError("no Kaggle username")


def finished_sessions(done):
    """(rel path, bytes) of complete sessions not uploaded yet, oldest first"""
    out = []
    if not os.path.isdir(REC):
        return out
    for t in sorted(os.listdir(REC)):
        tp = os.path.join(REC, t)
        if not os.path.isdir(tp) or t.startswith("_"):
            continue
        for e in sorted(os.listdir(tp)):
            ep = os.path.join(tp, e)
            if not os.path.isdir(ep) or e.startswith("_"):
                continue
            for s in sorted(os.listdir(ep)):
                sp = os.path.join(ep, s)
                rel = f"{t}/{e}/{s}"
                j = os.path.join(sp, "session.json")
                if rel in done or not os.path.exists(j) or time.time() - os.path.getmtime(j) < MIN_AGE_S:
                    continue
                try:
                    if not json.load(open(j)).get("complete"):
                        continue
                except ValueError:
                    continue
                b = sum(x.stat().st_size for x in os.scandir(os.path.join(sp, "images"))) + os.path.getsize(j)
                out.append((rel, b, os.path.getmtime(j)))
    return [(r, b) for r, b, _ in sorted(out, key=lambda x: x[2])]


def wait_for_disk(need):
    while shutil.disk_usage(CM).free < need + 3e9:                        # the recorders need their space first
        time.sleep(30)


def ready(ref, wait_s=900):
    t0 = time.time()
    while time.time() - t0 < wait_s:
        st = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "status", ref], capture_output=True,
                            text=True, encoding="utf-8", errors="replace").stdout.strip().lower()
        if st.endswith("ready"):
            return True
        time.sleep(30)
    return False


def upload(k, part, user):
    slug = f"donkey-v5-data-{k:02d}"
    wait_for_disk(sum(b for _, b in part))
    shutil.rmtree(STAGE, ignore_errors=True)
    os.makedirs(STAGE)
    z = os.path.join(STAGE, f"part{k:02d}.zip")
    t0 = time.time()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        for rel, _ in part:
            sp = os.path.join(REC, *rel.split("/"))
            for name in ("frames.csv", "session.json"):
                if os.path.exists(os.path.join(sp, name)):
                    zf.write(os.path.join(sp, name), f"recordings_v5/{rel}/{name}")
            for e in sorted(os.scandir(os.path.join(sp, "images")), key=lambda e: e.name):
                zf.write(e.path, f"recordings_v5/{rel}/images/{e.name}")
    json.dump({"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]},
              open(os.path.join(STAGE, "dataset-metadata.json"), "w"))
    size = os.path.getsize(z)
    t1 = time.time()
    exists = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "files", f"{user}/{slug}"], capture_output=True,
                            text=True, encoding="utf-8", errors="replace").returncode == 0
    cmd = ["datasets", "version", "-m", "re-upload"] if exists else ["datasets", "create"]   # a half-finished earlier
    r = subprocess.run([sys.executable, "-m", "kaggle", *cmd, "-p", STAGE, "--dir-mode", "skip"],  # upload: new version
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    t2 = time.time()
    ok = r.returncode == 0 and "error" not in (r.stdout + r.stderr).lower() and ready(f"{user}/{slug}")
    shutil.rmtree(STAGE, ignore_errors=True)
    return dict(part=k, slug=slug, sessions=[rel for rel, _ in part], bytes=size, zip_s=round(t1 - t0),
                upload_s=round(t2 - t1), mbit_s=round(size * 8 / 1e6 / max(t2 - t1, 1), 1), ok=ok,
                out=(r.stdout + r.stderr)[-300:])


def main():
    background()
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    done = {s for p in state.values() if p.get("ok") for s in p["sessions"]}
    if sys.argv[1] == "plan":
        ses = finished_sessions(done)
        print(f"{len(ses)} finished sessions not uploaded, {sum(b for _, b in ses) / 1e9:.2f} GB")
        return
    user = username()
    idle_since = time.time()
    while True:
        ses = finished_sessions(done)
        total = sum(b for _, b in ses)
        flush = time.time() - idle_since > 20 * 60 or sys.argv[1] == "flush"   # nothing new for 20 min: send the rest
        if ses and (total >= PART_BYTES or flush):
            part, size = [], 0
            for rel, b in ses:
                if part and size + b > PART_BYTES:
                    break
                part.append((rel, b)); size += b
            k = max([int(x) for x in state] + [0]) + 1
            info = upload(k, part, user)
            state[str(k)] = info
            json.dump(state, open(STATE, "w"), indent=1)
            print(time.strftime("%H:%M ") + f"part {k:02d}: {'OK' if info['ok'] else 'FAILED'} {len(part)} sessions "
                  f"{info['bytes'] / 1e9:.2f} GB, zip {info['zip_s']} s, upload {info['upload_s']} s", flush=True)
            if not info["ok"]:
                print(info["out"], flush=True)
                time.sleep(300)
                continue
            done |= set(info["sessions"])
            idle_since = time.time()
            continue
        if not ses and sys.argv[1] == "flush":
            print(time.strftime("%H:%M ") + "UPLOAD DONE (flush)", flush=True)
            return
        if not ses and time.time() - idle_since > 40 * 60:
            print(time.strftime("%H:%M ") + "UPLOAD DONE (40 min without new sessions)", flush=True)
            return
        if ses:
            pass
        else:
            idle_since = min(idle_since, time.time())
        time.sleep(60)


if __name__ == "__main__":
    main()
