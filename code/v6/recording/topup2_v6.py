"""Upload the 58 fast top-up sessions that never reached Kaggle (found 2026-12-04 by the v6 builder): topup_v6.upload()
zipped the top-up at 13:39 on 2026-12-03 while the top-up recording still ran until 13:41, so the sessions that ended
after the zip was made (roads mix54 .. warren4) were never uploaded. One of them (mix54/smooth3/fast_001) was cut in
the middle: its first 6 pictures went into donkey-v6-topup and were removed locally; they were downloaded back from
there (2026-12-04) so the session is whole again.
Dataset: <kaggle-user>/donkey-v6-topup2, the same folder layout as every v6 dataset (<road>/<expert>/<session>/
{frames.csv, session.json, images/}). Local pictures are KEPT. Recorded in recordings_v6/_uploaded.json as "_topup2"
with its session list.
    py -3.13 project/recording/topup2_v6.py project/v6/train/topup_not_uploaded.json
"""
import json, os, shutil, subprocess, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(HERE)
ROOT = os.path.join(CM, "recordings_v6")
OWNER, SLUG = "<kaggle-user>", "donkey-v6-topup2"
CFG = os.path.expanduser("~/.kaggle_team")
TEAM = ["<kaggle-user>", "<kaggle-user>", "<kaggle-user>", "<kaggle-user>"]     # as night_v6.TEAM


def kag(*a, timeout=3600):
    r = subprocess.run(["kaggle", *a], capture_output=True, text=True, errors="replace", timeout=timeout,
                       env=dict(os.environ, KAGGLE_CONFIG_DIR=CFG))
    return r.returncode, r.stdout + r.stderr


def main():
    sessions = json.load(open(sys.argv[1]))
    stage = os.path.join(ROOT, "_upload", "topup2")
    shutil.rmtree(stage, ignore_errors=True); os.makedirs(stage)
    files, local = [], 0
    import pandas as pd
    for s in sessions:
        d = pd.read_csv(os.path.join(ROOT, s, "frames.csv"))
        need = [os.path.join(ROOT, s, "frames.csv"), os.path.join(ROOT, s, "session.json")] + \
               [os.path.join(ROOT, s, "images", i) for i in d.image]
        miss = [p for p in need if not os.path.exists(p)]
        if miss:
            sys.exit(f"{s}: {len(miss)} files missing, e.g. {miss[0]}: nothing uploaded")
        files += need
    with zipfile.ZipFile(os.path.join(stage, "v6_topup2.zip"), "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in files:
            z.write(p, os.path.relpath(p, ROOT)); local += os.path.getsize(p)
    print(f"{len(sessions)} sessions, {len(files)} files, {local / 1e6:.0f} MB", flush=True)
    meta = dict(title=SLUG, id=f"{OWNER}/{SLUG}", licenses=[{"name": "other"}], isPrivate=True,
                collaborators=[{"username": u, "role": "writer"} for u in TEAM if u != OWNER])
    json.dump(meta, open(os.path.join(stage, "dataset-metadata.json"), "w"))
    rc, out = kag("datasets", "create", "-p", stage, "-q")
    print("create:", out.strip()[-300:], flush=True)
    t0, st = time.time(), ""
    while time.time() - t0 < 3 * 3600 and "ready" not in st:
        _, st = kag("datasets", "status", f"{OWNER}/{SLUG}", timeout=120)
        if "ready" not in st:
            time.sleep(30)
    print("status:", st.strip(), flush=True)
    _, out = kag("datasets", "metadata", f"{OWNER}/{SLUG}", "--update", "-p", stage, timeout=300)
    print("collaborators:", out.strip()[-200:], flush=True)
    _, out = kag("datasets", "list", "--user", OWNER, "-s", SLUG, "--csv", timeout=300)
    print(out.strip()[-400:], flush=True)
    u = json.load(open(os.path.join(ROOT, "_uploaded.json")))
    u["_topup2"] = dict(owner=OWNER, slug=SLUG, bytes=local, sessions=sessions, pictures_removed_locally=0,
                        t=time.strftime("%Y-%m-%d %H:%M:%S"),
                        note="the 58 top-up sessions recorded after donkey-v6-topup was zipped (2026-12-03)")
    json.dump(u, open(os.path.join(ROOT, "_uploaded.json"), "w"), indent=1)
    shutil.rmtree(stage, ignore_errors=True)
    print("recorded in _uploaded.json as _topup2", flush=True)


if __name__ == "__main__":
    main()
