"""Shared by the v5.1 studies explain_swap / _autopsy / _scene / _occlude / _heads / _identity
(donkey-v5/docs/17_explainability.md): loading the model, the saved drives and the recorded track sessions, building the
8-picture inputs, and running the network with every intermediate stage visible."""
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)                                               # the repo root
DRIVER = CM
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(DRIVER, "expert"))
sys.path.insert(2, os.path.join(CM, "v6"))                               # drive_v6.py, ref_expert.py of the v6 project (drives only)
import settings as C  # noqa: E402
import model as M  # noqa: E402

CKPT_REL = os.path.join("v5", "checkpoints", "v51.pt")                    # v5.1 = best_val_e033, relative to the repo root
CKPT = os.path.join(CM, CKPT_REL)
RUNS = os.path.join(CM, "v6", "roads", "explain_runs")                   # the drives made by explain_swap / _scene
OUT = os.path.join(CM, "docs", "results", "studies")                    # tables
IMG = os.path.join(CM, "docs", "img")                                    # figures
TRACKS = C.TRACKS
GEO = json.load(open(os.path.join(DRIVER, "simdata", "geometry.json"), encoding="utf-8-sig"))
GH, GW = C.GRID
PCT = 6.0
ROADS = ["rrl", "gtrack", "warehouse", "monaco", "chain1", "monaco2", "warren", "mix1", "mix2", "mix3", "mix4",
         "mix5", "mix13", "mix19"]                                       # the 14 roads of the gen-4 test (2026-11-28)
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
THREADS = max(4, (os.cpu_count() or 8) - 2)                              # picture reading runs on every core
_pool = ThreadPoolExecutor(THREADS)


def short(road):
    return road.replace("loop_v6_", "")


# ---------------------------------------------------------------- the simulator
def sim_listening(port):
    """is a simulator listening on the port? (read from netstat: connecting would create a car)"""
    out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, errors="replace").stdout
    return any(len(p) > 3 and p[1].endswith(f":{port}") and p[2].endswith(":0")       # remote :0 = listening
               for p in (ln.split() for ln in out.splitlines()))


def drive(road, save_rel, port, swap="none", look_file=None, max_frames=1500, timeout=300):
    """one 1-lap drive of v5.1 at 6 % through v6/drive_v6.py, every picture kept -> its SUMMARY dict.
    save_rel: .npz path relative to project/ (pictures: <save>_frames1.npz). The .json next to it is written only
    when the drive completed, so an interrupted drive is made again."""
    if not sim_listening(port):
        raise SystemExit(f"no simulator is listening on port {port}")
    cmd = [sys.executable, os.path.join(CM, "v6", "drive_v6.py"), "--ckpt", CKPT_REL, "--scene", f"loop_v6_{road}",
           "--pct", str(PCT), "--runs", "1", "--laps", "1", "--port", str(port), "--ref-expert", "--swap", swap,
           "--save", save_rel, "--save-frames", str(max_frames)]
    if look_file:
        cmd += ["--look-file", look_file]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
    for ln in p.stdout.splitlines():
        if ln.startswith("SUMMARY "):
            summary = json.loads(ln[8:])
            if not summary["runs"] or summary["runs"][0]["result"] == "simulator closed":
                break
            with open(os.path.join(CM, save_rel.replace(".npz", ".json")), "w") as f:
                json.dump(summary, f, indent=1)
            return summary
    raise SystemExit(f"drive failed ({road}, swap {swap}):\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}")


# ---------------------------------------------------------------- saved drives
def load_run(path):
    """a trace npz written by drive_v6 (+ its _frames1.npz if there) -> dict(road, tag, d = {column: values}, frames, t)"""
    z = np.load(path)
    a, cols = z["run1"], [str(c) for c in z["cols"]]
    name = os.path.basename(path)[:-4]
    if "__" in name:                                                     # explain_runs: <road>__<tag>.npz
        road, tag = name.split("__", 1)
    else:                                                                # older: v51_<road>[_cap<c>].npz
        road, tag = name[4:].split("_cap")[0], "old"
    hw = float(GEO[f"loop_v6_{road}"]["half_width"])
    run = dict(path=path, road=road, tag=tag, hw=hw, length=float(z["length"]),
               d={c: a[:, i] for i, c in enumerate(cols)})
    fp = path.replace(".npz", "_frames1.npz")
    if os.path.exists(fp):
        f = np.load(fp)
        frames, t = f["frames"], f["t"]                                  # read once (each f[...] re-reads the file)
        n = min(len(t), len(a))                                          # frame i = trace row i
        run["frames"], run["t"] = frames[:n], t[:n] - t[0]
        run["d"] = {c: v[:n] for c, v in run["d"].items()}
    return run


def run_paths(*folders, need_frames=True):
    """trace files under the given folders (default: explain_runs/swap, /scene and the older traces_motion)"""
    folders = folders or (os.path.join(RUNS, "swap"), os.path.join(RUNS, "scene"),
                          os.path.join(CM, "v6", "roads", "traces_motion"))
    out = []
    for f in folders:
        for p in sorted(glob.glob(os.path.join(f, "*.npz"))):
            if p.endswith("_frames1.npz"):
                continue
            if not need_frames or os.path.exists(p.replace(".npz", "_frames1.npz")):
                out.append(p)
    return out


def on_road(run, margin=0.3, v_min=1.0):
    """frames worth scoring: moving and on / near the road"""
    d = run["d"]
    return (d["speed"] >= v_min) & (np.abs(d["n"]) <= run["hw"] + margin)


def tel_pose(run, i):
    """frame i's pose for lines_v6.pose_from_tel (None for traces older than 2026-11-29: no pose saved)"""
    d = run["d"]
    if "x" not in d:
        return None
    return dict(pos_x=d["x"][i], pos_z=d["y"][i], yaw=d["yaw"][i], pitch=d["pitch"][i], roll=d["roll"][i])


# ---------------------------------------------------------------- recorded track sessions
def track_sessions(track, kind=None):
    """session folders of recordings_v5/<track> (any depth) that have frames.csv; kind = "dagger", "clean", ... """
    out = []
    for f in sorted(glob.glob(os.path.join(CM, "recordings_v5", track, "**", "frames.csv"), recursive=True)):
        s = os.path.dirname(f)
        if kind is None or os.path.basename(s).startswith(kind + "_"):
            out.append(s)
    return out


def read_picture(session, image):
    return cv2.imread(os.path.join(session, "images", image))[C.CROP_TOP:, :, ::-1].copy()


def read_pictures(session, images):
    """several pictures of one session, read in parallel (PNG decoding releases Python's lock)"""
    return list(_pool.map(lambda i: read_picture(session, i), images))


def iter_runs(paths, ahead=4):
    """load_run over many drives, `ahead` files being unpacked in the background (memory: about ahead x 150 MB)"""
    with ThreadPoolExecutor(ahead) as ex:
        for j in range(0, len(paths), ahead):
            yield from ex.map(load_run, paths[j:j + ahead])


def paint(track):
    return GEO[track].get("paint") or GEO[track]["half_width"]


# ---------------------------------------------------------------- the 8-picture input
def history(ts, i):
    """the frame indices of the 8 pictures at frame i, picked as in the drive loop (nearest by time, 0.05 s apart)"""
    lo = max(0, i - 15)
    return [lo + int(np.argmin(np.abs(ts[lo:i + 1] - (ts[i] - g * C.FRAME_DT)))) for g in C.FRAME_GAPS]


def stack(frames8):
    """8 pictures (H, W, 3) RGB -> (24, H, W) uint8"""
    return np.concatenate([f.transpose(2, 0, 1) for f in frames8], 0)


# ---------------------------------------------------------------- the network
class Model:
    def __init__(self, ckpt=CKPT):
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        self.net = M.Net(split=True).to(dev).eval()
        self.net.load_state_dict(ck["model"])
        d, s = ck["stats"]["drive"], ck["stats"]["shared"]
        self.d_mean, self.d_std = float(d[0][2]), float(d[1][2])          # plan_speed
        self.s_mean = torch.tensor(s[0], device=dev, dtype=torch.float32)
        self.s_std = torch.tensor(s[1], device=dev, dtype=torch.float32)
        self.cols = list(s[2])

    @torch.no_grad()
    def stages(self, x, pct=PCT, cnn_pool=None):
        """x: (B, 24, H, W) uint8 tensor -> (outputs, features): Net.forward written out, keeping every stage.
        cnn_pool = (h, w): also keep every conv layer's output average-pooled to that grid, flattened"""
        net = self.net
        x = (x.float() / 255.0 - net.pix_mean) / net.pix_std
        feats = {}
        y = x[:, :3]
        b = net.backbone
        for k, (conv, norm, res) in enumerate(zip(b.convs, b.norms, b.res)):
            z = norm(conv(y))
            y = b.act(y + z if res else z)
            if cnn_pool:
                feats[f"conv{k + 1}"] = torch.nn.functional.adaptive_avg_pool2d(y, cnn_pool).flatten(1)
        tok = y.flatten(2).transpose(1, 2)
        feats["cnn_grid"] = torch.nn.functional.adaptive_avg_pool2d(y, (5, 8)).flatten(1)
        pos = torch.cat([net.pos_row.expand(GH, GW, -1), net.pos_col.expand(GH, GW, -1)], -1)
        h = torch.cat([(net.summary + net.pos_summary).expand(len(tok), -1, -1), tok + pos.reshape(1, GH * GW, C.D)], 1)
        for k, layer in enumerate(net.neck.layers):
            h = layer(h)
            feats[f"layer{k + 1}"] = h[:, 0]
        sh = net.shared(net.norm(h)[:, 0])
        mv = net.motion(x)
        hm = net.shared_motion(torch.cat([sh, mv], 1))
        feats.update(shared=sh, motion=mv, shared_motion=hm)
        p = torch.full((len(sh), 1), pct / C.PCT_SCALE, device=dev)
        d = torch.cat([net.road_head(sh, p), net.motion_head(hm, p)], -1)[..., net.order][:, 0]
        s = torch.cat([net.speed_head(hm), net.road_shared_head(sh)], 1) * self.s_std + self.s_mean
        a = 1.7159 * torch.tanh(d[:, :2] * (2.0 / 3.0))
        out = dict(steer=a[:, 0].clamp(-1, 1), pedal=a[:, 1].clamp(-1, 1),
                   plan_speed=d[:, 2] * self.d_std + self.d_mean, speed=s[:, self.cols.index("speed")],
                   position=s[:, self.cols.index("position_pct")], xi=s[:, self.cols.index("xi")])
        return out, feats

    @torch.no_grad()
    def check(self, x):
        """the written-out forward equals Net.forward (raises if it ever drifts from model.py)"""
        out, _ = self.stages(x)
        d, s, _ = self.net(x, torch.full((len(x), 1), PCT / C.PCT_SCALE, device=dev))
        a = d[:, 0, :2].clamp(-1, 1)
        v = s[:, 0] * self.s_std[0] + self.s_mean[0]
        assert torch.allclose(a[:, 0], out["steer"], atol=2e-3) and torch.allclose(v, out["speed"], atol=2e-2), \
            "explain_common.Model.stages no longer matches model.Net.forward"

    def outputs(self, X, batch=16):
        """X (N, 24, H, W) uint8 numpy -> dict of (N,) numpy outputs"""
        res = []
        for i in range(0, len(X), batch):
            x = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).to(dev)
            if i == 0:
                self.check(x[:2])
            res.append({k: v.float().cpu() for k, v in self.stages(x)[0].items()})
        return {k: torch.cat([r[k] for r in res]).numpy() for k in res[0]}

    def run_outputs(self, run, idx, batch=64):
        """the model's outputs at frames idx of a saved drive (inputs built a batch at a time: memory)"""
        res = []
        for j in range(0, len(idx), batch):
            X = np.stack([stack([run["frames"][k] for k in history(run["t"], i)]) for i in idx[j:j + batch]])
            res.append(self.outputs(X))
        return {k: np.concatenate([r[k] for r in res]) for k in res[0]}


def save_table(df, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    df.to_csv(p, index=False)
    print("written", p)
