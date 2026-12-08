"""Explainability of v6 (2026-12-07): the v5.1 studies (donkey-v5/docs/17_explainability.md) redone on v6.0
and v6.1, with v5.1 as the reference, all three models evaluated on the SAME pictures (every drive of
v6_explain_drives.py + v5.1's 5-track drives). Offline, GPU, small batches.
  A  speed reading: the model's speed output vs the real speed (tracks / validation roads)
  B  position and heading reading: outputs vs truth
  C  probes per stage: ridge position probe fitted on the roads, tested on the tracks (and the reverse)
  D  identity: a linear classifier per stage names the place (first half of each drive -> second half)
  E  attention: the summary token's mean attention over the 25 x 32 picture grid, per layer (tracks / roads)
  F  occlusion: grey bands (horizon, far road, near road): how much each moves steer / pedal / speed
    py -3.13 project/v6/research/v6_explain.py   -> docs/v6/img/v6x_*.png, research/v6_explain_results.json
"""
import glob, importlib.util, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
CM = os.path.dirname(V6)
DRIVER = os.path.dirname(CM)
IMG = os.path.join(CM, "docs", "v6", "img")
os.makedirs(IMG, exist_ok=True)
dev = torch.device("cuda")
GEO = json.load(open(os.path.join(DRIVER, "simdata", "geometry.json"), encoding="utf-8-sig"))
TRACKS = ["roboracingleague_1", "generated_track", "warren", "warehouse", "mini_monaco"]
VAL = json.load(open(os.path.join(V6, "roads", "training_roads.json")))["validation"]
EVERY = 4                                                                 # every 4th frame (0.2 s)


def load_mod(name, path):
    sys.path.insert(0, os.path.dirname(path))
    for k in ("settings", "model"):
        sys.modules.pop(k, None)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.path.pop(0)
    return m


# ---------------------------------------------------------------- models
class Model:
    def __init__(self, label, ckpt, v6, pct, mode):
        mod = load_mod(f"model_{label}", os.path.join(CM, "v6", "train", "model.py") if v6 else
                       os.path.join(DRIVER, "donkey-v5", "v5", "model.py"))
        self.C = sys.modules["settings"] if "settings" in sys.modules else None
        self.C = mod.C
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        cfg = ck["cfg"]
        self.v6, self.label = v6, label
        self.net = (mod.Net(split=cfg["split"], wide=cfg["wide"], side=cfg["side"], token_drop=cfg["token_drop"],
                            place=cfg["place"]) if v6 else mod.Net(split=cfg["split"])).to(dev).eval()
        self.net.load_state_dict(ck["model"])
        s = ck["stats"]["shared"]
        self.s_mean = torch.tensor(s[0], device=dev); self.s_std = torch.tensor(s[1], device=dev); self.cols = list(s[2])
        self.pct, self.mode = pct, mode

    @torch.no_grad()
    def stages(self, x):
        """x (B, 24, H, W) uint8 -> outputs dict, features dict, attention (layers, B, 800)"""
        net, C = self.net, self.C
        GH, GW = C.GRID
        x = (x.float() / 255.0 - net.pix_mean) / net.pix_std
        tok = net.backbone(x[:, :3])                                      # (B, 128, 25, 32)
        feats = {"cnn": F.adaptive_avg_pool2d(tok, (5, 8)).flatten(1)}
        tok = tok.flatten(2).transpose(1, 2)
        pos = torch.cat([net.pos_row.expand(GH, GW, -1), net.pos_col.expand(GH, GW, -1)], -1)
        h = torch.cat([(net.summary + net.pos_summary).expand(len(tok), -1, -1), tok + pos.reshape(1, GH * GW, C.D)], 1)
        att = []
        for k, layer in enumerate(net.neck.layers):
            hn = layer.norm1(h)
            a, w = layer.self_attn(hn, hn, hn, need_weights=True, average_attn_weights=True)
            h = h + a
            h = h + layer._ff_block(layer.norm2(h))
            att.append(w[:, 0, 1:])
            feats[f"layer{k + 1}"] = h[:, 0]
        hs = net.shared(net.norm(h)[:, 0])
        hm = net.shared_motion(torch.cat([hs, net.motion(x)], 1))
        feats["shared"] = hs
        B = len(hs)
        p = torch.full((B, 1), self.pct / C.PCT_SCALE, device=dev)
        if self.v6:
            md = torch.full((B, 1), float(self.mode), device=dev)
            d = torch.cat([net.road_head(hs, p, md), net.motion_head(hm, p, md)], -1)[..., net.order][:, 0]
        else:
            d = torch.cat([net.road_head(hs, p), net.motion_head(hm, p)], -1)[..., net.order][:, 0]
        s = torch.cat([net.speed_head(hm), net.road_shared_head(hs)], 1) * self.s_std + self.s_mean
        a = 1.7159 * torch.tanh(d[:, :2] * (2.0 / 3.0))
        out = dict(steer=a[:, 0].clamp(-1, 1), pedal=a[:, 1].clamp(-1, 1), speed=s[:, self.cols.index("speed")],
                   position=s[:, self.cols.index("position_pct")], xi=s[:, self.cols.index("xi")])
        return out, feats, torch.stack(att)

    @torch.no_grad()
    def check(self, x):
        out, _, _ = self.stages(x)
        p = torch.full((len(x), 1), self.pct / self.C.PCT_SCALE, device=dev)
        r = self.net(x, p, torch.full((len(x), 1), float(self.mode), device=dev)) if self.v6 else self.net(x, p)
        assert torch.allclose(r[0][:, 0, 0].clamp(-1, 1), out["steer"], atol=2e-3), f"{self.label}: stages != forward"


# ---------------------------------------------------------------- pictures
def runs():
    """every saved drive with pictures: (place, kind, driver, trace dict, frames, t)"""
    paths = glob.glob(os.path.join(V6, "roads", "explain_v6", "*", "*.npz"))
    paths += glob.glob(os.path.join(V6, "roads", "drive_logs", "video_v51", "*.npz"))
    for p in sorted(paths):
        if p.endswith("_frames1.npz") or not os.path.exists(p.replace(".npz", "_frames1.npz")):
            continue
        z = np.load(p); a = z["run1"]; cols = [str(c) for c in z["cols"]]
        f = np.load(p.replace(".npz", "_frames1.npz"))
        n = min(len(a), len(f["t"]))
        place = os.path.basename(p)[:-4]
        drv = "v51" if "video_v51" in p else os.path.basename(os.path.dirname(p))
        yield dict(place=place, kind="track" if place in TRACKS else "road", driver=drv,
                   d={c: a[:n, i] for i, c in enumerate(cols)}, frames=f["frames"][:n], t=f["t"][:n] - f["t"][0])


def history(C, ts, i):
    lo = max(0, i - 15)
    return [lo + int(np.argmin(np.abs(ts[lo:i + 1] - (ts[i] - g * C.FRAME_DT)))) for g in C.FRAME_GAPS]


PER_DRIVE = 40                                                           # samples per drive (memory: 40 x 2.7 MB)


def samples(C, r):
    hw = float(GEO[r["place"]]["half_width"])
    d, N = r["d"], len(r["t"])
    ok = [i for i in range(12, N) if d["speed"][i] > 1.0 and abs(d["n"][i]) < hw + 0.3]
    idx = [ok[int(j)] for j in np.linspace(0, len(ok) - 1, min(PER_DRIVE, len(ok)))] if ok else []
    X = np.stack([np.concatenate([r["frames"][k].transpose(2, 0, 1) for k in history(C, r["t"], i)], 0) for i in idx]) if idx else None
    meta = [dict(place=r["place"], kind=r["kind"], driver=r["driver"], speed=float(d["speed"][i]), pos=float(d["n"][i] / hw),
                 xi=float(d["xi"][i]), half=int(i > N / 2)) for i in idx]
    return X, meta


def run_model(m, X, occl=None, batch=24):
    outs, feats, atts = [], [], []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).to(dev)
        if occl is not None:
            r0, r1 = occl
            x = x.clone(); x[:, :, r0:r1, :] = 128
        if i == 0 and occl is None:
            m.check(x[:2])
        o, f, a = m.stages(x)
        outs.append({k: v.float().cpu().numpy() for k, v in o.items()})
        if occl is None:
            feats.append({k: v.float().cpu().numpy() for k, v in f.items()}); atts.append(a.float().cpu().numpy())
    O = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    if occl is not None:
        return O
    return O, {k: np.concatenate([f[k] for f in feats]) for k in feats[0]}, np.concatenate(atts, 1)


# ---------------------------------------------------------------- probes
def ridge(Xtr, ytr, Xte, lam=10.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return B @ w + ytr.mean()


def classify(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=600, C=0.5).fit(sc.transform(Xtr), ytr)
    return clf.predict(sc.transform(Xte))


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    MODELS = [Model("v51", os.path.join(DRIVER, "donkey-v5", "v5", "checkpoints", "v51.pt"), False, 3.0, 0),
              Model("v60", os.path.join(DRIVER, "livraison", "models", "v6", "v60_final_118000.pt"), True, 6.0, 1),
              Model("v61", os.path.join(DRIVER, "livraison", "models", "v6", "v61_final_118000.pt"), True, 6.0, 1)]
    BANDS = {"horizon (rows 0-60)": (0, 60), "far road (60-140)": (60, 140), "near road (140-294)": (140, 294)}
    acc = {m.label: dict(O=[], F=[], A=[], OCC={b: [] for b in BANDS}) for m in MODELS}
    meta, img_sum = [], {"track": 0, "road": 0}
    img_n = {"track": 0, "road": 0}
    for r in runs():
        X, mt = samples(MODELS[0].C, r)
        if X is None:
            continue
        meta += mt
        img_sum[r["kind"]] = img_sum[r["kind"]] + X[:, :3].astype(np.float64).sum(0); img_n[r["kind"]] += len(X)
        for m in MODELS:
            O, Fe, A = run_model(m, X)
            acc[m.label]["O"].append(O); acc[m.label]["F"].append(Fe); acc[m.label]["A"].append(A)
            for bn, (r0, r1) in BANDS.items():
                acc[m.label]["OCC"][bn].append(run_model(m, X, occl=(r0, r1)))
        print(r["driver"], r["place"], len(X), flush=True)
        del X
        torch.cuda.empty_cache()
    cat = lambda L: {k: np.concatenate([x[k] for x in L]) for k in L[0]}
    res = {m.label: (cat(acc[m.label]["O"]), cat(acc[m.label]["F"]), np.concatenate(acc[m.label]["A"], 1)) for m in MODELS}
    occ_all = {m.label: {bn: cat(v) for bn, v in acc[m.label]["OCC"].items()} for m in MODELS}
    kind = np.array([m["kind"] for m in meta]); place = np.array([m["place"] for m in meta]); half = np.array([m["half"] for m in meta])
    spd = np.array([m["speed"] for m in meta]); pos = np.array([m["pos"] for m in meta]); xi = np.array([m["xi"] for m in meta])
    print(f"{len(meta)} pictures: {np.sum(kind == 'track')} on tracks, {np.sum(kind == 'road')} on validation roads, "
          f"{len(set(place))} places", flush=True)
    R = {"n_pictures": int(len(meta)), "n_tracks": int(np.sum(kind == "track")), "n_roads": int(np.sum(kind == "road"))}

    # A, B: reading speed, position, heading
    for m in MODELS:
        O = res[m.label][0]
        sgn = np.sign(np.corrcoef(O["position"][kind == "track"], pos[kind == "track"])[0, 1]) or 1
        for k in ("track", "road"):
            s = kind == k
            R.setdefault(m.label, {})[k] = dict(
                speed_ratio=float(np.median(O["speed"][s] / spd[s])), speed_mae=float(np.mean(np.abs(O["speed"][s] - spd[s]))),
                position_corr=float(np.corrcoef(sgn * O["position"][s], pos[s])[0, 1]),
                heading_corr=float(np.corrcoef(O["xi"][s], xi[s])[0, 1]))
    # C: position probe per stage, fitted on one kind, tested on the other (and within, by halves)
    stages = ["cnn", "layer1", "layer2", "shared"]
    for m in MODELS:
        Fe = res[m.label][1]
        for st in stages:
            f = Fe[st]
            within = {k: float(np.mean(np.abs(ridge(f[(kind == k) & (half == 0)], pos[(kind == k) & (half == 0)],
                                                     f[(kind == k) & (half == 1)]) - pos[(kind == k) & (half == 1)])))
                      for k in ("track", "road")}
            road2track = float(np.mean(np.abs(ridge(f[kind == "road"], pos[kind == "road"], f[kind == "track"]) - pos[kind == "track"])))
            track2road = float(np.mean(np.abs(ridge(f[kind == "track"], pos[kind == "track"], f[kind == "road"]) - pos[kind == "road"])))
            R[m.label].setdefault("probe_position", {})[st] = dict(within_track=within["track"], within_road=within["road"],
                                                                     roads_to_tracks=road2track, tracks_to_roads=track2road)
    # D: identity per stage
    for m in MODELS:
        Fe = res[m.label][1]
        for st in stages:
            pr = classify(Fe[st][half == 0], place[half == 0], Fe[st][half == 1])
            R[m.label].setdefault("identity", {})[st] = float(np.mean(pr == place[half == 1]))
    R["identity_chance"] = 1.0 / len(set(place))
    # F: occlusion bands
    for m in MODELS:
        O = res[m.label][0]
        for bn, Oc in occ_all[m.label].items():
            for k in ("track", "road"):
                sel = kind == k
                R[m.label].setdefault("occlusion", {}).setdefault(bn, {})[k] = {
                    o: float(np.mean(np.abs(Oc[o][sel] - O[o][sel]))) for o in ("steer", "pedal", "speed")}
    json.dump(R, open(os.path.join(HERE, "v6_explain_results.json"), "w"), indent=1)

    # figures
    COL = {"v51": "#7f7f7f", "v60": "#257de0", "v61": "#f47230"}
    NAME = {"v51": "v5.1", "v60": "v6.0", "v61": "v6.1"}
    # E: attention maps (mean of the summary token's attention), tracks / roads, layer 1 and 2
    fig, axs = plt.subplots(3, 4, figsize=(16, 8.4))
    mean_img = {k: (img_sum[k] / img_n[k]).transpose(1, 2, 0) / 255 for k in ("track", "road")}
    for i, m in enumerate(MODELS):
        A = res[m.label][2]
        for j, (k, L) in enumerate([("track", 0), ("track", 1), ("road", 0), ("road", 1)]):
            a = A[L][kind == k].mean(0).reshape(25, 32)
            ax = axs[i, j]
            ax.imshow(mean_img[k] * 0.55); ax.imshow(np.kron(a / a.max(), np.ones((12, 12)))[:294, :384], cmap="inferno", alpha=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{NAME[m.label]} - {'circuits' if k == 'track' else 'routes de validation'} - couche {L + 1}", fontsize=9)
    fig.suptitle("Attention moyenne du jeton résumé (même images pour les trois modèles)")
    fig.tight_layout(); fig.savefig(os.path.join(IMG, "v6x_attention.png"), dpi=80); plt.close(fig)
    # C + D: probes and identity per stage
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(stages))
    for i, m in enumerate(MODELS):
        pp = R[m.label]["probe_position"]
        a1.plot(x, [pp[s]["roads_to_tracks"] for s in stages], "-o", color=COL[m.label], label=f"{NAME[m.label]} : routes -> circuits")
        a1.plot(x, [pp[s]["within_track"] for s in stages], "--", color=COL[m.label], alpha=0.6, label=f"{NAME[m.label]} : circuits -> circuits")
        a2.bar(x + (i - 1) * 0.27, [100 * R[m.label]["identity"][s] for s in stages], 0.25, color=COL[m.label], label=NAME[m.label])
    a2.axhline(100 * R["identity_chance"], color="k", ls=":", lw=1)
    for a in (a1, a2):
        a.set_xticks(x, ["CNN", "couche 1", "couche 2", "partagée"])
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
    a1.set_ylabel("erreur de position (fraction de demi-largeur)"); a1.set_title("Sonde de position par étage"); a1.legend(fontsize=7, frameon=False)
    a2.set_ylabel("lieu identifié (%)"); a2.set_title("Sonde d'identité du lieu (pointillé : hasard)"); a2.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(IMG, "v6x_probes.png"), dpi=85); plt.close(fig)
    # A + F: speed reading and occlusion
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    for i, m in enumerate(MODELS):
        a1.bar(np.arange(2) + (i - 1) * 0.27, [100 * R[m.label][k]["speed_ratio"] for k in ("track", "road")], 0.25,
               color=COL[m.label], label=NAME[m.label])
        occ = R[m.label]["occlusion"]
        a2.bar(np.arange(3) + (i - 1) * 0.27, [np.mean([occ[b][k]["steer"] for k in ("track", "road")]) for b in BANDS], 0.25,
               color=COL[m.label], label=NAME[m.label])
    a1.axhline(100, color="k", ls=":", lw=1); a1.set_xticks([0, 1], ["circuits", "routes de validation"])
    a1.set_ylabel("vitesse estimée / réelle (%, médiane)"); a1.set_title("Lecture de la vitesse"); a1.legend(frameon=False)
    a2.set_xticks(range(3), ["horizon", "route lointaine", "route proche"]); a2.set_ylabel("variation moyenne de la direction")
    a2.set_title("Occultation d'une bande de l'image"); a2.legend(frameon=False)
    for a in (a1, a2):
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(IMG, "v6x_speed_occlusion.png"), dpi=85); plt.close(fig)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
