"""Video of where a v5 model looks while it drives (copied from v4/checks/attention_video.py and adapted): the model
drives at a speed % exactly as in v5/drive.py (one CUDA graph), every frame of its flying lap (lap 2) is kept, then the
summary token's attention (the token steering and pedal are read from) is computed for each frame and painted over the
picture. Left: attention layer 1; right: layer 2 (the last). Mean of the 4 heads, each frame scaled to its own peak.
Split models (v5.1, v5.3, v5.6): the attention is over the CURRENT picture only (that is all their steering sees).

    py -3.13 v5/attention_video.py --ckpt v5/checkpoints/v51.pt --pct 3 \
        --scenes roboracingleague_1 generated_track warren warehouse mini_monaco --name v51_p3
-> v5/videos/<name>_<scene>.mp4 per track + v5/videos/<name>_all.mp4 (all tracks, a title card before each)
   + v5/videos/<name>_maps.npz (every frame's raw attention, per track: frames x 2 layers x 25 x 32)
"""
import argparse
import base64
import gc
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
ROOT = CM                                                                # repo root
OUT = os.path.join(HERE, "videos")


def drive_lap(net, pct_t, C, S, SimLink, Sequence, scene, port, tries, dev):
    import cv2
    import torch
    gaps, size, crop = tuple(C.FRAME_GAPS), C.SIZE, C.CROP_TOP
    camera = dict(msg_type="cam_config", fov="150", fish_eye_x="0", fish_eye_y="0", img_w=str(size), img_h=str(size),
                  img_d="3", img_enc="PNG", offset_x="0.0", offset_y="1.0", offset_z="2.0", rot_x="30")

    def forward(x):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            d, _, _ = net(x, pct_t)
            return d[0, 0, :2].float().clamp(-1, 1)

    x_in = torch.zeros(1, 3 * len(gaps), size - crop, size, device=dev, dtype=torch.uint8)
    side = torch.cuda.Stream()                                           # the model as one CUDA graph (as drive.py)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            forward(x_in)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_out = forward(x_in)

    class Link(SimLink):
        def _on(self, j):
            if j.get("msg_type") == "telemetry" and "image" in j:
                j["_png"] = j.pop("image")
            super()._on(j)

    S.SIM_CAR.update(S.geometry(scene).get("expert", {}))
    seq = Sequence(scene)
    tr = seq.tr
    link = Link("127.0.0.1", port=port, keep_images=False)
    link.send({"msg_type": "exit_scene"}); time.sleep(3)
    link.load_scene(scene)
    link.send(camera); time.sleep(1.0)
    S.high_priority()
    lap = None
    try:
        for attempt in range(tries):
            link.reset_car()
            for _ in range(20):
                link.wait_tel(); link.control(0, -1.0, 1.0)
            hist, last_n, t0, frames = [], link.n_tel, None, []
            seq.i_last, t_prev, s_prev, s_run, still = None, None, None, 0.0, 0
            limit = 2 * 25 * max(tr.length / 50.0, 1.0) + 15
            gc.collect(); gc.disable()
            while True:
                with link.new_tel:
                    link.new_tel.wait_for(lambda: link.n_tel > last_n, 1.0)
                    tel, last_n = link.tel, link.n_tel
                if not link.alive or tel is None or "_png" not in tel:
                    if not link.alive:
                        raise SystemExit("simulator closed")
                    continue
                t = float(tel["time"]); t0 = t if t0 is None else t0
                img = cv2.imdecode(np.frombuffer(base64.b64decode(tel["_png"]), np.uint8), cv2.IMREAD_COLOR)[crop:, :, ::-1]
                img = np.ascontiguousarray(img)
                hist = (hist + [(t, torch.from_numpy(img).to(dev).permute(2, 0, 1))])[-16:]
                ts = np.array([a for a, _ in hist])
                pick = [0 if ts[-1] - gp * 0.05 < ts[0] - 0.025 else int(np.argmin(np.abs(ts - (ts[-1] - gp * 0.05))))
                        for gp in gaps]
                x_in.copy_(torch.cat([hist[i][1] for i in pick], 0)[None])
                graph.replay()
                steer, pedal = y_out.tolist()
                link.control(steer, *((pedal, 0.0) if pedal >= 0 else (pedal, -pedal)))
                state = SimLink.state(tel)
                _, s, n = seq.command(state, 0.05 if t_prev is None else max(t - t_prev, 1e-3))
                t_prev = t
                s = float(s) % tr.length
                if s_prev is not None:
                    s_run += (s - s_prev + tr.length / 2) % tr.length - tr.length / 2
                s_prev = s
                spd = float(tel["speed"])
                if s_run >= tr.length:                                   # lap 2 = the flying lap: kept
                    frames.append(dict(t=t - t0, x=x_in.cpu().clone(), img=img, steer=steer, pedal=pedal, speed=spd, s=s,
                                       kappa=float(np.interp((s + 1.0) % tr.length, tr.s, tr.kappa, period=tr.length)),
                                       pose=(float(state[0]), float(state[1]), float(state[2]),
                                             float(tel.get("pitch", 0.0)), float(tel.get("roll", 0.0)))))
                still = still + 1 if (spd < 0.1 and t - t0 > 2) else 0
                if s_run >= 2 * tr.length:
                    lap = frames; break
                if still > 40 or t - t0 > limit:
                    break
            gc.enable()
            link.control(0, -1.0, 1.0)
            print(f"{scene} try {attempt + 1}: "
                  f"{'flying lap in %.2f s' % (frames[-1]['t'] - frames[0]['t']) if lap else 'no flying lap'}", flush=True)
            if lap:
                break
    finally:
        gc.enable()
        try:
            link.control(0, 0, 1.0); link.send({"msg_type": "exit_scene"}); time.sleep(1)
        except OSError:
            pass
        link.close()
    return lap


def attention(net, lap, C, dev):
    """the summary token's attention over the image tokens, both layers, mean of the heads (eager, after the lap)"""
    import torch
    gh, gw = C.GRID
    pos = torch.cat([net.pos_row.expand(gh, gw, -1), net.pos_col.expand(gh, gw, -1)], -1).reshape(1, gh * gw, -1)
    first = net.summary + net.pos_summary
    maps = []
    with torch.no_grad():
        for f in lap:
            x = (f["x"].to(dev).float() / 255.0 - net.pix_mean) / net.pix_std
            tok = net.backbone(x[:, :3] if net.split else x).flatten(2).transpose(1, 2) + pos
            tok = torch.cat([first, tok], 1)
            per = []
            for layer in net.neck.layers:
                h = layer.norm1(tok)
                a, w = layer.self_attn(h, h, h, need_weights=True, average_attn_weights=True)
                per.append(w[0, 0, 1:].reshape(gh, gw).float().cpu().numpy())
                tok = tok + a
                tok = tok + layer._ff_block(layer.norm2(tok))
            maps.append(per)
    return maps


def render(lap, maps, title):
    """frames (BGR) of one track: two panels + a bar with time, speed, steering, pedal"""
    import cv2
    H, W = lap[0]["img"].shape[:2]
    sc = 2
    out = []
    for f, per in zip(lap, maps):
        panels = []
        for li, m in enumerate(per):
            m = m / max(m.max(), 1e-9)
            heat = cv2.resize(m, (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 1)
            col = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            bgr = np.ascontiguousarray(f["img"][:, :, ::-1])
            mix = (bgr * (1 - 0.55 * heat[..., None]) + col * 0.55 * heat[..., None]).astype(np.uint8)
            mix = cv2.resize(mix, (W * sc, H * sc), interpolation=cv2.INTER_LINEAR)
            cv2.putText(mix, f"attention layer {li + 1}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            panels.append(mix)
        frame = np.concatenate(panels, 1)
        bar = np.full((60, frame.shape[1], 3), 245, np.uint8)
        t = f["t"] - lap[0]["t"]
        txt = f"{title}   t {t:5.2f} s   speed {f['speed']:4.2f} m/s   steering {f['steer']:+.2f}   pedal {f['pedal']:+.2f}"
        cv2.putText(bar, txt, (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2)
        cx, half = frame.shape[1] - 200, 110                              # steering gauge
        cv2.line(bar, (cx - half, 30), (cx + half, 30), (180, 180, 180), 6)
        cv2.circle(bar, (int(cx + f["steer"] * half), 30), 11, (214, 120, 42), -1)
        out.append(np.concatenate([frame, bar], 0))
    return out


def card(shape, lines):
    import cv2
    img = np.full(shape, 30, np.uint8)
    for i, (txt, size) in enumerate(lines):
        (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, size, 2)
        y = shape[0] // 2 - 40 + i * 70
        cv2.putText(img, txt, ((shape[1] - w) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, size, (240, 240, 240), 2)
    return img


def write(path, frames, fps):
    import cv2
    h, w = frames[0].shape[:2]
    vw = None
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if vw.isOpened():
            break
    for f in frames:
        vw.write(f)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pct", type=float, default=3.0)
    ap.add_argument("--scenes", nargs="+", default=["roboracingleague_1", "generated_track", "warren", "warehouse",
                                                     "mini_monaco"])
    ap.add_argument("--name", default="v51_p3")
    ap.add_argument("--label", default="v5.1 at 3 %")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--port", type=int, default=9091)
    args = ap.parse_args()
    sys.path.insert(0, HERE)
    sys.path.insert(1, os.path.join(ROOT, "expert"))
    import torch
    import settings as C
    import model as M
    import sim_drive as S
    from simlink import SimLink
    from drive_sequence import Sequence
    dev = torch.device("cuda")
    ck = torch.load(os.path.join(CM, args.ckpt), map_location=dev, weights_only=False)
    net = M.Net(split=ck["cfg"]["split"]).to(dev).eval()
    net.load_state_dict(ck["model"])
    pct_t = torch.tensor([[args.pct / C.PCT_SCALE]], device=dev)
    os.makedirs(OUT, exist_ok=True)
    allf, saved = [], {}
    for scene in args.scenes:
        lap = drive_lap(net, pct_t, C, S, SimLink, Sequence, scene, args.port, args.tries, dev)
        if not lap:
            print(f"{scene}: no flying lap, skipped", flush=True)
            continue
        maps = attention(net, lap, C, dev)
        saved[scene] = np.array(maps, np.float32)                        # (frames, 2 layers, 25, 32)
        # what the picture really showed, per frame: the white-line target (lines/detect.py, as the training target) and
        # the yellow line; plus the situation (road curvature 1 m ahead, steering, pedal, speed, place on the lap)
        sys.path.insert(0, os.path.join(CM, "lines"))
        import detect as Dt
        wl, yl = [], []
        for f in lap:
            pitch = (f["pose"][3] + 180) % 360 - 180
            roll = (f["pose"][4] + 180) % 360 - 180
            ps = (*f["pose"][:3], pitch, roll)
            try:
                w = Dt.line_target(f["img"], scene, ps)
            except Exception:                                            # no geometry band: the picture-only detector
                w = Dt.white(f["img"], scene)
            wl.append(np.packbits(w.astype(bool), axis=None))
            yl.append(np.packbits(Dt.yellow(f["img"], scene).astype(bool), axis=None))
        saved[f"{scene}__white"] = np.stack(wl)
        saved[f"{scene}__yellow"] = np.stack(yl)
        saved[f"{scene}__meta"] = np.array([[f["kappa"], f["steer"], f["pedal"], f["speed"], f["s"]] for f in lap],
                                           np.float32)                   # kappa 1 m ahead (+ = left), steer, pedal, v, s
        frames = render(lap, maps, scene)
        fps = (len(lap) - 1) / max(lap[-1]["t"] - lap[0]["t"], 1e-3)
        write(os.path.join(OUT, f"{args.name}_{scene}.mp4"), frames, fps)
        lt = lap[-1]["t"] - lap[0]["t"]
        allf += [card(frames[0].shape, [(f"{args.label}: {scene}", 1.6), (f"flying lap {lt:.2f} s", 1.1)])] * int(2 * 20)
        allf += frames
        print(f"{scene}: {len(lap)} frames, {fps:.1f} fps, flying lap {lt:.2f} s", flush=True)
    if saved:                                                            # the raw maps, for averages (mean_map.py)
        np.savez(os.path.join(OUT, f"{args.name}_maps.npz"), **saved)
    if allf:
        write(os.path.join(OUT, f"{args.name}_all.mp4"), allf, 20.0)
        print("->", os.path.join(OUT, f"{args.name}_all.mp4"), flush=True)


if __name__ == "__main__":
    main()
