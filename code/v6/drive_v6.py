"""v5 models driving the v6 roads: project/v5/drive.py (unchanged) with one difference, the road is a v6 loop:
its points AND its look (loops.install) are put in the simulator, then the scene generated_road is loaded. Same fast
loop, same scoring (laps, lap times, seconds with 3+ wheels over the line).
    py -3.13 project/v6/drive_v6.py --ckpt v5/kaggle_out/v51/runs/v51/best_val_e033.pt --pct 3 --scene loop_v6_mix2 --runs 1 --laps 2
    (paths relative to project/)  -> one JSON line per run + a summary JSON line
"""
import argparse
import base64
import gc
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CM = os.path.dirname(HERE)
ROOT = os.path.dirname(CM)


DAYLIGHT = ["sun_intensity=1.10", "sun_color=1,0.97,0.92", "shadow_strength=0.7", "sky_exposure=1.30"]


def look_lines(scene, look):
    """the style the simulator gets: None = the road's own file; [] = none (generated_road's original look); bright =
    its own with the light replaced by plain daylight (no ambient override, no fog, no tint, no ceiling light)"""
    if look == "own":
        return None
    if look == "none":
        return []
    import loops
    own = open(os.path.join(loops.LOOPS, f"{scene}.style.txt")).read().splitlines()
    light = ("sun_intensity=", "sun_color=", "shadow_strength=", "sky_exposure=", "ambient=", "fog=", "sky_tint=")
    return [ln for ln in own if not ln.startswith(light)] + DAYLIGHT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scene", default="roboracingleague_1")
    ap.add_argument("--pct", type=float, default=0.0, help="expert speed %% (0 = best)")
    ap.add_argument("--mode", type=int, default=0, choices=[0, 1], help="v6 networks only: 1 = the safe expert "
                    "(trained with %% 0: --pct is then ignored, as in training)")
    ap.add_argument("--keep-pct", action="store_true", help="experiment (2026-12-06): with --mode 1 keep --pct too (safe + a speed %%: an input pair never seen in training)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--look", default="own", choices=["own", "none", "bright"],
                    help="own = the road's v6 look; none = generated_road's original look (1.0 m roads only); bright = "
                         "the v6 look with daylight like the test tracks (research/v6_research.md 1d)")
    ap.add_argument("--neck-layers", type=int, default=99, help="ablation: keep only the first N attention layers of "
                    "the neck (2 in v5); the heads then read layer N directly (17_explainability.md 17.4d)")
    ap.add_argument("--speed-cap", type=float, default=1.0,
                    help="hard speed limit outside the network: at most this x the model's own planned speed for the "
                         "spot (0.8 = 20 %% slower); pedal = min(model pedal, 1.5 x (target - speed)); 1 = off")
    ap.add_argument("--cap-telemetry", action="store_true",
                    help="--speed-cap judges the speed from the simulator's telemetry instead of the model's estimate")
    ap.add_argument("--endless", action="store_true", help="never stop by itself (no lap count, stuck, off-road or "
                                                           "time limit): runs until the simulator is closed")
    ap.add_argument("--port", type=int, default=9091)
    ap.add_argument("--save-frames", type=int, default=0, help="diagnostics: also keep the first N camera pictures of "
                    "the run with time, speed and the model's speed outputs, next to --save (npz, compressed)")
    ap.add_argument("--swap", default="none", choices=["none", "steer", "pedal", "both"], help="diagnostics: which "
                    "command comes from the --pct family expert instead of the model (steer, pedal, both)")
    ap.add_argument("--ref-expert", action="store_true", help="diagnostics: also log the --pct family expert's command "
                    "every frame (implied by --swap)")
    ap.add_argument("--stop-wheels", type=int, default=0, help="safety: brake and end the drive as soon as this many "
                    "wheels are over the line (e.g. 3: stop before a car could leave the road; 0 = off)")
    ap.add_argument("--look-file", default=None, help="diagnostics: a style file to use instead of the road's own")
    ap.add_argument("--save", default=None, help="npz path (relative to project/) for every frame of every run")
    ap.add_argument("--regen", type=float, default=0.0, help="generated_road only: regenerate a simple road with "
                    "this turn increment (small = gentle bends), checked never to touch itself (implies --no-expert)")
    ap.add_argument("--no-expert", action="store_true", help="new track: no expert lap (the model drives at once; "
                    "scored from the centreline, no expert comparison)")
    ap.add_argument("--slow", action="store_true", help="the loop before the 2 speed-ups (for comparison)")
    args = ap.parse_args()
    args.no_expert = args.no_expert or bool(args.regen)
    import cv2
    import torch
    dev = torch.device("cuda")
    ck = torch.load(os.path.join(CM, args.ckpt), map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    v6net = "wide" in cfg                                                # a v6 network (v6/train): mode input
    sys.path.insert(0, os.path.join(CM, "v6", "train") if v6net else os.path.join(CM, "v5"))   # its own settings/model
    sys.path.insert(1, os.path.join(CM, "v6", "expert"))                 # delivery layout: the v6 expert
    sys.path.insert(2, os.path.join(CM, "expert"))                       # then the shared expert code
    import settings as C
    import model as M
    import sim_drive as S
    from simlink import SimLink, _NUM
    if v6net:
        net = M.Net(split=cfg["split"], wide=cfg["wide"], side=cfg["side"], token_drop=cfg["token_drop"],
                    place=cfg["place"]).to(dev).eval()
        if args.mode == 1 and not args.keep_pct:
            args.pct = 0.0                                               # safe: one setting, % 0 (data.py)
        mode_t = torch.tensor([[float(args.mode)]], device=dev)
    else:
        net = M.Net(split=cfg["split"]).to(dev).eval()
    pct_t = torch.tensor([[args.pct / C.PCT_SCALE]], device=dev)
    net.load_state_dict(ck["model"])
    amp = torch.float16 if v6net else torch.bfloat16                     # v6 trained in fp16 (T4)
    if args.neck_layers < len(net.neck.layers):                          # ablation: drive with the first N attention
        net.neck.layers = net.neck.layers[:args.neck_layers]             # layers only (the rest skipped, not retrained)
    gaps = tuple(C.FRAME_GAPS)
    size = C.SIZE
    crop = C.CROP_TOP
    camera = dict(msg_type="cam_config", fov="150", fish_eye_x="0", fish_eye_y="0", img_w=str(size), img_h=str(size),
                  img_d="3", img_enc="PNG", offset_x="0.0", offset_y="1.0", offset_z="2.0", rot_x="30")

    d_mean, d_std = ck["stats"]["drive"][0][2], ck["stats"]["drive"][1][2]       # plan_speed (m/s) normalisation
    s_mean, s_std = ck["stats"]["shared"][0][0], ck["stats"]["shared"][1][0]     # speed (m/s), read from the frames

    def forward(x):
        """steer, pedal, the expert's planned speed here (m/s) and the car's speed (m/s), both read by the model"""
        with torch.no_grad(), torch.autocast("cuda", amp):
            d, s = net(x, pct_t, mode_t)[:2] if v6net else net(x, pct_t)[:2]
            return torch.cat([d[0, 0, :2].float().clamp(-1, 1), d[0, 0, 2:3].float() * d_std + d_mean,
                              s[0, :1].float() * s_std + s_mean])

    x_in = torch.zeros(1, 3 * len(gaps), size - crop, size, device=dev, dtype=torch.uint8)
    if args.slow:                                                        # the old loop: Python launches every GPU step
        def act(x):
            return forward(x).tolist()
    else:                                                                # speed-up 1: the whole model as one CUDA graph
        side = torch.cuda.Stream()                                       # (same output; ~15 ms -> ~1.6 ms)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                forward(x_in)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_out = forward(x_in)

        def act(x):
            x_in.copy_(x)
            graph.replay()
            return y_out.tolist()

    class Link(SimLink):
        def _rx(self):                                                   # SimLink._rx; speed-up 2: the decimal-comma
            buf = b""                                                    # fix skips the picture (~5 ms -> <1 ms)
            while self.alive:
                try:
                    data = self.sock.recv(1 << 20)
                except OSError:
                    break
                if not data:
                    break
                if not buf:
                    t_first = time.perf_counter()
                buf += data
                *lines, buf = buf.split(b"\n")
                for ln in lines:
                    if not ln.strip():
                        continue
                    png = None
                    if not args.slow:
                        i = ln.find(b'"image":"')
                        if i >= 0:
                            k = ln.find(b'"', i + 9)
                            png, ln = ln[i + 9:k], ln[:i + 9] + ln[k:]
                    try:
                        j = json.loads(_NUM.sub(rb"\1.\2", ln))
                    except ValueError:
                        continue
                    if png is not None:
                        j["image"] = png                                 # (b64decode drops any JSON "\/" escapes)
                    j["_t_first"] = t_first
                    self._on(j)
                if buf:
                    t_first = time.perf_counter()
            self.alive = False

        def _on(self, j):
            if j.get("msg_type") == "telemetry" and "image" in j:
                j["_png"] = j.pop("image")
            super()._on(j)

    # the expert of pace 1.0 only TRACKS the car (position along the lap, distance to the line): it never drives
    if args.no_expert:                                                   # a new track: no expert lap to solve
        class Tracker:                                                   # position on the centreline only (s, n)
            def __init__(self, scene):
                self.tr, self.i_last, self.lap_time = S.load_track(scene), None, float("nan")

            def command(self, state, dt):
                tr = self.tr
                _, i = tr.tree.query(state[:2])
                d = np.asarray(state[:2]) - tr.c[i]
                return (0.0, 0.0, 0.0), tr.s[i], float(d @ tr.nrm[i])

            def at(self, arr, s, angle=False):
                return arr[int(round(s / self.tr.ds)) % self.tr.n]
        seq = Tracker(args.scene)
    else:
        from drive_sequence import Sequence
        S.SIM_CAR.update(S.geometry(args.scene).get("expert", {}))
        seq = Sequence(args.scene)
    tr = seq.tr
    g = S.geometry(args.scene)
    line = g.get("paint", g["half_width"]) - 0.01

    def wheels_out(n, xi):
        c, s = np.cos(xi), np.sin(xi)
        return sum(abs(n + dx * s + dy * c) > line for dx in (-0.09, 0.09) for dy in (-0.11, 0.11))

    ref = None
    if args.swap != "none" or args.ref_expert:
        from ref_expert import RefExpert
        ref = RefExpert(args.scene, args.pct)
    style = open(args.look_file).read().splitlines() if args.look_file else look_lines(args.scene, args.look)
    link = Link("127.0.0.1", port=args.port, keep_images=False)
    import loops
    loops.load_road(link, args.scene, style_lines=style)                 # the v6 road, under the
    #                                                                      road-files lock (several simulators)
    if args.regen:                                                       # generated_road: a new, simple road
        from fetch_nodes import fetch_nodes
        turn = args.regen
        for seed in range(1, 40):
            link.send({"msg_type": "regen_road", "road_style": "0", "rand_seed": str(seed),
                       "turn_increment": f"{turn}".replace(".", ",")})   # the sim reads French decimal commas
            time.sleep(3.0)
            if os.environ.get("REGEN_FIRST"):                            # watch only: no node fetch, no scoring
                print(f"regen seed {seed}, turn {turn}: driving (scores NOT valid: old centreline)", flush=True)
                break
            link.events.clear() if hasattr(link.events, "clear") else None
            nodes = fetch_nodes(link)
            d = np.hypot(*(nodes[:, None] - nodes[None]).transpose(2, 0, 1))
            k = np.arange(len(nodes))
            gap = np.abs(k[:, None] - k[None])
            gap = np.minimum(gap, len(nodes) - gap)
            closest = float(d[gap > 15].min()) if (gap > 15).any() else 99.0   # other parts of the road
            print(f"regen seed {seed}, turn {turn}: {len(nodes)} nodes, other road parts at least {closest:.2f} m away",
                  flush=True)
            if closest > 2.5 or os.environ.get("REGEN_FIRST"):           # never touches itself (or: keep the first)
                break
        if not os.environ.get("REGEN_FIRST"):
            np.savez(os.path.join(S.DATA, "nodes_generated_road_simple.npz"), nodes=nodes)
            seq = Tracker("generated_road_simple")
            tr = seq.tr
    # the camera setting: resent until the pictures really are size x size (a freshly opened simulator drops a
    # cam_config sent while its car is still loading, and the model would get the 160 px default)
    def png_width(tel):
        return int.from_bytes(base64.b64decode(tel["_png"][:44])[16:20], "big")   # PNG header: width at bytes 16-19

    def ensure_camera():
        for _ in range(30):
            link.send(camera); time.sleep(1.0)
            tel = link.tel
            if tel is not None and "_png" in tel and png_width(tel) == size:
                return
        raise SystemExit(f"the simulator never sent {size} px pictures (camera setting not applied)")

    ensure_camera()
    act(torch.zeros_like(x_in))
    S.high_priority()
    gc.collect(); gc.disable()
    results, traces = [], []
    try:
        for r in range(args.runs):
            link.reset_car()
            for _ in range(20):
                link.wait_tel(); link.control(0, -1.0, 1.0)
            ensure_camera()                                              # a reset can bring back the default camera
            hist, last_n, t0, rows = [], link.n_tel, None, []
            frames = []                                                  # --save-frames: the camera pictures
            seq.i_last, t_prev, s_prev, s_run, laps, lap_t = None, None, None, 0.0, [], None
            if ref is not None:
                ref.i_last = None
            still = far = 0
            result = "finished"
            while True:
                with link.new_tel:
                    link.new_tel.wait_for(lambda: link.n_tel > last_n, 1.0)
                    tel, last_n = link.tel, link.n_tel
                if not link.alive:
                    result = "simulator closed"; break
                if tel is None or "_png" not in tel:
                    continue
                if png_width(tel) != size:                               # the camera fell back to its default
                    link.send(camera); link.control(0, -1.0, 1.0)        # (brake, ask again; never feed a wrong size)
                    continue
                t = float(tel["time"]); t0 = t if t0 is None else t0
                tic = time.perf_counter()
                img = cv2.imdecode(np.frombuffer(base64.b64decode(tel["_png"]), np.uint8), cv2.IMREAD_COLOR)[crop:, :, ::-1]
                if args.save_frames and len(frames) < args.save_frames:
                    frames.append((t, np.ascontiguousarray(img)))
                t_dec = time.perf_counter()
                hist = (hist + [(t, torch.from_numpy(np.ascontiguousarray(img)).to(dev).permute(2, 0, 1))])[-16:]
                ts = np.array([a for a, _ in hist])
                pick = []
                for gp in gaps:
                    want = ts[-1] - gp * 0.05
                    pick.append(0 if want < ts[0] - 0.025 else int(np.argmin(np.abs(ts - want))))
                x = torch.cat([hist[i][1] for i in pick], 0)[None]
                t_up = time.perf_counter()
                steer, pedal, plan_v, est_v = act(x)
                if args.speed_cap < 1.0:                                 # the hard speed limit (outside the network)
                    v_now = float(tel["speed"]) if args.cap_telemetry else est_v
                    pedal = min(pedal, max(-1.0, 1.5 * (args.speed_cap * plan_v - v_now)))
                t_mod = time.perf_counter()
                send_steer, send_pedal, ref_steer, ref_pedal = steer, pedal, float("nan"), float("nan")
                if ref is not None:                                      # diagnostics: the expert's command here
                    ref_steer, ref_pedal = ref.drive(SimLink.state(tel),
                                                     0.05 if t_prev is None else max(t - t_prev, 1e-3))
                    if args.swap in ("steer", "both"):
                        send_steer = ref_steer
                    if args.swap in ("pedal", "both"):
                        send_pedal = ref_pedal
                link.control(send_steer, *((send_pedal, 0.0) if send_pedal >= 0 else (send_pedal, -send_pedal)))
                ms = (time.perf_counter() - tic) * 1e3
                tot = (time.perf_counter() - tel["_t_first"]) * 1e3          # from the picture's first byte
                state = SimLink.state(tel)
                e_ctl, s, n = seq.command(state, 0.05 if t_prev is None else max(t - t_prev, 1e-3))
                t_prev = t
                xi = float(S.wrap(state[2] - seq.at(tr.th, s, angle=True)))
                s = float(s) % tr.length
                if s_prev is not None:
                    s_run += (s - s_prev + tr.length / 2) % tr.length - tr.length / 2
                    if s_run >= (len(laps) + 1) * tr.length:
                        laps.append(round(t - (lap_t if lap_t is not None else t0), 2)); lap_t = t
                s_prev = s
                spd = float(tel["speed"])
                rows.append((t - t0, s_run, n, spd, wheels_out(n, xi), ms, tot, steer, pedal, e_ctl[0], (-e_ctl[2] if e_ctl[2] > 0 else e_ctl[1]), xi,
                             (t_dec - tic) * 1e3, (t_up - t_dec) * 1e3, (t_mod - t_up) * 1e3, plan_v, est_v,
                             float(tel["pos_x"]), float(tel["pos_z"]), float(tel["yaw"]), float(tel.get("pitch", 0.0)),
                             float(tel.get("roll", 0.0)), s, ref_steer, ref_pedal, send_steer, send_pedal))
                still = still + 1 if (spd < 0.1 and t - t0 > 2) else 0
                far = far + 1 if abs(n) > line + 0.7 and not args.no_expert else 0   # new track: road width
                # unknown (no measured paint): the operator closes the simulator when it really leaves the road
                if args.stop_wheels and rows[-1][4] >= args.stop_wheels:     # safety stop (never let it leave)
                    result = f"stopped: {int(rows[-1][4])} wheels over"; break
                if args.endless:                                         # watching: only the operator ends it
                    continue
                if len(laps) >= args.laps:
                    break
                if still > 40 or far > 20 or t - t0 > 25 * max(tr.length / 50.0, 1.0) * args.laps + 15:   # per lap:
                    # 25 s per 50 m of track (the training tracks are ~50 m)
                    result = "stuck" if still > 40 else ("off the road" if far > 20 else "time out"); break
            link.control(0, -1.0, 1.0)
            a = np.array(rows)
            out = a[:, 4] >= 3
            starts = int(np.sum(out[1:] & ~out[:-1]) + out[0]) if len(a) else 0
            dt = np.diff(a[:, 0], prepend=a[0, 0]) if len(a) else np.zeros(0)
            first = np.flatnonzero(out)
            results.append(dict(
                run=r + 1, result=result, laps_completed=len(laps), lap_times=laps,
                metres_driven=round(float(max(a[:, 1].max(), 0)), 1) if len(a) else 0.0,
                metres_before_first_excursion=round(float(a[first[0], 1]), 1) if len(first) else round(float(a[:, 1].max()), 1),
                excursions=starts, seconds_with_3plus_out=round(float(dt[out].sum()), 2),
                reaction_ms=round(float(a[:, 5].mean()), 1),
                total_delay_ms=round(float(a[:, 6].mean()), 1)))
            print(json.dumps(results[-1]), flush=True)
            if args.save:
                traces.append(a)
            if args.save and args.save_frames and frames:
                np.savez_compressed(os.path.join(CM, args.save.replace(".npz", f"_frames{r + 1}.npz")),
                                    t=np.array([f[0] for f in frames]), frames=np.stack([f[1] for f in frames]))
    finally:
        gc.enable()
        try:
            link.control(0, 0, 1.0); link.send({"msg_type": "exit_scene"}); time.sleep(1)
        except OSError:
            pass
        link.close()
    if args.save:                                                        # every frame of every run, for comparisons
        os.makedirs(os.path.dirname(os.path.join(CM, args.save)), exist_ok=True)
        np.savez(os.path.join(CM, args.save), **{f"run{i + 1}": a for i, a in enumerate(traces)},
                 cols=np.array("t s n speed wheels_out loop_ms total_ms steer pedal expert_steer expert_pedal xi "
                               "decode_ms upload_ms model_ms model_plan_speed model_speed x y yaw pitch roll s_abs ref_steer "
                               "ref_pedal sent_steer sent_pedal".split()), length=tr.length, line=line,
                 expert_lap=seq.lap_time)
    print("SUMMARY " + json.dumps(dict(model=ck.get("model_name"), ckpt=args.ckpt, step=ck.get("step"), scene=args.scene, pct=args.pct, mode=args.mode, keep_pct=args.keep_pct, speed_cap=args.speed_cap, cap_telemetry=args.cap_telemetry, look=args.look, swap=args.swap, look_file=args.look_file,
                                       runs=results)), flush=True)


if __name__ == "__main__":
    main()
