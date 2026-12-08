"""v5 driving test WITH A START SIGNAL: v5/drive.py (left unchanged) plus a "wait for GO" step, as in a race where the
cars are spawned and wait for the start. Same fast loop, same model, same scoring.

Per run: the car is reset to the start line and held on the brake. The model is NOT running while it waits (it cannot
creep forward). At GO the picture history is emptied and the model takes over from the next picture: 8 identical
pictures of a car standing still, the standing start it was trained on. Lap 1 and the clock start at GO.

GO is either
    Enter in this terminal                           (default; q + Enter stops)
    --go-after SEC: an automatic countdown           (no key needed, e.g. for unattended tests)

Extra results per run: go_to_first_command_ms (GO -> the first command sent) and go_to_moving_s (the first picture
after GO -> the car rolls at 0.3 m/s, simulator time).
    py -3.13 v5/drive_go.py --ckpt v5/checkpoints/v51.pt --scene warren --pct 3 --runs 1
    py -3.13 v5/drive_go.py --ckpt v5/checkpoints/v51.pt --scene warren --pct 3 --go-after 3
    (paths relative to the repo root)  -> one JSON line per run + a summary JSON line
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
ROOT = CM                                                                # repo root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scene", default="roboracingleague_1")
    ap.add_argument("--pct", type=float, default=0.0, help="expert speed %% (0 = best)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--port", type=int, default=9091)
    ap.add_argument("--save", default=None, help="npz path (relative to the repo root) for every frame of every run")
    ap.add_argument("--regen", type=float, default=0.0, help="generated_road only: regenerate a simple road with "
                    "this turn increment (small = gentle bends), checked never to touch itself (implies --no-expert)")
    ap.add_argument("--no-expert", action="store_true", help="new track: no expert lap (the model drives at once; "
                    "scored from the centreline, no expert comparison)")
    ap.add_argument("--slow", action="store_true", help="the loop before the 2 speed-ups (for comparison)")
    ap.add_argument("--go-after", type=float, default=None, help="automatic GO after this many seconds of countdown "
                    "(default: wait for Enter in this terminal)")
    args = ap.parse_args()
    print("loading the model...", flush=True)
    args.no_expert = args.no_expert or bool(args.regen)
    sys.path.insert(0, HERE)                                             # v5's own settings.py / model.py
    sys.path.insert(1, os.path.join(ROOT, "expert"))
    import cv2
    import torch
    import settings as C
    import model as M
    import sim_drive as S
    from simlink import SimLink, _NUM
    dev = torch.device("cuda")
    ck = torch.load(os.path.join(CM, args.ckpt), map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    net = M.Net(split=cfg["split"]).to(dev).eval()
    pct_t = torch.tensor([[args.pct / C.PCT_SCALE]], device=dev)
    net.load_state_dict(ck["model"])
    gaps = tuple(C.FRAME_GAPS)
    size = C.SIZE
    crop = C.CROP_TOP
    camera = dict(msg_type="cam_config", fov="150", fish_eye_x="0", fish_eye_y="0", img_w=str(size), img_h=str(size),
                  img_d="3", img_enc="PNG", offset_x="0.0", offset_y="1.0", offset_z="2.0", rot_x="30")

    def forward(x):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            d, _, _ = net(x, pct_t)
            return d[0, 0, :2].float().clamp(-1, 1)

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

    for wait in range(121):                                              # the simulator may still be starting
        try:
            link = Link("127.0.0.1", port=args.port, keep_images=False)
            break
        except ConnectionRefusedError:
            if wait == 0:
                print(f"no simulator on port {args.port}: open it (desktop shortcut 'Donkey Simulator'); "
                      f"waiting up to 2 min...", flush=True)
            if wait == 120:
                sys.exit("still no simulator after 2 min: stopped")
            time.sleep(1.0)
    link.send({"msg_type": "exit_scene"}); time.sleep(3)
    print(f"connected to the simulator; loading {args.scene}...", flush=True)
    link.load_scene(args.scene)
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
    link.send(camera); time.sleep(1.0)
    act(torch.zeros_like(x_in))
    print("scene loaded, model ready", flush=True)
    import queue
    import threading
    keys = queue.Queue()

    def read_lines():                                                    # GO from the terminal: a plain line
        for ln in sys.stdin:                                             # read (works in every terminal)
            keys.put(ln.strip().lower())
        keys.put(None)                                                   # no terminal / input closed
    if args.go_after is None:
        threading.Thread(target=read_lines, daemon=True).start()

    def wait_for_go(run):
        """hold the brake on every picture until GO; True = GO, False = stop asked (q) or simulator closed"""
        while not keys.empty():                                          # forget lines typed before
            keys.get_nowait()
        if args.go_after is None:
            print(f"run {run}: READY on the start line, holding the brake. Press Enter to GO (q + Enter stops)",
                  flush=True)
        else:
            print(f"run {run}: READY, GO in {args.go_after:g} s", flush=True)
        t_end = time.perf_counter() + (args.go_after or 0.0)
        said = None
        while link.alive:
            link.wait_tel(); link.control(0, -1.0, 1.0)
            if args.go_after is not None:
                left = t_end - time.perf_counter()
                if left <= 0:
                    break
                if int(np.ceil(left)) != said:
                    said = int(np.ceil(left)); print(f"  {said}", flush=True)
            elif not keys.empty():
                k = keys.get_nowait()
                if k is None:
                    print("no terminal input (closed): give --go-after SEC to start without a key", flush=True)
                    return False
                if k in ("q", "quit", "stop"):
                    return False
                break                                                    # Enter (anything else typed + Enter)
        if not link.alive:
            return False
        print("  GO", flush=True)
        return True
    S.high_priority()
    gc.collect(); gc.disable()
    results, traces = [], []
    try:
        for r in range(args.runs):
            link.reset_car()
            for _ in range(20):
                link.wait_tel(); link.control(0, -1.0, 1.0)
            if not wait_for_go(r + 1):
                print("stopped before GO", flush=True)
                break
            go_wall, first_cmd_ms, t_moving = time.perf_counter(), None, None
            hist, last_n, t0, rows = [], link.n_tel, None, []                # history emptied: only pictures after GO
            seq.i_last, t_prev, s_prev, s_run, laps, lap_t = None, None, None, 0.0, [], None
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
                t = float(tel["time"]); t0 = t if t0 is None else t0
                tic = time.perf_counter()
                img = cv2.imdecode(np.frombuffer(base64.b64decode(tel["_png"]), np.uint8), cv2.IMREAD_COLOR)[crop:, :, ::-1]
                t_dec = time.perf_counter()
                hist = (hist + [(t, torch.from_numpy(np.ascontiguousarray(img)).to(dev).permute(2, 0, 1))])[-16:]
                ts = np.array([a for a, _ in hist])
                pick = []
                for gp in gaps:
                    want = ts[-1] - gp * 0.05
                    pick.append(0 if want < ts[0] - 0.025 else int(np.argmin(np.abs(ts - want))))
                x = torch.cat([hist[i][1] for i in pick], 0)[None]
                t_up = time.perf_counter()
                steer, pedal = act(x)
                t_mod = time.perf_counter()
                link.control(steer, *((pedal, 0.0) if pedal >= 0 else (pedal, -pedal)))
                if first_cmd_ms is None:
                    first_cmd_ms = (time.perf_counter() - go_wall) * 1e3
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
                if t_moving is None and spd >= 0.3:
                    t_moving = t - t0
                rows.append((t - t0, s_run, n, spd, wheels_out(n, xi), ms, tot, steer, pedal, e_ctl[0], (-e_ctl[2] if e_ctl[2] > 0 else e_ctl[1]), xi,
                             (t_dec - tic) * 1e3, (t_up - t_dec) * 1e3, (t_mod - t_up) * 1e3))
                still = still + 1 if (spd < 0.1 and t - t0 > 2) else 0
                far = far + 1 if abs(n) > line + 0.7 and not args.no_expert else 0   # new track: road width
                # unknown (no measured paint): the operator closes the simulator when it really leaves the road
                if len(laps) >= args.laps:
                    break
                if still > 40 or far > 20 or t - t0 > 25 * max(tr.length / 50.0, 1.0) * args.laps + 15:   # per lap:
                    # 25 s per 50 m of track (the training tracks are ~50 m)
                    result = "stuck" if still > 40 else ("off the road" if far > 20 else "time out"); break
            link.control(0, -1.0, 1.0)
            if not rows:
                print(f"run {r + 1}: no picture after GO ({result})", flush=True)
                break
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
                total_delay_ms=round(float(a[:, 6].mean()), 1),
                go_to_first_command_ms=round(first_cmd_ms, 1) if first_cmd_ms is not None else None,
                go_to_moving_s=round(float(t_moving), 2) if t_moving is not None else None))
            print(json.dumps(results[-1]), flush=True)
            if args.save:
                traces.append(a)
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
                               "decode_ms upload_ms model_ms".split()), length=tr.length, line=line,
                 expert_lap=seq.lap_time)
    print("SUMMARY " + json.dumps(dict(model=ck.get("model_name"), ckpt=args.ckpt, scene=args.scene, pct=args.pct,
                                       runs=results)), flush=True)


if __name__ == "__main__":
    main()
