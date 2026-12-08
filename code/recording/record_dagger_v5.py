"""DAgger for v5 (docs/13_dagger.md): a trained v5 MODEL drives from the camera at a speed %, the expert labels every
frame and takes over EARLY when the model's car drifts, then hands back. Saved in the v5 format (record_v5's recorder:
same columns, images, segments), so v5_labels.py / v5_masks.py / the v5 builder treat it like any other session.

    model     a v5 checkpoint (--ckpt, default v5/checkpoints/v51.pt) driven at --v5-pct
    takeover  the kept expert closest to that % drives when the car is > 0.30 m off that expert's line,
              > 0.3 m/s over its plan or points > 0.35 rad away from it; it hands back once the car is within
              0.10 m of the line, at most 0.15 m/s over the plan, and at least 1 s after taking over; no takeover
              before the car rolls at 1.5 m/s (START_V)
    labels    every kept expert's, offline (recording/v5_labels.py), as in every v5 recording
    columns   + dagger_model (1: the model drove this frame), model_steer, model_pedal (what the model asked)

    py -3.13 recording/record_dagger_v5.py --scene warehouse --v5-pct 3 --sessions 2 --laps 3
-> recordings_v5/<scene>/<closest expert>/dagger_NNN/{images, frames.csv, session.json}
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_v5 as RV                                                  # noqa: E402  (Rec, Q, R, MC, accept)
from record_v5 import Q, R, MC, S, Sequence, Car, wrap                 # noqa: E402

CM = os.path.dirname(HERE)
OUT = os.path.join(CM, "recordings_dagger")
OFF_N, OVER_V, OFF_XI = 0.30, 0.3, 0.35                                 # take over (from the pace expert's line)
BACK_N, BACK_V, MIN_HOLD = 0.10, 0.15, 1.0                              # hand back
START_V = 1.5   # the model drives the standing start; takeovers only once rolling (2026-11-24: at the start the car sat
                # 0.35 m from a family expert's line, its takeover steered hard from standstill and the car stayed
                # blocked 40 s at full throttle)


class ModelDriver:
    """The rec's `drive_seq`: what is SENT. The model's command, or the expert's while it has taken over."""
    stateful = True                                                     # plans only on the frame it acts on

    def __init__(self, scene, ckpt, pace, dev, v5_pct=None, ex=None):
        import importlib
        import torch
        self.v5 = v5_pct is not None
        # v4.6's model.py imports `settings` (v4's): the recorder already holds another module of that name
        saved = {k: sys.modules.pop(k) for k in ("settings", "model") if k in sys.modules}
        assert self.v5, "this repo drives v5 models only: give --v5-pct"
        paths = [os.path.join(CM, "v5")]
        sys.path[:0] = paths
        try:
            C4 = importlib.import_module("settings")
            M46 = importlib.import_module("model")
            if not self.v5:
                assert os.path.dirname(C4.__file__).endswith("v4") and os.path.dirname(M46.__file__).endswith("v46")
        finally:
            del sys.path[:len(paths)]
            for k in ("settings", "model"):
                sys.modules.pop(k, None)
            sys.modules.update(saved)
        self.torch = torch
        ck = torch.load(os.path.join(CM, ckpt), map_location=dev, weights_only=False)
        if self.v5:                                                      # v5: the % input (docs/v5/4_model.md)
            self.net = M46.Net(split=ck["cfg"]["split"]).to(dev).eval()
            self.pct_t = torch.tensor([[v5_pct / C4.PCT_SCALE]], device=dev)
        else:
            self.net = M46.Net(ck["variant"]).to(dev).eval()
            self.k = {1.0: 0, 0.9: 1, 0.8: 2}[pace]
        self.net.load_state_dict(ck["model"])
        self.gaps, self.crop, self.dev = tuple(C4.FRAME_GAPS), C4.CROP_TOP, dev
        self.x_in = torch.zeros(1, 3 * len(self.gaps), 384 - self.crop, 384, device=dev, dtype=torch.uint8)
        side = torch.cuda.Stream()                                      # the model as one CUDA graph (as the tests)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._forward()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.y_out = self._forward()
        # takeover expert = the pace the model drives (round 1, 2026-11-23: judged against BEST's edge-hugging line,
        # 577 of 645 takeovers were the model's own pace-0.8 line, and best's hard recoveries grazed the paint)
        sys.path.insert(0, HERE)
        import pace as P
        self.ex = ex if ex is not None else (P.pace_sequence(scene, pace) if pace < 1.0 else Sequence(scene))
        self.lap_time, self.i_last, self.settings = self.ex.lap_time, None, dict(expert="dagger")
        self.hist, self.expert_on, self.t_take, self.model_cmd, self.rolling = [], False, -1e9, (0.0, 0.0), False

    def _forward(self):
        with self.torch.no_grad(), self.torch.autocast("cuda", self.torch.bfloat16):
            if self.v5:
                d, _, _ = self.net(self.x_in, self.pct_t)
                return d[0, 0, :2].float().clamp(-1, 1)
            d, _, _ = self.net(self.x_in)
            return d[0, self.k, :2].float().clamp(-1, 1)

    def reset(self):
        self.hist, self.expert_on, self.t_take, self.rolling = [], False, -1e9, False
        self.ex.i_last = None

    def see(self, t, png):
        """every received frame enters the history (as the driving tests: 8 frames at the model's gaps)"""
        import base64
        import cv2
        img = cv2.imdecode(np.frombuffer(base64.b64decode(png), np.uint8), cv2.IMREAD_COLOR)[self.crop:, :, ::-1]
        g = self.torch.from_numpy(np.ascontiguousarray(img)).to(self.dev).permute(2, 0, 1)
        self.hist = (self.hist + [(t, g)])[-16:]

    def command(self, x, dt):
        ts = np.array([a for a, _ in self.hist])
        pick = [0 if ts[-1] - gp * 0.05 < ts[0] - 0.025 else int(np.argmin(np.abs(ts - (ts[-1] - gp * 0.05))))
                for gp in self.gaps]
        self.x_in.copy_(self.torch.cat([self.hist[i][1] for i in pick], 0)[None])
        self.graph.replay()
        ms, mp = self.y_out.tolist()
        self.model_cmd = (ms, mp)
        (es, et, eb), s, n = self.ex.command(x, dt)                     # the expert (localisation + takeover)
        L, q, t = self.ex.L, self.ex, ts[-1]
        off = abs(n - q.at(L.n_off, s))
        over = x[3] - q.at(L.v, s)
        head = abs(float(wrap(x[2] - q.at(L.th, s, angle=True))))
        if x[3] > START_V:                                              # rolling: takeovers allowed from now on
            self.rolling = True
        if not self.expert_on and self.rolling and (off > OFF_N or over > OVER_V or head > OFF_XI):
            self.expert_on, self.t_take = True, t
        elif self.expert_on and off < BACK_N and over < BACK_V and t - self.t_take >= MIN_HOLD:
            self.expert_on = False
        if self.expert_on:
            return (es, et, eb), s, n
        return (ms, *((mp, 0.0) if mp >= 0 else (mp, -mp))), s, n


class DaggerRec(RV.Rec):
    def _frame(self, tel, noise, hold, act, late, lost):
        d = self.drive_seq
        d.see(float(tel["time"]), tel["_png"])
        row = super()._frame(tel, noise, hold, act, late, lost)
        row.update(dagger_model=int(not d.expert_on), model_steer=round(d.model_cmd[0], 4),
                   model_pedal=round(d.model_cmd[1], 4))
        return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--ckpt", default="v5/checkpoints/v51.pt")
    ap.add_argument("--pace", type=float, default=0.8)
    ap.add_argument("--sessions", type=int, default=10)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--port", type=int, default=9091)
    ap.add_argument("--v5-pct", type=float, default=None, help="a v5 model at this %%: takeovers by the kept "
                    "expert closest to it; sessions saved in recordings_v5/<track>/<that expert>/dagger_NNN")
    args = ap.parse_args()
    import torch
    MC.SCENE = args.scene
    MC.RECORDINGS = os.path.join(OUT, args.scene)                       # <track>/<session>: v4/pace_labels.py layout
    os.makedirs(MC.RECORDINGS, exist_ok=True)
    geo = S.geometry(args.scene)
    hw = geo.get("paint", geo["half_width"])
    R.PAINT, R.WHEEL_LINE, R.GUARD_N = hw, hw - 0.01, 0.9 * hw
    Q.take_lock(args.port)
    S.SIM_CAR.update(geo.get("expert", {}))
    Car.configure(**S.SIM_CAR)
    best = Sequence(args.scene)
    best.settings = dict(expert="best", gap_pct=0.0)
    ex, ex_name = None, "best"
    if args.v5_pct is not None:                                         # the kept expert closest to the model's %
        import json
        st = json.load(open(os.path.join(RV.ROOT, args.scene, "experts.json")))
        kept = {n: float(r["gap_pct"]) for n, r in st.items() if r.get("state") == "kept"}
        ex_name = min(kept, key=lambda n: abs(kept[n] - args.v5_pct))
        if ex_name != "best":
            ex = RV.F.FamilySeq(args.scene, os.path.join(S.DATA, f"family_{args.scene}_{ex_name}.npz"), ex_name,
                                json.load(open(os.path.join(S.DATA, f"family_{args.scene}.json")))["smooth"][
                                    ex_name.replace("smooth", "")]["gap_pct"])
        else:
            ex = Sequence(args.scene)
        MC.RECORDINGS = os.path.join(RV.ROOT, args.scene, ex_name)
        print(f"v5 DAgger at {args.v5_pct}%: takeover expert {ex_name} ({kept[ex_name]:.2f}%)", flush=True)
    drv = ModelDriver(args.scene, args.ckpt, args.pace, torch.device("cuda"), v5_pct=args.v5_pct, ex=ex)
    Car.configure(**S.SIM_CAR)
    print(f"{args.scene}: best plan {best.lap_time:.2f} s; model {args.ckpt} pace {args.pace}", flush=True)
    S.high_priority()
    link = R.Link("127.0.0.1", port=args.port, keep_images=False)
    link.send({"msg_type": "exit_scene"}); time.sleep(3)
    link.load_scene(args.scene)
    link.send(MC.CAMERA)
    time.sleep(0.5)
    rec = DaggerRec(link, best, drv, show=False)
    rec.safe = True
    k = 0
    while os.path.exists(os.path.join(MC.RECORDINGS, f"dagger_{k:03d}")):
        k += 1
    for _ in range(args.sessions):
        drv.reset()
        rec.saving = True
        rec.open("dagger", k, dict(expert=ex_name, driver=f"model {args.ckpt} " + (f"v5 {args.v5_pct}%" if args.v5_pct
                                   is not None else f"pace {args.pace}"), laps_target=args.laps))
        R.start_line(rec, link)
        drv.reset()
        complete, limit = False, (args.laps + 2.5) * best.lap_time * 1.6 + 30
        try:
            t0 = time.time()
            while time.time() - t0 < limit:
                r = rec.step(None)
                if r is not None and len(rec.timer.laps) >= args.laps:
                    complete = True
                    break
        finally:
            rec.last_send = None
            rec.close(complete)
        import pandas as pd
        f = os.path.join(rec.dir, "frames.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            print(f"dagger_{k:03d}: {'complete' if complete else 'INCOMPLETE'}, {len(d)} frames, model drove "
                  f"{100 * d.dagger_model.mean():.0f}%, takeovers {int((d.dagger_model.diff() == -1).sum())}, "
                  f"max wheels out {int(d.wheels_out.max())}, laps {rec.info.get('laps')}", flush=True)
        k += 1


if __name__ == "__main__":
    main()
