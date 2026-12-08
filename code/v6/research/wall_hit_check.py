"""Are the track-look fences solid? (2026-12-06: "why are the fences not hard? fix it" -> V6Style: props from
walls* folders get a MeshCollider.) The car starts on a look road and drives with a fixed steering into the side;
logs its distance from the centreline against the wall's distance and its speed. Solid = the car stops at the wall
(distance stays <= the wall's, speed ~0 with the throttle on); not solid = it drives through.
    py -3.13 project/v6/research/wall_hit_check.py loop_v6_lk_mm1 [steer] [port]
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(V6))
sys.path[:0] = [os.path.join(ROOT, "expert"), V6]
import loops                                                             # noqa: E402
import sim_drive as S                                                    # noqa: E402
from simlink import SimLink                                              # noqa: E402
import live_val_tests as LT                                              # noqa: E402

road = sys.argv[1] if len(sys.argv) > 1 else "loop_v6_lk_mm1"
steer = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
port = int(sys.argv[3]) if len(sys.argv) > 3 else 9091
LT.ensure_sim(print, port)
tr = S.load_track(road)
c = np.asarray(tr.c)                                                     # centreline (telemetry x, z)
w = json.load(open(os.path.join(loops.LOOPS, f"{road}.walls.json")))["walls"]
wp = np.concatenate([np.asarray(x["pts"]) for x in w if x["kind"] == "barrier"])


def off(p):                                                              # distance to the centreline points
    return float(np.min(np.hypot(*(c - p).T)))


wall_d = np.median([off(p) for p in wp[:: max(1, len(wp) // 400)]])
link = SimLink(port=port)
link.send({"msg_type": "exit_scene"}); time.sleep(3)
link.load_scene(loops.install(road))
time.sleep(2)
rows = []
t0 = time.time()
while time.time() - t0 < 12:
    link.control(steer, 0.5)
    t = link.wait_tel()
    p = np.array([t["pos_x"], t["pos_z"]])
    rows.append((time.time() - t0, off(p), float(t["speed"])))
    time.sleep(0.05)
link.close()
r = np.array(rows)
print(f"{road}: wall {wall_d:.2f} from the centre | car max distance {r[:, 1].max():.2f} | speed over the last 3 s "
      f"{r[r[:, 0] > 9, 2].mean():.2f} (throttle 0.5 all along) -> "
      + ("SOLID (stopped at the wall)" if r[:, 1].max() < wall_d + 0.3 else "NOT SOLID (went past the wall)"))
for k in range(0, len(r), 20):
    print(f"  t {r[k, 0]:5.1f} s  distance {r[k, 1]:5.2f}  speed {r[k, 2]:5.2f}")
