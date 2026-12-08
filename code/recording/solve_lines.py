"""Solve (and cache) the real and safer expert lines of a scene, before recording: py -3.13 solve_lines.py <scene>"""
import sys, time
import record_384 as Q
R, MC = Q.R, Q.MC
from drive_sequence import Sequence  # noqa: E402
import sim_drive as S  # noqa: E402

scene = sys.argv[1]
t = time.time(); real = Sequence(scene)
print(f"{scene} real line ready in {time.time() - t:.0f} s", flush=True)
keep = dict(S.SIM_CAR); S.SIM_CAR.update(R.SAFE)
t = time.time(); safe = Sequence(scene)
S.SIM_CAR.clear(); S.SIM_CAR.update(keep)
print(f"{scene} safer line ready in {time.time() - t:.0f} s", flush=True)
