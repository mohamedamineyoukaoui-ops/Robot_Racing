"""Is the ~2 px left after the global camera fix a per-frame pose error (both lines of a frame off the same way ->
fixable from the picture) or noise of the measure? Per picture and line: the median row shift, near and far."""
import os, sys
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); CM = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "data_check")); sys.path.insert(0, os.path.dirname(HERE))
import refine as RF, lines_v6 as L, mask_vs_pictures as MV, eval_refine as ER  # noqa
