"""Settings shared by recording, training and driving (one place, so they can never disagree)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDINGS = os.path.join(HERE, "recordings")

SCENE = "roboracingleague_1"

# camera: identical to race/race.py (chosen with checks/camera_check.py)
CAMERA = {"msg_type": "cam_config", "fov": "150", "fish_eye_x": "0", "fish_eye_y": "0", "img_w": "255",
          "img_h": "255", "img_d": "3", "img_enc": "PNG", "offset_x": "0.0", "offset_y": "1.0",
          "offset_z": "2.0", "rot_x": "30"}

# model input
CROP_TOP = 60                 # rows removed at the top (ceiling): 255x255 -> 255x195
FRAME_GAPS = (0, 1, 3)        # frames t, t-1, t-3
FRAME_DT = 0.05               # simulator frame period (s)
GAP_TOLERANCE = 0.025         # a past frame may be this far (s) from its ideal time
