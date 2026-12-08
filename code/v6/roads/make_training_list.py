"""project/v6/roads/training_roads.json: the v6 roads used for recording / training ("training") and the ones
left out ("excluded", with the reason; their files stay on disk), and the held-out test roads ("heldout", from
heldout_roads.json: never recorded or trained on).
    py -3.13 project/v6/roads/make_training_list.py"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LOOPS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "simdata", "loops")
EXCLUDED = {
    "loop_v6_mix25": "every model leaves the road 1.4 m after the start (2026-11-28: not worth "
                     "investigating, removed)",
}

HELD = os.path.join(HERE, "heldout_roads.json")                          # pick_heldout.py (2026-11-30: 15)
HELDOUT = sorted(json.load(open(HELD))["heldout"]) if os.path.exists(HELD) else []
roads = sorted(os.path.basename(p)[:-len(".style.txt")] for p in glob.glob(os.path.join(LOOPS, "loop_v6_*.style.txt")))
json.dump(dict(note="v6 roads: recording and training use only 'training'; 'excluded' roads keep their files",
               training=[r for r in roads if r not in EXCLUDED and r not in HELDOUT], heldout=HELDOUT,
               excluded=EXCLUDED),
          open(os.path.join(HERE, "training_roads.json"), "w"), indent=1)
print(len(roads) - len(EXCLUDED) - len(HELDOUT), "training,", len(HELDOUT), "held out,", len(EXCLUDED), "excluded")
