#!/bin/bash
# v5.6 = v5.1 + DAgger (2026-11-24): after the DAgger recording (recording/record_dagger_v5.py --v5-pct 2/3/4, sessions
# in recordings_v5/<track>/<expert>/dagger_NNN), on the PC: labels + masks of the new sessions, v5.6's own tables
# (v5/cache_v56; v5.1's v5/cache untouched), its mask files (the existing ones reused), the fine-tune from v5.1.
set -e
cd "$(dirname "$0")/.."                                   # repo root
mkdir -p logs
TRACKS="roboracingleague_1 generated_track warren warehouse mini_monaco"   # per %: half the DAgger draws on the worst tracks, half on the others (user)
echo "$(date +%H:%M) labels"
for t in $TRACKS; do py -3.13 -u recording/v5_labels.py $t --missing > logs/v56_labels_$t.txt 2>&1 & done; wait
grep -h "^DONE" logs/v56_labels_*.txt
echo "$(date +%H:%M) masks (new sessions only)"
py -3.13 -u recording/v5_masks.py --workers 8 > logs/v56_masks.txt 2>&1; tail -1 logs/v56_masks.txt
echo "$(date +%H:%M) tables"
export V5_CACHE=$PWD/v5/cache_v56 V5_WORK=$PWD/v5/cache_v56 V5_RUNS=$PWD/v5/runs
py -3.13 -u -c "import sys; sys.path.insert(0,'v5'); import build; build.main()" > logs/v56_build.txt 2>&1; head -4 logs/v56_build.txt
echo "$(date +%H:%M) mask files"
py -3.13 -u -c "
import sys; sys.path.insert(0,'v5')
import pandas as pd, build, data
data.extend_masks(pd.read_pickle('v5/cache/frames.pkl'), 'v5/cache/masks5', pd.read_pickle(build.TABLE), 'v5/cache_v56/masks5')"
echo "$(date +%H:%M) fine-tune"
py -3.13 -u v5/train.py --model v56 --name v56 --init v5/checkpoints/v51.pt --lr 5e-5 \
    --warmup-steps 100 --epochs 2 --limit 1500 --dagger-share 0.5 --dagger-focus roboracingleague_1,generated_track,warehouse --workers 9 > logs/v56_train.txt 2>&1
grep -h "^epoch\|DAgger samples\|done:" logs/v56_train.txt
echo "$(date +%H:%M) V56 DONE"
