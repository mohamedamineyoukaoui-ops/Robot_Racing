#!/bin/bash
# v5 recording queue for one simulator: bash v5_record_queue.sh <port> <scene> [<scene> ...]  (record_v5.py per scene)
port=$1; shift
cd "$(dirname "$0")/.."                       # repo root
for scene in "$@"; do
  echo "$(date +%H:%M) start $scene"
  py -3.13 -u recording/record_v5.py --scene "$scene" --port "$port" > "recordings_v5/_console_${scene}.txt" 2>&1
  echo "$(date +%H:%M) end $scene: $(tail -1 recordings_v5/$scene/log.txt)"
done
