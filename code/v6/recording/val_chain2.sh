#!/bin/bash
# 2026-12-04 02:30: val_chain.sh stopped at "main limits seed 1: UNSAFE 2". Second part: merge (applies
# v6/roads/recovery_refused.json) -> verify 3 seeds main + v2 -> any unsafe point is added to the refusals and the round
# repeats (max 6 rounds) -> 0 unsafe in all seeds of one round -> wait for the extra night_v6 -> validation recording.
D=/c/Users/user/DonkeySim/driver
R=$D/project/v6/research
LOG=$D/project/recordings_v6/_val_chain.log
ROADS=loop_v6_mix12,loop_v6_mix18,loop_v6_mix26,loop_v6_mix38,loop_v6_mix60,loop_v6_mix62,loop_v6_mix63,loop_v6_mix71,loop_v6_mix8,loop_v6_mix9,loop_v6_warehouse3,loop_v6_warren3
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fail() { say "FAILED: $*  -> validation NOT recorded"; exit 1; }
cd $D
say "chain2 start (refusal rounds)"
TRAIN=$(py -3.13 -c "import json;print(' '.join(r+'.npz' for r in json.load(open('project/v6/roads/training_roads.json'))['training']+json.load(open('project/v6/roads/training_roads.json'))['recorded_but_validation']))")
for round in 1 2 3 4 5 6; do
  (cd $D/project/v6/roads/recovery_limits && md5sum $TRAIN) > /tmp/val_md5_train.txt
  py -3.13 -u project/v6/research/recovery_limits_gpu.py --merge 3 > $R/val_limits_merge.log 2>&1 || fail "limits merge"
  (cd $D/project/v6/roads/recovery_limits && md5sum $TRAIN) | diff -q - /tmp/val_md5_train.txt >/dev/null || fail "training roads' limits changed by the merge"
  bad=0
  for s in 1 2 3; do
    VERIFY_ROADS=$ROADS VERIFY_SEED=$s VERIFY_OUT=recovery_verify_val_s$s.csv py -3.13 -u project/v6/research/recovery_verify.py > $R/recovery_verify_val_s$s.log 2>&1 || fail "verify main seed $s"
    say "round $round main seed $s: $(grep UNSAFE $R/recovery_verify_val_s$s.log)"
    grep -q "| UNSAFE 0 " $R/recovery_verify_val_s$s.log || bad=1
    HAVE=$(for r in ${ROADS//,/ }; do [ -f $D/project/v6/roads/recovery_limits_v2/$r.npz ] && echo -n "$r,"; done)
    if [ -n "$HAVE" ]; then
      VERIFY_ROADS=${HAVE%,} VERIFY_LIM=$D/project/v6/roads/recovery_limits_v2 VERIFY_SEED=$s VERIFY_OUT=recovery_verify_val_v2_s$s.csv py -3.13 -u project/v6/research/recovery_verify.py > $R/recovery_verify_val_v2_s$s.log 2>&1 || fail "verify v2 seed $s"
      say "round $round v2 seed $s: $(grep UNSAFE $R/recovery_verify_val_v2_s$s.log)"
      grep -q "| UNSAFE 0 " $R/recovery_verify_val_v2_s$s.log || fail "v2 tables unsafe (no refusal path for v2 yet)"
    fi
  done
  [ $bad = 0 ] && break
  (cd $R && py -3.13 add_refusals.py recovery_verify_val_s1.csv recovery_verify_val_s2.csv recovery_verify_val_s3.csv) >> $LOG 2>&1 || fail "add refusals"
  [ $round = 6 ] && fail "still unsafe after 6 rounds"
done
touch $D/project/recordings_v6/_tight_edge_verified_val
say "all checks passed (UNSAFE 0, 3 seeds); waiting for the extra recording to finish"
while [ "$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process | ? { \$_.Name -like 'python*' -and \$_.CommandLine -match 'night_v6.py' } | Measure-Object).Count" | tr -dc 0-9)" != "0" ]; do sleep 60; done
say "extra recording finished; starting the validation recording (4 simulators)"
V6_VALIDATION=1 py -3.13 -u project/recording/night_v6.py --start 4 >> project/recordings_v6/_night_val_stdout.txt 2>> project/recordings_v6/_night_val_stderr.txt
say "validation night_v6 exited ($?)"
