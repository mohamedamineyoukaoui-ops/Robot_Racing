#!/bin/bash
# 2026-12-04 night: the 12 held-out VALIDATION roads (never recorded). Unattended chain:
#  1 recovery limits (3 parts, recovery_limits_part4-6of3.csv) -> merge (old 86 roads' npz must stay byte-identical)
#  2 tight-bend edge tables (noise_limits_gpu --edge-only) -> merge (old v2 npz byte-identical)
#  3 acceptance: recovery_verify on the 12 roads, main limits + v2 tables, 3 seeds each: UNSAFE must be 0
#  4 wait until the extra recording (night_v6, V6_EXTRA) has exited, then V6_VALIDATION=1 night_v6 --start 4
# Any failure: STOP, nothing recorded (logged in recordings_v6/_val_chain.log).
D=/c/Users/user/DonkeySim/driver
R=$D/project/v6/research
LOG=$D/project/recordings_v6/_val_chain.log
ROADS=loop_v6_mix12,loop_v6_mix18,loop_v6_mix26,loop_v6_mix38,loop_v6_mix60,loop_v6_mix62,loop_v6_mix63,loop_v6_mix71,loop_v6_mix8,loop_v6_mix9,loop_v6_warehouse3,loop_v6_warren3
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fail() { say "FAILED: $*  -> validation NOT recorded"; exit 1; }
cd $D

say "chain start"
while [ ! -f $R/recovery_limits_part4of3.csv ] || [ ! -f $R/recovery_limits_part5of3.csv ] || [ ! -f $R/recovery_limits_part6of3.csv ]; do
  for k in 0 1 2; do grep -q "Traceback" $R/val_limits_part$k.log && fail "limits part $k crashed"; done
  sleep 60
done
say "limits parts done"
(cd $D/project/v6/roads/recovery_limits && md5sum *.npz) > /tmp/val_md5_before.txt
py -3.13 -u project/v6/research/recovery_limits_gpu.py --merge 3 > $R/val_limits_merge.log 2>&1 || fail "limits merge"
(cd $D/project/v6/roads/recovery_limits && md5sum $(awk '{print $2}' /tmp/val_md5_before.txt)) | diff -q - /tmp/val_md5_before.txt >/dev/null || fail "old limits changed by the merge"
for r in ${ROADS//,/ }; do [ -f $D/project/v6/roads/recovery_limits/$r.npz ] || fail "no limits for $r"; done
say "limits merged: 12 new roads, old npz identical"

while ! grep -q "memory at the end" $R/val_edge_tight_part0.log || ! grep -q "memory at the end" $R/val_edge_tight_part1.log; do
  for k in 0 1; do grep -q "Traceback" $R/val_edge_tight_part$k.log && fail "edge-only part $k crashed"; done
  sleep 60
done
(cd $D/project/v6/roads/recovery_limits_v2 && md5sum *.npz) > /tmp/val_md5v2_before.txt
py -3.13 -u project/v6/research/noise_limits_gpu.py --merge 1 > $R/val_edge_merge.log 2>&1 || fail "v2 merge"
(cd $D/project/v6/roads/recovery_limits_v2 && md5sum $(awk '{print $2}' /tmp/val_md5v2_before.txt)) | diff -q - /tmp/val_md5v2_before.txt >/dev/null || fail "old v2 tables changed by the merge"
say "v2 merged: $(tail -n 5 $R/val_edge_merge.log | tr '\n' ' ')"

for s in 1 2 3; do
  VERIFY_ROADS=$ROADS VERIFY_SEED=$s VERIFY_OUT=recovery_verify_val_s$s.csv py -3.13 -u project/v6/research/recovery_verify.py > $R/recovery_verify_val_s$s.log 2>&1 || fail "verify main seed $s"
  grep -q "| UNSAFE 0 " $R/recovery_verify_val_s$s.log || fail "main limits seed $s: $(grep UNSAFE $R/recovery_verify_val_s$s.log)"
  say "verify main limits seed $s: $(grep UNSAFE $R/recovery_verify_val_s$s.log)"
  HAVE=$(for r in ${ROADS//,/ }; do [ -f $D/project/v6/roads/recovery_limits_v2/$r.npz ] && echo -n "$r,"; done)
  [ -z "$HAVE" ] && { say "verify v2: none of the 12 roads has tight bends"; continue; }
  VERIFY_ROADS=${HAVE%,} VERIFY_LIM=$D/project/v6/roads/recovery_limits_v2 VERIFY_SEED=$s VERIFY_OUT=recovery_verify_val_v2_s$s.csv py -3.13 -u project/v6/research/recovery_verify.py > $R/recovery_verify_val_v2_s$s.log 2>&1 || fail "verify v2 seed $s"
  if grep -q "UNSAFE" $R/recovery_verify_val_v2_s$s.log; then
    grep -q "| UNSAFE 0 " $R/recovery_verify_val_v2_s$s.log || fail "v2 seed $s: $(grep UNSAFE $R/recovery_verify_val_v2_s$s.log)"
  fi
  say "verify v2 seed $s: $(grep UNSAFE $R/recovery_verify_val_v2_s$s.log || echo 'no tight-bend roads')"
done
touch $D/project/recordings_v6/_tight_edge_verified_val
say "all checks passed (UNSAFE 0); waiting for the extra recording to finish"

while [ "$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process | ? { \$_.Name -like 'python*' -and \$_.CommandLine -match 'night_v6.py' } | Measure-Object).Count" | tr -dc 0-9)" != "0" ]; do sleep 60; done
say "extra recording finished; starting the validation recording (4 simulators)"
V6_VALIDATION=1 py -3.13 -u project/recording/night_v6.py --start 4 >> project/recordings_v6/_night_val_stdout.txt 2>> project/recordings_v6/_night_val_stderr.txt
say "validation night_v6 exited ($?)"
