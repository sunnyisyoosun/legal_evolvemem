#!/bin/bash
# TPE 대조군, step cap 있음. 데이터셋마다 락이 따로다.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
export FAST_RESCORE=1
for ds in "${@:-LeCaRDv2}"; do
  LOCK="logs/.tpecap_$ds.lock"
  mkdir "$LOCK" 2>/dev/null || { echo "$ds 이미 실행 중" >&2; continue; }
  LOG="logs/tpecap_$ds.log"
  for i in 1 2 3 4 5; do
    echo "##### $(date '+%H:%M:%S') $ds seed $i" >> "$LOG"
    python3 -u optuna_capped.py --dataset "$ds" --seed "$i" --trials 7 \
      --label tpecap-5x >> "$LOG" 2>&1
    RC=$?
    echo "##### $(date '+%H:%M:%S') $ds seed $i rc=$RC" >> "$LOG"
  done
  echo "##### $(date '+%H:%M:%S') $ds 채점" >> "$LOG"
  python3 -u report_final.py --datasets "$ds" --label tpecap-5x \
    --select-rule cv >> "$LOG" 2>&1
  echo "##### $(date '+%H:%M:%S') $ds TPECAP DONE" >> "$LOG"
  rmdir "$LOCK" 2>/dev/null
done
