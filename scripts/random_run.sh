#!/bin/bash
# 무작위 탐색 대조군. 루프와 같은 예산(7라운드 × 5시드), 시드만 다르다.
#
#   ./scripts/random_run.sh                 # LeCaRDv2
#   ./scripts/random_run.sh COLIEE LEGAR_stricter
#
# 데이터셋마다 락이 따로다 -- 둘을 동시에 돌리는 것이 안전하고, 같은
# 데이터셋을 두 번 띄우는 것은 막아야 한다(같은 label 디렉터리에 쓴다).
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
export FAST_RESCORE=1
for ds in "${@:-LeCaRDv2}"; do
  LOCK="logs/.random_$ds.lock"
  mkdir "$LOCK" 2>/dev/null || { echo "$ds 이미 실행 중" >&2; continue; }
  LOG="logs/random_$ds.log"
  for i in 1 2 3 4 5; do
    echo "##### $(date '+%H:%M:%S') $ds seed $i" >> "$LOG"
    python3 -u random_search.py --dataset "$ds" --seed "$i" --rounds 7 \
      --label random-5x >> "$LOG" 2>&1
  done
  echo "##### $(date '+%H:%M:%S') $ds 채점" >> "$LOG"
  python3 -u report_final.py --datasets "$ds" --label random-5x \
    --select-rule cv >> "$LOG" 2>&1
  echo "##### $(date '+%H:%M:%S') $ds RANDOM DONE" >> "$LOG"
  rmdir "$LOCK" 2>/dev/null
done
