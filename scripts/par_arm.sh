#!/bin/bash
# 한 데이터셋의 다섯 시드를 **병렬**로. 48 코어에 부하 18 이고 메모리가
# 170 GB 남아 있으므로 순차로 돌릴 이유가 없다 -- LEGAR 는 시드당 13 분
# (train 4,228 × 8 채점)이라 순차면 65 분, 병렬이면 ~15 분이다.
#
#   ./scripts/par_arm.sh <script> <label> <dataset>
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
SCRIPT=$1; LABEL=$2; DS=$3
LOCK="logs/.par_${LABEL}_${DS}.lock"
mkdir "$LOCK" 2>/dev/null || { echo "$LABEL/$DS 이미 실행 중" >&2; exit 3; }
export FAST_RESCORE=1
LOG="logs/${LABEL}_${DS}.log"
for i in 1 2 3 4 5; do
  ( python3 -u "$SCRIPT" --dataset "$DS" --seed "$i" --trials 7 \
      --label "$LABEL" > "logs/${LABEL}_${DS}_seed$i.log" 2>&1
    echo "##### $(date '+%H:%M:%S') $DS seed $i rc=$?" >> "$LOG" ) &
done
wait
echo "##### $(date '+%H:%M:%S') $DS 채점" >> "$LOG"
python3 -u report_final.py --datasets "$DS" --label "$LABEL" \
  --select-rule cv >> "$LOG" 2>&1
echo "##### $(date '+%H:%M:%S') $DS ${LABEL} DONE" >> "$LOG"
rmdir "$LOCK" 2>/dev/null
