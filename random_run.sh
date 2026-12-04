#!/bin/bash
# 무작위 탐색 대조군 5반복. 루프와 같은 예산(7라운드), 시드만 다르다.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOCK=logs/.random.lock
mkdir "$LOCK" 2>/dev/null || { echo "이미 실행 중" >&2; exit 3; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
export FAST_RESCORE=1
for i in 1 2 3 4 5; do
  echo "##### $(date '+%H:%M:%S') seed $i" >> logs/random.log
  python3 -u random_search.py --dataset LeCaRDv2 --seed "$i" --rounds 7 \
    --label random-5x >> logs/random.log 2>&1
done
echo "##### $(date '+%H:%M:%S') 채점" >> logs/random.log
python3 -u report_final.py --datasets LeCaRDv2 --label random-5x \
  --select-rule cv >> logs/random.log 2>&1
echo "##### $(date '+%H:%M:%S') RANDOM DONE" >> logs/random.log
