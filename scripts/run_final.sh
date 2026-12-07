#!/bin/bash
# The paper's run. Five replicates x four datasets, 7 rounds, bundles wired.
#
# Five because a single run's delta is not an effect -- sigma on LeCaRDv2 was
# +-0.0027 across five replicates on 11-30, and the one-run difference we
# nearly reported as an improvement was smaller than that. Seven rounds and
# `--recipes bundles` because every earlier run used them and a comparison
# needs the same shape.
#
# Datasets run in PARALLEL (independent) and replicates SEQUENTIALLY within a
# dataset, so the wall clock is LEGAR's: ~50 min x 5.
#
# The loop's head stays gpt-oss-120b. The rewrite WRITER is haiku-5.5, which
# is a cached input, not a participant in the loop -- two different roles.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOCK=logs/.final.lock
mkdir "$LOCK" 2>/dev/null || { echo "이미 실행 중" >&2; exit 3; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
LOG=logs/final.log
OUT=evolution_final
LABEL="final-5x"
REPS=5

echo "##### $(date '+%H:%M:%S') 승격 완료 대기 (LEGAR 라이브 stamp 가 haiku 인가)" >> $LOG
# Two conditions, not one. The live stamp flips the moment the cache is
# copied, but the VERDICT row is still the one measured with the old writer,
# and gate 4c9 then refuses it -- correctly -- so LEGAR would start its runs
# with the rewrite lever dropped while a fresh measurement might admit it.
# Wait for the row to name the live writer too.
until grep -q "anthropic/claude-haiku-5.5" cache/rewrite/LEGAR_stricter.stamp 2>/dev/null \
   && python3 -c "
import json,sys
r=((json.load(open('measurements/rule_lifts.json')).get('LEGAR_stricter') or {}).get('rules') or {}).get('strip_normalize') or {}
sys.exit(0 if 'haiku' in str(r.get('cache_stamp','')) else 1)" 2>/dev/null; do sleep 60; done
for ds in LeCaRD LeCaRDv2 COLIEE LEGAR_stricter; do
  echo "  $ds: $(cat cache/rewrite/$ds.stamp)" >> $LOG
done

echo "##### $(date '+%H:%M:%S') 게이트 (29칸, 병렬)" >> $LOG
# 목록도 판정 기록도 scripts/gate.sh 한 곳에만 있다. 이 블록이 여기 복사돼
# 있던 동안 기록기가 그룹 목록을 따로 들고 있었고, ONCE 에 paper 를 넣었을 때
# 칸은 돌면서 판정에서는 빠졌다.
bad=0
sh scripts/gate.sh "$LOG.gate" || bad=1
cat "$LOG.gate" >> $LOG; rm -f "$LOG.gate"

if [ "$bad" = "1" ]; then
  echo "##### 게이트 실패 -- 실행하지 않는다. 한 라운드가 설정이 만들지 않은 증거를 기록한다" >> $LOG
  exit 1
fi

for ds in LeCaRD LeCaRDv2 COLIEE LEGAR_stricter; do
(
  for i in $(seq 1 $REPS); do
    echo "##### $(date '+%H:%M:%S') $ds rep $i/$REPS" >> logs/final_$ds.log
    python3 legal_evolve.py --dataset "$ds" --split train --rounds 7 \
      --recipes bundles --seed "$i" --label "$LABEL" --out "$OUT" \
      >> logs/final_$ds.log 2>&1
  done
  echo "##### $(date '+%H:%M:%S') $ds ALL REPS DONE" >> logs/final_$ds.log
) &
done
wait
echo "##### $(date '+%H:%M:%S') FINAL DONE" >> $LOG
for ds in LeCaRD LeCaRDv2 COLIEE LEGAR_stricter; do
  echo "--- $ds" >> $LOG
  python3 runs.py select --dataset "$ds" --dir "$OUT" >> $LOG 2>&1
done
echo "##### $(date '+%H:%M:%S') SELECT DONE" >> $LOG

echo "##### $(date '+%H:%M:%S') 최종 보고: train / val / test (반복별)" >> $LOG
python3 report_final.py --dir "$OUT" --label "$LABEL" >> $LOG 2>&1
echo "##### $(date '+%H:%M:%S') REPORT DONE" >> $LOG
