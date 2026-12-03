#!/bin/bash
# Listwise arm on OpenRouter. No GPU: the four local cards are at 100% with
# the Qwen arms, and this one needs no logits.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOG=logs/listwise.log
echo "##### $(date '+%H:%M:%S') 리스트와이즈 캐시 (깊이 30, 질의당 1콜)" >> $LOG
python3 -u listwise_rerank.py --dataset LeCaRDv2 --depth 30 --doc-chars 900 \
  --workers 16 >> $LOG 2>&1
echo "##### $(date '+%H:%M:%S') 기록 (깊이 30 행만 해석 가능하다)" >> $LOG
python3 measure.py rerank --datasets LeCaRDv2 --variant listwise30 >> $LOG 2>&1
for g in levers prompt seams; do
  echo "--- LeCaRDv2/$g" >> $LOG
  python3 verify.py --only $g --dataset LeCaRDv2 2>&1 | grep -E "GATE|rerank rows" | tail -2 >> $LOG
done
echo "##### $(date '+%H:%M:%S') LISTWISE DONE" >> $LOG
