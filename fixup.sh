#!/bin/bash
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
export HF_HUB_OFFLINE=1
LOG=logs/fixup.log
step() { echo "" >> $LOG; echo "##### $(date '+%H:%M:%S') $*" >> $LOG; }

step "1/4 ep3 재기록 (오염 표식 -- 9셀이 진단으로 내려간다)"
python3 measure.py rerank --datasets LeCaRDv2 --variant hardneg_ep3 >> $LOG 2>&1
python3 measure.py rerank --datasets LeCaRD --variant hardneg_ep3 >> $LOG 2>&1

step "2/4 어제 빠뜨린 둘: LEGAR ft / LEGAR bge_ko"
python3 measure.py rerank --datasets LEGAR_stricter --variant ft >> $LOG 2>&1
python3 measure.py rerank --datasets LEGAR_stricter --variant bge_ko >> $LOG 2>&1

step "3/4 LEGAR bge 도 (표본이라 커버리지에서 막힐 것이다 -- 확인용)"
python3 measure.py rerank --datasets LEGAR_stricter --variant bge >> $LOG 2>&1

step "4/4 게이트 (4c5~4c8 은 seams 에 있다)"
for ds in LeCaRDv2 LeCaRD COLIEE LEGAR_stricter; do
  for g in levers prompt seams; do
    echo "--- $ds/$g" >> $LOG
    python3 verify.py --only $g --dataset $ds 2>&1 | grep -E "GATE|rerank rows|R8" | tail -2 >> $LOG
  done
done
step "FIXUP DONE"
