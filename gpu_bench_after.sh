#!/bin/bash
# Equivalence first, wiring second. Waits for the whole run to finish
# because `legal_retriever.py` is re-read by every new replicate process --
# editing it mid-run would change the code path of the replicates still to
# come, and the 20 runs have to be one condition.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOG=logs/gpu_bench.log
echo "##### $(date '+%H:%M:%S') 전체 실행 완료 대기 (REPORT DONE)" >> $LOG
until grep -q "REPORT DONE" logs/final.log 2>/dev/null; do sleep 120; done
echo "##### $(date '+%H:%M:%S') 동등성 + 속도 (LeCaRDv2, 질의 200)" >> $LOG
python3 -u bench_semantic.py --dataset LeCaRDv2 --queries 200 --device cuda:1 >> $LOG 2>&1
echo "##### $(date '+%H:%M:%S') 같은 검사, LEGAR (문서 수가 가장 많다)" >> $LOG
python3 -u bench_semantic.py --dataset LEGAR_stricter --queries 200 --device cuda:1 >> $LOG 2>&1
echo "##### $(date '+%H:%M:%S') BENCH DONE -- 상위 30 순위가 전부 동일할 때만 배선한다" >> $LOG
