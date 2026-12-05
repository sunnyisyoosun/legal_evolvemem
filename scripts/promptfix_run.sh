#!/bin/bash
# Arm A: the same loop under the FIXED Decision Rubric.
#
# What changed in the instruction (168be36): criterion 2 no longer
# recommends a reranking lever the action space has dropped; criterion 1
# carries the RRF arithmetic (1/(60+rank), so depth past ~100 buys
# candidates RRF cannot lift); criterion 2 no longer asserts "low score ->
# ordering problem"; and the prompt now SHOWS the recall numbers it tells
# the model to read (`view.recall`: gold that exist / in the pool / in the
# top N).
#
# The question this arm answers: "proposer model does not matter" was
# measured while the prompt withheld what we knew and pointed at two
# measured dead ends. Whether that result is about the models or about the
# instruction is not decidable from the runs we have.
#
# A separate --label so it cannot mix with final-5x, and the run's
# config.yaml now records the prompt digest (zh:d9b76206adc5 vs the old
# prompt's) so the two sets are distinguishable in the record.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOCK=logs/.promptfix.lock
mkdir "$LOCK" 2>/dev/null || { echo "이미 실행 중" >&2; exit 3; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
export FAST_RESCORE=1
LABEL=promptfix-5x
for i in 1 2 3 4 5; do
  echo "##### $(date '+%H:%M:%S') rep $i 시작" >> logs/promptfix.log
  python3 legal_evolve.py --dataset LeCaRDv2 --split train --rounds 7 \
    --recipes bundles --seed "$i" --label "$LABEL" --out evolution_final \
    >> logs/promptfix.log 2>&1
  echo "##### $(date '+%H:%M:%S') rep $i 종료 rc=$?" >> logs/promptfix.log
done
echo "##### $(date '+%H:%M:%S') PROMPTFIX ALL DONE" >> logs/promptfix.log
