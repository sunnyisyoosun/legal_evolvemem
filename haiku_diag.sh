#!/bin/bash
# The DIAGNOSIS model as a variable. Separate label, so it never mixes with
# the gpt-oss-120b runs: this is a tier-(1) change -- the loop's head -- and
# the subject of the experiment changes with it.
#
# Five replicates, not one. sigma on LeCaRDv2 is 0.0023, so a single-run
# difference between two proposers would be smaller than the noise of
# either. The whole reason this is affordable is the call count: 7 rounds x
# 5 reps = 35 calls, about $0.09.
#
# Prediction on record before the result: little or no change. The loop
# converged on `rrf` + `semantic_top_k=200`, which is the END of the range a
# human opened, and the 11-30 control arm attributed +0.013 of the +0.018 to
# that range. A better proposer cannot raise a ceiling the range sets.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOCK=logs/.haikudiag.lock
mkdir "$LOCK" 2>/dev/null || { echo "이미 실행 중" >&2; exit 3; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
LOG=logs/haiku_diag.log
LABEL="final-5x-haikudiag"
for i in 1 2 3 4 5; do
  echo "##### $(date '+%H:%M:%S') rep $i/5 (진단 anthropic/claude-haiku-5.5)" >> $LOG
  python3 legal_evolve.py --dataset LeCaRDv2 --split train --rounds 7 \
    --recipes bundles --seed "$i" --label "$LABEL" --out evolution_final \
    --model anthropic/claude-haiku-5.5 >> $LOG 2>&1
done
echo "##### $(date '+%H:%M:%S') 보고" >> $LOG
python3 report_final.py --dir evolution_final --label "$LABEL" \
  --datasets LeCaRDv2 --out measurements/final_report_haikudiag.json >> $LOG 2>&1
echo "##### $(date '+%H:%M:%S') HAIKUDIAG DONE" >> $LOG
