#!/bin/bash
# LeCaRD, diagnosis = claude-haiku-5.5, FAST scoring path.
#
# The label carries `-fast` because this arm differs from the gpt-oss
# baseline in TWO things, not one: the proposer and the scoring path. FAST
# is verified identical for NDCG@30 (576/576 on LeCaRDv2) but NOT for the
# per-view evidence table the diagnosis prompt shows the LLM -- the semantic
# view's returned SET matched in only 15 of 200 queries -- so the loop can
# see different evidence and propose differently. Reading this arm against
# the baseline has to account for that.
#
# The question it asks is still worth asking: gpt-oss found NOTHING on
# LeCaRD (0/5 replicates kept theta_0, every proposal -0.05 to -0.14). Does
# a proposer that follows instructions better do any better where the
# fold is this small (train 79 / val 8 / test 20)?
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOCK=logs/.lecardhf.lock
mkdir "$LOCK" 2>/dev/null || { echo "이미 실행 중" >&2; exit 3; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
export FAST_RESCORE=1 SEMANTIC_DEVICE=cuda:1
LOG=logs/lecard_haiku_fast.log
LABEL="final-5x-haikudiag-fast"
for i in 1 2 3 4 5; do
  echo "##### $(date '+%H:%M:%S') rep $i/5 (haiku 진단 + FAST 채점)" >> $LOG
  python3 legal_evolve.py --dataset LeCaRD --split train --rounds 7 \
    --recipes bundles --seed "$i" --label "$LABEL" --out evolution_final \
    --model anthropic/claude-haiku-5.5 >> $LOG 2>&1
done
echo "##### $(date '+%H:%M:%S') 보고" >> $LOG
python3 report_final.py --dir evolution_final --label "$LABEL" \
  --datasets LeCaRD --out measurements/final_report_lecard_haikufast.json >> $LOG 2>&1
echo "##### $(date '+%H:%M:%S') LECARD-HAIKU-FAST DONE" >> $LOG
