#!/bin/sh
# COLIEE's seven per-class (Axis A) loop runs, on the DEDUPLICATED corpus.
#
# A separate tree, not `evolution_percat/`. The existing COLIEE per-class runs
# there are the ORIGINAL corpus and stay as that record; worse, they are in the
# pre-2026-11-30 layout (rounds directly under {class}/COLIEE/), which makes
# `resolve_run_dir` short-circuit on them and never look deeper -- a new run
# written beside them would be INVISIBLE to every reader. One corpus per tree.
set -u
cd /home/yoosun/legal/evolve_legal
export FAST_RESCORE=1
LOG=logs/percat_dedup_COLIEE.log
mkdir -p logs

# train n: 581 / 171 / 153 / 151 / 39 / 28 / 25 = 1148
for cl in A_난민이민 A_행정기타 A_기타 A_지식재산 A_형사 A_조세 A_노동연금; do
  echo "##### $(date '+%m-%d %H:%M:%S') COLIEE / $cl" >> $LOG
  python3 legal_evolve.py --dataset COLIEE --split train --rounds 7 \
    --legal-class "$cl" --out evolution_percat_dedup --label "$cl" >> $LOG 2>&1
  echo "##### $(date '+%m-%d %H:%M:%S') COLIEE / $cl rc=$?" >> $LOG
done
echo "##### $(date '+%m-%d %H:%M:%S') PERCAT DEDUP DONE" >> $LOG
