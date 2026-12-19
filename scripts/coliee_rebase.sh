#!/bin/sh
# COLIEE re-base on the deduplicated corpus: floor, then the loop and the three
# control arms. The corpus was replaced by `build.py dedup --write` (5452 ->
# 4947 docs, 505 doc_ids remapped, 360 queries' gold remapped, 0 gold pairs
# collapsed); the original is archived as corpus/COLIEE_orig_*.
#
# The floor comes FIRST and the runs wait for it. `--acceptance-threshold auto`
# reads measurements/noise_floor.json, so a run started before the re-derivation
# would judge its rounds against the OLD corpus's floor -- a round would record
# evidence the configuration did not produce (METHODOLOGY 13).
#
# New labels, not the old ones. `arm.sh` counts completed replicates inside
# `evolution_final/{ds}/{label}/` and TOPS UP to five, so reusing `randalign-5x`
# would see the original-corpus seeds as done and run nothing -- and whatever it
# did run would be scored together with them. One corpus per label.
set -u
cd /home/yoosun/legal/evolve_legal
export FAST_RESCORE=1
LOG=logs/coliee_rebase.log
mkdir -p logs

echo "##### $(date '+%m-%d %H:%M:%S') floor 재유도 (train)" >> $LOG
python3 -u measure.py floor --datasets COLIEE --split train >> $LOG 2>&1 || {
  echo "##### floor 실패 -- 런을 시작하지 않는다" >> $LOG; exit 1; }
echo "##### $(date '+%m-%d %H:%M:%S') floor DONE" >> $LOG

# Two streams, not four: one GPU and one index. The loop is the long pole
# (5 reps x 7 rounds, 1 diagnosis call per round); the arms carry no LLM call.
(
  for i in 1 2 3 4 5; do
    echo "##### $(date '+%m-%d %H:%M:%S') 루프 rep $i/5" >> logs/dedup-5x_COLIEE.log
    python3 -u legal_evolve.py --dataset COLIEE --split train --rounds 7 \
      --recipes bundles --seed "$i" --label dedup-5x --out evolution_final \
      >> logs/dedup-5x_COLIEE.log 2>&1
    echo "##### $(date '+%m-%d %H:%M:%S') 루프 rep $i rc=$?" >> logs/dedup-5x_COLIEE.log
  done
  echo "##### $(date '+%m-%d %H:%M:%S') 채점" >> logs/dedup-5x_COLIEE.log
  python3 -u report_final.py --datasets COLIEE --label dedup-5x \
    --select-rule cv >> logs/dedup-5x_COLIEE.log 2>&1
  echo "##### $(date '+%m-%d %H:%M:%S') LOOP ALL DONE" >> logs/dedup-5x_COLIEE.log
) &
(
  # script          label             (the three arms of PAPER 4.2, depth
  # random_search   randdedup-5x       already aligned: measurement.LOOP_DEPTH
  # optuna_capped   tpecapdedup-5x     is (0,200) for all three, so there is
  # optuna_search   tpededup-5x        no separate "align" condition now)
  for pair in "random_search.py randdedup-5x" \
              "optuna_capped.py tpecapdedup-5x" \
              "optuna_search.py tpededup-5x"; do
    sc=${pair%% *}; lab=${pair##* }
    echo "##### $(date '+%m-%d %H:%M:%S') 대조군 $lab" >> logs/coliee_rebase_arms.log
    sh scripts/arm.sh "$sc" "$lab" COLIEE >> logs/coliee_rebase_arms.log 2>&1
    echo "##### $(date '+%m-%d %H:%M:%S') 대조군 $lab rc=$?" >> logs/coliee_rebase_arms.log
    python3 -u report_final.py --datasets COLIEE --label "$lab" \
      --select-rule cv >> logs/coliee_rebase_arms.log 2>&1
  done
  echo "##### $(date '+%m-%d %H:%M:%S') ARMS ALL DONE" >> logs/coliee_rebase_arms.log
) &
wait
echo "##### $(date '+%m-%d %H:%M:%S') COLIEE REBASE DONE" >> $LOG
