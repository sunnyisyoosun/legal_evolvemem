#!/bin/bash
# learn_recipes on all four datasets, GPU rescoring.
#
# The mechanism has existed since 11-13 and has never produced a card:
# `measurements/learned_recipes.json` is {"admitted": [], "rejected": []}.
# That emptiness is a result, not a gap -- but it is the result of never
# having been run, which is a different statement from "the LLM cannot
# propose a recipe". This run separates the two.
#
# Separate stores per dataset: the dedup check compares against whatever
# the store holds, so one shared file would give the later datasets a
# bigger collision set and make their proposals look more duplicated than
# they are.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOCK=logs/.recipes.lock
mkdir "$LOCK" 2>/dev/null || { echo "이미 실행 중" >&2; exit 3; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
export FAST_RESCORE=1
for ds in LeCaRDv2 COLIEE LEGAR_stricter LeCaRD; do
  echo "##### $(date '+%H:%M:%S') $ds 시작" >> logs/recipes.log
  python3 -u learn_recipes.py --dataset "$ds" --proposals 8 \
    --temperature 0.8 \
    --store "measurements/learned_recipes_${ds}.json" \
    >> logs/recipes_$ds.log 2>&1
  echo "##### $(date '+%H:%M:%S') $ds 종료 rc=$?" >> logs/recipes.log
done
echo "##### $(date '+%H:%M:%S') RECIPES ALL DONE" >> logs/recipes.log
