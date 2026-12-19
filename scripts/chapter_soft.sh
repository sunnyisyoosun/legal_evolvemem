#!/bin/bash
# Is the chapter filter better as a PRIOR than as a GATE?
#
# The per-category experiment localised the cost of the hard mask on one
# LEGAR class (A_금융및보험, train delta -0.1668, gold cited out of chapter).
# Turning the filter off per class is capped at effect x coverage (+0.0010
# overall). CHAPTER_SOFT demotes out-of-chapter documents instead of deleting
# them, which applies to every query rather than 1.4% of them.
#
# Four conditions on the grid's `best+filter` base, train fold, paired by
# query via score_base's --out. Nothing new is scored: these are flags on the
# probe that already exists.
cd /home/yoosun/legal/evolve_legal
export FAST_RESCORE=1 ALLOW_TEST=1
# SPLIT=val|test checks transfer: PAPER 9.7 was measured on train only, and a
# fixed on/off comparison has no selection on train -- but "no selection bias"
# is not "the same size on another fold", and 9.7 rests on LEGAR's null.
SPLIT=${SPLIT:-train}
# CONDS lets a transfer run skip the soft variants, which are already refuted.
CONDS=${CONDS:-"hard soft05 soft08 off"}
BASE="--set fusion_mode=weighted_sum --set keyword_top_k=100 \
--set weight_keyword=1.0 --set weight_semantic=0.3 --set structured_top_k=0 \
--set enable_entity_swap=true --set entity_swap_keyword_k=100"
SUM=results/chapter_soft_${SPLIT}.md
{ echo "# Chapter filter: hard mask vs soft demotion vs off (train)"
  echo; echo "started $(date '+%F %H:%M:%S')"; echo; } > "$SUM"
# DATASETS 로 한 데이터셋만 다시 잴 수 있다 -- COLIEE 는 중복 제거 코퍼스로
# 재기준화했으므로 그 칸만 교체한다(§9.6).
for DS in ${DATASETS:-LeCaRDv2 COLIEE LEGAR_stricter LeCaRD}; do
  (
    for C in $CONDS; do
      case $C in
        hard)   SOFT=0;   FILT="--set enable_chapter_filter=true" ;;
        soft05) SOFT=0.5; FILT="--set enable_chapter_filter=true" ;;
        soft08) SOFT=0.8; FILT="--set enable_chapter_filter=true" ;;
        off)    SOFT=0;   FILT="" ;;
      esac
      CHAPTER_SOFT=$SOFT python3 -u probes/score_base.py --dataset "$DS" --split "$SPLIT" \
        $BASE $FILT --out "results/chapter_${C}_${DS}_${SPLIT}.json" \
        > "logs/chapter_${C}_${DS}_${SPLIT}.log" 2>&1
      echo "  $DS/$C done $(date '+%H:%M:%S')" >> "$SUM"
    done
  ) &
done
wait
echo "" >> "$SUM"; echo "ALL DONE $(date '+%F %H:%M:%S')" >> "$SUM"
