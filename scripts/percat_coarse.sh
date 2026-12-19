#!/bin/bash
# Axis A at two granularities: 8 classes (as reported) vs 3 legal groups.
#
# ADMIT=1 adds measure.py's --admit: the per-class choice goes through this
# project's acceptance bar instead of a bare argmax. Same script, so the two
# conditions cannot drift apart in anything else.
#
# The question: per-category overrides did not transfer (val +0.0101
# significant -> test +0.0015 not). Two readings -- the idea is wrong, or the
# per-class fold was too small to fit anything. Coarsening holds the idea
# fixed and multiplies per-group n by ~2.7, so the readings separate.
#
# fit_apply picks each class's best config from grid_classes() on TRAIN and
# scores it on TEST, which is what per_category_overrides does at inference.
# One process per dataset, fine then coarse inside it, so four indexes are in
# memory at once rather than eight.
cd /home/yoosun/legal/evolve_legal
export ALLOW_TEST=1 FAST_RESCORE=1
ADMIT=${ADMIT:-}
if [ -n "$ADMIT" ]; then AFLAG="--admit"; TAG="admit"; else AFLAG=""; TAG="argmax"; fi
SUM=results/percat_${TAG}.md
{ echo "# Axis A with the admission bar: 8 classes vs 3 coarse groups"
  echo; echo "started $(date '+%F %H:%M:%S')  FAST_RESCORE=1"; echo; } > "$SUM"
for DS in LeCaRDv2 COLIEE LEGAR_stricter LeCaRD; do
  (
    for MODE in fine coarse; do
      FLAG=""; [ "$MODE" = coarse ] && FLAG="--coarse"
      python3 -u measure.py grid --grid classes --dataset "$DS" --fit-apply \
        $FLAG $AFLAG > "logs/percat_${TAG}_${MODE}_${DS}.log" 2>&1
      echo "  $DS/$MODE done $(date '+%H:%M:%S')" >> "$SUM"
    done
  ) &
done
wait
echo "" >> "$SUM"; echo "ALL DONE $(date '+%F %H:%M:%S')" >> "$SUM"
