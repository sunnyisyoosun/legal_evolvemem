#!/bin/bash
# Same prompt, same datasets, different WRITER. The three refused verdicts
# (LeCaRD -0.0152, LeCaRDv2 +0.0026, COLIEE +0.0024) rest on rewrites that
# gpt-oss-120b produced; a rule's effect is the effect of that instruction
# as executed by that writer, and nothing has ever varied the writer.
#
# The live caches stay on disk: a variant is written to <ds>__<tag>.json and
# measured into table["<ds>__<tag>"], so the old verdict and the new one sit
# side by side instead of one erasing the other.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1

# One instance only. Four copies of this script ran at once earlier today --
# the first three died on 401 but their per-dataset loops kept going -- and
# they wrote the SAME variant files: the keyless instances filled
# LeCaRDv2__haiku55.json with 600 empty values on top of a run that was
# succeeding. The same collision cost the LEGAR sampled cache yesterday.
LOCK=logs/.rewriters.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "이미 실행 중이다 ($LOCK). 중복 실행이 변종 캐시를 덮는다." >&2
  exit 3
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
# The key is read by query_rewrite.py from config.py directly. Passing
# it through the shell gave 401 "Missing Authentication header" twice,
# and argv would expose it in `ps` on a shared machine.

LOG=logs/rewriters.log
step() { echo "" >> $LOG; echo "##### $(date '+%H:%M:%S') $*" >> $LOG; }

# luna dropped 2026-12-03: with the schedule down to hours, a second writer
# adds a variable we would not have time to act on. haiku is the arm that
# decides whether the writer explains the three refusals.
for spec in "haiku55:anthropic/claude-haiku-5.5"; do
  tag=${spec%%:*}; model=${spec##*:}
  for ds in LeCaRD LeCaRDv2 COLIEE; do
    step "생성 $ds / $tag ($model)"
    ALLOW_TEST=1 python3 -u query_rewrite.py --dataset "$ds" --split all \
      --limit 999999 --workers 16 --no-eval --out-tag "$tag" \
      --model "$model" >> $LOG 2>&1
  done
  step "측정 $tag"
  python3 measure.py rules --datasets LeCaRD LeCaRDv2 COLIEE \
    --variant "$tag" >> $LOG 2>&1
done
step "게이트 (변종이 액션스페이스를 넓히지 않았는지)"
for ds in LeCaRD LeCaRDv2 COLIEE; do
  python3 verify.py --only prompt --dataset $ds 2>&1 | grep -E "GATE|action space" | tail -2 >> $LOG
done
step "REWRITERS DONE"
