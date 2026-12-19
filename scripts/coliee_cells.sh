#!/bin/bash
# COLIEE 의 남은 원본-코퍼스 칸 중 동점 처리에 직접 걸리는 셋을 중복 제거
# 코퍼스에서 다시 잰다 (§9.6 재기준화의 후속).
#
# 왜 이 셋인가. §9.8 의 per-category 심사를 중복 제거 코퍼스에서 다시 돌렸더니
# 결론의 부호가 0 에서 음수로 뒤집혔다. "어느 코퍼스에서 나온 칸인지 표시만
# 한다" 는 처리가 안전하지 않다는 뜻이고, 중복이 만드는 semantic 동점에 가장
# 직접 걸리는 칸이 이 셋이다 -- chapter_filter(§5), 레버 2x2(§8), rrf_k(§8).
#
# 직렬이다. 셋 다 같은 COLIEE 코퍼스 캐시를 읽으므로 병렬로 띄울 이유가 없고,
# 병렬 다중 시드가 공유 cache/*.pkl 을 건드린 전례가 있다.
#
# STAGE=recipes 는 둘째 묶음이다 -- 규칙(strip_normalize) 상승과 학습 레시피.
# 첫 묶음과 달리 레시피 쪽은 진단 LLM 이 제안을 새로 만들므로 **같은 제안의
# 재채점이 아니다**: 비교는 칸 대 칸이 아니라 "0 수용" 이라는 판정 수준이다.
cd /home/yoosun/legal/evolve_legal
export FAST_RESCORE=1 ALLOW_TEST=1
STAGE=${STAGE:-cells}
LOG=logs/coliee_cells.log
[ "$STAGE" = recipes ] && LOG=logs/coliee_recipes.log
: > "$LOG"
say() { echo "##### $(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

if [ "$STAGE" = recipes ]; then
  : > "$LOG"
  # 1. 규칙 상승 -- 결정적이다. measure.py 가 rule_lifts.json 의 COLIEE 키를
  #    덮어쓴다(원본은 scratchpad 와 results/coliee_orig_corpus/ 에 보존).
  say "measure.py rules COLIEE"
  python3 -u measure.py rules --datasets COLIEE >> "$LOG" 2>&1
  say "  rc=$?"
  # 2. 학습 레시피 -- 원래 돌린 조건 그대로(제안 8, temperature 0.8).
  say "learn_recipes COLIEE (proposals 8, temp 0.8)"
  python3 -u learn_recipes.py --dataset COLIEE --proposals 8 \
    --temperature 0.8 --store measurements/learned_recipes_COLIEE.json \
    >> "$LOG" 2>&1
  say "  rc=$?"
  # 3. 집계 -- floor 를 n 에 맞춰 다시 계산해 §9.2 의 행을 만든다.
  say "recipe_admission.py"
  python3 -u recipe_admission.py >> "$LOG" 2>&1
  say "  rc=$?"
  say "COLIEE RECIPES DONE"
  exit 0
fi

# 1. chapter_filter -- hard vs off, 세 폴드. soft 변종은 이미 반박돼 건너뛴다.
for SP in train val test; do
  say "chapter_soft COLIEE / $SP"
  DATASETS=COLIEE CONDS="hard off" SPLIT=$SP bash scripts/chapter_soft.sh >> "$LOG" 2>&1
  say "chapter_soft COLIEE / $SP rc=$?"
done

# 2. 레버 2x2 -- 세 쌍 전부, COLIEE 행만 덮어쓴다 (factor2x2 는 데이터셋 단위 병합).
say "factor2x2 rewrite x swap @ fused_noswap"
python3 -u probes/factor2x2.py --a rewrite --b swap --base fused_noswap \
  --datasets COLIEE --out measurements/lever_interactions.json >> "$LOG" 2>&1
say "  rc=$?"
say "factor2x2 swap x structured @ fused_nostruct"
python3 -u probes/factor2x2.py --a swap --b structured --base fused_nostruct \
  --datasets COLIEE --out measurements/lever_interactions.json >> "$LOG" 2>&1
say "  rc=$?"
say "factor2x2 swap x w_sem_lower @ t0_rrf_sem100"
python3 -u probes/factor2x2.py --a swap --b w_sem_lower --base t0_rrf_sem100 \
  --datasets COLIEE --out measurements/lever_interactions.json >> "$LOG" 2>&1
say "  rc=$?"

# 3. rrf_k -- 고원 설정은 dedup-5x 에서 읽는다. final-5x 를 읽으면 다른
#    코퍼스에서 고른 설정을 기준선으로 삼게 된다.
say "rrf_k_sweep COLIEE (--label dedup-5x)"
python3 -u rrf_k_sweep.py --dataset COLIEE --label dedup-5x >> "$LOG" 2>&1
say "  rc=$?"

say "COLIEE CELLS DONE"
