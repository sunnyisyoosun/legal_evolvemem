#!/bin/bash
# Promote the haiku rewrite caches to live, and start LEGAR's generation in
# parallel. One writer across all four datasets: choosing per dataset would
# rebuild the confound this whole day was spent removing.
#
# haiku wins where there is resolution -- COLIEE +0.0079 [+0.0050,+0.0111]
# ADMITTED against gpt-oss +0.0024 refused, LeCaRDv2 +0.0051 against +0.0026
# -- and loses only on LeCaRD, whose n=79 gives a CI of +-0.02 and settles
# nothing either way.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOCK=logs/.promote.lock
mkdir "$LOCK" 2>/dev/null || { echo "이미 실행 중" >&2; exit 3; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
LOG=logs/promote.log
step() { echo "" >> $LOG; echo "##### $(date '+%H:%M:%S') $*" >> $LOG; }

step "1/5 LEGAR haiku 생성 시작 (배경, 5803 질의)"
ALLOW_TEST=1 setsid nohup python3 -u query_rewrite.py --dataset LEGAR_stricter \
  --split all --limit 999999 --workers 16 --no-eval --out-tag haiku55 \
  --model anthropic/claude-haiku-5.5 > logs/rewrite_LEGAR_haiku.log 2>&1 &

step "2/5 세 데이터셋 승격 (원본은 .pre-haiku 로 백업)"
for ds in LeCaRD LeCaRDv2 COLIEE; do
  for ext in json stamp meta.json; do
    cp "cache/rewrite/$ds.$ext" "cache/rewrite/$ds.$ext.pre-haiku-20261203.bak" 2>/dev/null
    cp "cache/rewrite/${ds}__haiku55.$ext" "cache/rewrite/$ds.$ext" 2>/dev/null
  done
  echo "  $ds: $(head -c 120 cache/rewrite/$ds.stamp)" >> $LOG
done

step "3/5 라이브 판정 재측정 (작성자가 바뀌었으므로 옛 행은 4c9 가 거절한다)"
python3 measure.py rules --datasets LeCaRD LeCaRDv2 COLIEE >> $LOG 2>&1

step "4/5 게이트"
for ds in LeCaRD LeCaRDv2 COLIEE; do
  echo "--- $ds" >> $LOG
  python3 verify.py --only prompt --dataset $ds 2>&1 | grep -E "GATE|action space|dropped for" | tail -3 >> $LOG
done

step "5/5 LEGAR 생성 완료 대기 -> 승격 -> 측정"
until [ "$(python3 -c "import json;print(len([v for v in json.load(open('cache/rewrite/LEGAR_stricter__haiku55.json')).values() if str(v).strip()]))" 2>/dev/null || echo 0)" -ge 5790 ]; do sleep 60; done
for ext in json stamp meta.json; do
  cp "cache/rewrite/LEGAR_stricter.$ext" "cache/rewrite/LEGAR_stricter.$ext.pre-haiku-20261203.bak" 2>/dev/null
  cp "cache/rewrite/LEGAR_stricter__haiku55.$ext" "cache/rewrite/LEGAR_stricter.$ext" 2>/dev/null
done
python3 measure.py rules --datasets LEGAR_stricter >> $LOG 2>&1
python3 verify.py --only prompt --dataset LEGAR_stricter 2>&1 | grep -E "GATE|action space|dropped for" | tail -3 >> $LOG
step "PROMOTE DONE"
