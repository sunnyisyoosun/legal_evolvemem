#!/bin/bash
# Overnight reranking queue. Detached on purpose: it must outlive the
# session that started it, so every step logs to logs/ and nothing depends
# on a shell staying open.
#
# `set +e` is deliberate. A step that fails must not take the rest with it:
# the point of a queue is that the morning has as many answers as possible,
# not that it stops at the first error.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs/overnight.log
step() { echo "" >> $LOG; echo "##### $(date '+%H:%M:%S') $*" >> $LOG; }

step "1/8 LEGAR rules (재작성 캐시가 정렬본이면)"
python3 measure.py rules --datasets LEGAR_stricter >> $LOG 2>&1

step "2/8 대조군 재추출: bge 무학습 + Result 포함 (파인튜닝과 같은 입력)"
python3 ce_cache.py --dataset LeCaRDv2 --tag bge_fr3 \
  --fields fact,reason,result --doc-chars 4000 --maxlen 1024 >> $LOG 2>&1

step "3/8 파인튜닝: 다국어 베이스 + listwise ListNet"
python3 train_reranker.py --cuda 1 >> $LOG 2>&1

step "4/8 파인튜닝 캐시: LeCaRDv2(오염) + 깨끗한 셋"
FT=training/LeCaRDv2/bge_rerank_ft.pt
if [ -f "$FT" ]; then
  for ds in LeCaRDv2 LeCaRD COLIEE; do
    python3 ce_cache.py --dataset $ds --tag ft --ckpt "$FT" \
      --fields fact,reason,result --doc-chars 4000 --maxlen 1024 >> $LOG 2>&1
  done
  python3 ce_cache.py --dataset LEGAR_stricter --tag ft --ckpt "$FT" \
    --fields fact,reason,result --doc-chars 4000 --maxlen 1024 \
    --sample 1000 >> $LOG 2>&1
else
  echo "파인튜닝 체크포인트가 없다 -- 3단계 실패" >> $LOG
fi

step "5/8 LEGAR 전용 한국어 재랭커 (사용자가 제안한 모델, 학습 0)"
KO=/opt/huggingface/hub/models--dragonkue--bge-reranker-v2-m3-ko/snapshots
KODIR=$(ls -d $KO/*/ 2>/dev/null | head -1)
if [ -n "$KODIR" ]; then
  python3 ce_cache.py --dataset LEGAR_stricter --tag bge_ko \
    --model "$KODIR" --stamp-model dragonkue/bge-reranker-v2-m3-ko \
    --fields fact,reason,result --doc-chars 4000 --maxlen 1024 \
    --sample 1000 >> $LOG 2>&1
else
  echo "ko 재랭커 스냅샷을 찾지 못했다" >> $LOG
fi

step "6/8 R8 재기록: 오염 표식을 붙인다"
python3 measure.py rerank --datasets LeCaRDv2 >> $LOG 2>&1
python3 measure.py rerank --datasets LeCaRDv2 --variant hardneg_ep1 >> $LOG 2>&1
python3 measure.py rerank --datasets LeCaRDv2 --variant hardneg_ep3 >> $LOG 2>&1

step "7/8 남은 변종 기록"
for v in bge8k qwen06 bge_fr3 ft; do
  python3 measure.py rerank --datasets LeCaRDv2 --variant $v >> $LOG 2>&1
done
for spec in "LeCaRD:ft" "LeCaRD:hardneg_ep3" "COLIEE:ft"; do
  python3 measure.py rerank --datasets "${spec%%:*}" --variant "${spec##*:}" >> $LOG 2>&1
done

step "8/8 게이트"
for ds in LeCaRDv2 LeCaRD COLIEE LEGAR_stricter; do
  for g in levers prompt seams; do
    echo "--- $ds/$g" >> $LOG
    python3 verify.py --only $g --dataset $ds 2>&1 | tail -2 >> $LOG
  done
done

step "ALL DONE"
