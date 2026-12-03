#!/bin/bash
# Qwen3-Reranker-4B: same prompt format, same candidates, same depth as the
# 0.6B run -- only capacity changes. The 0.6B produced the one uncontaminated
# positive we have (100@0.25, +0.30pp), and it is the only arm worth more
# compute, so the question is whether capacity moves it.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
SP=/tmp/claude-1003/-home-yoosun-legal/0fb20f38-c757-4274-9424-b0e2730de3eb/scratchpad
LOG=logs/qwen4b.log
step() { echo "" >> $LOG; echo "##### $(date '+%H:%M:%S') $*" >> $LOG; }

step "0/3 선행 작업 대기 (fixup, 4B 다운로드)"
while pgrep -f "bash ./fixup.sh" >/dev/null; do sleep 60; done
while pgrep -f "snapshot_download" >/dev/null; do sleep 60; done
du -sh /home/yoosun/models/Qwen3-Reranker-4B >> $LOG 2>&1

step "1/3 4B 점수 캐시 (깊이 100, 절단 없음)"
# 4B 는 0.6B 의 6.7배라 배치를 8 로 줄인다. GPU 2 가 가장 비어 있다.
HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
QWEN_MODEL=/home/yoosun/models/Qwen3-Reranker-4B \
QWEN_TAG=qwen4b QWEN_STAMP=Qwen3-Reranker-4B QWEN_BS=8 QWEN_DEV=cuda:2 \
python3 -u $SP/qwen_any.py >> $LOG 2>&1

step "2/3 기록"
python3 measure.py rerank --datasets LeCaRDv2 --variant qwen4b >> $LOG 2>&1

step "3/3 게이트"
for g in levers prompt seams; do
  echo "--- LeCaRDv2/$g" >> $LOG
  python3 verify.py --only $g --dataset LeCaRDv2 2>&1 | grep -E "GATE|rerank rows" | tail -2 >> $LOG
done
step "QWEN4B DONE"
