#!/bin/bash
# No wait loops. The earlier version waited on `pgrep -f "bash ./fixup.sh"`
# and `pgrep -f snapshot_download`, and both patterns matched the shell
# wrapper that had LAUNCHED this script -- its argv contains the heredoc
# text, strings included. It slept forever. Fifth time today that matching
# my own command line cost something; wait on files, not on process text.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
SP=/tmp/claude-1003/-home-yoosun-legal/0fb20f38-c757-4274-9424-b0e2730de3eb/scratchpad
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs/qwen4b.log
echo "##### $(date '+%H:%M:%S') 4B 캐시 (깊이 100, bs 8, cuda:2)" >> $LOG
QWEN_MODEL=/home/yoosun/models/Qwen3-Reranker-4B QWEN_TAG=qwen4b \
QWEN_STAMP=Qwen3-Reranker-4B QWEN_BS=32 QWEN_DEV=cuda:2 \
python3 -u $SP/qwen_any.py >> $LOG 2>&1
echo "##### $(date '+%H:%M:%S') 기록" >> $LOG
python3 measure.py rerank --datasets LeCaRDv2 --variant qwen4b >> $LOG 2>&1
for g in levers prompt seams; do
  echo "--- LeCaRDv2/$g" >> $LOG
  python3 verify.py --only $g --dataset LeCaRDv2 2>&1 | grep -E "GATE|rerank rows" | tail -2 >> $LOG
done
echo "##### $(date '+%H:%M:%S') QWEN4B DONE" >> $LOG
