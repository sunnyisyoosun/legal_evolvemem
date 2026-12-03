#!/bin/bash
# Two 0.6B arms beside the 4B one, on separate GPUs. Three arms, three
# single-variable comparisons:
#   qwen06      (old instruct, "Chinese criminal") -- already measured
#   qwen06_v2   (aligned instruct)        -> the instruction's effect
#   qwen4b      (aligned instruct, 4B)    -> capacity's effect
#   qwen06_noinst (no instruct)           -> the asymmetry against bge,
#                                            which never received one
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
SP=/tmp/claude-1003/-home-yoosun-legal/0fb20f38-c757-4274-9424-b0e2730de3eb/scratchpad
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

( QWEN_TAG=qwen06_v2 QWEN_BS=24 QWEN_DEV=cuda:1 \
  python3 -u $SP/qwen_any.py > logs/qwen06_v2.log 2>&1
  python3 measure.py rerank --datasets LeCaRDv2 --variant qwen06_v2 \
    >> logs/qwen06_v2.log 2>&1
  echo "##### $(date '+%H:%M:%S') V2 DONE" >> logs/qwen06_v2.log ) &

( QWEN_TAG=qwen06_noinst QWEN_NO_INSTRUCT=1 QWEN_BS=24 QWEN_DEV=cuda:3 \
  python3 -u $SP/qwen_any.py > logs/qwen06_noinst.log 2>&1
  python3 measure.py rerank --datasets LeCaRDv2 --variant qwen06_noinst \
    >> logs/qwen06_noinst.log 2>&1
  echo "##### $(date '+%H:%M:%S') NOINST DONE" >> logs/qwen06_noinst.log ) &

wait
echo "##### $(date '+%H:%M:%S') ARMS DONE" >> logs/qwen_arms.log
