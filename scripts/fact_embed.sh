#!/bin/bash
# `_Fact` 코퍼스의 bge-m3 벡터를 네 데이터셋에 만든다. GPU 자리가 없으면
# 생길 때까지 기다려 끼운다 -- 이 기계는 다른 사용자와 공유하고, 오늘
# 프로파일에서 네 장 전부 utilization 100% 인 순간이 있었다.
#
# 태그를 `m3fact` 로 분리한다. 벡터는 데이터셋+태그로 조회되고 suffix 가
# 들어가지 않으므로, `m3` 를 재사용하면 `all` 벡터를 덮어쓰고 BM25 는 새
# 텍스트를 semantic 은 옛 벡터를 읽는 상태가 된다 -- .meta.json 지문이
# 잡으려는 바로 그 불일치다. build.py 가 이제 그 조합을 거부한다.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOCK=logs/.factembed.lock
mkdir "$LOCK" 2>/dev/null || { echo "이미 실행 중" >&2; exit 3; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
LOG=logs/fact_embed.log
NEED_MB=${NEED_MB:-12000}

pick_gpu() {
  # 가장 많이 빈 카드. NEED_MB 보다 적게 비어 있으면 빈 문자열.
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
    | awk -F', ' -v need="$NEED_MB" '{free=$3-$2; if(free>best){best=free;idx=$1}}
        END{ if(best>=need) print idx }'
}

for ds in LeCaRDv2 LEGAR_stricter COLIEE LeCaRD; do
  if [ -f "embeddings/${ds}_cases_m3fact.npy" ]; then
    echo "##### $(date '+%H:%M:%S') $ds 이미 있음 -- 건너뜀" >> $LOG
    continue
  fi
  # 자리를 기다린다. 5분마다 보고하고 영원히 기다리지 않는다(6시간).
  waited=0
  while :; do
    G=$(pick_gpu)
    [ -n "$G" ] && break
    [ $waited -ge 21600 ] && { echo "##### $ds 6시간 대기 초과 -- 중단" >> $LOG; break; }
    [ $((waited % 300)) -eq 0 ] && \
      echo "##### $(date '+%H:%M:%S') $ds GPU 대기 ${waited}s  $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')" >> $LOG
    sleep 30; waited=$((waited+30))
  done
  [ -z "$G" ] && continue
  echo "##### $(date '+%H:%M:%S') $ds -> cuda:$G" >> $LOG
  # 배치 크기는 데이터셋마다 다르다. LeCaRD 는 문서가 가장 길어서 기본
  # 배치가 한 번에 15.58 GiB 를 요구하고 OOM 으로 죽었다.
  BS=8
  case "$ds" in LeCaRD) BS=2 ;; LeCaRDv2|LEGAR_stricter) BS=4 ;; esac
  python3 -u build.py embed --dataset "$ds" --suffix _Fact --tag m3fact \
    --model "/opt/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181/" \
    --queries --device "cuda:$G" --batch-size "$BS" >> $LOG 2>&1
  # rc 를 먼저 잡는다. `rc=$?` 를 `$(date)` 뒤에 쓰면 날짜 명령의 상태가
  # 들어가고, 그래서 LeCaRD 의 OOM 크래시가 `rc=0` 으로 기록됐다 --
  # 로그가 성공이라고 거짓말했다.
  RC=$?
  echo "##### $(date '+%H:%M:%S') $ds 종료 rc=$RC" >> $LOG
done
echo "##### $(date '+%H:%M:%S') FACT EMBED DONE" >> $LOG
