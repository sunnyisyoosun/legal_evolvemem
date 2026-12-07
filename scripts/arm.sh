#!/bin/bash
# 재시작 가능한 대조군 러너. 세션이 죽어도 **다시 실행하면 이어진다.**
#
#   ./scripts/arm.sh <script> <label> <ds...>
#   ./scripts/arm.sh random_search.py  random-5x  LEGAR_stricter LeCaRD
#   ./scripts/arm.sh optuna_capped.py  tpecap-5x  LEGAR_stricter
#
# 왜 이렇게 만들었나. 2026-12-05 에 세션이 끝나면서 COLIEE 3/5 와
# LEGAR 1/5 를 버려야 했다 -- 런 디렉터리가 타임스탬프뿐이라 **어느 시드가
# 끝났는지 알 수 없었다**. 지금은 디렉터리 이름에 `_s<seed>` 가 들어가고
# 마지막 라운드까지 끝난 시드만 `SEED_DONE` 을 갖는다. 그래서:
#
#   - 끝난 시드는 **건너뛴다** (중복 실행도, 부분 작업 폐기도 없다)
#   - 중간에 죽은 시드는 표시가 없으므로 **다시 돌린다**
#   - 아무 때나 다시 실행해도 안전하다(멱등)
#
# 분리: `setsid` 로 새 세션을 만들고 터미널을 떼고, 로그를 파일로 보낸다.
# 락은 PID 파일로 판별하므로 **죽은 락이 다음 실행을 막지 않는다.**
#
# 2026-12-05: 데이터셋 루프를 하위 셸 병렬로 바꿀 때 두 가지가 같이 바뀌어야
# 했다 -- 하위 셸 안의 `continue` 는 루프 문맥이 없어 무의미하므로 `exit 0`
# 이고, `$$` 는 하위 셸에서도 **부모** pid 라 세 칸이 같은 pid 를 적는다.
# `$BASHPID` 로 각 칸이 자기 pid 를 적는다.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
SCRIPT=$1; LABEL=$2; shift 2
[ -z "$SCRIPT" ] || [ -z "$LABEL" ] || [ $# -eq 0 ] && {
  echo "사용법: $0 <script> <label> <ds...>" >&2; exit 2; }
export FAST_RESCORE=1
SEEDS="1 2 3 4 5"
mkdir -p logs

# 예산 플래그 이름이 스크립트마다 다르다: random_search.py 는 `--rounds`,
# optuna_capped.py / optuna_search.py 는 `--trials`. 앞 판은 둘 다 넘겼고
# 그래서 **모든 런이 argparse 에서 rc=2 로 즉사했다** -- 7 초 만에. 재개
# 기반을 만들면서 프로세스가 detach 되는지는 확인하고 일을 하는지는 확인하지
# 않은 결과다. 이제 스크립트에게 직접 물어본다. 둘 다 없거나 둘 다 있으면
# 멈춘다 -- 추측해서 또 조용히 죽는 것보다 낫다.
HELP=$(python3 "$SCRIPT" --help 2>&1)
BUDGET=""
case "$HELP" in *"--rounds"*) BUDGET="--rounds 7" ;; esac
case "$HELP" in *"--trials"*) BUDGET="${BUDGET:+$BUDGET }--trials 7" ;; esac
if [ -z "$BUDGET" ]; then
  echo "arm.sh: $SCRIPT 는 --rounds 도 --trials 도 받지 않는다" >&2; exit 1
fi
echo "arm.sh: $SCRIPT 예산 = $BUDGET" >&2

# 데이터셋은 서로 독립이다. 순차로 돌면 9 칸이 직렬이 되는데 그럴 이유가
# 없다 -- 칸마다 락이 따로다. 각 데이터셋을 하위 셸로 띄우고 끝에서
# 기다린다. 채점이 데이터셋당 ~13 GiB 이고 가용 메모리가 200 GiB 라
# 세 팔 × 세 데이터셋 = 9 칸을 동시에 열어도 들어간다.
for DS in "$@"; do
 (
  LOCK="logs/.arm_${LABEL}_${DS}.lock"
  if mkdir "$LOCK" 2>/dev/null; then
    echo $BASHPID > "$LOCK/pid"
  else
    OLD=$(cat "$LOCK/pid" 2>/dev/null)
    if [ -n "$OLD" ] && kill -0 "$OLD" 2>/dev/null; then
      echo "$LABEL/$DS 이미 실행 중 (pid $OLD)" >&2; exit 0
    fi
    # 죽은 락 -- 치우고 이어받는다
    echo "$LABEL/$DS 죽은 락 정리 (옛 pid ${OLD:-?})" >&2
    echo $BASHPID > "$LOCK/pid"
  fi
  LOG="logs/${LABEL}_${DS}.log"
  echo "##### $(date '+%m-%d %H:%M:%S') $LABEL/$DS 시작" >> "$LOG"

  # 끝난 시드를 이름으로 찾는 대신 **완료된 반복 수**를 센다.
  #
  # 이 패치 이전의 런은 라운드 json 에 `seed` 가 없고 디렉터리 이름에도
  # 없어서 어느 시드였는지 알 수 없다. 시드 값은 RNG 를 고르는 것뿐이고
  # 필요한 것은 **독립 반복 5 개**이므로, 완료된 반복을 세고 부족한 만큼
  # 기존 `_s<n>` 과 **충돌하지 않는** 새 시드로 채운다. 그러면 옛 런을
  # 버리지 않고도 이어진다.
  HAVE=$(python3 - "$DS" "$LABEL" <<'PYC'
import glob, sys, os
ds, lab = sys.argv[1], sys.argv[2]
n = 0
for d in glob.glob(f"evolution_final/{ds}/{lab}/*/"):
    if os.path.exists(os.path.join(d, "SEED_DONE")):
        n += 1
    elif len(glob.glob(d + "round_*.json")) >= 7:
        n += 1          # 이 패치 이전의 완료된 런
print(n)
PYC
)
  USED=$(ls -d "evolution_final/$DS/$LABEL"/*_s* 2>/dev/null          | sed 's/.*_s//' | sort -un | tr '\n' ' ')
  NEED=$((5 - HAVE))
  echo "  완료된 반복 $HAVE/5  (쓰인 시드: ${USED:-없음})" >> "$LOG"
  TODO=""
  if [ "$NEED" -gt 0 ]; then
    i=1; c=0
    while [ "$c" -lt "$NEED" ] && [ "$i" -le 50 ]; do
      case " $USED " in *" $i "*) ;; *) TODO="$TODO $i"; c=$((c+1)) ;; esac
      i=$((i+1))
    done
  fi
  echo "  돌릴 시드:${TODO:- (없음 -- 이미 5/5)}" >> "$LOG"

  for i in $TODO; do
    ( python3 -u "$SCRIPT" --dataset "$DS" --seed "$i" $BUDGET \
        --label "$LABEL" > "logs/${LABEL}_${DS}_s$i.log" 2>&1
      RC=$?
      echo "##### $(date '+%m-%d %H:%M:%S') $DS seed $i rc=$RC" >> "$LOG" ) &
  done
  wait

  # 다섯 시드가 다 끝났을 때만 채점한다. 아니면 다음 실행이 이어받는다.
  N=$(python3 - "$DS" "$LABEL" <<'PYC'
import glob, sys, os
ds, lab = sys.argv[1], sys.argv[2]
n = 0
for d in glob.glob(f"evolution_final/{ds}/{lab}/*/"):
    if os.path.exists(os.path.join(d, "SEED_DONE")) or \
       len(glob.glob(d + "round_*.json")) >= 7:
        n += 1
print(n)
PYC
)
  if [ "$N" -ge 5 ]; then
    echo "##### $(date '+%m-%d %H:%M:%S') $DS 채점 ($N/5)" >> "$LOG"
    python3 -u report_final.py --datasets "$DS" --label "$LABEL" \
      --select-rule cv >> "$LOG" 2>&1
    echo "##### $(date '+%m-%d %H:%M:%S') $DS DONE" >> "$LOG"
  else
    echo "##### $(date '+%m-%d %H:%M:%S') $DS 미완 ($N/5) -- 다시 실행하면 이어진다" >> "$LOG"
  fi
  rm -rf "$LOCK"
 ) &
done
wait
