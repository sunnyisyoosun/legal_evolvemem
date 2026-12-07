#!/bin/bash
# 9 칸이 다 차면 표를 쓰고 커밋·푸시한다. **사람이 자리에 없어도** 결과가
# 디스크와 원격에 남게 하는 것이 목적이다.
#
# 감시 루프(watchdog.sh)와 별도로 돈다. 그쪽은 빈 칸을 채우는 일을 하고
# 이쪽은 끝난 것을 기록하는 일만 한다 -- 섞으면 측정을 멈춰야 코드를
# 고칠 수 있게 되고, 그게 2026-12-05 에 한 번 문제가 됐다.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
L=logs/finish_arms.log
echo "$$" > logs/finish_arms.pid
END=$(( $(date +%s) + 172800 ))
LABELS="randalign-5x tpecapalign-5x tpealign-5x"
DSS="LeCaRDv2 COLIEE LEGAR_stricter"
while [ "$(date +%s)" -lt "$END" ]; do
  HAVE=0
  for lab in $LABELS; do for ds in $DSS; do
    [ -f "evolution_final/$ds/$lab/select_cv.json" ] && HAVE=$((HAVE+1))
  done; done
  echo "$(date '+%m-%d %H:%M:%S') 채점 완료 $HAVE/9" >> $L
  if [ "$HAVE" -ge 9 ]; then
    python3 arm_table.py > /dev/null 2>&1
    echo "$(date '+%m-%d %H:%M:%S') 표 생성" >> $L
    git add measurements/control_arms.json measurements/control_arms.md >> $L 2>&1
    for lab in $LABELS; do for ds in $DSS; do
      f="evolution_final/$ds/$lab/select_cv.json"
      [ -f "$f" ] && git add -f "$f" >> $L 2>&1
    done; done
    git commit -q -m "대조군 깊이 정렬 재측정 — 9 칸 채점 완료 (자동)

세 대조군(random / tpecap / tpe) × 세 데이터셋을 루프와 같은 깊이 범위
(measurement.LOOP_DEPTH = (0,200)) 로 다시 돌린 결과다. 옛 (0,2000) 팔은
지우지 않고 나란히 둔다 -- 비대칭의 크기가 보여야 한다.

표는 arm_table.py 가 쓴다. 유의 정의(sep AND over_floor)를 report_final 과
한 곳에 묶어, 손으로 옮겨 적다 틀리는 길을 없앴다.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>" >> $L 2>&1
    git push -q origin publish-results >> $L 2>&1
    echo "$(date '+%m-%d %H:%M:%S') 커밋·푸시 완료" >> $L
    echo "FINISH_ARMS_DONE" >> $L
    break
  fi
  sleep 300
done
rm -f logs/finish_arms.pid
