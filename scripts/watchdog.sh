#!/bin/bash
# `resume_all.sh` 를 반복 호출한다. 그것이 멱등하므로 이 루프는 **죽은
# 작업을 스스로 이어받는다** -- 세션이 끊겨 하위 프로세스가 사라져도 다음
# 주기에 빈 칸을 다시 채운다.
#
# 모든 칸이 차면 스스로 멈춘다. 상한 24 시간.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
L=logs/watchdog.log
echo "$$" > logs/watchdog.pid
# 48 시간. 9 칸 병렬이면 한 시간 안이지만, 자리를 비운 동안
# 한 칸이 죽어 다시 채워지는 주기까지 여유를 둔다.
END=$(( $(date +%s) + 172800 ))
while [ "$(date +%s)" -lt "$END" ]; do
  ./scripts/resume_all.sh
  # 남은 일이 있는지 확인
  REMAIN=$(python3 - <<'PYC'
import glob, os
left = 0
# 범위를 맞춘 재측정: 세 대조군 × 세 데이터셋 = 9 칸 × 5 반복
for lab, dss in (("randalign-5x", ("LeCaRDv2", "COLIEE", "LEGAR_stricter")),
                 ("tpecapalign-5x", ("LeCaRDv2", "COLIEE", "LEGAR_stricter")),
                 ("tpealign-5x", ("LeCaRDv2", "COLIEE", "LEGAR_stricter"))):
    for ds in dss:
        n = sum(1 for d in glob.glob(f"evolution_final/{ds}/{lab}/*/")
                if os.path.exists(d + "SEED_DONE")
                or len(glob.glob(d + "round_*.json")) >= 7)
        left += max(0, 5 - n)
# LeCaRD final-5x 는 5 라운드가 맞다 -- 조기 종료 기준을 밟는 유일한
# 데이터셋이다(resume_all.sh 1b 참고). 7 로 세면 영원히 빈 칸이 된다.

if not os.path.exists("embeddings/LeCaRD_cases_m3fact.npy"):
    left += 1
print(left)
PYC
)
  echo "$(date '+%m-%d %H:%M:%S') 남은 일 $REMAIN" >> $L
  if [ "$REMAIN" = "0" ]; then
    python3 arm_table.py > /dev/null 2>&1
    echo "$(date '+%m-%d %H:%M:%S') 전부 완료 -- 표를 쓰고 감시 종료" >> $L
    echo "$(date '+%m-%d %H:%M:%S') ALL_ARMS_DONE" >> $L
    break
  fi
  sleep 600
done
rm -f logs/watchdog.pid
