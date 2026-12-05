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
END=$(( $(date +%s) + 86400 ))
while [ "$(date +%s)" -lt "$END" ]; do
  ./scripts/resume_all.sh
  # 남은 일이 있는지 확인
  REMAIN=$(python3 - <<'PYC'
import glob, os
left = 0
for lab, dss in (("random-5x", ("LEGAR_stricter", "LeCaRD")),
                 ("tpecap-5x", ("LEGAR_stricter",))):
    for ds in dss:
        n = sum(1 for d in glob.glob(f"evolution_final/{ds}/{lab}/*/")
                if os.path.exists(d + "SEED_DONE")
                or len(glob.glob(d + "round_*.json")) >= 7)
        left += max(0, 5 - n)
# LeCaRD final-5x 는 7 라운드로 이어붙여야 한다 (다섯 반복 × 7 = 35)
left += max(0, 35 - len(glob.glob(
    "evolution_final/LeCaRD/final-5x/*/round_*.json")))
if not os.path.exists("evolution_final/LeCaRD/final-5x/.cv_at_7rounds"):
    left += 1
if not os.path.exists("embeddings/LeCaRD_cases_m3fact.npy"):
    left += 1
print(left)
PYC
)
  echo "$(date '+%m-%d %H:%M:%S') 남은 일 $REMAIN" >> $L
  [ "$REMAIN" = "0" ] && { echo "$(date '+%m-%d %H:%M:%S') 전부 완료 -- 감시 종료" >> $L; break; }
  sleep 600
done
rm -f logs/watchdog.pid
