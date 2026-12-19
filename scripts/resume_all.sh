#!/bin/bash
# 남은 측정을 전부 이어받는다. **멱등하다** — 아무 때나 몇 번이든 실행해도
# 끝난 것은 건너뛰고 빈 것만 채운다. 그래서 감시 루프가 이것을 반복 호출
# 하는 것만으로 세션 종료를 견딘다.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
L=logs/resume_all.log
echo "===== $(date '+%m-%d %H:%M:%S') resume_all 시작" >> $L

# 1) 비어 있는 대조군 팔 (arm.sh 가 완료된 반복 수를 세고 부족분만 돌린다)
# 2026-12-05: 원래 16 칸의 빈 칸을 채우는 단계였고 다 찼다. 이제 **범위를
# 맞춘 재측정**이다 -- 12-05 이전의 세 대조군은 깊이를 `RANGES` 의
# (0, 2000) 에서 뽑아 루프보다 10 배 넓은 공간을 뒤졌다(§0b 정정). 세
# 스크립트의 기본이 이제 루프와 같은 `measurement.LOOP_DEPTH` 이므로,
# 같은 명령이 정렬된 팔을 만든다. `-align` 라벨로 따로 쌓아 옛 수치를
# 지우지 않는다.
DS3="LeCaRDv2 COLIEE LEGAR_stricter"
# 세 팔은 서로 독립이다. 순차로 호출하면 9 칸이 직렬이 되는데 그럴 이유가
# 없다 -- 칸마다 `logs/.arm_<label>_<ds>.lock` 이 따로라 충돌하지 않는다.
#
# 폭을 9 가 아니라 3 으로 둔다. 채점 프로세스 하나가 13 GiB 를 쓰고(576 질의
# LeCaRDv2 실측), 9 칸을 동시에 열면 채점만 ~117 GiB 다. 가용 200 GiB 에서
# 다른 사용자와 같이 쓰는 기계이므로 팔 단위 3 병렬(동시 채점 최대 3,
# 탐색 프로세스 15)로 묶는다. 팔 안에서는 데이터셋이 순차이고, 그쪽이
# 가벼운 LeCaRDv2 를 먼저 끝내 LEGAR 채점이 혼자 남게 한다.
./scripts/arm.sh random_search.py  randalign-5x   $DS3 >> $L 2>&1 &
./scripts/arm.sh optuna_capped.py  tpecapalign-5x $DS3 >> $L 2>&1 &
./scripts/arm.sh optuna_search.py  tpealign-5x    $DS3 >> $L 2>&1 &
wait

# 1b) LeCaRD final-5x 를 7 라운드로 "이어붙이는" 단계가 여기 있었다. 지웠다.
#     **빈 칸이 아니었다.** LeCaRD 는 네 데이터셋 중 조기 종료 기준
#     (`max_consec_noaccept = 5`, vendor 기본값)을 밟는 유일한 데이터셋이다 --
#     다섯 반복 전부 `consec_noaccept = 4` 로 라운드 4 를 마치고, 라운드 5 가
#     거부되어 5 가 되면서 수렴해 멈췄다. 나머지 셋은 consec <= 3 이라 그
#     경로를 한 번도 밟지 않았고, 그래서 7 라운드다. 7 과 5 의 차이는 고쳐야
#     할 불일치가 아니라 **결과**다.
#
#     이어붙이려 시도하면 두 가지가 더 드러난다:
#      - 엔진의 수렴 분기는 그 라운드의 `round_N.json` 을 쓰지 않는다. 원래
#        런은 깨끗이 끝났고(`all 5 diagnosis calls OK`) 라운드 5 의 점수를
#        로그에만 남겼다: 0.6510 / 0.6555 / 0.6637 / 0.6485 / 0.6155 --
#        전부 theta_0 (0.6637) 이하다. 즉 Delta=0 결론을 흔들지 않고 확인한다.
#      - `--resume` 로 그 분기에 들어가면 vendor 가 죽는다
#        (evolution.py:687 `report` 미할당 -- 재개는 pending_diff 가 있어
#        진단 호출을 건너뛰므로 `report` 가 만들어지지 않는다). vendor 는
#        우리 것이 아니라 손대지 않는다. 그래서 이 단계는 재시도할 일이
#        아니라 **기록할 일**이다.

# 2) LeCaRD 는 cv 를 한 번도 돌리지 않았다 -- 네 데이터셋 cv 표의 빈 칸
if [ ! -f evolution_final/LeCaRD/final-5x/select_cv.json ]; then
  echo "--- LeCaRD cv 채점" >> $L
  FAST_RESCORE=1 python3 -u report_final.py --datasets LeCaRD \
    --label final-5x --select-rule cv >> $L 2>&1
fi

# 3) `_Fact` 벡터 (fact_embed.sh 가 이미 있는 것을 건너뛴다). LeCaRD 는 첫
#    시도가 OOM 이었고 배치 2 로 재시도한다 -- 문서가 가장 길다.
if [ ! -f embeddings/LeCaRD_cases_m3fact.npy ]; then
  echo "--- LeCaRD _Fact 임베딩" >> $L
  ./scripts/fact_embed.sh >> $L 2>&1
fi

# 4) 벡터가 네 데이터셋 다 생기면 고원 Fact 측정 (철회한 LeCaRD 행을 채운다)
if [ "$(ls embeddings/*_cases_m3fact.npy 2>/dev/null | wc -l)" -eq 4 ] \
   && [ ! -f measurements/doc_field_plateau_full.json ]; then
  echo "--- 고원 Fact 측정 (네 데이터셋)" >> $L
  # 2026-12-05: 이 줄은 스크래치패드 경로를 가리켰다. 그 디렉터리는 재부팅이나
  # 정리로 비워질 수 있으므로, 세션이 죽어도 이어지는 것을 목표로 한 스크립트가
  # 세션 임시 파일에 의존하고 있었다. 저장소로 옮겼다.
  # 2026-12-14: `cp doc_field_plateau.json doc_field_plateau_full.json` 이
  # 여기 있었다. 스크립트가 직접 `_full` 에 쓰도록 바꿨으므로 복사는 없앴다 --
  # 복사본이 있으면 `python3 fact_plateau.py` 를 손으로 돌렸을 때 게이트가
  # 읽는 파일이 갱신되지 않는다.
  ALLOW_TEST=1 FAST_RESCORE=1 PYTHONPATH=. python3 -u fact_plateau.py >> $L 2>&1
fi

# 측정이 끝나면 표를 **자동으로** 쓴다. 손으로 옮겨 적으면 숫자 하나가
# 틀려도 아무도 모르고, 12-05 에 실제로 틀렸다(유의 정의를 반쪽만 셌다).
# 그리고 이것이 있으면 세션이 죽어도 결과가 디스크에 남는다.
python3 arm_table.py > /dev/null 2>&1 \
  && echo "표 갱신: measurements/control_arms.{json,md}" >> $L

echo "===== $(date '+%m-%d %H:%M:%S') resume_all 끝" >> $L
