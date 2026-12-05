#!/bin/bash
# 남은 측정을 전부 이어받는다. **멱등하다** — 아무 때나 몇 번이든 실행해도
# 끝난 것은 건너뛰고 빈 것만 채운다. 그래서 감시 루프가 이것을 반복 호출
# 하는 것만으로 세션 종료를 견딘다.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
L=logs/resume_all.log
echo "===== $(date '+%m-%d %H:%M:%S') resume_all 시작" >> $L

# 1) 비어 있는 대조군 팔 (arm.sh 가 완료된 반복 수를 세고 부족분만 돌린다)
./scripts/arm.sh random_search.py random-5x LEGAR_stricter LeCaRD >> $L 2>&1
./scripts/arm.sh optuna_capped.py tpecap-5x LEGAR_stricter      >> $L 2>&1

# 1b) LeCaRD final-5x 는 `rounds: 7` 을 요청했는데 다섯 반복 전부 5 라운드에서
#     끊겼다 (resume_state.json 에 round 4 + pending_diff 가 남아 있다).
#     나머지 세 데이터셋과 네 대조군 팔은 모두 7 라운드이므로, 5 라운드로
#     읽은 LeCaRD 행은 **다른 예산의 수치**다. 각 반복을 `--run-dir` 로
#     지목해 이어붙인다. 이미 7 라운드인 것은 건너뛴다.
for RD in evolution_final/LeCaRD/final-5x/*/; do
  [ -d "$RD" ] || continue
  N=$(ls "$RD"/round_*.json 2>/dev/null | wc -l)
  [ "$N" -ge 7 ] && continue
  [ -f "$RD/resume_state.json" ] || continue
  SEED=$(python3 -c "import yaml,sys;print((yaml.safe_load(open(sys.argv[1]+'/config.yaml')).get('loop') or {}).get('seed',1))" "$RD" 2>/dev/null || echo 1)
  echo "--- LeCaRD final-5x 이어붙이기 $(basename $RD) ($N/7 라운드, seed $SEED)" >> $L
  python3 -u legal_evolve.py --dataset LeCaRD --split train --rounds 7 \
    --recipes bundles --seed "$SEED" --label final-5x --out evolution_final \
    --run-dir "$RD" --resume >> "logs/final_LeCaRD_resume.log" 2>&1
  echo "--- $(basename $RD) rc=$? -> $(ls "$RD"/round_*.json 2>/dev/null | wc -l)/7" >> $L
done

# 1c) 라운드가 늘어나면 LeCaRD 의 cv 채점은 낡는다 -- 다시 채점한다
if [ "$(ls evolution_final/LeCaRD/final-5x/*/round_*.json 2>/dev/null | wc -l)" -eq 35 ] \
   && [ ! -f evolution_final/LeCaRD/final-5x/.cv_at_7rounds ]; then
  echo "--- LeCaRD cv 재채점 (7 라운드)" >> $L
  FAST_RESCORE=1 python3 -u report_final.py --datasets LeCaRD \
    --label final-5x --select-rule cv >> $L 2>&1 \
    && touch evolution_final/LeCaRD/final-5x/.cv_at_7rounds
fi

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
  ALLOW_TEST=1 FAST_RESCORE=1 PYTHONPATH=. python3 -u fact_plateau.py \
    >> $L 2>&1 && cp measurements/doc_field_plateau.json \
    measurements/doc_field_plateau_full.json
fi

echo "===== $(date '+%m-%d %H:%M:%S') resume_all 끝" >> $L
