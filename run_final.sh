#!/bin/bash
# The paper's run. Five replicates x four datasets, 7 rounds, bundles wired.
#
# Five because a single run's delta is not an effect -- sigma on LeCaRDv2 was
# +-0.0027 across five replicates on 11-30, and the one-run difference we
# nearly reported as an improvement was smaller than that. Seven rounds and
# `--recipes bundles` because every earlier run used them and a comparison
# needs the same shape.
#
# Datasets run in PARALLEL (independent) and replicates SEQUENTIALLY within a
# dataset, so the wall clock is LEGAR's: ~50 min x 5.
#
# The loop's head stays gpt-oss-120b. The rewrite WRITER is haiku-5.5, which
# is a cached input, not a participant in the loop -- two different roles.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOCK=logs/.final.lock
mkdir "$LOCK" 2>/dev/null || { echo "이미 실행 중" >&2; exit 3; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
LOG=logs/final.log
OUT=evolution_final
LABEL="final-5x"
REPS=5

echo "##### $(date '+%H:%M:%S') 승격 완료 대기 (LEGAR 라이브 stamp 가 haiku 인가)" >> $LOG
# Two conditions, not one. The live stamp flips the moment the cache is
# copied, but the VERDICT row is still the one measured with the old writer,
# and gate 4c9 then refuses it -- correctly -- so LEGAR would start its runs
# with the rewrite lever dropped while a fresh measurement might admit it.
# Wait for the row to name the live writer too.
until grep -q "anthropic/claude-haiku-5.5" cache/rewrite/LEGAR_stricter.stamp 2>/dev/null \
   && python3 -c "
import json,sys
r=((json.load(open('measurements/rule_lifts.json')).get('LEGAR_stricter') or {}).get('rules') or {}).get('strip_normalize') or {}
sys.exit(0 if 'haiku' in str(r.get('cache_stamp','')) else 1)" 2>/dev/null; do sleep 60; done
for ds in LeCaRD LeCaRDv2 COLIEE LEGAR_stricter; do
  echo "  $ds: $(cat cache/rewrite/$ds.stamp)" >> $LOG
done

echo "##### $(date '+%H:%M:%S') 게이트 (네 데이터셋 x 3)" >> $LOG
bad=0
# All five gate groups, all four datasets. Three of them (levers, prompt,
# seams) were what I ran by habit; `vectors` checks that the embeddings match
# the text they were built from, and `main` checks the wiring of the entry
# point itself. A run that skips either can still be wrong in a way the
# other three cannot see.
for ds in LeCaRD LeCaRDv2 COLIEE LEGAR_stricter; do
  for g in levers prompt seams vectors main; do
    out=$(python3 verify.py --only $g --dataset $ds 2>&1 | tail -1)
    echo "  $ds/$g: $out" >> $LOG
    case "$out" in *"GATE OK"*) ;; *) bad=1 ;; esac
  done
done
# 판정을 버전 관리되는 파일로 옮긴다. $LOG 는 logs/*.log 이고 그것은
# gitignore 이므로, 판정이 저장소 밖에만 있으면 "게이트를 통과했다" 는
# 주장을 나중에 확인할 길이 없다.
python3 - <<'PYGATE' >> $LOG 2>&1
import json, re, os
rows = {}
for l in open("logs/final.log", encoding="utf-8"):
    if re.match(r"^  (LeCaRD|LeCaRDv2|COLIEE|LEGAR_stricter)/", l):
        k, _, v = l.strip().partition(": ")
        rows[k] = "OK" if "GATE OK" in v else v[:120]
g = ("levers", "prompt", "seams", "vectors", "main")
out = {"_source": "logs/final.log", "runs": {
    ds: {x: rows.get(f"{ds}/{x}", "(기록 없음)") for x in g}
    for ds in ("LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter")}}
out["_summary"] = (f"{sum(1 for d in out['runs'] for x in out['runs'][d] "
                   f"if out['runs'][d][x] == 'OK')}/20 OK")
os.makedirs("measurements", exist_ok=True)
json.dump(out, open("measurements/gate_runs.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"  게이트 판정 -> measurements/gate_runs.json ({out['_summary']})")
PYGATE

if [ "$bad" = "1" ]; then
  echo "##### 게이트 실패 -- 실행하지 않는다. 한 라운드가 설정이 만들지 않은 증거를 기록한다" >> $LOG
  exit 1
fi

for ds in LeCaRD LeCaRDv2 COLIEE LEGAR_stricter; do
(
  for i in $(seq 1 $REPS); do
    echo "##### $(date '+%H:%M:%S') $ds rep $i/$REPS" >> logs/final_$ds.log
    python3 legal_evolve.py --dataset "$ds" --split train --rounds 7 \
      --recipes bundles --seed "$i" --label "$LABEL" --out "$OUT" \
      >> logs/final_$ds.log 2>&1
  done
  echo "##### $(date '+%H:%M:%S') $ds ALL REPS DONE" >> logs/final_$ds.log
) &
done
wait
echo "##### $(date '+%H:%M:%S') FINAL DONE" >> $LOG
for ds in LeCaRD LeCaRDv2 COLIEE LEGAR_stricter; do
  echo "--- $ds" >> $LOG
  python3 runs.py select --dataset "$ds" --dir "$OUT" >> $LOG 2>&1
done
echo "##### $(date '+%H:%M:%S') SELECT DONE" >> $LOG

echo "##### $(date '+%H:%M:%S') 최종 보고: train / val / test (반복별)" >> $LOG
python3 report_final.py --dir "$OUT" --label "$LABEL" >> $LOG 2>&1
echo "##### $(date '+%H:%M:%S') REPORT DONE" >> $LOG
