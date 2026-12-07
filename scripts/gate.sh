#!/bin/sh
# 게이트 29칸을 전부, 병렬로 돌린다.
#
# 왜 따로 떼어냈나. 이 단계가 run_final.sh 안에만 있던 동안 게이트만 보고
# 싶을 때마다 `python3 verify.py` 를 통째로 돌렸고 그건 한 프로세스 직렬
# 13분 22초다. 같은 29칸을 부채꼴로 띄우면 그 절반도 안 걸린다. 느린 길이
# 기본값이면 느린 길로 간다.
#
# 공유 상태 불변식을 한 프로세스에서 보려고 직렬을 택했다는 게 내 변명이었고
# verify.py main() 의 주석이 그걸 반박한다 -- "a single `--only` group checks
# itself too". 칸마다 제 프로세스에서 불변식을 확인하므로 병렬로 잃는 게 없다.
#
# 사용: scripts/gate.sh [로그파일]   (기본 logs/gate.log)
set -u
cd "$(dirname "$0")/.."
LOG=${1:-logs/gate.log}
mkdir -p logs measurements
: > "$LOG"

echo "##### $(date '+%H:%M:%S') 게이트 29칸 (공통 5 + 데이터셋별 6x4), 전부 병렬" >> "$LOG"
bad=0
# All five gate groups, all four datasets. Three of them (levers, prompt,
# seams) were what I ran by habit; `vectors` checks that the embeddings match
# the text they were built from, and `main` checks the wiring of the entry
# point itself. A run that skips either can still be wrong in a way the
# other three cannot see.
# 그룹마다 데이터셋 의존성이 다르다. `rubric` 은 조립된 프롬프트를 읽으므로
# 데이터셋별이고, `records`·`bm25`·`semcache`·`credential` 은 데이터셋과
# 무관하다(네 번 돌리면 같은 검사를 네 번 한다).
#
# 2026-12-05 정정: 이 목록이 `levers prompt seams vectors main` 이었고
# **4c11~4c19 가 사는 다섯 그룹이 빠져 있었다.** 그래서 논문 실행이 게이트를
# 통과하면서 새 게이트 아홉은 한 번도 돌지 않았다.
PER_DS="levers prompt seams vectors main rubric"
ONCE="records bm25 semcache credential paper"

# 29칸 전부가 서로 독립한 프로세스다. 공통 다섯 칸도 병렬로 띄운다 --
# 직렬로 남겨 뒀던 이유가 없었고, `vectors` 가 비용의 81% 라 어차피
# 데이터셋별 칸이 벽시계를 결정한다.
#
# 한 칸의 판정을 절대 `bad=1` 로 부모에 쓰지 않는다. `( ) &` 안의 대입은
# 서브셸에서 죽으므로 부모는 영원히 bad=0 을 본다 -- 이 디렉터리에서
# `continue` 가 서브셸 안에서 무의미했던 것과 같은 종류다. 파일로 쓴다.
rm -f logs/.gate_bad
for g in $ONCE; do
  (
    _s=$(date +%s)
    out=$(python3 verify.py --only $g 2>&1 | tail -1)
    echo "  (공통)/$g: $out  [$(( $(date +%s)-_s ))s]" >> "$LOG"
    case "$out" in *"GATE OK"*) ;; *) echo "(공통)/$g" >> logs/.gate_bad ;; esac
  ) &
done
for ds in LeCaRD LeCaRDv2 COLIEE LEGAR_stricter; do
  for g in $PER_DS; do
    (
      # 칸별 소요를 로그에 남긴다. 남기지 않으면 "어느 칸이 느린가" 를
      # 물을 때마다 칸을 따로 다시 돌려야 하고, 그게 이 단계에서 벽시계를
      # 가장 많이 쓴 일이었다.
      _s=$(date +%s)
      out=$(python3 verify.py --only $g --dataset $ds 2>&1 | tail -1)
      echo "  $ds/$g: $out  [$(( $(date +%s)-_s ))s]" >> "$LOG"
      case "$out" in *"GATE OK"*) ;; *) echo "$ds/$g" >> logs/.gate_bad ;; esac
    ) &
  done
done
wait
[ -s logs/.gate_bad ] && bad=1
rm -f logs/.gate_bad
# 판정을 버전 관리되는 파일로 옮긴다. $LOG 는 logs/*.log 이고 그것은
# gitignore 이므로, 판정이 저장소 밖에만 있으면 "게이트를 통과했다" 는
# 주장을 나중에 확인할 길이 없다.
# 목록은 위의 PER_DS/ONCE 하나뿐이다. 기록기가 자기 목록을 따로 들고
# 있었고, `paper` 를 ONCE 에 넣었을 때 칸은 돌면서 판정에서는 빠졌다 --
# 목록이 두 군데 있으면 어긋난다는 것이 이 단계가 처음 고친 버그다.
PER_DS="$PER_DS" ONCE="$ONCE" GATE_LOG="$LOG" python3 - <<'PYGATE' >> "$LOG" 2>&1
import json, re, os
# 자기 로그를 읽는다. 상수 "logs/final.log" 였고, 그러면 독립 실행은 자기
# 결과가 아니라 지난 논문 실행의 판정을 다시 기록한다 -- 기록이 자기가 읽은
# 실행 옆에 있어야 한다는 게 게이트 4c11 의 내용이다.
_log = os.environ["GATE_LOG"]
rows = {}
for l in open(_log, encoding="utf-8"):
    if re.match(r"^  (LeCaRD|LeCaRDv2|COLIEE|LEGAR_stricter|\(공통\))/", l):
        k, _, v = l.strip().partition(": ")
        rows[k] = "OK" if "GATE OK" in v else v[:120]
g = tuple(os.environ["PER_DS"].split())
once = tuple(os.environ["ONCE"].split())
out = {"_source": _log,
       "common": {x: rows.get(f"(공통)/{x}", "(기록 없음)") for x in once},
       "runs": {
    ds: {x: rows.get(f"{ds}/{x}", "(기록 없음)") for x in g}
    for ds in ("LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter")}}
_ok = (sum(1 for d in out["runs"] for x in out["runs"][d]
           if out["runs"][d][x] == "OK")
       + sum(1 for x in out["common"] if out["common"][x] == "OK"))
_tot = len(g) * 4 + len(once)
out["_summary"] = f"{_ok}/{_tot} OK"
os.makedirs("measurements", exist_ok=True)
json.dump(out, open("measurements/gate_runs.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"  게이트 판정 -> measurements/gate_runs.json ({out['_summary']})")
PYGATE


if [ "$bad" = "1" ]; then
  echo "##### 게이트 실패" >> "$LOG"
  exit 1
fi
exit 0
