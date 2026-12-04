#!/bin/bash
# Measure the haiku rewrite variant once its COLIEE cache finishes.
#
# A separate file rather than an edit to rewriters.sh: bash reads a script by
# byte offset, so inserting lines into one that is RUNNING makes its next
# read resume in the wrong place. Editing the live script is how the luna
# removal nearly corrupted this run.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOG=logs/haiku_measure.log
step() { echo "" >> $LOG; echo "##### $(date '+%H:%M:%S') $*" >> $LOG; }

step "COLIEE 생성 완료 대기 (캐시 항목 수로 판단한다 -- 프로세스 이름으로 기다리면 내 명령줄을 맞춘다)"
until [ "$(python3 -c "import json;print(len([v for v in json.load(open('cache/rewrite/COLIEE__haiku55.json')).values() if str(v).strip()]))" 2>/dev/null || echo 0)" -ge 1670 ]; do sleep 30; done
python3 -c "
import json
for t in ('LeCaRD','LeCaRDv2','COLIEE'):
    d=json.load(open(f'cache/rewrite/{t}__haiku55.json'))
    ne=[v for v in d.values() if str(v).strip()]
    import statistics as st
    print(f'{t}__haiku55 {len(d)} 항목 비어있지않음 {len(ne)} 중앙값 {st.median([len(v) for v in ne]):.0f}자')
" >> $LOG 2>&1

step "측정: 작성자만 다른 비교 (table[\"<ds>__haiku55\"] 로 들어간다)"
python3 measure.py rules --datasets LeCaRD LeCaRDv2 COLIEE --variant haiku55 >> $LOG 2>&1

step "비교표"
python3 - >> $LOG 2>&1 <<'PY'
import json
t=json.load(open('measurements/rule_lifts.json'))
print(f"{'데이터셋':16s} {'작성자':14s} {'delta':>9s} {'CI95':>22s} {'claim':>7s}")
for ds in ('LeCaRD','LeCaRDv2','COLIEE','LEGAR_stricter'):
    for key,w in ((ds,'gpt-oss-120b'), (f'{ds}__haiku55','haiku-5.5')):
        r=((t.get(key) or {}).get('rules') or {}).get('strip_normalize')
        if not r: continue
        ci=f"[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}]"
        print(f"{ds:16s} {w:14s} {r['delta']:+9.4f} {ci:>22s} {r['claim_pp']:7.2f}")
PY
step "HAIKU DONE"
