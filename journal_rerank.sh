#!/bin/bash
# Record the reranking arms in the journal once 4B lands. Reranking is out of
# the paper, so this writes to JOURNAL only -- the measurements still have to
# exist somewhere, and the journal is where the record lives.
set +e
cd /home/yoosun/legal/evolve_legal || exit 1
LOG=logs/journal_rerank.log
echo "##### $(date '+%H:%M:%S') 4B 완료 대기 (캐시 파일로 판단)" >> $LOG
until [ -f cache/rerank/LeCaRDv2__qwen4b.json ]; do sleep 60; done
until grep -q "QWEN4B DONE" logs/qwen4b.log 2>/dev/null; do sleep 60; done
echo "##### $(date '+%H:%M:%S') 전체 재랭킹 표" >> $LOG
python3 - >> $LOG 2>&1 <<'PY'
import json
t=json.load(open('measurements/rerank_lifts.json'))
print(f"{'stamp':54s} {'30@1':>9s} {'100@1':>9s} {'200@1':>9s} {'최고 혼합':>12s} 수용")
for ds, row in t.items():
    print(f"\n[{ds}]  n={row.get('n')}  floor={row.get('floor')}")
    for st_, rows in (row.get('by_stamp') or {}).items():
        def g(k):
            r = rows.get(k)
            return f"{r['delta']:+.4f}" if r else "   --   "
        mixed = [(v['delta'], k) for k, v in rows.items()
                 if not k.endswith('@1')]
        best = max(mixed)[1] if mixed else "-"
        bd = max(mixed)[0] if mixed else 0.0
        ok = [k for k, v in rows.items() if v.get('claim_pp')]
        print(f"  {st_[:52]:52s} {g('30@1'):>9s} {g('100@1'):>9s} "
              f"{g('200@1'):>9s} {best:>8s} {bd:+.4f}  {ok if ok else '없음'}")
PY
echo "##### $(date '+%H:%M:%S') JOURNAL TABLE DONE" >> $LOG
