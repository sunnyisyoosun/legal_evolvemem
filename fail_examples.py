"""실패 질의 실물 — 0 점 질의가 무엇을 받았는가.

진단 모델은 카테고리 점수와 0 점 개수만 받는다(실제 라운드 기록 547자).
질의 본문도, 검색된 문서도 보지 않는다. 그래서 "A4_인신권리가 0.3181 로
낮다" 에서 "structured view 를 켜라" 로 가는 것은 추론이 아니라 추측이다.
그 추측이 무엇을 놓쳤는지 보려면 실패를 직접 봐야 한다.
"""
from __future__ import annotations
import json, os, statistics as st, sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E, legal_retriever as L

ds = sys.argv[1] if len(sys.argv) > 1 else "LeCaRDv2"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
index, rows, labels = E.load_fold(ds, "train")
t0 = E.weak_config()
# 고원 설정: cv 가 고른 채택 설정. 없으면 theta_0 + 카드.
# LeCaRD 는 cv 를 돌린 적이 없고(원래 실행은 LeCaRDv2, 체인이 COLIEE·
# LEGAR), 그 자체가 네 데이터셋 cv 표의 빈 칸이다.
CARD = {"fusion_mode": "rrf", "semantic_top_k": 200, "weight_semantic": 0.4}
_f = f"evolution_final/{ds}/final-5x/select_cv.json"
sel = []
if os.path.exists(_f):
    sel = [r for r in (json.load(open(_f, encoding="utf-8")).get(ds) or {}
                       ).get("replicates", []) if r.get("selected")]
if sel:
    cfg = replace(t0, **max(sel, key=lambda r: r["train"]["delta"])["config"])
    src = "cv 채택 설정"
else:
    cfg = replace(t0, **CARD)
    src = "theta_0 + 카드 (cv 기록 없음)"

scores = E.per_query(index, rows, labels, cfg)
pairs = sorted(zip(scores, rows), key=lambda p: p[0])
out = []
print(f"{ds} [{src}], train n={len(rows)}  평균 {st.fmean(scores):.4f}")
print(f"0 점 질의 {sum(1 for s in scores if s == 0)}개 / "
      f"0.1 미만 {sum(1 for s in scores if s < 0.1)}개\n")
for sc, q in pairs[:N]:
    gold = {d: g for d, g in labels[q["query_id"]].items() if float(g) > 0}
    ranked = L.search(index, q, cfg, top_n=30)
    got = [getattr(h, "doc_id", h) for h in ranked]
    hit = [d for d in got if d in gold]
    print(f"--- qid {q['query_id']}  NDCG@30 {sc:.4f}  "
          f"카테고리 {q.get('category')}  정답 {len(gold)}개  "
          f"상위30 적중 {len(hit)}개")
    print(f"    질의({len(q['text'])}자): {q['text'][:220]}")
    print(f"    받은 상위5: {got[:5]}")
    print(f"    정답 예: {list(gold)[:5]}")
    out.append({"query_id": q["query_id"], "ndcg": round(sc, 6),
                "category": q.get("category"), "n_gold": len(gold),
                "hits_in_top30": len(hit), "query_chars": len(q["text"]),
                "query_head": q["text"][:300],
                "top5": [str(x) for x in got[:5]],
                "gold_sample": [str(x) for x in list(gold)[:5]]})
os.makedirs("measurements", exist_ok=True)
p = "measurements/fail_examples.json"
on = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
on[ds] = {"n": len(rows), "plateau_src": src,
          "mean": round(st.fmean(scores), 6),
          "n_zero": sum(1 for s in scores if s == 0), "examples": out}
json.dump(on, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\n저장 {p}")
