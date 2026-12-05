"""저쪽 30개 후보 풀 위에서, 저쪽 공식으로 — 진짜 머리맞대기.

왜 필요한가. 저쪽 `pool_path` 가 `bm25_pool_top30.json` 이고 질의당 후보가
**정확히 30개**다. K=30 이면 후보 전부를 돌려주므로 그쪽 `Recall@30` 은
모델이 아니라 **BM25 풀의 속성**이다 -- 증거로 LeCaRDv2 에서 bert_aux ·
ranknet · joint 가 셋 다 0.375 이고 LeCaRD 는 셋 다 1.000 이다. 즉 그쪽
과제는 **주어진 30 개를 재정렬**하는 것이고 우리는 55,000 개에서 검색한다.

그리고 NDCG 공식도 다르다(§11): 저쪽은 `2**rel` 로 무관 문서에 gain 1 을
주고 K 전체를 더하므로 바닥이 0 이 아니다(정답 1 개 질의에서 전부 틀려도
0.90).

그래서 비교는 **한쪽을 다른 쪽 조건에 올려야** 성립한다. 이 스크립트는 우리
순위를 저쪽 풀에 올리고 **두 공식 모두로** 채점한다 -- 저쪽 공식 값이
저쪽 공개 수치와 직접 비교된다.
"""
from __future__ import annotations
import json, math, os, statistics as st, sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E, legal_retriever as L

POOL = {"LeCaRD": "/home/yoosun/legal/result/LeCaRD/bm25_pool_top30.json",
        "LeCaRDv2": "/home/yoosun/legal/result/LeCaRDv2/bm25_pool_top30.json",
        "COLIEE": "/home/yoosun/legal/result/COLIEE/bm25_pool_top30.json",
        "LEGAR_stricter":
            "/home/yoosun/legal/result/LEGAR_BENCH/bm25_pool_top30.json"}
CARD = {"fusion_mode": "rrf", "semantic_top_k": 200, "weight_semantic": 0.4}
K = 30


def theirs(pred_labels, gt_labels, k=K):
    """ranknet_metrics.ndcg_official 그대로 -- 2**rel, K 전체 합산."""
    sgt = sorted(gt_labels, reverse=True)
    dcg = idcg = 0.0
    for i in range(k):
        lg = math.log(i + 2, 2)
        dcg += (2 ** (pred_labels[i] if i < len(pred_labels) else 0)) / lg
        idcg += (2 ** (sgt[i] if i < len(sgt) else 0)) / lg
    return dcg / idcg if idcg > 0 else 0.0


def ours(pred_labels, gt_labels, k=K):
    """표준 -- (2**rel - 1), rel>0 인 항만."""
    dcg = sum((2 ** r - 1) / math.log2(i + 2)
              for i, r in enumerate(pred_labels[:k]) if r > 0)
    sgt = sorted(gt_labels, reverse=True)
    idcg = sum((2 ** r - 1) / math.log2(i + 2)
               for i, r in enumerate(sgt[:k]) if r > 0)
    return dcg / idcg if idcg > 0 else 0.0


for ds in ("LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter"):
    p = POOL[ds]
    if not os.path.exists(p):
        print(f"{ds:16s} 풀 파일 없음: {p}")
        continue
    pool = json.load(open(p, encoding="utf-8"))
    index, rows, labels = E.load_fold(ds, "train")
    t0 = E.weak_config()
    f = f"evolution_final/{ds}/final-5x/select_cv.json"
    sel = []
    if os.path.exists(f):
        sel = [r for r in (json.load(open(f, encoding="utf-8")).get(ds) or {}
                           ).get("replicates", []) if r.get("selected")]
    cfg = replace(t0, **max(sel, key=lambda r: r["train"]["delta"])["config"]) \
        if sel else replace(t0, **CARD)
    use = [q for q in rows if str(q["query_id"]) in pool]
    if not use:
        print(f"{ds:16s} 질의 id 가 풀과 맞지 않는다 "
              f"(우리 {str(rows[0]['query_id'])!r} vs 풀 "
              f"{list(pool)[0]!r})")
        continue
    t_scores, o_scores, cov = [], [], []
    for q in use:
        cand = [str(x) for x in pool[str(q["query_id"])]]
        ranked = L.search(index, q, cfg, top_n=K,
                          pool=cand)
        got = [str(getattr(h, "doc_id", h)) for h in ranked]
        qr = {str(d): float(v) for d, v in labels[q["query_id"]].items()}
        pred = [qr.get(d, 0.0) for d in got]
        gt = [v for v in qr.values() if v > 0]
        t_scores.append(theirs(pred, gt))
        o_scores.append(ours(pred, gt))
        cov.append(sum(1 for d in cand if qr.get(d, 0) > 0) /
                   max(len(gt), 1))
    print(f"{ds:16s} 질의 {len(use):4d}/{len(rows)}  "
          f"저쪽 공식 {st.fmean(t_scores):.4f}   우리 공식 "
          f"{st.fmean(o_scores):.4f}   풀 재현율 {st.fmean(cov):.4f}",
          flush=True)
