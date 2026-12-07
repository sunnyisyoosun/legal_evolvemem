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
import glob
import json, math, os, statistics as st, sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E, legal_retriever as L

RESULT_DIR = {"LeCaRD": "/home/yoosun/legal/result/LeCaRD",
              "LeCaRDv2": "/home/yoosun/legal/result/LeCaRDv2",
              "COLIEE": "/home/yoosun/legal/result/COLIEE",
              "LEGAR_stricter": "/home/yoosun/legal/result/LEGAR_BENCH"}
OUT = "measurements/pool_headtohead.json"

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


def floor_of(labels, use):
    """정답을 하나도 못 맞힌 30 개 랭킹의 저쪽 공식 점수.

    그 공식은 무관 문서에 gain `2**0 = 1` 을 주고 K 전체를 더하므로 바닥이
    0 이 아니다. 바닥이 질의마다 다르다 -- 정답 개수와 등급 분포가 idcg 를
    정하므로. 그래서 데이터셋의 **실제 분포로** 평균한다.
    """
    out = []
    for q in use:
        gt = [v for v in labels[q["query_id"]].values() if v > 0]
        out.append(theirs([0.0] * K, gt))
    return st.fmean(out)


def _model_of(fname):
    """파일명 -> 저쪽 모델 이름. 표가 "저쪽" 이라고만 적으면 읽는 사람이
    어느 방식과 비교되는지 알 수 없다."""
    if not fname:
        return None
    f = fname.lower()
    if "bert_aux" in f:
        return "bert_aux"
    if "ranknet" in f:
        return "ranknet"
    if "joint" in f:
        return "joint"
    return fname


def external(ds):
    """저쪽 공개 수치를 **파일에서 읽는다**.

    손으로 옮기면 틀린다: RESULTS.md 의 LEGAR 삼중항이 0.863/0.863/0.863
    인데 `bert_aux_finetuned_result.json` 은 0.8666 이다. 그 차가 그대로
    "바닥 위 여유" 로 들어가고 §10 의 결론 문장이 그 숫자다.

    고르지 않는다 -- 그 데이터셋의 모든 result/eval 파일을 적고, '저쪽
    최고' 는 그중 최대이며 어느 파일이었는지 함께 적는다.
    """
    d = RESULT_DIR.get(ds)
    rows = {}
    for f in sorted(glob.glob(f"{d}/*result*.json") +
                    glob.glob(f"{d}/*eval*.json")):
        try:
            j = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        blk = j.get("test_ranking") or j.get("test_metrics") or {}
        r30, r1 = blk.get("30") or {}, blk.get("1") or {}
        if "NDCG" not in r30:
            continue
        # 공식 판별: NDCG@1 은 정의상 Precision@1 과 같아야 한다(등급이
        # 이진일 때). 크게 높으면 그 행은 부풀린 공식으로 계산된 것이다.
        n1, p1 = r1.get("NDCG"), r1.get("Precision")
        rows[os.path.basename(f)] = {
            "ndcg30": round(float(r30["NDCG"]), 4),
            "recall30": (round(float(r30["Recall"]), 4)
                         if "Recall" in r30 else None),
            "ndcg1": n1, "precision1": p1,
            "formula": (None if n1 is None or p1 is None else
                        ("standard" if abs(n1 - p1) < 1e-6 else "inflated"))}
    return rows


table = {"_generator": "pool_headtohead.py", "K": K,
         "_external_src": RESULT_DIR, "rows": {}}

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
    # θ₀ 도 같은 풀·같은 공식으로 재야 한다. 그러지 않으면 "+0.671" 이
    # 루프의 몫인지 BM25 의 몫인지 표에서 알 수 없다 -- §10 은 바닥 위
    # 여유를 비교하는 절이고 θ₀ 가 그 여유의 출발점이다.
    t_scores, o_scores, cov, z_scores = [], [], [], []
    for q in use:
        cand = [str(x) for x in pool[str(q["query_id"])]]
        qr = {str(d): float(v) for d, v in labels[q["query_id"]].items()}
        gt = [v for v in qr.values() if v > 0]
        for c, sink in ((cfg, t_scores), (t0, z_scores)):
            got = [str(getattr(h, "doc_id", h))
                   for h in L.search(index, q, c, top_n=K, pool=cand)]
            sink.append(theirs([qr.get(d, 0.0) for d in got], gt))
            if c is cfg:
                o_scores.append(ours([qr.get(d, 0.0) for d in got], gt))
        cov.append(sum(1 for d in cand if qr.get(d, 0) > 0) /
                   max(len(gt), 1))
    fl = floor_of(labels, use)
    theta0_theirs = st.fmean(z_scores)
    ext = external(ds)
    best = (max(ext.items(), key=lambda kv: kv[1]["ndcg30"])
            if ext else (None, {"ndcg30": None}))
    ours_theirs = st.fmean(t_scores)
    rec30 = sorted({v["recall30"] for v in ext.values()
                    if v["recall30"] is not None})
    table["rows"][ds] = {
        "n_queries": len(use), "n_rows": len(rows),
        "ours_their_formula": round(ours_theirs, 4),
        "theta0_their_formula": round(theta0_theirs, 4),
        "theta0_over_floor": round(theta0_theirs - fl, 4),
        "ours_our_formula": round(st.fmean(o_scores), 4),
        "pool_recall": round(st.fmean(cov), 4),
        "floor_their_formula": round(fl, 4),
        "ours_over_floor": round(ours_theirs - fl, 4),
        "external": ext,
        "external_best_file": best[0],
        "external_best_model": _model_of(best[0]),
        "external_best_ndcg30": best[1]["ndcg30"],
        "external_best_over_floor": (None if best[1]["ndcg30"] is None
                                     else round(best[1]["ndcg30"] - fl, 4)),
        # §10 의 두 번째 주장: 저쪽 Recall@30 은 모델이 아니라 풀의
        # 성질이다(풀 = K = 30 이므로 모든 후보가 반환된다). 모델마다
        # 같으면 그 증거이고, 다르면 **이 데이터셋에서는 아니다**.
        "external_recall30_values": rec30,
        "external_recall30_identical": len(rec30) == 1}
    e = table["rows"][ds]
    print(f"{ds:16s} 질의 {len(use):4d}/{len(rows)}  "
          f"저쪽 공식 {ours_theirs:.4f}   우리 공식 "
          f"{st.fmean(o_scores):.4f}   풀 재현율 {st.fmean(cov):.4f}   "
          f"바닥 {fl:.4f}   여유 θ₀ {e['theta0_over_floor']:+.4f} / 루프 "
          f"{e['ours_over_floor']:+.4f} / {e['external_best_model']} "
          f"{e['external_best_over_floor']:+.4f}",
          flush=True)

os.makedirs("measurements", exist_ok=True)
json.dump(table, open(OUT, "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"\n저장 {OUT}", flush=True)
