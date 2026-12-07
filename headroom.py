"""§9.2 의 여유 분해를 기계가 만든다 — recall · 순서 · 깊이 · 검색 실패.

왜 스크립트인가. 2026-12-07 감사에서 §9.2 의 숫자가 **어느 기록에도 없다**는
것이 드러났다. `recall@30 39% / recall@200 64.3%` 는 `rrf_seam.py` 의
도커스트링에, oracle `+0.0921@30 / +0.3319@200` 은 `measure.py` 와
`measurement.py` 의 도커스트링에만 있었고 **어느 설정에서 잰 것인지 적혀
있지 않았다.** 설정이 적혀 있지 않은 수치는 재현할 수 없고, 실제로 다시
재면 설정마다 0.36~0.38 과 0.32~0.33 사이에서 움직인다 -- 주장(깊이 여유가
순서 여유의 세 배 넘는다)은 어느 설정에서도 같지만, 논문이 인쇄하는 숫자는
하나여야 하고 그 하나에 설정이 붙어 있어야 한다.

기준 설정은 **재랭킹이 쓴 그 융합 설정**이다(`measurements/rerank_lifts.json`
의 `measured_from`, base NDCG@30 = 0.4058). §9.2 의 주장이 "그 후보 풀에서
재랭킹(9.1)과 순위 산술(9.2)로 꺼낼 수 있는 것" 이므로 그 둘이 본 풀과 같은
풀에서 재는 것이 맞다.

재는 것
-------
  recall@K      정답 중 상위 K 에 들어온 비율 (K = 30 / 200 / 2000)
  순서 여유     상위 30 을 완벽히 재정렬했을 때의 NDCG@30 − 실제
  깊이 여유     상위 200 에서 최선의 30 을 골라 완벽히 정렬했을 때 − 실제
  검색 실패     어떤 깊이로도(K=2000) 못 찾는 정답의 비율과 질의당 개수

산출물: measurements/headroom.json  (게이트 4c21 이 읽는다)
"""
from __future__ import annotations
import json
import os
import statistics as st
import time
from dataclasses import replace

import evaluate as E
import legal_retriever as L

DS = "LeCaRDv2"
SPLIT = "train"
# 재랭킹이 측정한 그 융합 설정. 손으로 옮기지 않고 기록에서 읽는다.
RERANK = "measurements/rerank_lifts.json"
DEPTHS = (30, 200, 2000)
M = L.MBR.compute_query_metrics


def _base_config(t0):
    """재랭킹이 쓴 `measured_from` 을 기록에서 읽어 θ₀ 에 얹는다."""
    d = json.load(open(RERANK, encoding="utf-8")).get(DS) or {}
    for stamp, rows in (d.get("by_stamp") or {}).items():
        for key, row in rows.items():
            mf = row.get("measured_from")
            if mf:
                return replace(t0, **mf), f"{RERANK} {stamp} {key}", mf
    raise SystemExit(f"{RERANK} 에 {DS} 의 measured_from 이 없다 -- §9.2 의 "
                     f"기준 설정을 손으로 적으면 안 된다")


def main() -> int:
    t_all = time.time()
    index, rows, labels = E.load_fold(DS, SPLIT)
    t0 = E.weak_config()
    base, src, mf = _base_config(t0)
    print(f"[{DS}] {SPLIT} n={len(rows)}  기준 설정 {src}\n  {mf}", flush=True)

    out = {"_generator": "headroom.py", "ds": DS, "split": SPLIT,
           "base_config": mf, "base_config_src": src, "depths": list(DEPTHS),
           "by_depth": {}}
    actual = None
    for K in DEPTHS:
        # max_context 는 조정 차원이 아니라 **막지만 않으면 되는** 값이다.
        # top_n 보다 작으면 search 가 거부한다(융합 목록이 먼저 잘린다).
        cfg = replace(base, max_context=max(K, base.max_context))
        if K > 200:
            cfg = replace(cfg, keyword_top_k=K,
                          semantic_top_k=(K if base.semantic_top_k else 0),
                          structured_top_k=(K if base.structured_top_k else 0),
                          entity_swap_keyword_k=(
                              K if base.enable_entity_swap
                              else base.entity_swap_keyword_k))
        rec, nd, orc, miss, ngold = [], [], [], [], []
        t = time.time()
        for q in rows:
            got = [str(x) for x in L.search(index, q, cfg, top_n=K)]
            qr = {str(d): int(v) for d, v in labels[q["query_id"]].items()}
            gold = {c for c, v in qr.items() if v > 0}
            if not gold:
                continue
            found = gold & set(got)
            rec.append(len(found) / len(gold))
            miss.append(len(gold) - len(found))
            ngold.append(len(gold))
            nd.append(M(got[:30], qr, [30])["NDCG@30"])
            orc.append(M(sorted(got, key=lambda d: -qr.get(d, 0))[:30],
                         qr, [30])["NDCG@30"])
        e = {"recall": round(st.fmean(rec), 5),
             "ndcg30": round(st.fmean(nd), 5),
             "oracle_ndcg30": round(st.fmean(orc), 5),
             "headroom": round(st.fmean(orc) - st.fmean(nd), 5),
             "gold_missing_mean": round(st.fmean(miss), 3),
             "gold_mean": round(st.fmean(ngold), 3),
             "n": len(rec), "max_context": cfg.max_context,
             "secs": round(time.time() - t)}
        out["by_depth"][str(K)] = e
        if K == 30:
            actual = e["ndcg30"]
        print(f"  K={K:5d}  recall {e['recall']:.4f}  ndcg@30 "
              f"{e['ndcg30']:.4f}  oracle {e['oracle_ndcg30']:.4f}  "
              f"여유 {e['headroom']:+.4f}  못 찾은 정답 "
              f"{e['gold_missing_mean']:.1f}/{e['gold_mean']:.1f}  "
              f"[{e['secs']}s]", flush=True)

    d30, d200, deep = (out["by_depth"][str(k)] for k in DEPTHS)
    out["decomposition"] = {
        # 순서: 이미 상위 30 에 있는 것을 다시 세우면 얻는 것
        "order": d30["headroom"],
        # 깊이: 30~200 에서 끌어올리면 얻는 것
        "depth": d200["headroom"],
        # 검색 실패: 어떤 깊이로도 못 찾는 정답
        "retrieval_failure": round(1 - deep["recall"], 5),
        "retrieval_failure_depth": DEPTHS[-1],
        "gold_unreachable_mean": deep["gold_missing_mean"],
        "actual_ndcg30": actual,
        "depth_over_order": (round(d200["headroom"] / d30["headroom"], 2)
                             if d30["headroom"] else None)}
    out["recall_gap_30_to_200_pp"] = round(
        (d200["recall"] - d30["recall"]) * 100, 1)

    os.makedirs("measurements", exist_ok=True)
    p = "measurements/headroom.json"
    json.dump(out, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    dc = out["decomposition"]
    print(f"\n분해  순서 {dc['order']:+.4f} / 깊이 {dc['depth']:+.4f} / "
          f"검색 실패 {dc['retrieval_failure']:.4f} "
          f"(어떤 깊이로도 못 찾는 정답 {dc['gold_unreachable_mean']:.1f} 개)")
    print(f"깊이/순서 = {dc['depth_over_order']}배, "
          f"rank 30~200 에 {out['recall_gap_30_to_200_pp']} pp "
          f"({time.time() - t_all:.0f}s)")
    print(f"저장 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
