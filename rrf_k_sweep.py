"""RRF 오프셋 k 를 쓸어 본다 — 깊이가 의미를 가질 수 있는지를 정하는 상수.

왜 이것인가. 상위 200 에 정답의 64.3% 가 있고 상위 30 에는 39% 다. 즉
25 pp 가 rank 30~200 에 놓여 있고 NDCG@30 이 그것을 못 쓴다. 못 쓰는
이유가 특정돼 있다: RRF 가중치가 `1/(60+rank)` 라 네 view 모두 500 위인
문서(0.0071)가 한 view 1 위(0.0164)를 못 이긴다. **그 60 이 범인이고
아무도 고른 적이 없다** -- `doc_field=all`, `weight_semantic=1.0`,
BM25 `1.5/0.75` 와 같은 모양이고, 그 중 둘은 실제로 움직였다.

`max_context` 는 쓸지 않는다. 융합 결과를 점수로 정렬한 뒤 자르므로
100 에서 자르든 200 에서 자르든 **상위 30 은 같다** -- NDCG@30 에 영향이
없고, 아침에 theta_0 에서 재서 "판정 안 됨" 으로 끝난 그 가설은 애초에
이 지표로는 판정할 수 없다.

기준선은 각 데이터셋의 **고원 설정**(cv 가 고른 채택 설정)이다. 채택이
없는 데이터셋(LeCaRD)은 theta_0 + 카드 세 필드를 대신 쓰고 그렇게 적는다.
"""
from __future__ import annotations
import argparse, json, os, statistics as st, sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E
import measurement as M
import legal_retriever as L
from legal_meta import LANG_OF
import rrf_seam as RS

CARD = {"fusion_mode": "rrf", "semantic_top_k": 200, "weight_semantic": 0.4}
KS = (10.0, 30.0, 60.0, 120.0, 300.0, 1000.0)


def plateau_config(ds: str, t0, label: str = "final-5x"):
    """cv 가 고른 설정 중 train Δ 가 가장 큰 것. 없으면 theta_0 + 카드.

    `label` 은 어느 팔의 고원을 쓸지다. COLIEE 는 중복 제거 코퍼스로
    재기준화했으므로(§9.6) 고원도 `dedup-5x` 쪽이어야 한다 -- `final-5x`
    를 그대로 읽으면 다른 코퍼스에서 고른 설정을 기준선으로 삼게 된다.
    """
    f = f"evolution_final/{ds}/{label}/select_cv.json"
    if os.path.exists(f):
        rows = (json.load(open(f, encoding="utf-8")).get(ds) or {}
                ).get("replicates") or []
        sel = [r for r in rows if r.get("selected")]
        if sel:
            best = max(sel, key=lambda r: r["train"]["delta"])
            return replace(t0, **best["config"]), f"{best['run']} {best['selected']}"
    return replace(t0, **CARD), "theta_0 + 카드 (채택 설정 없음)"


def recall_at(index, rows, labels, cfg, depth):
    out = []
    for q in rows:
        ranked = L.search(index, q, cfg, top_n=depth)
        gold = {d for d, g in labels[q["query_id"]].items() if float(g) > 0}
        if not gold:
            out.append(0.0)
            continue
        got = {getattr(h, "doc_id", h) for h in ranked}
        out.append(len(gold & got) / len(gold))
    return st.fmean(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LeCaRDv2", choices=sorted(LANG_OF))
    ap.add_argument("--out", default="measurements/rrf_k.json")
    ap.add_argument("--label", default="final-5x",
                    help="고원 설정을 읽어올 팔 (COLIEE 중복제거는 dedup-5x)")
    a = ap.parse_args()

    folds = E.load_fold(a.dataset, "train")
    index, rows, labels = folds
    t0 = E.weak_config()
    cfg, src = plateau_config(a.dataset, t0, a.label)
    floor, _ = M.noise_floor(a.dataset, n=len(rows))

    RS.set_k(60.0)
    ref = E.per_query(*folds, cfg)
    print(f"{a.dataset} train n={len(rows)}  기준선 {st.fmean(ref):.4f} "
          f"(k=60)  floor {floor:.5f}", flush=True)
    print(f"  고원 설정: {src}", flush=True)
    print(f"\n  {'k':>7s} {'NDCG@30':>9s} {'Δ':>9s} {'CI95':>21s} "
          f"{'recall@30':>10s}", flush=True)
    res = {"dataset": a.dataset, "n": len(rows), "plateau_src": src,
           "floor": round(floor, 5), "base": round(st.fmean(ref), 6),
           "rows": []}
    for k in KS:
        RS.set_k(k)
        q = E.per_query(*folds, cfg)
        dq = [x - y for x, y in zip(q, ref)]
        lo, hi = M.bootstrap_ci(dq)
        r30 = recall_at(index, rows, labels, cfg, 30)
        star = "*" if lo > 0 and st.fmean(dq) > floor else " "
        print(f"  {k:7.0f} {st.fmean(q):9.4f} {st.fmean(dq):+9.4f}{star} "
              f"[{lo:+.4f},{hi:+.4f}] {r30:10.4f}", flush=True)
        res["rows"].append({"k": k, "ndcg": round(st.fmean(q), 6),
                            "delta": round(st.fmean(dq), 6),
                            "ci95": [round(lo, 6), round(hi, 6)],
                            "recall_at_30": round(r30, 6),
                            "admitted": bool(lo > 0 and st.fmean(dq) > floor),
                            # 증거: `bootstrap_ci(dq)` 바로 다음에 버려지던
                            # 벡터다. `adjudicate.py` 가 WY 에 쓴다.
                            "deltas": M.evidence(dq)})
    RS.set_k(60.0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    on_disk = {}
    if os.path.exists(a.out):
        try:
            on_disk = json.load(open(a.out, encoding="utf-8"))
        except ValueError:
            on_disk = {}
    on_disk[a.dataset] = res
    json.dump(on_disk, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n저장 {a.out}", flush=True)


if __name__ == "__main__":
    main()
