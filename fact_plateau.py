"""고원 설정에서도 Fact 가 좋은가 — 그리고 고원−θ₀ 간격이 줄어드는가.

theta_0(BM25 단독)에서 `Fact` 가 좋은 것과 **semantic 을 켠 고원 설정에서도
좋은 것**은 다른 질문이다. 그리고 12-01 기록에 단서가 있다: `Fact` 색인에서
손−theta_0 간격이 val 에서 +0.0185 -> +0.0107 로 줄었다. 색인을 고치면
융합으로 얻던 이득이 줄어든다는 뜻이고, 사실이면 **루프 Δ 의 일부가 나쁜
색인을 보상하던 몫**이다. 그건 점수 이야기가 아니라 논문의 주장에 걸린다.

네 숫자를 재고 두 간격을 비교한다:
  theta_0 @ all,  theta_0 @ Fact,  고원 @ all,  고원 @ Fact
  간격_all  = 고원@all  − theta_0@all
  간격_Fact = 고원@Fact − theta_0@Fact
"""
import json, os, statistics as st
from dataclasses import replace
import evaluate as E, measurement as M, legal_retriever as L

CARD = {"fusion_mode": "rrf", "semantic_top_k": 200, "weight_semantic": 0.4}


def plateau(ds, t0):
    f = f"evolution_final/{ds}/final-5x/select_cv.json"
    if os.path.exists(f):
        rows = (json.load(open(f, encoding="utf-8")).get(ds) or {}
                ).get("replicates") or []
        sel = [r for r in rows if r.get("selected")]
        if sel:
            b = max(sel, key=lambda r: r["train"]["delta"])
            return replace(t0, **b["config"]), f"{b['run']} {b['selected']}"
    return replace(t0, **CARD), "theta_0 + 카드 (채택 없음)"


print(f"{'ds':16s} {'theta0@all':>10s} {'theta0@Fact':>11s} "
      f"{'고원@all':>9s} {'고원@Fact':>10s} {'간격_all':>9s} "
      f"{'간격_Fact':>10s} {'간격 변화':>10s}", flush=True)
out = {}
for ds in ("LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter"):
    try:
        fa = E.load_fold(ds, "train")
        fb = E.load_fold(ds, "train", emb_tag="m3fact", suffix="_Fact")
    except Exception as e:                                   # noqa: BLE001
        print(f"{ds:16s} 불가 ({type(e).__name__}: {str(e)[:90]})", flush=True)
        continue
    t0 = E.weak_config()
    cfg, src = plateau(ds, t0)
    ta = E.per_query(*fa, t0)
    tb = E.per_query(*fb, t0)
    pa = E.per_query(*fa, cfg)
    pb = E.per_query(*fb, cfg)
    if not (len(ta) == len(tb) == len(pa) == len(pb)):
        print(f"{ds}: 질의 수가 다르다 -- 짝지을 수 없다", flush=True)
        continue
    gap_a = [p - t for p, t in zip(pa, ta)]
    gap_b = [p - t for p, t in zip(pb, tb)]
    dgap = [b - a for a, b in zip(gap_a, gap_b)]
    lo, hi = M.bootstrap_ci(dgap)
    floor, _ = M.noise_floor(ds, n=len(ta))
    star = "*" if (hi < 0 or lo > 0) and abs(st.fmean(dgap)) > floor else " "
    print(f"{ds:16s} {st.fmean(ta):10.4f} {st.fmean(tb):11.4f} "
          f"{st.fmean(pa):9.4f} {st.fmean(pb):10.4f} "
          f"{st.fmean(gap_a):+9.4f} {st.fmean(gap_b):+10.4f} "
          f"{st.fmean(dgap):+10.4f}{star}", flush=True)
    print(f"{'':16s}   고원 설정: {src}   간격 변화 CI95 "
          f"[{lo:+.4f},{hi:+.4f}]  floor {floor:.5f}", flush=True)
    out[ds] = {"theta0_all": round(st.fmean(ta), 6),
               "theta0_fact": round(st.fmean(tb), 6),
               "plateau_all": round(st.fmean(pa), 6),
               "plateau_fact": round(st.fmean(pb), 6),
               "gap_all": round(st.fmean(gap_a), 6),
               "gap_fact": round(st.fmean(gap_b), 6),
               "gap_change": round(st.fmean(dgap), 6),
               "gap_change_ci95": [round(lo, 6), round(hi, 6)],
               "floor": round(floor, 5), "plateau_src": src, "n": len(ta)}
os.makedirs("measurements", exist_ok=True)
# The name the GATE reads and every document names (verify.py 4c21, PAPER
# §12, AUDIT.md, RESULTS.md). It used to be `doc_field_plateau.json`, with
# `scripts/resume_all.sh` copying that to `_full.json` afterwards -- and the
# copy was guarded by `[ ! -f ..._full.json ]`, so a RE-RUN of this script
# updated the plain file and the gate kept reading the stale `_full` one. The
# documented reproduction command (`python3 fact_plateau.py`) therefore could
# not refresh the file it is documented as producing. One name instead.
p = "measurements/doc_field_plateau_full.json"
on = {}
if os.path.exists(p):
    try:
        on = json.load(open(p, encoding="utf-8"))
    except ValueError:
        on = {}
on.update(out)
json.dump(on, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\n저장 {p}", flush=True)
