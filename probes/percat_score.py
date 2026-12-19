"""Score field-level per_category_overrides, assembled from the per-class runs.

Not `evolution_percat/LeCaRDv2_assembled.json`: that file's base carries
`entity_swap_keyword_k: 10`, theta_0's value BEFORE weak_config pinned it to
100, so it predates the per-class runs now on disk -- and it disagrees with
them (override for category 5, which has no run and 6 queries; no override
for 8, which did move; `weighted_sum` where the runs chose `rrf`). The
assembly is rebuilt here from each class's own best_config.json so what is
scored is what the per-class loops actually reached.
"""
import sys, json, os, statistics as st
from dataclasses import replace
sys.path.insert(0, "/home/yoosun/legal/evolve_legal")
import legal_retriever as L
import measurement as RL
from evaluate import load_fold, per_query, weak_config
from runs import percat_dirs

# category key <- legal_class, from the rows themselves (printed below).
NUM = {"A5_재산": 1, "A3_시장질서": 2, "A6_사회관리질서": 3, "A2_공공안전": 4,
       "A9_독직": 5, "A4_인신권리": 6, "A_기타": 7, "A8_탐오뇌물": 8}
# Only the fields a per-class run may legitimately differ in: the action
# space. Copying the whole config would carry theta_0's own values in as
# "overrides" and make every class look overridden.
FIELDS = ("semantic_top_k", "keyword_top_k", "structured_top_k",
          "fusion_mode", "weight_semantic", "weight_keyword",
          "weight_structured", "enable_entity_swap", "entity_swap_keyword_k",
          "enable_chapter_filter", "mmr_diversity_weight")

ds = "LeCaRDv2"
index, rows, labels = load_fold(ds, "train")
t0 = weak_config()
base_vals = {f: getattr(t0, f, None) for f in FIELDS}

ov, moved = {}, []
for cls, d in percat_dirs("/home/yoosun/legal/evolve_legal/evolution_percat", ds):
    bc = os.path.join(d, "best_config.json")
    if not os.path.exists(bc):
        continue
    c = json.load(open(bc, encoding="utf-8"))
    cfg = c.get("config") or c
    diff = {f: cfg[f] for f in FIELDS
            if f in cfg and cfg[f] != base_vals.get(f)}
    if diff:
        ov[str(NUM[cls])] = diff
        moved.append((cls, NUM[cls], diff))

print(f"[{ds}] train n={len(rows)}")
print("theta_0 를 떠난 클래스:")
for cls, n, diff in moved:
    cnt = sum(1 for r in rows if r.get("category") == n)
    print(f"  {cls:18s} category={n}  n={cnt}  {diff}")
print(f"override 받는 질의: "
      f"{sum(1 for r in rows if str(r.get('category')) in ov)}/{len(rows)}")

floor, src = RL.noise_floor(ds, n=len(rows))
print(f"floor {floor:.5f}")

A = t0
B = replace(t0, per_category_overrides=ov)
va = per_query(index, rows, labels, A)
vb = per_query(index, rows, labels, B)
d = [y - x for x, y in zip(va, vb)]
lo, hi = RL.bootstrap_ci(d, alpha=RL.ALPHA)
print(f"\ntheta_0            {st.fmean(va):.4f}")
print(f"theta_0 + per-cat  {st.fmean(vb):.4f}")
print(f"delta              {st.fmean(d):+.5f}  CI95 [{lo:+.5f}, {hi:+.5f}]"
      f"  floor {floor:.5f}  "
      f"{'floor 초과, CI 0 배제' if st.fmean(d) > floor and lo > 0 else 'NOT significant'}")

# Per-class, so a gain that lives in one class is visible as that.
print("\n클래스별 (override 받은 클래스만):")
for cls, n, _ in moved:
    idx = [i for i, r in enumerate(rows) if r.get("category") == n]
    if not idx:
        print(f"  {cls:18s} train 에 질의 없음"); continue
    da = st.fmean(va[i] for i in idx); db = st.fmean(vb[i] for i in idx)
    print(f"  {cls:18s} n={len(idx):3d}  {da:.4f} -> {db:.4f}  {db-da:+.5f}")
with open("/tmp/claude-1003/s/340046891390/scratchpad/percat_result.json", "w",
          encoding="utf-8") as f:
    json.dump({"dataset": ds, "n": len(rows), "overrides": ov,
               "theta0": round(st.fmean(va), 4),
               "per_cat": round(st.fmean(vb), 4),
               "delta": round(st.fmean(d), 5), "ci95": [round(lo, 5), round(hi, 5)],
               "floor": floor}, f, ensure_ascii=False, indent=1)
