"""A 2x2 over two named lever groups, on the same queries, paired.

Generalised from rewrite_swap_2x2.py, which measured one pair and hard-coded
it. The question that generalised it: party-strip measured inert on a base
that HAS the structured view, while `recipe_lifts.json` measured it at
+3.12 pp on a base that does not -- so "which base" is an argument, not a
constant, and the interaction between the two levers is the thing to read.

Every row records its own base and factor moves: a delta carries its
conditions (R4), and an interaction is conditional on the operating point
the same way a bundle's is (measure.py BUNDLE_MOVES).
"""
import sys, os, json, time, argparse, statistics as st
from dataclasses import replace
sys.path.insert(0, "/home/yoosun/legal/evolve_legal")
import legal_retriever as L
import measurement as RL
import query_rewrite as QR
from evaluate import load_fold, per_query, weak_config
from legal_meta import LANG_OF

# Named lever groups. A group, not a field: turning the swap view on without
# a depth leaves it at a default nobody chose, and the structured view needs
# its weight the same way (JOURNAL 33).
FACTORS = {
    "swap":      {"enable_entity_swap": True, "entity_swap_keyword_k": 100},
    "structured": {"structured_top_k": 100, "weight_structured": 0.1},
    "rewrite":   {"enable_query_rewrite": True},
    "semantic":  {"semantic_top_k": 100, "weight_semantic": 0.3},
    # A VALUE move, not a view switch: theta_0 leaves weight_semantic at 1.0,
    # a default nobody chose, and 0.3 is where the fused bases put it. Making
    # it a factor is what turns "party-strip measured +3.12 pp once and is
    # inert now" into a measurable question, because the base of that old
    # measurement was {rrf, sem100} -- i.e. weight_semantic 1.0.
    "w_sem_lower": {"weight_semantic": 0.3},
}
# Bases, by name. `fused_nostruct` is FUSED minus the structured view, which
# is what makes "does party-strip need structured OFF" measurable.
BASES = {
    "fused_nostruct": {"fusion_mode": "rrf", "semantic_top_k": 100,
                       "weight_semantic": 0.3},
    "fused_noswap":   {"fusion_mode": "rrf", "semantic_top_k": 100,
                       "structured_top_k": 100, "weight_semantic": 0.3,
                       "weight_structured": 0.1},
    # recipe_lifts.json's `measured_from` for entity_swap_shallow on LeCaRD,
    # LeCaRDv2 and COLIEE, verbatim. weight_semantic and structured_top_k are
    # therefore theta_0's own 1.0 and 0 -- which is the point: this base is a
    # REPLICATION TARGET, not a configuration anyone would choose.
    "t0_rrf_sem100":  {"fusion_mode": "rrf", "semantic_top_k": 100},
}

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True, choices=sorted(FACTORS))
ap.add_argument("--b", required=True, choices=sorted(FACTORS))
ap.add_argument("--base", required=True, choices=sorted(BASES))
ap.add_argument("--datasets", nargs="+",
                default=["LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter"])
ap.add_argument("--split", default="train")
ap.add_argument("--out", required=True)
# The one condition that is NOT a config field. `SEMANTIC_USES_ROW_TEXT` is a
# module constant, so it cannot be an arm of the 2x2 -- it is set once for the
# whole process and recorded in every row it produced. False is the state the
# 2026-11-12 numbers were measured in: theta_0 carries
# entity_swap_semantic_k=15, `resolve_config` pins it to 0 only while the
# constant is True, and with it False the swap view asks for a vector keyed by
# the NAME-STRIPPED query, which the precomputed cache does not have. The
# view goes dark rather than erroring, which is what `_SEM_MISS` counts --
# so every row carries the miss/hit tally as the PROOF of the condition
# rather than a claim about it.
ap.add_argument("--semantic-uses-row-text", default="true",
                choices=("true", "false"))
a = ap.parse_args()

L.SEMANTIC_USES_ROW_TEXT = (a.semantic_uses_row_text == "true")
print(f"SEMANTIC_USES_ROW_TEXT = {L.SEMANTIC_USES_ROW_TEXT}", flush=True)

A, B = FACTORS[a.a], FACTORS[a.b]
overlap = set(A) & set(B) or set(A) & set(BASES[a.base]) or set(B) & set(BASES[a.base])
if overlap:
    sys.exit(f"factors/base overlap on {sorted(overlap)} -- a field set by "
             f"the base is not a factor that can be switched off")

# Merge into one table so two pairs can live in one file under their own keys.
table = {}
if os.path.exists(a.out):
    with open(a.out, encoding="utf-8") as f:
        table = json.load(f)
pair_key = f"{a.a}_x_{a.b}@{a.base}"
if not L.SEMANTIC_USES_ROW_TEXT:
    pair_key += "+semrowtext_off"
rows_all = table.setdefault(pair_key, {})

for ds in a.datasets:
    index, rows, labels = load_fold(ds, a.split)
    needs_rw = "rewrite" in (a.a, a.b)
    cov = None
    if needs_rw:
        cov_n, cov_tot, c = L.rewrite_coverage(ds, [r["query_id"] for r in rows])
        cov = [cov_n, cov_tot]
        print(f"[{ds}] rewrite coverage {cov_n}/{cov_tot}={c:.1%}", flush=True)
        if c < L.MIN_REWRITE_COVERAGE:
            print(f"  SKIPPED -- under {L.MIN_REWRITE_COVERAGE:.0%}", flush=True)
            continue
    floor, floor_src = RL.noise_floor(ds, n=len(rows))
    print(f"[{ds}] {a.split} n={len(rows)}  floor {floor:.5f}", flush=True)

    base_cfg = replace(weak_config(), **BASES[a.base])
    arms = {"00_neither": {}, f"10_{a.a}": dict(A), f"01_{a.b}": dict(B),
            "11_both": {**A, **B}}
    names = list(arms)
    vecs = {}
    sem = {}
    for name, change in arms.items():
        t = time.time()
        L.reset_semantic_misses()
        vecs[name] = per_query(index, rows, labels, replace(base_cfg, **change))
        sem[name] = L.semantic_misses()
        print(f"  {name:14s} mean {st.fmean(vecs[name]):.4f}  "
              f"sem hit/miss {sem[name]['hit']}/{sem[name]['miss']}  "
              f"({time.time()-t:.0f}s)", flush=True)

    def paired(x, y):
        d = [q - p for p, q in zip(vecs[x], vecs[y])]
        lo, hi = RL.bootstrap_ci(d, alpha=RL.ALPHA)
        return {"delta": round(st.fmean(d), 5),
                "ci95": [round(lo, 5), round(hi, 5)],
                "beats_floor": bool(abs(st.fmean(d)) > floor and lo * hi > 0),
                # 증거. 보정은 `adjudicate.py` 가 family 가 모인 뒤 한다.
                # arm 점수 벡터 4 벌이 아니라 칸별 delta 를 싣는 이유: WY 는
                # 쿼리 인덱스를 재표집해 **모든 칸에 같은 재표집을 적용**
                # 하므로, 같은 쿼리 순서로 저장된 delta 면 칸 사이 상관이
                # 그대로 보존된다. arm 벡터로 저장하면 칸이 각자 증거를 들지
                # 못해 `_evidence` 의 계약을 고쳐야 한다.
                "deltas": RL.evidence(d)}

    n0, n10, n01, n11 = names
    inter = [(vecs[n11][i] - vecs[n01][i]) - (vecs[n10][i] - vecs[n0][i])
             for i in range(len(rows))]
    ilo, ihi = RL.bootstrap_ci(inter, alpha=RL.ALPHA)

    rows_all[ds] = {
        "n": len(rows), "split": a.split, "floor": floor,
        "floor_source": floor_src,
        "base": a.base, "base_fields": BASES[a.base],
        "factor_a": {"name": a.a, "fields": A},
        "factor_b": {"name": a.b, "fields": B},
        "means": {k: round(st.fmean(v), 4) for k, v in vecs.items()},
        f"{a.a}_without_{a.b}": paired(n0, n10),
        f"{a.a}_with_{a.b}":    paired(n01, n11),
        f"{a.b}_without_{a.a}": paired(n0, n01),
        f"{a.b}_with_{a.a}":    paired(n10, n11),
        "interaction": {"delta": round(st.fmean(inter), 5),
                        "ci95": [round(ilo, 5), round(ihi, 5)],
                        # 주장을 실은 칸은 이것뿐이다 (families.py 의
                        # lever-interaction-effect). JOURNAL 58 의 +0.0056 이
                        # 이 칸들 중 최댓값이므로 보정 대상이다.
                        "deltas": RL.evidence(inter)},
        "semantic_uses_row_text": L.SEMANTIC_USES_ROW_TEXT,
        "sem_miss": sem,
    }
    if cov:
        rows_all[ds]["rewrite_coverage"] = cov
        rows_all[ds]["cache_stamp_expected"] = QR.cache_stamp(LANG_OF[ds])
    r = rows_all[ds]
    print(f"  {a.a} | {a.b} OFF {r[f'{a.a}_without_{a.b}']['delta']:+.4f} "
          f"CI{r[f'{a.a}_without_{a.b}']['ci95']}", flush=True)
    print(f"  {a.a} | {a.b} ON  {r[f'{a.a}_with_{a.b}']['delta']:+.4f} "
          f"CI{r[f'{a.a}_with_{a.b}']['ci95']}", flush=True)
    print(f"  interaction      {r['interaction']['delta']:+.4f} "
          f"CI{r['interaction']['ci95']}", flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False, indent=1)
print(f"{a.out}: {pair_key} -> {', '.join(rows_all)}")
