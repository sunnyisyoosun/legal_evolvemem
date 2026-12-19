"""Score configurations on a fold and report what separates them.

    python3 measure.py floor                      # acceptance threshold
    python3 measure.py rules  --datasets LeCaRDv2 # a rewriting rule's lift
    python3 measure.py grid   --dataset LeCaRDv2 --grid fusion
    python3 measure.py strip  --dataset LeCaRDv2  # what each strip component costs

Four jobs, one operation: score two (or N) configurations on the same
queries and read the per-query differences. They were four scripts with the
same argparse, the same per-dataset loop and the same merge-write, which is
where `measurement.measure_pair` came from.

What each one answers
---------------------
floor  the smallest delta this fold can tell apart. Fixed config pairs, NOT
       recipe cards -- a card-derived threshold is a property of the pool and
       moved whenever a card was added or removed (METHODOLOGY 5).
rules  a Rule's lift. After the type split only a Rule has one: a Bundle
       carries no values, so there is no delta to take.
grid   a named grid of configurations, the hand-run answer key the loop is
       scored against. NOT an input to the loop -- putting its conclusions
       into a card is the circularity METHODOLOGY 10.1 warns about.
strip  which component of the strip list (persons / orgs / places) costs
       what, measured separately rather than as one switch.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse, json, os, statistics as st, sys, time
import dataclasses
from dataclasses import replace
import legal_retriever as L                      # noqa: E402
import measurement as RL                     # noqa: E402
import registry as REG                           # noqa: E402
import query_rewrite as QR                       # noqa: E402
from evaluate import (CASE_DIR, EVAL_K, PRIMARY, QRELS, format_strata,  # noqa: E402
                      in_split, load_fold, load_pool, per_query, stratify,
                      weak_config)
from legal_meta import LANG_OF                   # noqa: E402
import legal_taxonomy as TAX                      # noqa: E402
import collections, re                           # noqa: E402
from evolvemem.multi_retriever import RetrievalConfig
import legal_meta as LM                          # noqa: E402


# ======================================================================
# measure.py — Measure something on a fold: the acceptance threshold, or a rule's lift.
# ======================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR_OUT = os.path.join(RL.MEASURE_DIR, "noise_floor.json")
RULE_OUT = os.path.join(RL.MEASURE_DIR, "rule_lifts.json")
BUNDLE_OUT = os.path.join(RL.MEASURE_DIR, "bundle_lifts.json")
RERANK_OUT = os.path.join(RL.MEASURE_DIR, "rerank_lifts.json")
SWAP_OUT = os.path.join(RL.MEASURE_DIR, "swap_removal.json")
FINAL_REPORT = os.path.join(RL.MEASURE_DIR, "final_report.json")

# A fused state that is not theta_0. Half the floor pairs start here so the
# estimate is not only "deltas away from the starting point", and the rule
# measurement uses it because at theta_0 the semantic view is off and fusion
# does nothing -- a lexical rewrite measured there is measured against a
# configuration no tuned run would hold. Depths are all 100 (JOURNAL 47).
FUSED = {"fusion_mode": "rrf", "semantic_top_k": 100, "structured_top_k": 100,
         "enable_entity_swap": True, "entity_swap_keyword_k": 100,
         "weight_semantic": 0.3, "weight_structured": 0.1}

# (label, base, change). One field moved to another value a run could
# plausibly hold -- not a boundary, and not a value chosen to be inert. Fixed
# rather than sampled so two runs on the same corpus return the same
# threshold; a threshold that moves on its own is the problem this replaced.
PAIRS: list[tuple[str, str, dict]] = [
    ("sem_on",            "t0",    {"semantic_top_k": 100, "fusion_mode": "rrf",
                                    "weight_semantic": 0.3}),
    ("struct_on",         "t0",    {"structured_top_k": 100, "fusion_mode": "rrf",
                                    "weight_structured": 0.1}),
    ("swap_on",           "t0",    {"enable_entity_swap": True,
                                    "entity_swap_keyword_k": 100,
                                    "fusion_mode": "rrf"}),
    ("kw_depth_100_50",   "t0",    {"keyword_top_k": 50}),
    ("chapter_filter",    "t0",    {"enable_chapter_filter": True}),
    ("fusion_rrf_ws",     "fused", {"fusion_mode": "weighted_sum"}),
    ("w_sem_.3_.6",       "fused", {"weight_semantic": 0.6}),
    ("w_kw_1.0_0.8",      "fused", {"weight_keyword": 0.8}),
    ("w_struct_.1_.5",    "fused", {"weight_structured": 0.5}),
    ("swap_depth_100_30", "fused", {"entity_swap_keyword_k": 30}),
    ("sem_depth_100_30",  "fused", {"semantic_top_k": 30}),
    ("mmr_on",            "fused", {"mmr_diversity_weight": 0.3}),
    ("rewrite_on",        "fused", {"enable_query_rewrite": True}),
]


def _load_table(path: str) -> dict:
    """Merge, never overwrite: one dataset's re-measurement must not delete
    three others' rows. The loss is silent and makes `--acceptance-threshold
    auto` refuse to start for the datasets that vanished."""
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(table: dict, path: str) -> None:
    """Called after EVERY dataset, not once at the end -- and it RE-READS
    before writing.

    Two failures, two lessons. The first run of the floor estimator was
    killed during the third of four datasets and lost the two that had
    already finished, so the write moved inside the per-dataset loop. That
    fixed the crash but not the second failure: two of these processes
    running at once each load the table at startup and write the whole
    thing back, so whichever finishes last silently deletes the other's
    rows. LEGAR_stricter's floor was computed, written, and then erased by a
    concurrent LeCaRDv2+COLIEE run about an hour later.

    So the merge happens at write time, against what is on disk NOW, and
    only the rows this process actually measured are replaced. It is not
    atomic -- two writers inside the same instant can still interleave --
    but the realistic race here is two hour-long jobs, not two microseconds.
    """
    on_disk = _load_table(path)
    on_disk.update(table)
    # Which re-scoring path produced these rows. `report_final.py` has
    # recorded it since 2026-12-04; this file did not, and
    # `measurements/recipe_lifts.json` is the file whose COLIEE base then
    # could not be reproduced for two days -- the number was right, the path
    # was not written down. The two paths differ by +0.0020 there
    # (legal_retriever's note), so this is part of a measurement's identity,
    # not bookkeeping. Off-canonical writes are flagged in the file itself
    # rather than refused: a deliberate slow-path measurement is legitimate,
    # an unlabelled one is not.
    on_disk["_rescore_path"] = L.rescore_path()
    if L.rescore_path() != L.CANONICAL_RESCORE_PATH:
        on_disk["_warning"] = (
            f"written on the {L.rescore_path()} re-scoring path; the "
            f"canonical path is {L.CANONICAL_RESCORE_PATH}. These rows are "
            f"NOT comparable with rows measured on the canonical path "
            f"(COLIEE differs by +0.0020).")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(on_disk, f, ensure_ascii=False, indent=1)


def run_floor(a) -> None:
    table = _load_table(a.out)
    for ds in a.datasets:
        index, rows, labels = load_fold(ds, a.split)
        print(f"[{ds}] {a.split} n={len(rows)}", flush=True)
        t0cfg = weak_config()
        bases = {"t0": t0cfg, "fused": replace(t0cfg, **FUSED)}
        scored = {}
        for name, cfg in bases.items():
            t = time.time()
            scored[name] = per_query(index, rows, labels, cfg)
            print(f"  base {name:6s} {st.fmean(scored[name]):.4f} "
                  f"({time.time() - t:.0f}s)", flush=True)

        pairs_out, widths = {}, []
        for label, base, change in PAIRS:
            m = RL.measure_pair(index, rows, labels, bases[base], change,
                                base_scores=scored[base])
            hw = m["halfwidth"]
            # The same delta, split by how many relevant documents the
            # query has. A pair that moves only the |gold|=1 queries is
            # moving RECALL OF ONE; a pair that moves only |gold|>=30 is
            # moving ORDER. Reading one mean over both regimes hides which
            # of the two a lever does (METHODOLOGY 5).
            strata = stratify(rows, labels, m["deltas"])
            pairs_out[label] = {"base": base, "change": change,
                                "by_gold": {k: [n, round(mu, 5)]
                                            for k, (n, mu) in strata.items()},
                                "delta": round(m["delta"], 5),
                                "ci95": [round(m["ci95"][0], 5),
                                         round(m["ci95"][1], 5)],
                                "halfwidth": round(hw, 5),
                                # 증거: 보정은 `adjudicate.py` 가 family 가
                                # 모인 뒤 한다. 바로 위 `stratify` 가 이미
                                # 같은 벡터를 쓰고 버리고 있었다.
                                "deltas": RL.evidence(m["deltas"])}
            if hw > 1e-9:
                widths.append(hw)
                print(f"  {label:20s} delta {m['delta']:+.4f}  "
                      f"halfwidth {hw:.5f}", flush=True)
            else:
                # Not a measurement of noise: nothing moved. Usually a lever
                # that cannot act on this dataset (enable_query_rewrite has no
                # cache outside LeCaRDv2), which inert_report also names.
                print(f"  {label:20s} inert here (every per-query delta 0)",
                      flush=True)

        floor = round(st.median(widths), 5) if widths else 0.0
        table[ds] = {"n": len(rows), "split": a.split, "floor": floor,
                     "usable_pairs": len(widths), "pairs": pairs_out}
        _save(table, a.out)
        print(f"  -> floor {floor:.5f} (median of {len(widths)} "
              f"non-degenerate half-widths), written\n", flush=True)
    print(f"{a.out}: {', '.join(sorted(table))}")


def _cache_provenance(ds: str, variant: str = "") -> tuple[str, str]:
    """(stamp on disk, note). Empty stamp means the cache predates stamping."""
    name = f"{ds}__{variant}.stamp" if variant else f"{ds}.stamp"
    try:
        with open(os.path.join(L.REWRITE_DIR, name), encoding="utf-8") as f:
            return (f.read().strip(), "")
    except OSError:
        return ("", f"no {name}: cache predates stamping, assumed seed rule")


RERANK_DEPTHS = (30, 100, 200)
# alpha 1.0 is replacement -- the fused order is discarded. It is kept in
# the sweep because it is the claim "a separate reranking STAGE works",
# which is the one the literature makes; the lower values make the
# reranker a fifth RRF view instead, a weaker and different claim.
RERANK_ALPHAS = (1.0, 0.75, 0.5, 0.25)


def _variant_stamp(ds: str, variant: str) -> str:
    """The stamp of a variant cache's sidecar.

    A variant with no sidecar has no stamp, and a row with no stamp is a row
    that cannot say which model it is about -- `run_rerank` refuses it, the
    same refusal the live cache gets.
    """
    try:
        with open(f"{L.RERANK_DIR}/{ds}__{variant}.meta.json",
                  encoding="utf-8") as f:
            return str(json.load(f).get("stamp") or "")
    except (OSError, ValueError):
        return ""


def run_rerank(a) -> None:
    """Measure reranking at each depth, one row per depth.

    "Reranking helps" is not one claim: depth 30 and depth 200 hand the
    model different candidates, and the ceiling differs by a factor of four
    (oracle +0.0921 at 30 against +0.3319 at 200 on LeCaRDv2 train). So the
    row is keyed by depth and `admitted_rerank` reads it that way.

    The gate is the Rule's -- a reranker claims an effect, not an
    interaction: CI over zero, mean over this dataset's noise floor,
    endpoint above theta_0.
    """
    table = _load_table(a.out)
    variant = getattr(a, "variant", "") or ""
    for ds in a.datasets:
        index, rows, labels = load_fold(ds, a.split)
        if variant:
            # Inject the variant as this dataset's cache for the whole
            # measurement. `load_reranks` memoises per dataset, so filling
            # the memo is how a variant is measured without touching the
            # installed file.
            vpath = f"{L.RERANK_DIR}/{ds}__{variant}.json"
            if not os.path.exists(vpath):
                print(f"[{ds}] no such variant: {vpath}", flush=True)
                continue
            with open(vpath, encoding="utf-8") as f:
                L._RERANK[ds] = json.load(f)
        cov_n, cov_tot, cov = L.rerank_coverage(ds, [r["query_id"] for r in rows])
        if cov < L.MIN_REWRITE_COVERAGE:
            print(f"[{ds}] rerank cache covers {cov_n}/{cov_tot} = {cov:.1%} "
                  f"of the {a.split} rows, under "
                  f"{L.MIN_REWRITE_COVERAGE:.0%} -- nothing measurable yet",
                  flush=True)
            continue
        floor, floor_src = RL.noise_floor(ds, n=len(rows))
        t0cfg = weak_config()
        base_cfg = replace(t0cfg, **{**FUSED, "max_context": max(RERANK_DEPTHS)})
        t0mean = st.fmean(per_query(index, rows, labels, t0cfg))
        print(f"[{ds}] {a.split} n={len(rows)}  theta_0 {t0mean:.4f}  "
              f"floor {floor:.5f}\n  floor source: {floor_src}", flush=True)
        stamp = (_variant_stamp(ds, variant) if variant
                 else L.cache_stamp(ds, "rerank"))
        if not stamp:
            print(f"[{ds}] the rerank cache has no .meta.json stamp -- a "
                  f"verdict would not say which model it is about", flush=True)
            continue
        trained_on = L.cache_trained_on(ds, variant)
        # R8 을 **채점할 행 기준** 으로 묻는다. `trained_on == ds` 는 데이터셋
        # 단위라 양방향으로 틀렸다: `ft` 는 train 만 봤으므로 test 가 깨끗한데
        # 버렸고, `hardneg_ep3` 는 train+val 을 봤으므로 val 이 더러운데 아무도
        # 잡지 못했다. 두 사실 모두 사이드카에 산문으로 있었다.
        contaminated, why_contam = L.contaminated_rows(
            ds, variant, a.split, [r["query_id"] for r in rows])
        print(f"  cache {stamp}"
              + (f"  !! {why_contam} -- rows are DIAGNOSTIC "
                 f"(R8: 라벨에서 배우는 레버는 배운 fold 에서 판정할 수 없다)"
                 if contaminated else f"  [clean: {why_contam}]"), flush=True)
        out, base_scores = {}, None
        for k in RERANK_DEPTHS:
          for alpha in RERANK_ALPHAS:
            t = time.time()
            m = RL.measure_pair(index, rows, labels, base_cfg,
                                {"enable_rerank": True, "rerank_top_k": k,
                                 "rerank_alpha": alpha},
                                base_scores=base_scores)
            base_scores = m["base_scores"]
            ok = (("ci", m["ci95"][0] > 0), ("size", m["delta"] > floor),
                  ("<t0", m["after"] > t0mean))
            claim = round(m["delta"] * 100, 2) if all(v for _, v in ok) else 0.0
            why = "" if claim else " [" + ",".join(n for n, v in ok if not v) + "]"
            if contaminated:
                # The three gates measure precision, not provenance. This
                # model read this fold's labels, so a positive delta here is
                # consistent with memorisation and cannot be told apart from
                # an effect. The row is kept -- it is evidence ABOUT the
                # contamination -- with the claim zeroed.
                claim, why = 0.0, " [trained-on-this-fold]"
            out[f"{k}@{alpha:g}"] = {
                "trained_on": trained_on,
                # 행 기준 판정의 사유. 데이터셋 이름만으로는 어느 fold 가
                # 깨끗한지 나중에 알 수 없다.
                "contaminated": bool(contaminated),
                "contamination": why_contam,
                "depth": k, "alpha": alpha,
                "delta": round(m["delta"], 5),
                "ci95": [round(m["ci95"][0], 5), round(m["ci95"][1], 5)],
                "base": round(m["base"], 4), "after": round(m["after"], 4),
                "theta0": round(t0mean, 4),
                "vs_theta0": round(m["after"] - t0mean, 4),
                "claim_pp": claim, "measured_from": FUSED,
                "coverage": [cov_n, cov_tot],
                "zero_reason": why.strip(" []"),
                # 증거: 보정은 `adjudicate.py` 가 family 가 모인 뒤 한다.
                "deltas": RL.evidence(m["deltas"]),
            }
            print(f"  top_k={k:<4d} a={alpha:<4g} {m['delta']:+.4f}  CI95 "
                  f"[{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}]  "
                  f"claim {claim:+.2f}pp{why}  ({time.time() - t:.0f}s)",
                  flush=True)
        # Keyed by the cache's stamp. A row is a claim about ONE model at
        # one depth at one alpha; dropping the stamp let a new cache inherit
        # the previous checkpoint's refusal.
        # fold 를 키에 넣는다. `split` 은 데이터셋 블록의 **필드** 였고
        # `by_stamp` 는 stamp 로만 갈렸으므로, 같은 데이터셋을 다른 fold 로
        # 재면 `n` / `split` / `floor` 만 새 fold 의 값으로 바뀌고 다른 arm 의
        # 행은 이전 fold 의 값으로 남았다 -- 블록 전체가 새 fold 라고 주장하는
        # 파일이 된다. `--splits test` 가 train/val 행을 덮어쓴 `run_swap` 과
        # 같은 종류이고, 거기서는 행이 사라져 눈에 띄었지만 여기서는 **라벨만
        # 틀려서** 눈에 띄지 않는다.
        #
        # train 은 키를 바꾸지 않는다: 기존 기록과 그것을 읽는 게이트를
        # 그대로 두기 위해서다.
        key = ds if a.split == "train" else f"{ds}@{a.split}"
        prev = (table.get(key) or {}).get("by_stamp") or {}
        table[key] = {"n": len(rows), "split": a.split,
                     # The floor the gate used, and where it came from. A row
                     # without this cannot be re-judged later: the floor may
                     # have been scaled for this n (gate 4c5).
                     "floor": floor, "floor_src": floor_src,
                     "by_stamp": {**prev, stamp: out}}
        _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(table))}", flush=True)


def _query_length(rows: list, ds: str) -> dict:
    """How long this corpus's queries are, and how much the rewrite removes.

    Why a rule's verdict carries this. `strip_normalize` is admitted on
    COLIEE and LEGAR_stricter and refused on LeCaRD and LeCaRDv2, and the
    split is not subtle: the rewrite's premise is that BM25 spends its
    weight on the incidental half of a LONG narrative -- names, addresses,
    plate numbers, amounts -- so where the query is already short there is
    little incidental mass to strip. Measured 2026-12-14: the two admitted
    corpora have median queries of 9,485 and 2,137 characters, the two
    refused ones 373 and 369. Without this field the verdict rows say
    "refused (CI)" and give the reader nothing to explain it with, and the
    obvious next experiment -- regenerate the cache with a stronger writer --
    is aimed at the wrong variable.

    `truncated` is here because it was the first hypothesis and it is dead:
    `MAX_CHARS` cuts 0 of LeCaRDv2's 576 train queries.
    """
    import statistics as _st
    rw = L.load_rewrites(ds)
    q = [len(r["text"]) for r in rows]
    rwl = [len(v) for r in rows
           if (v := str(rw.get(str(r["query_id"]), "")).strip())]
    cap = QR.MAX_CHARS.get(ds, QR.DEFAULT_MAX_CHARS)
    out = {"n": len(q),
           "query_chars": {"median": int(_st.median(q)),
                           "mean": int(_st.fmean(q)), "max": max(q)},
           "max_chars_cap": cap,
           "truncated": sum(1 for x in q if x > cap)}
    if rwl:
        out["rewrite_chars"] = {"median": int(_st.median(rwl)),
                                "mean": int(_st.fmean(rwl))}
        out["compression"] = round(_st.median(rwl) / _st.median(q), 2)
    return out


def run_rules(a) -> None:
    table = _load_table(a.out)
    for ds in a.datasets:
        rvar = getattr(a, "variant", "") or ""
        if rvar:
            # A rewrite variant is a different WRITER on the same prompt.
            # Injecting it leaves the live cache on disk untouched, so the
            # old verdict and the new one can sit in the same table instead
            # of one overwriting the other.
            vp = f"{L.REWRITE_DIR}/{ds}__{rvar}.json"
            if not os.path.exists(vp):
                print(f"[{ds}] no such rewrite variant: {vp}", flush=True)
                continue
            with open(vp, encoding="utf-8") as f:
                L._REWRITES[ds] = json.load(f)
        stamp, note = _cache_provenance(ds, rvar)
        index, rows, labels = load_fold(ds, a.split)
        # Coverage, not existence. `expand_query` hands back the untouched
        # query for every id the cache misses, so measuring a rule on a
        # partly generated cache averages the rule's effect together with
        # rounds where the rule never ran, and reports the diluted mean as
        # the effect (R3). The denominator is THIS split's rows -- the
        # queries the measurement actually scores -- which is stricter than
        # the all-folds figure the action-space gate uses.
        cov_n, cov_tot, cov = L.rewrite_coverage(
            ds, [r["query_id"] for r in rows])
        if cov < L.MIN_REWRITE_COVERAGE:
            print(f"[{ds}] rewrite cache covers {cov_n}/{cov_tot} = "
                  f"{cov:.1%} of the {a.split} rows, under "
                  f"{L.MIN_REWRITE_COVERAGE:.0%} -- the rule cannot be "
                  f"measured here yet, so nothing is written", flush=True)
            continue
        floor, floor_src = RL.noise_floor(ds, n=len(rows))
        t0cfg = weak_config()
        base_cfg = replace(t0cfg, **FUSED)
        t0v = per_query(index, rows, labels, t0cfg)
        t0mean = st.fmean(t0v)
        print(f"[{ds}] {a.split} n={len(rows)}  theta_0 {t0mean:.4f}  "
              f"floor {floor:.5f}\n  floor source: {floor_src}", flush=True)
        if note:
            print(f"  WARNING {note}", flush=True)

        rows_out, base_scores = {}, None
        for rule in REG.RULES:
            # Compare the RULE identity only (rules|lang|prompt-hash); the
            # trailing model field is provenance, printed rather than
            # enforced -- a cache from another model is a different
            # condition, not an invalid one.
            expected = QR.cache_stamp(LANG_OF[ds])
            if stamp:
                print(f"  cache stamp: {stamp}", flush=True)
            if stamp and not stamp.startswith(expected):
                print(f"  {rule.name}: SKIPPED -- cache was built by {stamp!r}, "
                      f"not {expected!r}", flush=True)
                continue
            t = time.time()
            m = RL.measure_pair(index, rows, labels, base_cfg,
                                {"enable_query_rewrite": True},
                                base_scores=base_scores)
            base_scores = m["base_scores"]
            ok = (("ci", m["ci95"][0] > 0), ("size", m["delta"] > floor),
                  ("<t0", m["after"] > t0mean))
            claim = round(m["delta"] * 100, 2) if all(v for _, v in ok) else 0.0
            why = "" if claim else " [" + ",".join(n for n, v in ok if not v) + "]"
            rows_out[rule.name] = {
                "delta": round(m["delta"], 5),
                "ci95": [round(m["ci95"][0], 5), round(m["ci95"][1], 5)],
                "base": round(m["base"], 4), "after": round(m["after"], 4),
                "theta0": round(t0mean, 4),
                "vs_theta0": round(m["after"] - t0mean, 4),
                "claim_pp": claim, "measured_from": FUSED,
                "cache_stamp": stamp or "(unstamped)",
                # R4: a delta carries its conditions. 99.5% is not 100%, and
                # a later re-measurement on a completed cache must be
                # distinguishable from this one rather than overwrite it
                # silently.
                "coverage": [cov_n, cov_tot],
                "zero_reason": why.strip(" []"),
                # 증거: 보정은 `adjudicate.py` 가 family 가 모인 뒤 한다.
                "deltas": RL.evidence(m["deltas"]),
            }
            print(f"  {rule.name:24s} {m['delta']:+.4f}  CI95 "
                  f"[{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}]  "
                  f"claim {claim:+.2f}pp{why}  ({time.time() - t:.0f}s)",
                  flush=True)
        # A variant goes under its OWN dataset key. Writing it to `table[ds]`
        # would overwrite the live verdict, and the point of a variant is to
        # sit beside the live one: `admitted_rules(ds)` reads `table[ds]`
        # only, so a variant can never widen the action space by accident.
        key = f"{ds}__{rvar}" if rvar else ds
        table[key] = {"n": len(rows), "split": a.split, "rules": rows_out,
                      "writer_variant": rvar or None,
                      "query_length": _query_length(rows, ds)}
        _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(table))}")


# A representative move per field, for measuring bundles ONLY.
#
# A Bundle declares which fields must move together and deliberately carries
# NO values -- that is the whole point of the type (METHODOLOGY 3). But an
# interaction cannot be measured without moving something, so the
# measurement has to choose values. They are declared here, in the measuring
# script, and NOT in the bundle: a value that lives in the card is a value
# the card hands the loop, which is the circularity JOURNAL 33 found.
#
# Consequence to keep in sight: the verdict is CONDITIONAL on these values.
# A pair of fields can be additive at one operating point and interacting at
# another, so every row records the move it used.
BUNDLE_MOVES: dict[str, object] = {
    "fusion_mode": "rrf",
    "semantic_top_k": 100,
    "structured_top_k": 100,
    "keyword_top_k": 50,
    "enable_entity_swap": True,
    "entity_swap_keyword_k": 100,
    "weight_semantic": 0.3,
    "weight_structured": 0.1,
    "weight_keyword": 0.8,
    "enable_query_rewrite": True,
    "enable_chapter_filter": True,
    "mmr_diversity_weight": 0.3,
}


def run_bundles(a) -> None:
    """Is each Bundle an EDGE, or just two fields someone grouped?

    For fields A and B the loop scores four configurations on one fold --
    base, +A, +B, +AB -- and asks whether the whole differs from the sum of
    the parts. `measurement.admit_bundle` does the test; this produces
    the three per-query delta lists it needs.

    A bundle of more than two fields is measured as 2x2 over a SPLIT of its
    fields (first vs rest), because the question the bundle answers is "do
    these have to move together", not "which subset interacts" -- the full
    factorial would be 2^k scorings for an answer nobody asked for.

    The base is a state where the bundle's trigger is true: measuring an
    edge from a state the bundle would never fire in says nothing about the
    edge.
    """
    import registry as REG
    table = _load_table(a.out)
    for ds in a.datasets:
        index, rows, labels = load_fold(ds, a.split)
        t0cfg = weak_config()
        print(f"[{ds}] {a.split} n={len(rows)}", flush=True)
        out = {}
        for b in REG.BUNDLES:
            fields = sorted(b.fields)
            if not b.trigger({f: getattr(t0cfg, f, None)
                              for f in RL._FIELD_TYPE}):
                print(f"  {b.name}: trigger false at theta_0 -- skipped "
                      f"(measure it from a state it fires in)", flush=True)
                continue
            missing = [f for f in fields if f not in BUNDLE_MOVES]
            if missing:
                print(f"  {b.name}: no declared move for {missing} -- "
                      f"add it to BUNDLE_MOVES", flush=True)
                continue
            a_fields, b_fields = fields[:1], fields[1:]
            mv = lambda fs: {f: BUNDLE_MOVES[f] for f in fs}
            t = time.time()
            m_a = RL.measure_pair(index, rows, labels, t0cfg, mv(a_fields))
            m_b = RL.measure_pair(index, rows, labels, t0cfg, mv(b_fields),
                                  base_scores=m_a["base_scores"])
            m_ab = RL.measure_pair(index, rows, labels, t0cfg, mv(fields),
                                   base_scores=m_a["base_scores"])
            ok, why = RL.admit_bundle(m_a["deltas"], m_b["deltas"],
                                      m_ab["deltas"])
            out[b.name] = {
                "fields": fields, "A": a_fields, "B": b_fields,
                "moves": mv(fields),
                "delta_a": round(m_a["delta"], 5),
                "delta_b": round(m_b["delta"], 5),
                "delta_ab": round(m_ab["delta"], 5),
                "interaction": round(
                    m_ab["delta"] - (m_a["delta"] + m_b["delta"]), 5),
                "admitted": ok, "why": why,
            }
            print(f"  {b.name:28s} {'EDGE' if ok else 'additive'}  {why}  "
                  f"({time.time() - t:.0f}s)", flush=True)
        table[ds] = {"n": len(rows), "split": a.split, "bundles": out}
        _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(table))}")


# ======================================================================
# measure.py swap — What does dropping party-strip cost the ACCEPTED recipe?
# ======================================================================
# Why this is not `measure.py rules`. Every party-strip number on record was
# taken from a hand-written base: `lever_interactions.json` measured it from
# `fused_noswap` (all views at depth 100), and the verdict there was
# "neutral alone, and it FIGHTS the rewrite" -- interaction -0.0056 on
# LeCaRDv2, `swap_with_rewrite` significantly negative. The recipes the loop
# actually selected sit somewhere else: depth 200, `entity_swap_keyword_k`
# 200. Depth has already flipped a party-strip verdict once (the "dead at
# depth 30" reading was an old-corpus leftover, JOURNAL 47), so the lever
# cannot be retired on a delta measured at a depth it is not used at.
#
# So this measures ONE thing: the accepted configs, swap on vs swap off, on
# each fold the final report scores. It writes a measurement and touches
# neither `registry.py` nor the recipes -- retiring the lever is a separate
# decision that this file is the evidence for.
#
# `enable_query_rewrite` is ON in the base. That is the whole question: the
# claim is that the rewrite already does party-strip's deletion, so the
# comparison has to be made where the rewrite is running. The provenance
# block of every `final_report.json` row carries a `rewrite_stamp`, which is
# how we know those runs had it on.

# train and val only. `evaluate.in_split` refuses `test` unless ALLOW_TEST=1
# is set explicitly, because the test fold is scored once at the very end --
# a lever-retirement question is not that moment. Pass `--splits test` with
# ALLOW_TEST=1 only when the final run is what you mean.
SWAP_SPLITS = ("train", "val")


def _accepted_swap_configs(ds: str) -> list[tuple[str, dict]]:
    """(run id, config) for accepted replicates that HAVE party-strip on.

    A replicate with `config: null` is not skipped quietly -- the caller
    prints it. LeCaRD's five rows are all null in `final_report.json`, so
    LeCaRD cannot answer this question at all and must not appear in the
    output as a zero.
    """
    try:
        with open(FINAL_REPORT, encoding="utf-8") as f:
            report = json.load(f)
    except OSError:
        return []
    block = report.get(ds)
    if not isinstance(block, dict):
        return []
    out, seen = [], set()
    for rep in block.get("replicates") or []:
        cfg = rep.get("config")
        if not isinstance(cfg, dict) or not cfg.get("enable_entity_swap"):
            continue
        # Two replicates can select the same config; scoring it twice would
        # put the same delta in the table twice and make the spread across
        # replicates look tighter than it is.
        key = json.dumps(cfg, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append((str(rep.get("run") or f"rep{len(out)}"), cfg))
    return out


def run_swap(a) -> None:
    """Score each accepted recipe with `enable_entity_swap` on, then off."""
    table = _load_table(a.out)
    valid = {f.name for f in dataclasses.fields(RetrievalConfig)}
    for ds in a.datasets:
        cfgs = _accepted_swap_configs(ds)
        if not cfgs:
            print(f"[{ds}] no accepted replicate carries party-strip "
                  f"(or configs are null) -- nothing to measure", flush=True)
            continue
        print(f"[{ds}] {len(cfgs)} distinct accepted config(s) with "
              f"party-strip on", flush=True)
        # Start from what is already recorded for this dataset. A later run
        # that names only one split (`--splits test`) must ADD that fold, not
        # replace the table -- rebuilding `per_split` empty silently dropped
        # the train and val rows the earlier run had paid for.
        prev = table.get(ds)
        per_split = dict((prev or {}).get("splits") or {})
        for split in a.splits:
            index, rows, labels = load_fold(ds, split)
            if not rows:
                print(f"  {split}: empty fold, skipped", flush=True)
                continue
            floor, floor_src = RL.noise_floor(ds, n=len(rows))
            print(f"  {split} n={len(rows)}  floor {floor:.5f}", flush=True)
            runs = {}
            for run_id, cfg in cfgs:
                unknown = sorted(set(cfg) - valid)
                if unknown:
                    print(f"    {run_id}: unknown config field(s) "
                          f"{unknown}, skipped", flush=True)
                    continue
                t = time.time()
                # The base is the accepted recipe AS RECORDED, nothing
                # added. `final_report.json` stores only the fields that
                # differ from theta_0, so a key that is absent is not
                # "unspecified" -- it is theta_0's value, and for
                # `enable_query_rewrite` that is False. The first version of
                # this function forced the rewrite ON "so the comparison is
                # made where the rewrite runs", which measured 24 of 33 cells
                # against a base no replicate ever selected (8 of the 11
                # accepted configs have the rewrite off). The question this
                # file answers is what dropping party-strip costs the recipe
                # that was actually accepted, so the recipe is the base.
                base_cfg = replace(weak_config(), **cfg)
                m = RL.measure_pair(index, rows, labels, base_cfg,
                                    {"enable_entity_swap": False})
                # Sign convention: `delta` is (swap off) - (swap on), so a
                # POSITIVE delta means removing party-strip HELPS. The gates
                # are the same three the rest of the file uses, read in that
                # direction.
                ok = (("ci", m["ci95"][0] > 0), ("size", m["delta"] > floor))
                why = ",".join(n for n, v in ok if not v)
                runs[run_id] = {
                    "delta": round(m["delta"], 5),
                    "ci95": [round(m["ci95"][0], 5), round(m["ci95"][1], 5)],
                    "swap_on": round(m["base"], 4),
                    "swap_off": round(m["after"], 4),
                    "n": len(rows), "floor": round(floor, 5),
                    "config": cfg,
                    "deltas": RL.evidence(m["deltas"]),
                    # Recorded because it is the condition the row is read
                    # under, and because its absence from `cfg` means False,
                    # not unset.
                    "rewrite": bool(cfg.get("enable_query_rewrite", False)),
                    "removal_helps": not why,
                    "zero_reason": why,
                }
                print(f"    {run_id:16s} {m['delta']:+.4f}  CI95 "
                      f"[{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}]"
                      f"{'' if not why else '  [' + why + ']'}"
                      f"  ({time.time() - t:.0f}s)", flush=True)
            per_split[split] = {"n": len(rows), "floor": round(floor, 5),
                                "floor_src": floor_src, "runs": runs}
            table[ds] = {"_base": "accepted recipes from final_report.json, "
                                  "enable_query_rewrite=True",
                         "_sign": "delta = (swap off) - (swap on); "
                                  "positive means removing party-strip helps",
                         "splits": per_split}
            _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(table))}")



# ======================================================================
# measure.py prior-g0 -- the gate that decides whether Eq. 1's additive
# prior is measurable at all, before any grid is spent on it.
# ======================================================================

PRIOR_G0_OUT = os.path.join(RL.MEASURE_DIR, "prior_g0.json")

# The base is the arrangement the prior would be ADDED TO, and it has the
# metadata view switched OFF (`structured_top_k=0`). That is the design, not
# a tuning choice: the prior scores the same `legal_refs` overlap the view
# scores, and if both are live the delta cannot be attributed to either.
# Both fusion modes are measured because a prior is claimed to be
# mode-invariant (it is scaled by this query's own top fused score), and the
# two windows it reorders are not the same ranking.
PRIOR_G0_BASES = {
    "rrf": dict(max_context=100, keyword_top_k=100, weight_keyword=1.0,
                semantic_top_k=100, weight_semantic=0.3,
                structured_top_k=0, enable_entity_swap=False,
                fusion_mode="rrf"),
    "weighted_sum": dict(max_context=100, keyword_top_k=100, weight_keyword=1.0,
                         semantic_top_k=100, weight_semantic=0.3,
                         structured_top_k=0, enable_entity_swap=False,
                         fusion_mode="weighted_sum"),
}


def _auc(pos: dict, neg: dict) -> float | None:
    """P(overlap of a gold doc > overlap of a non-gold doc), ties at 0.5.

    From value histograms rather than pairs: the overlap counts are small
    integers, so this is a handful of multiplications instead of |pos|x|neg|
    comparisons per query.
    """
    P, N = sum(pos.values()), sum(neg.values())
    if not P or not N:
        return None
    s = 0.0
    for v, pc in pos.items():
        for w, nc in neg.items():
            s += pc * nc * (1.0 if v > w else 0.5 if v == w else 0.0)
    return s / (P * N)


def _auc_stat(vals: list) -> dict:
    """Mean AUC over the queries that HAVE both classes, with a paired CI.

    `vals` is one entry per query in `rows` order; None marks a query whose
    window held no gold (or no non-gold), where AUC is undefined. Those are
    dropped from the statistic and counted, rather than silently treated as
    0.5 -- an undefined comparison is missing information, not a tie.
    """
    xs = [x for x in vals if x is not None]
    if not xs:
        return {"auc": None, "centred": None, "ci95": None,
                "beats_chance": None, "n": 0}
    lo, hi = RL.bootstrap_ci([x - 0.5 for x in xs])
    m = st.mean(xs)
    return {"auc": round(m, 4), "centred": round(m - 0.5, 5),
            "ci95": [round(lo, 5), round(hi, 5)],
            "beats_chance": bool(lo > 0), "n": len(xs)}


def run_prior_g0(a) -> None:
    """Two numbers per (dataset, base), neither of which needs the grid.

    (a) CEILING. A post-fusion prior adds no candidate: it can only reorder
        the window fusion already produced. So its upper bound is fixed
        before any lambda is chosen -- the NDCG@30 of that same window
        sorted by the qrels themselves. If `ceiling - now` is not larger
        than this dataset's noise floor, no setting of the prior can be
        measured, and the right finding is that the whole post-fusion layer
        is bounded here (the same argument the cross-encoder rerank note in
        `registry.py` makes about its own ceiling). Reported per query so
        the headroom gets a paired CI like everything else.

    (b) DISCRIMINABILITY. Whether `legal_refs` overlap separates gold from
        non-gold INSIDE that window. The metadata view's -9.0pp is usually
        explained by ties (thousands of documents at one match); if gold and
        non-gold have the same overlap distribution here, no transform g of
        the count can help and the g axis of the grid is pointless. AUC is
        computed per query and averaged over queries that have both classes.

        Measured twice, because the query's `legal_refs` include the
        annotated `Crime` field (`build.build_queries`) and a pure reorder
        would exploit that annotation handsomely for the wrong reason:

          full      -- as the retriever sees it today
          text_only -- minus whatever `query_crime_metadata` contributes

        A large gap between the two IS the leakage, surfaced before the grid
        rather than after it.
    """
    import legal_meta as LM
    from evaluate import EVAL_K, PRIMARY, load_fold
    table = _load_table(a.out)
    for ds in a.datasets:
        index, rows, labels = load_fold(ds, a.split, emb_tag=a.emb_tag)
        cases = json.load(open(f"{CASE_DIR}/{ds}_cases.json", encoding="utf-8"))
        drefs = {c["doc_id"]: set(c.get("legal_refs") or []) for c in cases}
        lang = LANG_OF[ds]
        floor, floor_src = RL.noise_floor(ds, len(rows))
        print(f"[{ds}] split={a.split} n={len(rows)} floor={floor:.5f}", flush=True)
        per_base = {}
        for bname, bcfg in PRIOR_G0_BASES.items():
            cfg = RetrievalConfig(**bcfg)
            t = time.time()
            L.semantic_prefetch(index, [r["text"] for r in rows], 2000)
            now, ceil, rec100 = [], [], []
            hists = {"full": [], "text_only": []}
            aucs = {"full": [], "text_only": []}
            for q in rows:
                ranked = L.search(index, q, cfg, top_n=100)
                rel = labels[q["query_id"]]
                now.append(L.MBR.compute_query_metrics(ranked, rel, EVAL_K)[PRIMARY])
                ideal = sorted(ranked, key=lambda d: -rel.get(d, 0))
                ceil.append(L.MBR.compute_query_metrics(ideal, rel, EVAL_K)[PRIMARY])
                ngold = sum(1 for d, s in rel.items() if s > 0) or 1
                rec100.append(sum(1 for d in ranked if rel.get(d, 0) > 0) / ngold)
                full = set(q.get("legal_refs") or [])
                cm = LM.query_crime_metadata(q.get("crime") or [], lang, ds) or {}
                variants = {"full": full,
                            "text_only": full - set(cm.get("legal_refs") or [])}
                for vn, qref in variants.items():
                    pos, neg = {}, {}
                    for d in ranked:
                        c = len(qref & drefs.get(d, ()))
                        tgt = pos if rel.get(d, 0) > 0 else neg
                        tgt[c] = tgt.get(c, 0) + 1
                        hists[vn].append(c)
                    # Appended for EVERY query, None included, so the
                    # array stays aligned with `rows` -- the same ordering
                    # `measurement.evidence` keeps, and the precondition for
                    # re-running one resample across cells (adjudicate.py).
                    aucs[vn].append(_auc(pos, neg))
            head = [c - n for c, n in zip(ceil, now)]
            lo, hi = RL.bootstrap_ci(head)
            hm = st.mean(head)
            row = {
                "n": len(rows),
                "ndcg30_now": round(st.mean(now), 4),
                "ndcg30_ceiling": round(st.mean(ceil), 4),
                "headroom": round(hm, 5),
                "headroom_ci95": [round(lo, 5), round(hi, 5)],
                "headroom_over_floor": round(hm / floor, 2) if floor else None,
                "recall@100": round(st.mean(rec100), 4),
                "overlap_auc": {k: _auc_stat(v)["auc"] for k, v in aucs.items()},
                # AUC centred on 0.5: the question is whether the overlap
                # separates gold from non-gold AT ALL, so the null is chance,
                # not zero. CI by the same paired bootstrap as every other
                # interval in this project, over per-query AUCs.
                "auc_minus_half": {k: _auc_stat(v)["centred"]
                                   for k, v in aucs.items()},
                "auc_ci95": {k: _auc_stat(v)["ci95"] for k, v in aucs.items()},
                "auc_beats_chance": {k: _auc_stat(v)["beats_chance"]
                                     for k, v in aucs.items()},
                "auc_queries": {k: _auc_stat(v)["n"] for k, v in aucs.items()},
                "auc_evidence": {k: [None if x is None else round(x, RL.EVIDENCE_DP)
                                     for x in v] for k, v in aucs.items()},
                "overlap_hist": {k: {str(c): h.count(c) for c in sorted(set(h))[:8]}
                                 for k, h in hists.items()},
                "overlap_zero_or_one_frac": {
                    k: round(sum(1 for c in h if c <= 1) / max(1, len(h)), 4)
                    for k, h in hists.items()},
                "floor": round(floor, 5), "floor_src": floor_src,
                "secs": round(time.time() - t),
            }
            per_base[bname] = row
            print(f"  {bname:13s} now {row['ndcg30_now']:.4f} -> ceiling "
                  f"{row['ndcg30_ceiling']:.4f}  headroom {hm:+.4f} "
                  f"CI[{lo:+.4f},{hi:+.4f}] = {row['headroom_over_floor']}x floor "
                  f"| R@100 {row['recall@100']:.3f} | AUC full "
                  f"{row['overlap_auc']['full']}"
                  f"{'*' if row['auc_beats_chance']['full'] else ''} text_only "
                  f"{row['overlap_auc']['text_only']}"
                  f"{'*' if row['auc_beats_chance']['text_only'] else ''} "
                  f"CI{row['auc_ci95']['text_only']} "
                  f"| <=1 match {row['overlap_zero_or_one_frac']['full']:.3f} "
                  f"({row['secs']}s)", flush=True)
        table[ds] = {"_gate": "G0: ceiling and discriminability for the "
                              "post-fusion legal_refs prior (paper Eq. 1). "
                              "PASS needs headroom > 2x floor AND overlap_auc "
                              "> 0.5 on text_only.",
                     "split": a.split, "bases": per_base}
        del index
        _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(table))}")


# ======================================================================
# measure.py prior-g1 -- the prior is in the code; prove it changed nothing.
# ======================================================================

PRIOR_G1_OUT = os.path.join(RL.MEASURE_DIR, "prior_g1.json")
PRIOR_G1_BASE = os.path.join(RL.MEASURE_DIR, "prior_g1_baseline.json")
# Window depth, not scoring depth. The claim "a prior adds no candidate" is
# false at 30 by construction -- reordering moves different documents into
# the top 30 -- so the set is compared where fusion actually cut it.
PRIOR_G1_DEPTH = 100
PRIOR_G1_PROBE = 0.5      # a weight big enough to move the order
# Big enough that the prior dominates relevance -- and 1e3 was NOT, for a
# continuous g. Under rrf two documents can differ in fused score by ~0.027
# (first in two views vs hundredth in one), while the bonus gap is
# lambda*top*dg = 16.7*dg at 1e3, so any g gap under ~6e-4 loses to fusion.
# That is exactly what the idf run showed: 4 inversions at gaps of
# 1.3e-5 to 2.4e-4, and 0 inversions at both 1e6 and 1e9. `bin` cannot hit
# this -- its gap is always 1.0 -- so its pass at 1e3 stands a fortiori.
PRIOR_G1_EXTREME = 1e6


def _fingerprint(ranked: list[str]) -> list[str]:
    """(order, set) digests of one ranking.

    Digests rather than the lists themselves: the identity check needs only
    equality, and storing 4228 queries x 100 ids x 8 cells is 25 MB of
    repository for a question answerable in 16 hex characters. A mismatch
    reports the query id, which re-runs in a second if anyone needs the
    documents.
    """
    import hashlib
    o = hashlib.sha1("\n".join(ranked).encode()).hexdigest()[:16]
    s = hashlib.sha1("\n".join(sorted(ranked)).encode()).hexdigest()[:16]
    return [o, s]


def _g1_rank(index, rows, cfg):
    return {q["query_id"]: L.search(index, q, cfg, top_n=PRIOR_G1_DEPTH)
            for q in rows}


def run_prior_g1(a) -> None:
    """Three checks, none of which is a score.

    (a) IDENTITY. With the prior at 0 the ranking must be the one the code
        produced before the field existed -- byte for byte, every query. The
        early return in `apply_priors` is what makes this true, and it is
        load-bearing: `hits` does not always arrive sorted by score (the rrf
        path and the party-strip union do not guarantee it), so an
        unconditional final sort would silently reorder a configuration that
        is supposed to be off. Baseline digests are taken BEFORE the patch;
        there is no way to reconstruct them afterwards.

    (b) CANDIDATE-SET INVARIANCE. With the prior on, the SET of retrieved
        documents at the window depth must be unchanged and the ORDER must
        not be. The first half is the ceiling argument from G0 -- a prior
        reorders what fusion returned and adds nothing -- and if it fails,
        the ceiling measured in `prior_g0.json` does not bound this lever
        after all. The second half catches the opposite failure: a term that
        is wired in but inert.

    (c) MONOTONICITY. At an absurd weight the ranking must be sorted by the
        overlap the prior scores. Counts inversions (a later document with
        strictly higher overlap than an earlier one). Catches a sign error
        and a `top`-scale error, neither of which (a) or (b) would see.
    """
    from evaluate import load_fold
    base_tbl = _load_table(PRIOR_G1_BASE)
    if a.stage == "baseline":
        for ds in a.datasets:
            index, rows, labels = load_fold(ds, a.split, emb_tag=a.emb_tag)
            per = {}
            for bname, bcfg in PRIOR_G0_BASES.items():
                t = time.time()
                ranked = _g1_rank(index, rows, RetrievalConfig(**bcfg))
                per[bname] = {q: _fingerprint(r) for q, r in ranked.items()}
                print(f"  [{ds}] {bname:13s} {len(per[bname])} queries "
                      f"({time.time() - t:.0f}s)", flush=True)
            base_tbl[ds] = {"split": a.split, "depth": PRIOR_G1_DEPTH,
                            "taken": "before the prior field existed",
                            "bases": per}
            del index
            _save(base_tbl, PRIOR_G1_BASE)
        print(f"{PRIOR_G1_BASE}: {', '.join(sorted(base_tbl))}")
        return

    table = _load_table(a.out)
    for ds in a.datasets:
        if ds not in base_tbl:
            print(f"[{ds}] no baseline -- run `--stage baseline` first "
                  f"BEFORE patching", flush=True)
            continue
        index, rows, labels = load_fold(ds, a.split, emb_tag=a.emb_tag)
        print(f"[{ds}] n={len(rows)} depth={PRIOR_G1_DEPTH}", flush=True)
        per = {}
        for bname, bcfg in PRIOR_G0_BASES.items():
            ref = base_tbl[ds]["bases"][bname]
            # by_id, not a scan per query: the loops below need the row for
            # every query, and `next(x for x in rows if ...)` made that
            # quadratic -- 4228 queries x three passes is where LEGAR's ten
            # minutes went. Pure speed; the rankings are unchanged.
            by_id = {x["query_id"]: x for x in rows}
            cfg0 = RetrievalConfig(**bcfg, prior_ref_weight=0.0,
                                   prior_ref_shape=a.shape)
            cfgP = RetrievalConfig(**bcfg, prior_ref_weight=PRIOR_G1_PROBE,
                                   prior_ref_shape=a.shape)
            cfgX = RetrievalConfig(**bcfg, prior_ref_weight=PRIOR_G1_EXTREME,
                                   prior_ref_shape=a.shape)

            r0 = _g1_rank(index, rows, cfg0)
            bad_a = [q for q, r in r0.items()
                     if _fingerprint(r)[0] != ref[q][0]]

            rP = _g1_rank(index, rows, cfgP)
            bad_set, moved, movable = [], 0, 0
            for q, r in rP.items():
                fp = _fingerprint(r)
                if fp[1] != ref[q][1]:
                    bad_set.append(q)
                if fp[0] != ref[q][0]:
                    moved += 1
                if L.query_prior_refs(by_id[q], ds):
                    movable += 1

            # Monotonicity is a property of g(c), NOT of c. `bin` maps every
            # overlap >= 1 to the same bonus, so a document at overlap 1 may
            # legitimately precede one at overlap 3 -- their order is settled
            # by fused relevance, which is the whole point of a tie. Counting
            # rises in the raw count therefore flagged correct behaviour, and
            # did so exactly in proportion to how often overlaps above 1
            # exist: 0 inversions on LeCaRD (99.9% of candidates at 0 or 1),
            # 26-29 on LeCaRDv2, 237-249 on COLIEE (JOURNAL 61's `<=1`
            # column, in that order). The implementation was never what this
            # check caught.
            shape = a.shape
            rX = _g1_rank(index, rows, cfgX)
            inversions, checked = 0, 0
            for q, r in rX.items():
                row = by_id[q]
                gs = [L.prior_signal(row, d, ds, shape) for d in r]
                checked += 1
                best = -1.0
                for g in gs:
                    if g > best and best >= 0.0:
                        inversions += 1
                    best = max(best, g)

            ok = (not bad_a) and (not bad_set) and moved > 0 and inversions == 0
            per[bname] = {
                "identity_ok": not bad_a,
                "identity_mismatches": bad_a[:20],
                "identity_n_mismatch": len(bad_a),
                "set_invariant_ok": not bad_set,
                "set_mismatches": bad_set[:20],
                "order_moved": moved, "order_movable": movable,
                "order_changed_ok": moved > 0,
                "inversions": inversions, "monotone_ok": inversions == 0,
                "inversions_measured_on": f"g(c), shape={shape}",
                "queries_checked": checked,
                "PASS": ok,
            }
            print(f"  {bname:13s} identity {'OK' if not bad_a else f'FAIL({len(bad_a)})'}"
                  f" | set {'OK' if not bad_set else f'FAIL({len(bad_set)})'}"
                  f" | order moved {moved}/{movable}"
                  f" | inversions {inversions}"
                  f" -> {'PASS' if ok else 'FAIL'}", flush=True)
        table[ds] = {"split": a.split, "depth": PRIOR_G1_DEPTH,
                     "probe_weight": PRIOR_G1_PROBE,
                     "extreme_weight": PRIOR_G1_EXTREME,
                     "ref_scope": L.PRIOR_REF_SCOPE, "shape": a.shape,
                     "bases": per}
        del index
        _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(table))}")


# ======================================================================
# measure.py prior-g2 -- the sweep. What the prior is worth, if anything.
# ======================================================================

PRIOR_G2_OUT = os.path.join(RL.MEASURE_DIR, "prior_g2.json")
PRIOR_G2_LAMBDAS = (0.05, 0.1, 0.25, 0.5, 1.0)
# `bin` everywhere; `idf` only where the overlap counts are not all 0 or 1.
# G0's `<=1` column: LeCaRD 0.999, LeCaRDv2 0.977, COLIEE 0.939, LEGAR 0.357.
# On the first three the two shapes are the same function, so measuring both
# would spend a fold to rediscover that.
PRIOR_G2_SHAPES = {"LEGAR_stricter": ("bin", "idf")}
# The R2 arm: the SAME signal through the metadata VIEW instead of the
# prior. `registry.py` says combine is recorded, not identifying -- if the
# sign flips between these cells and the prior's, that rule is wrong.
PRIOR_G2_VIEW_W = (0.25, 1.0)


def _g2_cells(ds: str) -> dict:
    out = {}
    for bname, bcfg in PRIOR_G0_BASES.items():
        out[f"{bname}|ctrl"] = dict(bcfg, prior_ref_weight=0.0)
        for shape in PRIOR_G2_SHAPES.get(ds, ("bin",)):
            for lam in PRIOR_G2_LAMBDAS:
                out[f"{bname}|{shape}|{lam}"] = dict(
                    bcfg, prior_ref_weight=lam, prior_ref_shape=shape)
        for w in PRIOR_G2_VIEW_W:
            out[f"{bname}|view|w{w}"] = dict(
                bcfg, structured_top_k=100, weight_structured=w)
    return out


def run_prior_g2(a) -> None:
    """One sweep, two denominators, and no argmax.

    DENOMINATORS. A prior can only act on a query whose own `legal_refs` are
    non-empty, and G1 counted how rare that is: 96/576 on LeCaRDv2, 700/1148
    on COLIEE, 4224/4228 on LEGAR, 3/79 on LeCaRD (which is why LeCaRD is
    not swept). A fold mean therefore divides whatever the lever does by up
    to six before it reaches the acceptance bar. Both numbers are reported:
    the fold delta, which is what the evolution loop optimises, and the
    delta over the queries the lever can touch, which is what the lever
    does. Each is judged against the floor AT ITS OWN n -- `noise_floor`
    rescales by sqrt(n0/n), so the subset is not judged by the full fold's
    precision.

    NO ARGMAX. lambda is a one-parameter family, so the whole curve is the
    result. Reporting the best cell would hand tier (2) a hand-tuned
    constant dressed as a measurement (METHODOLOGY 10.1), and the peak moves
    between folds for every other continuous lever here (rerank_alpha: 0.5
    train, 0.25 val). What may be admitted later is an interval.

    EVIDENCE. Per-query deltas are stored for every cell, because the
    correct multiplicity correction over correlated cells (Westfall-Young)
    recomputes every cell of a family on the SAME resample and cannot run
    from delta and ci95 alone (`measurement.EVIDENCE_DP`, adjudicate.py).
    """
    from evaluate import load_fold, per_query
    table = _load_table(a.out)
    for ds in a.datasets:
        index, rows, labels = load_fold(ds, a.split, emb_tag=a.emb_tag)
        movable = [bool(L.query_prior_refs(q, ds)) for q in rows]
        n_mov = sum(movable)
        floor_all, src_all = RL.noise_floor(ds, len(rows))
        floor_mov, _ = RL.noise_floor(ds, n_mov) if n_mov else (0.0, "")
        # Recorded once, not per cell: on LeCaRDv2 64% of documents carry
        # articles that were IMPUTED rather than extracted (build.py
        # `_impute_articles`), so an overlap signal there is partly a
        # property of the corpus build. It is 0% on COLIEE and LEGAR.
        cases = json.load(open(f"{CASE_DIR}/{ds}_cases.json", encoding="utf-8"))
        imputed = sum(1 for c in cases if c.get("imputed_articles")) / max(1, len(cases))
        print(f"[{ds}] n={len(rows)} movable={n_mov} ({n_mov/len(rows):.1%}) "
              f"floor={floor_all:.5f} floor@movable={floor_mov:.5f} "
              f"imputed_docs={imputed:.1%}", flush=True)

        cells = _g2_cells(ds)
        base_scores: dict = {}
        rowsout = {}
        for name, cfgd in cells.items():
            bname = name.split("|")[0]
            cfg = RetrievalConfig(**cfgd)
            t = time.time()
            sc = per_query(index, rows, labels, cfg, top_n=30)
            if name.endswith("|ctrl"):
                base_scores[bname] = sc
                rowsout[name] = {"mean": round(st.mean(sc), 5), "is_control": True}
                print(f"  {name:28s} {st.mean(sc):.4f}  (control, {time.time()-t:.0f}s)",
                      flush=True)
                continue
            ref = base_scores[bname]
            d_all = [x - y for x, y in zip(sc, ref)]
            d_mov = [d for d, m in zip(d_all, movable) if m]
            lo_a, hi_a = RL.bootstrap_ci(d_all)
            lo_m, hi_m = RL.bootstrap_ci(d_mov) if d_mov else (0.0, 0.0)
            m_a, m_m = st.mean(d_all), (st.mean(d_mov) if d_mov else 0.0)
            rowsout[name] = {
                "mean": round(st.mean(sc), 5),
                "delta": round(m_a, 5), "ci95": [round(lo_a, 5), round(hi_a, 5)],
                "admitted": bool(lo_a > 0 and m_a > floor_all),
                "delta_movable": round(m_m, 5),
                "ci95_movable": [round(lo_m, 5), round(hi_m, 5)],
                "admitted_movable": bool(lo_m > 0 and m_m > floor_mov),
                "n": len(d_all), "n_movable": len(d_mov),
                "deltas": RL.evidence(d_all),
                "secs": round(time.time() - t),
            }
            r = rowsout[name]
            print(f"  {name:28s} {st.mean(sc):.4f}  fold {m_a:+.4f} "
                  f"[{lo_a:+.4f},{hi_a:+.4f}]{'*' if r['admitted'] else ' '} | "
                  f"movable {m_m:+.4f} [{lo_m:+.4f},{hi_m:+.4f}]"
                  f"{'*' if r['admitted_movable'] else ' '} ({r['secs']}s)",
                  flush=True)
        table[ds] = {"split": a.split, "n": len(rows), "n_movable": n_mov,
                     "floor": round(floor_all, 5), "floor_src": src_all,
                     "floor_movable": round(floor_mov, 5),
                     "imputed_doc_frac": round(imputed, 4),
                     "ref_scope": L.PRIOR_REF_SCOPE,
                     "shapes": list(PRIOR_G2_SHAPES.get(ds, ("bin",))),
                     "cells": rowsout}
        del index
        _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(table))}")

# ======================================================================
# measure.py expand-g0 -- G0(a) of the expansion lever.
#
# THE QUESTION IS NOT THE PRIOR'S QUESTION. `prior-g0` asked whether a
# post-fusion signal can REORDER the window; this asks whether new query
# terms could REACH documents outside it. So the unit is recall, not
# NDCG@30 -- a deliberate, local exception to the project's primary metric,
# because the claim is about the candidate set and NDCG@30 cannot see a
# document that was never retrieved. NDCG@30 returns at G2.
#
# What it tests is a sentence in `registry.py`'s VACANT cell, which has
# never been measured:
#
#   "BM25 can only match terms present in the document, so deletion alone
#    cannot raise recall."
#
# If that is right, the gold a deep search still misses should share little
# of the query's IDF mass -- it should look, lexically, like an arbitrary
# document. If it is wrong, the terms are already there and the miss is a
# SCORING failure, which expansion cannot fix and which would kill the
# lever here, before a single LLM call.
#
# Three populations per query, all scored by the same number: the share of
# the query's IDF mass that the document contains.
#
#   reached     gold inside the depth-2000 window
#   unreached   gold outside it            <- the 9.9% from headroom.json
#   random      non-gold documents         <- the anchor
#
# Terms absent from the corpus are dropped from BOTH numerator and
# denominator, the same rule `legal_retriever.ref_idf` uses: a term no
# document contains cannot be matched by any configuration, so charging the
# query for it would depress every cover equally for a reason that has
# nothing to do with this lever.
# ======================================================================

EXPAND_G0_OUT = os.path.join(RL.MEASURE_DIR, "expand_g0.json")
EXPAND_G0_DEPTH = 2000
# Non-gold documents sampled per query as the anchor. Sampled, because the
# population is the whole corpus (55k on LeCaRDv2) and the statistic is a
# mean; the seed is fixed so a re-run reproduces the same anchor.
EXPAND_G0_NEG = 200
EXPAND_G0_SEED = 0
# The same base `prior-g0` used, so the two gates describe one pipeline,
# with the view depths opened to EXPAND_G0_DEPTH. `structured_top_k=0` and
# `enable_entity_swap=False` carry over for the same reason they did there:
# this measures what the LEXICAL path can and cannot reach.
EXPAND_G0_BASE = dict(PRIOR_G0_BASES["rrf"],
                      max_context=EXPAND_G0_DEPTH,
                      keyword_top_k=EXPAND_G0_DEPTH,
                      semantic_top_k=EXPAND_G0_DEPTH)


def _idf_table(index):
    """log(N/df) over the tokenised corpus BM25 actually scores."""
    import math, collections
    N = len(index.bm25_corpus)
    df = collections.Counter()
    for toks in index.bm25_corpus:
        df.update(set(toks))
    return {t: math.log(N / c) for t, c in df.items()}, N


def _cover(qterms: set, dterms: set, idf: dict, den: float) -> float:
    """Share of the query's IDF mass present in the document."""
    return sum(idf[t] for t in qterms & dterms) / den


def run_expand_g0(a) -> None:
    """G0(a): is the residual miss a VOCABULARY gap or a SCORING failure?

    PASS (vocabulary, so expansion is the right lever) needs both:

      (1) unreached gold covers significantly LESS of the query's IDF mass
          than reached gold -- CI95 upper bound of (unreached - reached)
          below 0; and
      (2) it is close to an arbitrary document -- CI95 of
          (unreached - random) not clearly positive.

    (1) alone is weak: gold further down a ranking should cover a little
    less almost by construction. (2) is what makes it a GAP rather than a
    gradient, and it is the condition under which no reweighting of the
    terms the query already has can reach those documents.

    REJECT (scoring) if (1) fails -- the terms are present and the lever is
    the wrong one. Either verdict is the gate doing its job; only the first
    buys the right to spend LLM calls.
    """
    from evaluate import load_fold
    import random as _rnd
    table = _load_table(a.out)
    for ds in a.datasets:
        index, rows, labels = load_fold(ds, a.split, emb_tag=a.emb_tag)
        if a.limit:
            rows = rows[:a.limit]
        idf, N = _idf_table(index)
        cfg = RetrievalConfig(**EXPAND_G0_BASE)
        floor, floor_src = RL.noise_floor(ds, len(rows))
        print(f"[{ds}] split={a.split} n={len(rows)} docs={N} "
              f"depth={EXPAND_G0_DEPTH}", flush=True)
        t = time.time()
        L.semantic_prefetch(index, [r["text"] for r in rows],
                            EXPAND_G0_DEPTH)
        rng = _rnd.Random(EXPAND_G0_SEED)
        docsets = [set(toks) for toks in index.bm25_corpus]
        per = {"reached": [], "unreached": [], "random": []}
        d_vs_reached, d_vs_random = [], []
        n_gold, n_unreached, n_both = 0, 0, 0
        skipped_no_terms = 0
        for i, q in enumerate(rows):
            qt = set(index.tokenize(q["text"])) & idf.keys()
            den = sum(idf[t] for t in qt)
            if not den:
                skipped_no_terms += 1
                continue
            qr = {str(d): int(v) for d, v in labels[q["query_id"]].items()}
            gold = {c for c, v in qr.items() if v > 0}
            gold = {c for c in gold if c in index.docid2idx}
            if not gold:
                continue
            got = {str(x) for x in L.search(index, q, cfg,
                                            top_n=EXPAND_G0_DEPTH)}
            reach = gold & got
            unreach = gold - got
            n_gold += len(gold)
            n_unreached += len(unreach)

            def cov(ids):
                return [_cover(qt, docsets[index.docid2idx[c]], idf, den)
                        for c in ids]

            # The anchor is drawn from NON-gold documents only, so a query
            # whose gold happens to be large cannot inflate it.
            neg_idx, tries = [], 0
            goldi = {index.docid2idx[c] for c in gold}
            while len(neg_idx) < EXPAND_G0_NEG and tries < EXPAND_G0_NEG * 4:
                j = rng.randrange(N)
                tries += 1
                if j not in goldi:
                    neg_idx.append(j)
            c_rand = [_cover(qt, docsets[j], idf, den) for j in neg_idx]
            c_re, c_un = cov(reach), cov(unreach)
            if c_rand:
                per["random"].append(st.fmean(c_rand))
            if c_re:
                per["reached"].append(st.fmean(c_re))
            if c_un:
                per["unreached"].append(st.fmean(c_un))
            # Paired, and only on queries that HAVE both populations: the
            # difference is the statistic, so a query missing either side
            # contributes nothing to it (same rule as prior-g0's AUC).
            if c_re and c_un:
                n_both += 1
                d_vs_reached.append(st.fmean(c_un) - st.fmean(c_re))
            if c_un and c_rand:
                d_vs_random.append(st.fmean(c_un) - st.fmean(c_rand))
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(rows)} [{time.time() - t:.0f}s]",
                      flush=True)

        ci_re = RL.bootstrap_ci(d_vs_reached) if d_vs_reached else None
        ci_rd = RL.bootstrap_ci(d_vs_random) if d_vs_random else None
        below_reached = bool(ci_re and ci_re[1] < 0)
        near_random = bool(ci_rd and ci_rd[0] <= 0)
        # A dataset with NO residual miss is not evidence either way: there
        # is nothing outside the window for new terms to reach, so the lever
        # is moot here rather than refuted. LeCaRD (recall@100 = 0.993) is
        # this case, and calling it "scoring" would have read as a rejection.
        verdict = ("no_residual" if not n_unreached else
                   "vocabulary" if below_reached and near_random else
                   "scoring" if not below_reached else "mixed")
        e = {
            "split": a.split, "n": len(rows), "docs": N,
            "depth": EXPAND_G0_DEPTH, "base_config": EXPAND_G0_BASE,
            "floor": round(floor, 5), "floor_src": floor_src,
            "gold_total": n_gold, "gold_unreached": n_unreached,
            "unreached_frac": round(n_unreached / n_gold, 5) if n_gold else None,
            "n_queries_both": n_both,
            "skipped_no_terms": skipped_no_terms,
            "cover": {k: (round(st.fmean(v), 5) if v else None)
                      for k, v in per.items()},
            "cover_n": {k: len(v) for k, v in per.items()},
            "unreached_minus_reached": (round(st.fmean(d_vs_reached), 5)
                                        if d_vs_reached else None),
            "ci95_vs_reached": [round(x, 5) for x in ci_re] if ci_re else None,
            "unreached_minus_random": (round(st.fmean(d_vs_random), 5)
                                       if d_vs_random else None),
            "ci95_vs_random": [round(x, 5) for x in ci_rd] if ci_rd else None,
            "below_reached": below_reached,
            "near_random": near_random,
            "verdict": verdict,
            "evidence_vs_reached": RL.evidence(d_vs_reached),
            "evidence_vs_random": RL.evidence(d_vs_random),
            "secs": round(time.time() - t),
        }
        cv = e["cover"]
        print(f"  덮임  도달 {cv['reached']}  미도달 {cv['unreached']}  "
              f"무작위 {cv['random']}")
        print(f"  미도달-도달 {e['unreached_minus_reached']} "
              f"{e['ci95_vs_reached']}  |  미도달-무작위 "
              f"{e['unreached_minus_random']} {e['ci95_vs_random']}")
        print(f"  못 찾은 정답 {n_unreached}/{n_gold} "
              f"({e['unreached_frac']})  판정 {verdict}  [{e['secs']}s]",
              flush=True)
        table[ds] = e
        del index, docsets
        _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(table))}")


# ======================================================================
# measure.py expand-g0b -- G0(b) of the expansion lever: the oracle ceiling.
#
# G0(a) said the residual miss is lexical: gold outside the depth-2000
# window covers far less of the query's IDF mass than gold inside it, and on
# COLIEE less than an arbitrary document. That is a statement about TERMS.
# It is not yet a statement about RETRIEVAL -- the terms could be missing
# and adding them could still change nothing, because what finally ranks a
# document is the fusion, and RRF discounts a document that is deep in every
# view (registry.py, the cross-encoder note). G0(b) closes that gap with an
# upper bound.
#
# The oracle takes terms FROM THE GOLD DOCUMENTS. That is leakage by
# construction and the arm exists only as a ceiling -- the same standing
# `PRIOR_REF_SCOPE="full"` has in the prior program: a comparison arm, never
# a tuning dimension. Nothing here is admissible.
#
# FOUR ARMS, because "add a view" and "add these terms" are different
# claims and only the second one is this lever:
#
#   base   the G0(a) configuration, unchanged
#   ctrl   RRF(base, BM25(original query))      <- a 4th view, NO new terms
#   m5     RRF(base, BM25(original + 5 oracle terms))
#   m20    RRF(base, BM25(original + 20 oracle terms))
#
# The headline is m - ctrl, not m - base. Without `ctrl` a gain could be
# nothing but BM25 re-weighted up by appearing twice in the fusion, which is
# a fusion-weight finding and not an expansion finding.
#
# Term selection is Rocchio-shaped: a candidate must be absent from the
# query, and is scored by idf(t) * (share of this query's gold that contains
# it). Pure IDF would pick hapax terms that one gold document happens to
# carry; the share factor asks for terms the gold set agrees on.
#
# The retriever is NOT patched. G0 measures the signal, G1 implements it --
# the same split the prior program used, and the reason its G1 could take
# fingerprints BEFORE the patch existed.
# ======================================================================

EXPAND_G0B_OUT = os.path.join(RL.MEASURE_DIR, "expand_g0b.json")
EXPAND_G0B_M = (5, 20)
EXPAND_G0B_DEPTH = 200      # the window the fused metrics are read at
EXPAND_G0B_RRF_K = 60       # the engine's constant, not a choice made here


def _rrf(lists: list[list[str]], k: int = EXPAND_G0B_RRF_K) -> list[str]:
    s: dict[str, float] = {}
    for ids in lists:
        for r, d in enumerate(ids):
            s[d] = s.get(d, 0.0) + 1.0 / (k + r + 1)
    return sorted(s, key=lambda d: -s[d])


def _bm25_list(index, tokens, depth, np):
    """Top-`depth` doc ids for a token list. Empty in, empty out."""
    if not tokens:
        return []
    s = index.bm25.get_scores(list(tokens))
    order = np.argsort(-s)[:depth]
    return [index.doc_ids[int(j)] for j in order if s[int(j)] > 0]


def _expansion_tokens(toks, extra, combine):
    """What the EXPANSION view is scored on.

    `inplace`  the original query with the terms appended -- one BM25 list,
               the terms competing for tf weight inside the query. This is
               what G0(b)/(c)/(d) measured first, and on a long query it
               dilutes: COLIEE's median query is 224 unique tokens and the
               expansion adds ~15, so the ranking barely moves.
    `view`     the terms ALONE as their own candidate list, fused by RRF.
               This is the combine `registry.py` actually declares for the
               cell -- `(expand, bm25, view)` -- and dilution cannot occur
               because the original query is not in this list at all.

    Both are kept because the first set of numbers was taken under
    `inplace` and deleting the option would make them unreproducible.
    `ctrl` is the same in both modes (the original query as a fourth view),
    so the two combines are read against one control.
    """
    return (list(toks) + list(extra)) if combine == "inplace" else list(extra)


def _oracle_terms(gold_idx, docsets, qterms, idf, m):
    """Terms the gold set agrees on that the query does not have."""
    import collections
    dfg = collections.Counter()
    for j in gold_idx:
        dfg.update(docsets[j] - qterms)
    n = len(gold_idx) or 1
    scored = ((idf[t] * (c / n), t) for t, c in dfg.items() if t in idf)
    return [t for _, t in sorted(scored, reverse=True)[:m]]


def run_expand_g0b(a) -> None:
    """G0(b): can ANY expansion of this query reach what the window missed?

    Reported on three metrics because they answer different questions:

      recall@200   did the candidate set grow?          <- the lever's claim
      recall@30    did the growth survive to the cut?
      NDCG@30      did it help the metric the loop optimises?

    The bar differs by metric, and saying so matters. `noise_floor` is
    measured on NDCG@30; applying it to a recall delta would be a unit
    error. So NDCG@30 carries the prior program's bar (delta > 2x floor)
    and the recall deltas carry only the paired CI, with the magnitude
    reported plainly. A recall gain that does not reach NDCG@30 is still
    the finding this gate exists to produce -- it would say the terms work
    and the CUT is what loses them, which is a different lever's problem.
    """
    from evaluate import load_fold
    import numpy as np
    M = L.MBR.compute_query_metrics
    table = _load_table(a.out)
    for ds in a.datasets:
        index, rows, labels = load_fold(ds, a.split, emb_tag=a.emb_tag)
        if a.limit:
            rows = rows[:a.limit]
        idf, N = _idf_table(index)
        docsets = [set(t) for t in index.bm25_corpus]
        cfg = RetrievalConfig(**EXPAND_G0_BASE)
        floor, floor_src = RL.noise_floor(ds, len(rows))
        arms = ["base", "ctrl"] + [f"m{m}" for m in EXPAND_G0B_M]
        print(f"[{ds}] split={a.split} n={len(rows)} floor={floor:.5f} "
              f"arms={arms}", flush=True)
        t = time.time()
        L.semantic_prefetch(index, [r["text"] for r in rows],
                            EXPAND_G0_DEPTH)
        sc = {arm: {"r30": [], "r200": [], "nd30": []} for arm in arms}
        nterms = []
        for i, q in enumerate(rows):
            qr = {str(d): int(v) for d, v in labels[q["query_id"]].items()}
            gold = {c for c, v in qr.items() if v > 0 and c in index.docid2idx}
            if not gold:
                continue
            gidx = [index.docid2idx[c] for c in gold]
            toks = index.tokenize(q["text"])
            qterms = set(toks)

            def bm25_ids(extra):
                return _bm25_list(
                    index, _expansion_tokens(toks, extra, a.combine),
                    EXPAND_G0B_DEPTH, np)

            base = [str(x) for x in L.search(index, q, cfg,
                                             top_n=EXPAND_G0B_DEPTH)]
            ranked = {"base": base,
                      "ctrl": _rrf([base, _bm25_list(
                          index, toks, EXPAND_G0B_DEPTH, np)])}
            for m in EXPAND_G0B_M:
                terms = _oracle_terms(gidx, docsets, qterms, idf, m)
                nterms.append(len(terms))
                ranked[f"m{m}"] = _rrf([base, bm25_ids(terms)])
            for arm, ids in ranked.items():
                sc[arm]["r30"].append(len(gold & set(ids[:30])) / len(gold))
                sc[arm]["r200"].append(len(gold & set(ids[:200])) / len(gold))
                sc[arm]["nd30"].append(M(ids[:30], qr, [30])["NDCG@30"])
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(rows)} [{time.time() - t:.0f}s]",
                      flush=True)

        e = {"split": a.split, "n": len(sc["base"]["r30"]),
             "floor": round(floor, 5), "floor_src": floor_src,
             "depth": EXPAND_G0B_DEPTH, "rrf_k": EXPAND_G0B_RRF_K,
             "base_config": EXPAND_G0_BASE,
             "combine": a.combine,
             "oracle_terms_mean": (round(st.fmean(nterms), 2)
                                   if nterms else None),
             "arms": {}, "vs_ctrl": {}, "secs": None}
        for arm in arms:
            e["arms"][arm] = {k: round(st.fmean(v), 5)
                              for k, v in sc[arm].items()}
        for arm in arms[2:]:
            row = {}
            for k in ("r30", "r200", "nd30"):
                d = [x - y for x, y in zip(sc[arm][k], sc["ctrl"][k])]
                lo, hi = RL.bootstrap_ci(d)
                row[k] = {"delta": round(st.fmean(d), 5),
                          "ci95": [round(lo, 5), round(hi, 5)],
                          "positive": bool(lo > 0)}
                if k == "nd30":
                    # The only metric the floor is measured on.
                    row[k]["over_2x_floor"] = bool(st.fmean(d) > 2 * floor)
                row[k]["evidence"] = RL.evidence(d)
            e["vs_ctrl"][arm] = row
        e["secs"] = round(time.time() - t)
        for arm in arms:
            A = e["arms"][arm]
            print(f"  {arm:5s} r@30 {A['r30']:.4f}  r@200 {A['r200']:.4f}  "
                  f"NDCG@30 {A['nd30']:.4f}")
        for arm, row in e["vs_ctrl"].items():
            print(f"  {arm} vs ctrl  r@200 {row['r200']['delta']:+.4f} "
                  f"{row['r200']['ci95']}  NDCG@30 "
                  f"{row['nd30']['delta']:+.4f} {row['nd30']['ci95']} "
                  f"2xfloor={row['nd30']['over_2x_floor']}")
        print(f"  [{e['secs']}s]", flush=True)
        table[ds] = e
        del index, docsets
        _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(k for k in table if not k.startswith('_')))}")


# ======================================================================
# measure.py expand-g0c -- G0(c) of the expansion lever: PRF.
#
# G0(b) is a ceiling taken from the gold documents, so it is leakage by
# construction and nothing in it is admissible. G0(c) takes the same shape
# and removes the leak: the terms come from the TOP OF THE ORIGINAL RUN,
# which is what the retriever already saw. Nothing is read that a live
# query could not read.
#
# This is NOT a proxy for the LLM arm. By R2 (`registry.py`) a lever is
# `(input, scorer)` and `combine` is recorded but not identifying, so PRF
# and an LLM that both ADD terms to the query and score with BM25 are ONE
# lever -- the same way a regex and an LLM that both delete party names are
# one lever. So this is the FIRST MEASUREMENT OF THE LEVER ITSELF, and the
# oracle above is its ceiling.
#
# What the number is for: the recovery rate (c / b) is the bar an LLM arm
# has to clear to be worth one call per query. An LLM that does not beat
# PRF is paying for something PRF gives away.
#
# Leakage: `EXPAND_SCOPE` is declared in the design as text_only | prf |
# oracle. PRF reads documents, not the query's annotation -- the `Crime`
# field never enters. The feedback documents are the retriever's own output
# under the base config, so the arm is self-contained.
#
# fb  how many top documents the terms are drawn from
# m   how many terms are added (the oracle averaged 12.4-12.5 usable terms,
#     so m=20 is already past saturation there; both points are kept so the
#     two gates are read on the same axis)
# ======================================================================

EXPAND_G0C_OUT = os.path.join(RL.MEASURE_DIR, "expand_g0c.json")
EXPAND_G0C_FB = (5, 20)
EXPAND_G0C_M = (5, 20)


def _prf_terms(fb_idx, docsets, qterms, idf, m):
    """Same scorer as the oracle, a different source of documents.

    Deliberately identical in form to `_oracle_terms`: idf(t) times the
    share of the feedback set containing t, over terms the query lacks. If
    the two arms differed in their term SCORER as well as their term
    SOURCE, the gap between them would not be attributable to the source.
    """
    import collections
    dfb = collections.Counter()
    for j in fb_idx:
        dfb.update(docsets[j] - qterms)
    n = len(fb_idx) or 1
    scored = ((idf[t] * (c / n), t) for t, c in dfb.items() if t in idf)
    return [t for _, t in sorted(scored, reverse=True)[:m]]


def run_expand_g0c(a) -> None:
    """G0(c): how much of the ceiling does a query-side source recover?

    Arms: `base`, `ctrl` (the no-new-terms fourth view, as in G0(b)), and
    one cell per (fb, m). Reported against `ctrl` for the same reason.

    No admission here either. G0(c) is still a gate: it says whether the
    cell is worth implementing in the retriever (G1) and sweeping (G2),
    and it fixes the bar the LLM arm must beat.
    """
    from evaluate import load_fold
    import numpy as np
    M = L.MBR.compute_query_metrics
    table = _load_table(a.out)
    for ds in a.datasets:
        index, rows, labels = load_fold(ds, a.split, emb_tag=a.emb_tag)
        if a.limit:
            rows = rows[:a.limit]
        idf, N = _idf_table(index)
        docsets = [set(t) for t in index.bm25_corpus]
        cfg = RetrievalConfig(**EXPAND_G0_BASE)
        floor, floor_src = RL.noise_floor(ds, len(rows))
        cells = [(fb, m) for fb in EXPAND_G0C_FB for m in EXPAND_G0C_M]
        arms = ["base", "ctrl"] + [f"fb{fb}|m{m}" for fb, m in cells]
        print(f"[{ds}] split={a.split} n={len(rows)} floor={floor:.5f} "
              f"cells={len(cells)}", flush=True)
        t = time.time()
        L.semantic_prefetch(index, [r["text"] for r in rows],
                            EXPAND_G0_DEPTH)
        sc = {arm: {"r30": [], "r200": [], "nd30": []} for arm in arms}
        nterms = {f"fb{fb}|m{m}": [] for fb, m in cells}
        for i, q in enumerate(rows):
            qr = {str(d): int(v) for d, v in labels[q["query_id"]].items()}
            gold = {c for c, v in qr.items() if v > 0 and c in index.docid2idx}
            if not gold:
                continue
            toks = index.tokenize(q["text"])
            qterms = set(toks)

            def bm25_ids(extra):
                return _bm25_list(
                    index, _expansion_tokens(toks, extra, a.combine),
                    EXPAND_G0B_DEPTH, np)

            base = [str(x) for x in L.search(index, q, cfg,
                                             top_n=EXPAND_G0B_DEPTH)]
            ranked = {"base": base,
                      "ctrl": _rrf([base, _bm25_list(
                          index, toks, EXPAND_G0B_DEPTH, np)])}
            # The feedback set is the BASE ranking, so every cell reads the
            # same documents the live retriever would have returned.
            for fb, m in cells:
                fb_idx = [index.docid2idx[d] for d in base[:fb]
                          if d in index.docid2idx]
                terms = _prf_terms(fb_idx, docsets, qterms, idf, m)
                nterms[f"fb{fb}|m{m}"].append(len(terms))
                ranked[f"fb{fb}|m{m}"] = _rrf([base, bm25_ids(terms)])
            for arm, ids in ranked.items():
                sc[arm]["r30"].append(len(gold & set(ids[:30])) / len(gold))
                sc[arm]["r200"].append(len(gold & set(ids[:200])) / len(gold))
                sc[arm]["nd30"].append(M(ids[:30], qr, [30])["NDCG@30"])
            if (i + 1) % 400 == 0:
                print(f"  {i + 1}/{len(rows)} [{time.time() - t:.0f}s]",
                      flush=True)

        e = {"split": a.split, "n": len(sc["base"]["r30"]),
             "floor": round(floor, 5), "floor_src": floor_src,
             "depth": EXPAND_G0B_DEPTH, "rrf_k": EXPAND_G0B_RRF_K,
             "base_config": EXPAND_G0_BASE,
             "combine": a.combine, "arms": {}, "vs_ctrl": {},
             "terms_mean": {k: (round(st.fmean(v), 2) if v else None)
                            for k, v in nterms.items()}}
        for arm in arms:
            e["arms"][arm] = {k: round(st.fmean(v), 5)
                              for k, v in sc[arm].items()}
        for arm in arms[2:]:
            row = {}
            for k in ("r30", "r200", "nd30"):
                d = [x - y for x, y in zip(sc[arm][k], sc["ctrl"][k])]
                lo, hi = RL.bootstrap_ci(d)
                row[k] = {"delta": round(st.fmean(d), 5),
                          "ci95": [round(lo, 5), round(hi, 5)],
                          "positive": bool(lo > 0)}
                if k == "nd30":
                    row[k]["over_2x_floor"] = bool(st.fmean(d) > 2 * floor)
                row[k]["evidence"] = RL.evidence(d)
            e["vs_ctrl"][arm] = row
        # Recovery against G0(b)'s ceiling, when it has been measured.
        try:
            cel = json.load(open(EXPAND_G0B_OUT, encoding="utf-8"))[ds]
            e["recovery_vs_m20"] = {
                arm: {k: (round(row[k]["delta"]
                                / cel["vs_ctrl"]["m20"][k]["delta"], 4)
                          if cel["vs_ctrl"]["m20"][k]["delta"] else None)
                      for k in ("r30", "r200", "nd30")}
                for arm, row in e["vs_ctrl"].items()}
        except (OSError, KeyError):
            e["recovery_vs_m20"] = None
        e["secs"] = round(time.time() - t)
        for arm in arms:
            A = e["arms"][arm]
            print(f"  {arm:10s} r@30 {A['r30']:.4f}  r@200 {A['r200']:.4f}  "
                  f"NDCG@30 {A['nd30']:.4f}")
        for arm, row in e["vs_ctrl"].items():
            rc = (e["recovery_vs_m20"] or {}).get(arm, {})
            print(f"  {arm:10s} vs ctrl  r@200 {row['r200']['delta']:+.4f} "
                  f"{row['r200']['ci95']}  NDCG@30 "
                  f"{row['nd30']['delta']:+.4f} {row['nd30']['ci95']} "
                  f"2xfloor={row['nd30']['over_2x_floor']}  "
                  f"회수 r200={rc.get('r200')} nd30={rc.get('nd30')}")
        print(f"  [{e['secs']}s]", flush=True)
        table[ds] = e
        del index, docsets
        _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(k for k in table if not k.startswith('_')))}")


# ======================================================================
# measure.py expand-g0d -- the LLM arm of the expansion lever.
#
# Same grid, same `ctrl`, same `_rrf`, same depth, same base config as
# G0(b) and G0(c). Only the SOURCE of the terms changes:
#
#   G0(b) oracle   terms from the gold documents    <- ceiling, leaks
#   G0(c) PRF      terms from the top of the run    <- 13.2% of it at best
#   G0(d) LLM      terms from the query TEXT        <- this
#
# By R2 (c) and (d) are the same lever, so (d) has to BEAT (c) or the call
# per query is buying what PRF gives away.
#
# THE TOKENISATION SEAM, which (b) and (c) did not have. Their terms came
# out of `index.bm25_corpus`, so they were already tokens of the corpus
# vocabulary. The model returns free text. Each term goes through the SAME
# tokenizer the query does and the pieces that are not in the corpus are
# dropped -- a term that survives as nothing cannot be matched, and a term
# that survives only as common morphemes carries almost no IDF. Both are
# recorded (`tokens_per_term`, `idf_per_term`, `terms_dropped_frac`),
# because "the model wrote the wrong terms" and "the terms evaporated in
# the tokenizer" are different failures and the second one is a bug in this
# gate rather than a verdict on the rule.
#
# LEAKAGE. The model infers charges and doctrines FROM THE FACTS. That is
# not reading the annotation -- it is what a lawyer does -- so it is not
# gated. But the number is recorded anyway, on the prior programme's
# precedent (`full` vs `text_only`): the overlap between the generated
# terms and `query_crime_metadata(...)['legal_refs']`, which is the field
# the metadata lever reads. Reported, never a pass condition.
# ======================================================================

EXPAND_G0D_OUT = os.path.join(RL.MEASURE_DIR, "expand_g0d.json")
EXPAND_G0D_M = (5, 20)
EXPAND_G0D_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "cache", "expand")


def _parse_terms(raw: str) -> list[str]:
    """The model is asked for a JSON array; accept less without inventing.

    A model that wraps the array in prose or a fence still produced the
    array, and discarding it would understate the rule. A model that
    produced no array at all contributes NOTHING -- it is not silently
    turned into one long term, because that would be this gate scoring a
    sentence as if the rule had asked for one.
    """
    s = (raw or "").strip()
    if not s:
        return []
    i, j = s.find("["), s.rfind("]")
    if i < 0 or j <= i:
        return []
    try:
        arr = json.loads(s[i:j + 1])
    except Exception:                        # noqa: BLE001 -- malformed JSON
        return []
    return [str(x).strip() for x in arr
            if isinstance(x, (str, int, float)) and str(x).strip()]


def run_expand_g0d(a) -> None:
    """G0(d): does a query-side LLM beat PRF, and how much of the ceiling?

    Three bars, in order of what they decide:

      vs ctrl   CI lower > 0 AND NDCG@30 delta > 2x floor -- the prior
                programme's bar; says the arm measures at all
      vs PRF    the best G0(c) cell on this dataset -- says the LLM call
                is worth making
      vs m20    recovery against G0(b)'s ceiling -- says how much is left

    Nothing is admitted here. G0(d) decides whether the cell is worth
    implementing in the retriever (G1) and sweeping (G2).
    """
    from evaluate import load_fold
    import legal_meta as LM
    import numpy as np
    M = L.MBR.compute_query_metrics
    table = _load_table(a.out)
    for ds in a.datasets:
        cpath = os.path.join(EXPAND_G0D_CACHE, f"{ds}.json")
        if not os.path.exists(cpath):
            print(f"[{ds}] no expansion cache at {cpath} -- "
                  f"`query_rewrite.py --pool expand --dataset {ds}` first; "
                  f"nothing measured", flush=True)
            continue
        raw = json.load(open(cpath, encoding="utf-8"))
        stamp = ""
        spath = os.path.splitext(cpath)[0] + ".stamp"
        if os.path.exists(spath):
            stamp = open(spath, encoding="utf-8").read().strip()
        index, rows, labels = load_fold(ds, a.split, emb_tag=a.emb_tag)
        if a.limit:
            rows = rows[:a.limit]
        idf, N = _idf_table(index)
        cfg = RetrievalConfig(**EXPAND_G0_BASE)
        floor, floor_src = RL.noise_floor(ds, len(rows))
        arms = ["base", "ctrl"] + [f"llm|m{m}" for m in EXPAND_G0D_M]
        print(f"[{ds}] split={a.split} n={len(rows)} floor={floor:.5f}\n"
              f"  stamp {stamp}", flush=True)
        t = time.time()
        L.semantic_prefetch(index, [r["text"] for r in rows],
                            EXPAND_G0_DEPTH)
        sc = {arm: {"r30": [], "r200": [], "nd30": []} for arm in arms}
        n_terms, n_tok, n_idf, n_drop, n_empty, leak = [], [], [], [], 0, []
        mass = []
        for i, q in enumerate(rows):
            qr = {str(d): int(v) for d, v in labels[q["query_id"]].items()}
            gold = {c for c, v in qr.items() if v > 0 and c in index.docid2idx}
            if not gold:
                continue
            toks = index.tokenize(q["text"])
            qterms = set(toks)
            terms = _parse_terms(raw.get(q["query_id"], ""))
            if not terms:
                n_empty += 1
            n_terms.append(len(terms))
            if a.term_order == "idf":
                # Re-rank the model's own output by how discriminative it is
                # HERE, on this corpus. The model orders by what it thinks
                # matters legally; `m` then truncates that order, so a
                # generic term the model happened to name first displaces a
                # rare one it named tenth. Measured gap on COLIEE: the
                # oracle's terms average IDF 6.111, the model's 2.261
                # (JOURNAL 66), so the question this answers is whether the
                # good terms were THERE and being cut.
                def _term_idf(term):
                    pcs = [idf[p] for p in index.tokenize(term)
                           if p in idf and p not in qterms]
                    return st.fmean(pcs) if pcs else -1.0
                terms = sorted(terms, key=_term_idf, reverse=True)

            def tok_of(ts):
                """Terms -> corpus tokens the query does not already have."""
                out, dropped = [], 0
                for term in ts:
                    pieces = [p for p in index.tokenize(term)
                              if p in idf and p not in qterms]
                    if not pieces:
                        dropped += 1
                    out.extend(pieces)
                return out, dropped

            def bm25_ids(extra):
                return _bm25_list(
                    index, _expansion_tokens(toks, extra, a.combine),
                    EXPAND_G0B_DEPTH, np)

            base = [str(x) for x in L.search(index, q, cfg,
                                             top_n=EXPAND_G0B_DEPTH)]
            ranked = {"base": base,
                      "ctrl": _rrf([base, _bm25_list(
                          index, toks, EXPAND_G0B_DEPTH, np)])}
            for m in EXPAND_G0D_M:
                # The model's own ordering is the ranking; m truncates it.
                pieces, dropped = tok_of(terms[:m])
                # `--boost k` repeats each expansion token k times. BM25 sums
                # over the query's token list, so a repeat is a query-side tf
                # weight and NOTHING is deleted -- the coordinate stays
                # `expand`. (Trimming rare tokens out of the QUERY would be a
                # deletion and would land in party-strip's cell, R2, so it is
                # not an arm here.)
                #
                # What it is for, measured in JOURNAL 67's diagnostics: the
                # expansion carries 37.6% of the query's IDF mass on
                # LeCaRDv2, where it works, and 12.9%/14.0% on LEGAR/COLIEE,
                # where it does not. Repetition is the only free way to move
                # that ratio -- the model is already at its 20-term cap, so
                # more terms would cost a new cache.
                if a.boost > 1:
                    pieces = list(pieces) * a.boost
                ranked[f"llm|m{m}"] = _rrf([base, bm25_ids(pieces)])
                if m == max(EXPAND_G0D_M):
                    qm = sum(idf[t] for t in qterms if t in idf)
                    am = sum(idf[p] for p in pieces)
                    if qm:
                        mass.append(am / qm)
                if m == max(EXPAND_G0D_M):
                    n_tok.append(len(pieces))
                    n_drop.append(dropped / max(1, len(terms[:m])))
                    if pieces:
                        n_idf.append(st.fmean(idf[p] for p in pieces))
            if terms:
                cm = LM.query_crime_metadata(
                    q.get("crime") or [], LANG_OF[ds], ds) or {}
                cr = set(cm.get("legal_refs") or ())
                if cr:
                    joined = " ".join(terms)
                    leak.append(sum(1 for r in cr if str(r) in joined)
                                / len(cr))
            for arm, ids in ranked.items():
                sc[arm]["r30"].append(len(gold & set(ids[:30])) / len(gold))
                sc[arm]["r200"].append(len(gold & set(ids[:200])) / len(gold))
                sc[arm]["nd30"].append(M(ids[:30], qr, [30])["NDCG@30"])
            if (i + 1) % 400 == 0:
                print(f"  {i + 1}/{len(rows)} [{time.time() - t:.0f}s]",
                      flush=True)

        e = {"split": a.split, "n": len(sc["base"]["r30"]),
             "floor": round(floor, 5), "floor_src": floor_src,
             "cache": cpath, "stamp": stamp,
             "depth": EXPAND_G0B_DEPTH, "rrf_k": EXPAND_G0B_RRF_K,
             "base_config": EXPAND_G0_BASE,
             "combine": a.combine, "term_order": a.term_order,
             "boost": a.boost,
             "added_idf_mass_ratio_m20": (round(st.fmean(mass), 4)
                                          if mass else None),
             "terms_mean": round(st.fmean(n_terms), 2) if n_terms else None,
             "queries_with_no_terms": n_empty,
             "tokens_per_query_m20": (round(st.fmean(n_tok), 2)
                                      if n_tok else None),
             "idf_per_token_m20": (round(st.fmean(n_idf), 3)
                                   if n_idf else None),
             "terms_dropped_frac_m20": (round(st.fmean(n_drop), 4)
                                        if n_drop else None),
             "crime_field_overlap": (round(st.fmean(leak), 4)
                                     if leak else None),
             "arms": {}, "vs_ctrl": {}}
        for arm in arms:
            e["arms"][arm] = {k: round(st.fmean(v), 5)
                              for k, v in sc[arm].items()}
        for arm in arms[2:]:
            row = {}
            for k in ("r30", "r200", "nd30"):
                d = [x - y for x, y in zip(sc[arm][k], sc["ctrl"][k])]
                lo, hi = RL.bootstrap_ci(d)
                row[k] = {"delta": round(st.fmean(d), 5),
                          "ci95": [round(lo, 5), round(hi, 5)],
                          "positive": bool(lo > 0)}
                if k == "nd30":
                    row[k]["over_2x_floor"] = bool(st.fmean(d) > 2 * floor)
                row[k]["evidence"] = RL.evidence(d)
            e["vs_ctrl"][arm] = row
        # Against the ceiling (b) and the free implementation (c).
        for key, path, pick in (("recovery_vs_m20", EXPAND_G0B_OUT, "m20"),
                                ("vs_prf_best", EXPAND_G0C_OUT, None)):
            try:
                other = json.load(open(path, encoding="utf-8"))[ds]
                if pick is None:
                    # PRF's best cell BY NDCG@30, named so the comparison is
                    # not quietly taken against a different cell per dataset.
                    pick = max(other["vs_ctrl"],
                               key=lambda c: other["vs_ctrl"][c]["nd30"]["delta"])
                    e["prf_best_cell"] = pick
                ref = other["vs_ctrl"][pick]
                if key == "recovery_vs_m20":
                    e[key] = {arm: {k: (round(row[k]["delta"]
                                              / ref[k]["delta"], 4)
                                        if ref[k]["delta"] else None)
                                    for k in ("r30", "r200", "nd30")}
                              for arm, row in e["vs_ctrl"].items()}
                else:
                    e[key] = {arm: {k: round(row[k]["delta"]
                                             - ref[k]["delta"], 5)
                                    for k in ("r30", "r200", "nd30")}
                              for arm, row in e["vs_ctrl"].items()}
            except (OSError, KeyError, ValueError):
                e[key] = None
        e["secs"] = round(time.time() - t)
        print(f"  용어 {e['terms_mean']}개/질의, 토큰 "
              f"{e['tokens_per_query_m20']}개, IDF/토큰 "
              f"{e['idf_per_token_m20']}, 증발 "
              f"{e['terms_dropped_frac_m20']}, 빈 응답 {n_empty}, "
              f"Crime 겹침 {e['crime_field_overlap']}, 질량비 "
              f"{e['added_idf_mass_ratio_m20']}")
        for arm in arms:
            A = e["arms"][arm]
            print(f"  {arm:8s} r@30 {A['r30']:.4f}  r@200 {A['r200']:.4f}  "
                  f"NDCG@30 {A['nd30']:.4f}")
        for arm, row in e["vs_ctrl"].items():
            rc = (e["recovery_vs_m20"] or {}).get(arm, {})
            vp = (e["vs_prf_best"] or {}).get(arm, {})
            print(f"  {arm:8s} vs ctrl r@200 {row['r200']['delta']:+.4f} "
                  f"{row['r200']['ci95']}  NDCG@30 "
                  f"{row['nd30']['delta']:+.4f} {row['nd30']['ci95']} "
                  f"2xfloor={row['nd30']['over_2x_floor']}")
            print(f"           회수 r200={rc.get('r200')} "
                  f"nd30={rc.get('nd30')}  |  PRF({e.get('prf_best_cell')}) "
                  f"대비 nd30 {vp.get('nd30')}")
        print(f"  [{e['secs']}s]", flush=True)
        table[ds] = e
        del index
        _save(table, a.out)
    print(f"{a.out}: {', '.join(sorted(k for k in table if not k.startswith('_')))}")


# ======================================================================
# measure.py expand-g1 -- implementing the expansion lever in the pipeline.
#
# G0(a)-(d) scored the rule OUTSIDE the retriever: measure.py built the
# BM25 list itself and fused it with `_rrf`. That was right for a gate --
# nothing had to be patched to find out the answer was LeCaRDv2-only -- but
# it means the numbers in JOURNAL 67 were produced by a SECOND
# implementation of the pipeline, not the pipeline. G1 moves it in and
# checks that the move changed nothing.
#
# Four checks. The first three mirror the prior programme's G1; the fourth
# is available here and was not available there.
#
#   (a) IDENTITY     off by default -> ranking byte-identical to the
#                    ranking taken BEFORE the field existed
#   (b) ACTS         on -> the order actually moves
#   (c) MONOTONIC    more terms -> a superset of the tokens, never fewer
#   (d) EQUIVALENCE  the in-pipeline ranking == what G0(d) computed offline
#
# (d) is the one that matters. Two independent implementations of the same
# operation agreeing on every query is a much stronger statement than any
# of the other three, and if they disagree the G0 numbers do not describe
# the system that would ship.
# ======================================================================

EXPAND_G1_OUT = os.path.join(RL.MEASURE_DIR, "expand_g1.json")
EXPAND_G1_BASE_OUT = os.path.join(RL.MEASURE_DIR, "expand_g1_baseline.json")
EXPAND_G1_DEPTH = 100
EXPAND_G1_PROBE = 20       # terms, the measured-safe end of the m range
EXPAND_G1_N = 120          # queries per dataset; the checks are not scores


def run_expand_g1(a) -> None:
    """Checks, not scores. A cell is PASS/FAIL, never a delta."""
    from evaluate import load_fold
    base_tbl = _load_table(EXPAND_G1_BASE_OUT)
    table = _load_table(a.out)
    for ds in a.datasets:
        index, rows, labels = load_fold(ds, a.split, emb_tag=a.emb_tag)
        rows = rows[:EXPAND_G1_N]
        cfg = RetrievalConfig(**dict(EXPAND_G0_BASE,
                                     max_context=EXPAND_G1_DEPTH,
                                     keyword_top_k=EXPAND_G1_DEPTH,
                                     semantic_top_k=EXPAND_G1_DEPTH))
        t = time.time()
        L.semantic_prefetch(index, [r["text"] for r in rows], EXPAND_G1_DEPTH)

        def rank(c):
            return {q["query_id"]: L.search(index, q, c,
                                            top_n=EXPAND_G1_DEPTH)
                    for q in rows}

        if a.stage == "baseline":
            # MUST run before the field exists. Afterwards there is no way to
            # obtain this ranking again except by reverting the patch, and a
            # baseline you can only get by undoing the change is not a
            # baseline -- it is a second measurement of the new code.
            off = rank(cfg)
            base_tbl[ds] = {
                "split": a.split, "depth": EXPAND_G1_DEPTH, "n": len(rows),
                "taken": "before the expansion field existed",
                "fp": {q: _fingerprint(r) for q, r in off.items()}}
            _save(base_tbl, EXPAND_G1_BASE_OUT)
            print(f"[{ds}] baseline {len(rows)} queries "
                  f"[{time.time() - t:.0f}s]", flush=True)
            del index
            continue

        prev = (base_tbl.get(ds) or {}).get("fp")
        if not prev:
            print(f"[{ds}] no baseline -- run `--stage baseline` BEFORE the "
                  f"field exists; nothing checked", flush=True)
            del index
            continue

        off = rank(cfg)
        on = rank(replace(cfg, expand_top_terms=EXPAND_G1_PROBE))
        half = rank(replace(cfg, expand_top_terms=5))

        # (a) identity
        bad = [q for q in off if _fingerprint(off[q]) != prev.get(q)]
        # (b) acts
        moved = sum(1 for q in off if on[q] != off[q])
        # (c) MONOTONIC in the token set. 5 terms' tokens must be a subset
        # of 20 terms' tokens: the model's order is kept and truncation is a
        # prefix, so a wider m can only ADD evidence. If this fails the
        # filter is order-dependent and m is not a depth knob at all.
        mono = all(
            set(L.expansion_tokens(q, 5, ds, index))
            <= set(L.expansion_tokens(q, EXPAND_G1_PROBE, ds, index))
            for q in rows)

        # (d) EQUIVALENCE, and the honest statement of its limit.
        #
        # This compares the TOKEN SET reaching BM25, not the ranking -- and
        # the distinction is the finding of this stage. The offline G0(d)
        # arm computed `rrf(base, bm25(query + terms))`, where `base` ALREADY
        # contained the unexpanded keyword view. So offline the fusion saw
        # BOTH an unexpanded and an expanded keyword list; in the pipeline
        # the keyword view is expanded in place and there is only one.
        #
        # They are therefore different operators, and the +0.0113 measured
        # on LeCaRDv2 in JOURNAL 67 is NOT inherited by this implementation.
        # G2 has to re-measure it. What CAN be checked here, and is, is that
        # both implementations select the same tokens -- if they did not,
        # the G0 programme would have been gating on a different rule than
        # the one that now exists in the retriever.
        import numpy as np              # noqa: F401 -- parity with G0(d)
        idf, _ = _idf_table(index)
        mismatch = []
        for q in rows:
            qterms = set(index.tokenize(q["text"]))
            terms = _parse_terms(
                L.load_expansions(ds).get(str(q["query_id"]), ""))
            pieces = []
            for term in terms[:EXPAND_G1_PROBE]:
                pieces += [p for p in index.tokenize(term)
                           if p in idf and p not in qterms]
            got = L.expansion_tokens(q, EXPAND_G1_PROBE, ds, index)
            if sorted(got) != sorted(pieces):
                mismatch.append(q["query_id"])

        # Not a check and not an admission: a sign read, so that G1 cannot
        # report PASS on a lever that the in-place move silently inverted.
        # 120 queries and no CI -- G2 is where this gets measured.
        M = L.MBR.compute_query_metrics

        def nd30(r):
            return st.mean(
                M([str(x) for x in r[q["query_id"]]][:30],
                  labels[q["query_id"]], [30])["NDCG@30"] for q in rows)

        nd_off, nd_on, nd_half = nd30(off), nd30(on), nd30(half)

        e = {"split": a.split, "depth": EXPAND_G1_DEPTH, "n": len(rows),
             "probe_terms": EXPAND_G1_PROBE,
             "identity_pass": not bad, "identity_bad": bad[:5],
             "order_moved": moved, "acts_pass": moved > 0,
             "monotonic_pass": bool(mono),
             "equivalence_mismatch": len(mismatch),
             "equivalence_pass": not mismatch,
             "equivalence_bad": mismatch[:5],
             "equivalence_note": ("token set only; the offline G0(d) arm "
                                  "fused base with a SEPARATE expanded bm25 "
                                  "list, so its score does not transfer -- "
                                  "G2 re-measures"),
             "sign_read": {"off": round(nd_off, 5), "m5": round(nd_half, 5),
                           "m20": round(nd_on, 5),
                           "d_m20": round(nd_on - nd_off, 5),
                           "d_m5": round(nd_half - nd_off, 5),
                           "note": "no CI, n=120, NOT an admission"},
             "secs": round(time.time() - t)}
        e["pass"] = bool(e["identity_pass"] and e["acts_pass"]
                         and e["monotonic_pass"] and e["equivalence_pass"])
        print(f"[{ds}] identity {'PASS' if e['identity_pass'] else 'FAIL'}"
              f"({len(bad)} bad)  acts {moved}/{len(rows)}  "
              f"monotonic {'PASS' if mono else 'FAIL'}  "
              f"equivalence {'PASS' if not mismatch else 'FAIL'}"
              f"({len(mismatch)})  -> {'PASS' if e['pass'] else 'FAIL'}  "
              f"| sign nd30 off={nd_off:.4f} m5={nd_half - nd_off:+.4f} "
              f"m20={nd_on - nd_off:+.4f} (no CI) [{e['secs']}s]",
              flush=True)
        table[ds] = e
        _save(table, a.out)
        del index


# ======================================================================
# measure.py expand-g2 -- the expansion lever, measured IN the pipeline.
#
# Why this re-measures what JOURNAL 67 already reported: it does not. G0(d)
# computed `rrf(base, bm25(query + terms))`, where `base` already held the
# UNEXPANDED keyword view, so fusion saw an expanded and an unexpanded list.
# The pipeline expands the keyword view in place and there is one list. G1
# proved the two select the same tokens and could prove nothing about the
# ranking, because they are different operators (JOURNAL 68). So the
# +0.0113 is not inherited and this is the lever's first real measurement.
#
# TWO DENOMINATORS, as in prior-g2. A query the rule returns nothing usable
# for cannot be moved, and averaging over it divides the effect by whatever
# share that is. `movable` = at least one surviving token at m=20, which is
# decidable BEFORE scoring. Not "the ranking changed", which is the same
# quantity measured after the fact and would select on the outcome.
#
# NO ARGMAX. m is a one-parameter family; the curve is the result. m5 beat
# m20 in all 12 offline cells, so the smaller end is extended rather than
# the best cell reported (METHODOLOGY 10.1).
#
# LeCaRD is absent and that is a finding, not an omission: G0(a) measured
# ZERO unreached gold there (0/2102), so there is nothing for added terms to
# reach and no expansion cache was ever built. The lever is structurally
# inert on it.
# ======================================================================

EXPAND_G2_OUT = os.path.join(RL.MEASURE_DIR, "expand_g2.json")
EXPAND_G2_M = (3, 5, 10, 20)
EXPAND_G2_MOVABLE_M = 20     # the m that defines `movable`: the widest one


def _g2_expand_cells() -> dict:
    out = {}
    for bname, bcfg in PRIOR_G0_BASES.items():
        out[f"{bname}|ctrl"] = dict(bcfg, expand_top_terms=0)
        for m in EXPAND_G2_M:
            out[f"{bname}|m{m}"] = dict(bcfg, expand_top_terms=m)
    return out


def run_expand_g2(a) -> None:
    from evaluate import load_fold, per_query
    table = _load_table(a.out)
    for ds in a.datasets:
        index, rows, labels = load_fold(ds, a.split, emb_tag=a.emb_tag)
        if a.limit:
            rows = rows[:a.limit]
        cache = L.load_expansions(ds)
        if not cache:
            print(f"[{ds}] no expansion cache -- the lever is inert here; "
                  f"skipped", flush=True)
            del index
            continue
        movable = [bool(L.expansion_tokens(q, EXPAND_G2_MOVABLE_M, ds, index))
                   for q in rows]
        n_mov = sum(movable)
        floor_all, src_all = RL.noise_floor(ds, len(rows))
        floor_mov, _ = RL.noise_floor(ds, n_mov) if n_mov else (0.0, "")
        # How much of the rule's output survives the two filters, recorded
        # once rather than per cell. A low number here and a null result
        # together mean the rule misfired; a HIGH number and a null result
        # mean the terms were found and did not help, which is what LEGAR
        # showed offline (12.5 new tokens per query, delta -0.00003).
        tok = [len(L.expansion_tokens(q, EXPAND_G2_MOVABLE_M, ds, index))
               for q in rows]
        nterms = [len(L.parse_expansion(cache.get(str(q["query_id"]), "")))
                  for q in rows]
        print(f"[{ds}] n={len(rows)} movable={n_mov} ({n_mov/len(rows):.1%}) "
              f"floor={floor_all:.5f} floor@movable={floor_mov:.5f} "
              f"terms/q={st.mean(nterms):.2f} tokens/q={st.mean(tok):.2f}",
              flush=True)

        cells = _g2_expand_cells()
        base_scores: dict = {}
        rowsout = {}
        for name, cfgd in cells.items():
            bname = name.split("|")[0]
            cfg = RetrievalConfig(**cfgd)
            t = time.time()
            sc = per_query(index, rows, labels, cfg, top_n=30)
            if name.endswith("|ctrl"):
                base_scores[bname] = sc
                rowsout[name] = {"mean": round(st.mean(sc), 5),
                                 "is_control": True}
                print(f"  {name:22s} {st.mean(sc):.4f}  (control, "
                      f"{time.time() - t:.0f}s)", flush=True)
                continue
            ref = base_scores[bname]
            d_all = [x - y for x, y in zip(sc, ref)]
            d_mov = [d for d, m in zip(d_all, movable) if m]
            lo_a, hi_a = RL.bootstrap_ci(d_all)
            lo_m, hi_m = RL.bootstrap_ci(d_mov) if d_mov else (0.0, 0.0)
            m_a = st.mean(d_all)
            m_m = st.mean(d_mov) if d_mov else 0.0
            rowsout[name] = {
                "mean": round(st.mean(sc), 5),
                "delta": round(m_a, 5),
                "ci95": [round(lo_a, 5), round(hi_a, 5)],
                "admitted": bool(lo_a > 0 and m_a > floor_all),
                "delta_movable": round(m_m, 5),
                "ci95_movable": [round(lo_m, 5), round(hi_m, 5)],
                "admitted_movable": bool(lo_m > 0 and m_m > floor_mov),
                "n": len(d_all), "n_movable": len(d_mov),
                "deltas": RL.evidence(d_all),
                "secs": round(time.time() - t),
            }
            r = rowsout[name]
            print(f"  {name:22s} {st.mean(sc):.4f}  fold {m_a:+.4f} "
                  f"{r['ci95']} {'ADMIT' if r['admitted'] else '-'}   "
                  f"movable {m_m:+.4f} {r['ci95_movable']} "
                  f"{'ADMIT' if r['admitted_movable'] else '-'} "
                  f"[{r['secs']}s]", flush=True)

        # WHICH cache this measured. A rule's text IS the rule: when the
        # three languages were aligned on 2026-12-02 every digest changed
        # and COLIEE and LEGAR kept rows measured under wording that no
        # longer existed -- admitted, from a prompt nobody could read
        # (measurement.admitted_rules). The identity of the input belongs in
        # the verdict, so `admitted_expansion` can refuse a stale row
        # instead of trusting it.
        try:
            stamp = open(os.path.join(L.EXPAND_CACHE, f"{ds}.stamp"),
                         encoding="utf-8").read().strip()
        except OSError:
            stamp = ""
        table[ds] = {
            "split": a.split, "n": len(rows), "n_movable": n_mov,
            "cache_stamp": stamp,
            "floor": round(floor_all, 5), "floor_src": src_all,
            "floor_movable": round(floor_mov, 5),
            "m_values": list(EXPAND_G2_M),
            "terms_per_query": round(st.mean(nterms), 3),
            "tokens_per_query": round(st.mean(tok), 3),
            "movable_def": (f"at least one surviving token at m="
                            f"{EXPAND_G2_MOVABLE_M}; decided before scoring"),
            "inherits_g0d": False,
            "note": ("G0(d) fused base with a SEPARATE expanded bm25 list; "
                     "the pipeline expands the keyword view in place. "
                     "Different operators, so the offline deltas are not "
                     "inherited (JOURNAL 68)."),
            "rows": rowsout,
        }
        _save(table, a.out)
        del index


def _measure_table():
    """(name, default out, fn). A function, not a module constant, because
    the run_* names are defined above it and a constant would have to sit
    after all of them -- which is where the subparser loop already was."""
    return (("floor", FLOOR_OUT, run_floor),
            ("rules", RULE_OUT, run_rules),
            ("bundles", BUNDLE_OUT, run_bundles),
            ("rerank", RERANK_OUT, run_rerank),
            ("swap", SWAP_OUT, run_swap),
            ("prior-g0", PRIOR_G0_OUT, run_prior_g0),
            ("prior-g1", PRIOR_G1_OUT, run_prior_g1),
            ("prior-g2", PRIOR_G2_OUT, run_prior_g2),
            ("expand-g0", EXPAND_G0_OUT, run_expand_g0),
            ("expand-g0b", EXPAND_G0B_OUT, run_expand_g0b),
            ("expand-g0c", EXPAND_G0C_OUT, run_expand_g0c),
            ("expand-g0d", EXPAND_G0D_OUT, run_expand_g0d),
            ("expand-g1", EXPAND_G1_OUT, run_expand_g1),
            ("expand-g2", EXPAND_G2_OUT, run_expand_g2))


def _cli_measure() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    for name, out, fn in _measure_table():
        p = sub.add_parser(name)
        p.add_argument("--datasets", nargs="+",
                       default=["LeCaRDv2", "LeCaRD", "COLIEE", "LEGAR_stricter"])
        p.add_argument("--split", default="train",
                       help="the fold the loop optimises on")
        p.add_argument("--out", default=out)
        if name in ("rerank", "rules"):
            # A cache variant is a DIFFERENT MODEL, and a model is one of the
            # three coordinates of a reranking verdict. Measuring
            # `<ds>__bge.json` writes rows under bge's own stamp, so the
            # record holds every arm we ran instead of only whichever file
            # happened to be installed as the live cache. `admitted_rerank`
            # still reads the live cache's stamp alone, so recording an arm
            # can never make it proposable.
            p.add_argument("--variant", default="",
                           help="cache suffix: rerank -> cache/rerank/"
                                "<ds>__<v>.json, rules -> cache/rewrite/"
                                "<ds>__<v>.json (default: the live cache)")
        if name in ("prior-g0", "prior-g1", "prior-g2", "expand-g0",
                    "expand-g0b", "expand-g0c", "expand-g0d",
                    "expand-g1", "expand-g2"):
            p.add_argument("--emb-tag", default="m3")
        if name == "expand-g0d":
            p.add_argument("--boost", type=int, default=1,
                           help="repeat each expansion token this many "
                                "times, raising its query-side tf. 1 is the "
                                "measured default; a higher value writes "
                                "<out>_b<k>.json")
            p.add_argument("--term-order", default="model",
                           choices=["model", "idf"],
                           help="which order `m` truncates. `model` keeps "
                                "the LLM's own ranking; `idf` re-ranks its "
                                "terms by mean IDF on this corpus. A "
                                "non-default order writes "
                                "<out>_<order>.json")
        if name in ("expand-g0b", "expand-g0c", "expand-g0d"):
            p.add_argument("--combine", default="inplace",
                           choices=["inplace", "view"],
                           help="how the expansion joins the ranking. "
                                "`view` is what registry.py declares for "
                                "the (expand, bm25) cell; `inplace` is what "
                                "the first run measured. A non-default "
                                "combine writes <out>_<combine>.json so the "
                                "two never overwrite each other")
        if name in ("expand-g0", "expand-g0b", "expand-g0c",
                    "expand-g0d", "expand-g2"):
            p.add_argument("--limit", type=int, default=0,
                           help="score only the first N queries -- for "
                                "verifying the subcommand RUNS, which is "
                                "what reading `--help` failed to do for "
                                "prior-g0 (JOURNAL 61)")
        if name == "expand-g1":
            p.add_argument("--stage", default="check",
                           choices=["baseline", "check"],
                           help="baseline MUST run BEFORE the expansion "
                                "field exists; check compares against it")
        if name == "prior-g1":
            p.add_argument("--shape", default="bin", choices=["bin", "idf"],
                           help="which g the checks score. A pass under bin "
                                "does not carry to idf: they are different "
                                "functions of the same overlap")
            p.add_argument("--stage", default="check",
                           choices=["baseline", "check"],
                           help="baseline MUST be run before the prior field "
                                "is added; check compares against it")
        if name == "swap":
            # The accepted recipes are reported on three folds, so the
            # removal has to be answerable on all three; `--split` stays for
            # the other subcommands and is ignored here.
            p.add_argument("--splits", nargs="+", default=list(SWAP_SPLITS))
        p.set_defaults(fn=fn)
    a = ap.parse_args()
    # A different combine is a different measurement, so it gets its own
    # file unless the caller named one explicitly.
    cmb = getattr(a, "combine", "inplace")
    order = getattr(a, "term_order", "model")
    if a.out == dict((n, o) for n, o, _ in _measure_table())[a.what]:
        bst = getattr(a, "boost", 1)
        tag = "".join(f"_{x}" for x in (cmb, order)
                      if x not in ("inplace", "model"))
        tag += f"_b{bst}" if bst != 1 else ""
        if tag:
            a.out = a.out[:-5] + tag + ".json"
    a.fn(a)
    return 0


# ======================================================================
# measure.py grid — Score a named grid of configurations over a split.
# ======================================================================

PRIMARY = "NDCG@30"


def grid_classes() -> dict[str, RetrievalConfig]:
    """The best fused setting found so far, with and without the taxonomy filter."""
    base = dict(max_context=100, structured_top_k=0, keyword_top_k=100,
                semantic_top_k=100, weight_keyword=1.0, weight_semantic=0.3,
                fusion_mode="weighted_sum")
    # entity_swap_semantic_k=0 is the design, not a tuning choice: deletion
    # is a lexical act, so party-strip is BM25's twin and has no semantic
    # half. `resolve_config` pins it anyway, so a 30 here never applied --
    # it just read as though the view had two halves.
    swap = dict(enable_entity_swap=True, entity_swap_keyword_k=100,
                entity_swap_semantic_k=0)
    out = {
        "bm25_only": RetrievalConfig(fusion_mode="keyword_only", keyword_top_k=100,
                                     semantic_top_k=0, structured_top_k=0,
                                     max_context=100, enable_entity_swap=False),
        "best_sofar": RetrievalConfig(**base, **swap),
        "best+filter": RetrievalConfig(**base, **swap, enable_chapter_filter=True),
        "bm25+filter": RetrievalConfig(
            fusion_mode="keyword_only", keyword_top_k=100, semantic_top_k=0,
            structured_top_k=0, max_context=100, enable_entity_swap=False,
            enable_chapter_filter=True),
        "sem+filter": RetrievalConfig(**base, enable_chapter_filter=True),
    }
    return out



# ── the dataset-level grids ───────────────────────────────────────────────
# Shared by all of them: max_context=100, keyword_top_k=100,
# weight_keyword=1.0. `weight_structured` is left at the repo default (0.5)
# wherever the metadata view is on -- section 8 never set it, and reading a
# default as a deliberate choice is the mistake that broke two recipes
# (section 9).
# Per-view candidate depth is 100 everywhere. Measured on train, all
# four datasets (measure.py grid --grid depth / --grid swap-depth):
#   k=30  loses most of the semantic view's gain (LeCaRDv2 +0.0140
#         -> +0.0042; LeCaRD falls back to theta_0)
#   k=100 is the knee
#   k=200 adds +0.0024 on LeCaRDv2 and ~0 elsewhere, under its floor
# metadata's 10 was the engine default and party-strip's 30 came off
# the old corpus. Depth is not an echo of top_n=30, which the metric
# fixes (NDCG@30); these are how many candidates a VIEW contributes.
_KW = dict(max_context=100, keyword_top_k=100, weight_keyword=1.0)


def grid_fusion() -> dict[str, RetrievalConfig]:
    """Every view subset, spelled out.

    BM25 is on in all of them, so the subsets are the on/off of the other
    three views: 1 + 3 + 3 + 1 = 8. Section 8 ran seven and left out the
    one with all four views on -- party-strip measured dead at the time
    (max +0.0004), so "party-strip plus everything" looked like it could
    not pay. That premise moved: `STRIP_SCOPE` now deletes orgs and places
    as well as party names, so what the view deletes is not what it was.

    This is a THIN SLICE of the real combination space, and the eighth
    setting does not change that. The weights are pinned at one value each
    (semantic 0.3, metadata 0.5, party-strip depth 30) while the optimum
    for `weight_semantic` alone spans 0.1-2.0 across datasets. Read every
    comparison here as true at these weights, not in general.
    """
    # Names carry the VIEW SET, never a depth. The old keys said `str10`
    # and `swap30` and went on saying it after the depths were unified to
    # 100 -- a name that encodes a number it no longer holds is worse than
    # no name. Every view here is at depth 100.
    sem = dict(semantic_top_k=100, weight_semantic=0.3)
    # entity_swap_semantic_k=0 is the design, not a tuning choice: deletion
    # is a lexical act, so party-strip is BM25's twin and has no semantic
    # half. `resolve_config` pins it anyway, so a 30 here never applied --
    # it just read as though the view had two halves.
    swap = dict(enable_entity_swap=True, entity_swap_keyword_k=100,
                entity_swap_semantic_k=0)
    return {
        "1_bm25":        RetrievalConfig(**_KW, fusion_mode="keyword_only",
                                              semantic_top_k=0, structured_top_k=0,
                                              enable_entity_swap=False),
        "2_sem":     RetrievalConfig(**_KW, **sem, fusion_mode="rrf",
                                              structured_top_k=0,
                                              enable_entity_swap=False),
        "3_meta":        RetrievalConfig(**_KW, fusion_mode="rrf",
                                              semantic_top_k=0, structured_top_k=100,
                                              enable_entity_swap=False),
        "4_sem_meta":    RetrievalConfig(**_KW, **sem, fusion_mode="rrf",
                                              structured_top_k=100,
                                              enable_entity_swap=False),
        "5_meta_strip": RetrievalConfig(**_KW, **swap, fusion_mode="rrf",
                                              semantic_top_k=0, structured_top_k=100),
        "6_strip":       RetrievalConfig(**_KW, **swap, fusion_mode="rrf",
                                              semantic_top_k=0, structured_top_k=0),
        "7_ws_sem_strip":  RetrievalConfig(**_KW, **sem, **swap,
                                              fusion_mode="weighted_sum",
                                              structured_top_k=0),
        # The eighth: all four views. See the docstring.
        "8_all_four": RetrievalConfig(**_KW, **sem, **swap,
                                              fusion_mode="rrf",
                                              structured_top_k=100),
    }


def grid_wstruct() -> dict[str, RetrievalConfig]:
    """`weight_structured`: the metadata view's weight, never swept until now.

    Why it became necessary. "The metadata view is harmful on all four
    datasets" was measured with `structured_top_k=10` -- the engine default --
    and with `weight_structured` left at the engine's 0.5. Both were defaults
    read as choices, the mistake that broke two recipes (section 9). At a
    common depth of 100 the picture changed: metadata alone is still negative
    on three datasets, but ALONGSIDE the semantic view it is positive --
    4_sem_meta beats 2_sem on COLIEE (+0.0061 vs +0.0041) and LEGAR (+0.0064
    vs +0.0062), and 8_all_four is first on three of four.

    So the view contributes as a complement, and the weight that governs how
    much has never been measured. The base is the arrangement where it does
    contribute: rrf + semantic + metadata, everything at depth 100. w=0 is
    the control -- it is the same as the view being off, and the deltas are
    read against it.
    """
    base = dict(max_context=100, keyword_top_k=100, weight_keyword=1.0,
                semantic_top_k=100, weight_semantic=0.3, structured_top_k=100,
                fusion_mode="rrf", enable_entity_swap=False)
    return {f"w_str={w}": RetrievalConfig(**base, weight_structured=w)
            for w in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)}


def grid_depth() -> dict[str, RetrievalConfig]:
    """One per-view candidate depth for every view, swept.

    THREE DIFFERENT NUMBERS get confused here, so they are named first:

      top_n          how many ids `search()` RETURNS. The caller sets it;
                     scoring uses 30 because the metric is NDCG@30. Not a
                     dimension -- the metric fixes it.
      max_context    how far down the FUSED ranking is kept before that
                     slice. Also not a dimension: it must simply not bind,
                     which `search()` asserts.
      *_top_k        how many candidates each VIEW contributes. These are
                     the free parameters, and this grid is about them only.

    The per-view depths have no relation to the 30 we return, and an earlier
    version of this docstring wrongly argued from one to the other.

    What is actually wrong with them today is not that they differ -- views
    may well deserve different depths -- but that the four numbers were
    fixed at four unrelated moments. BM25's 100 has a measurement behind it
    (above 100 it is exactly inert, because RRF discounts by 1/(60+rank)).
    metadata's 10 is the engine default. party-strip's 30 came off the old
    corpus, from a table whose `weight_semantic` row has since been
    overturned as a 512-token truncation artefact.

    So: a common k over the two views that measure positive on train, at
    k in {30, 100, 200}. 30 is the shallow point, not an echo of top_n; 200
    is past the known BM25 ceiling, to see whether semantic keeps paying
    where BM25 cannot. `max_context` tracks k only to keep the assert happy.
    `_KW` is not reused because its `keyword_top_k=100` is the number under
    test.
    """
    out = {}
    for k in (30, 100, 200):
        out[f"k={k}"] = RetrievalConfig(
            max_context=max(k, 100), keyword_top_k=k, weight_keyword=1.0,
            semantic_top_k=k, weight_semantic=0.3, fusion_mode="rrf",
            structured_top_k=0, enable_entity_swap=False)
    return out


def grid_swap_depth() -> dict[str, RetrievalConfig]:
    """`entity_swap_keyword_k`: how deep party-strip's second search goes.

    Why this had to be measured. Every "party-strip hurts" number in this
    project was taken at depth 30 while BM25 ran at 100, so it compared a
    shallow view with a deep one rather than comparing the views. RRF sums
    1/(60+rank), so a view that returns more candidates injects more score
    mass; depth is not a detail here.

    The 30 itself was never a choice on this corpus. The engine default is
    10, METHODOLOGY 3 records "30 best (+1.1pp), 100 is +0.4" from the OLD
    corpus -- and the same table's `weight_semantic` claim ("only near 0.3")
    was already overturned as an artefact of 512-token truncation. The code
    says it outright: the swap view's depth is UNMEASURED on this corpus
    (legal_evolve.py, the action-space notes).

    The base is `rrf + semantic`, the best setting measured on train, not
    BM25 alone: party-strip would only ever be switched on from a state the
    loop actually reaches. 0 means the view is off, which is the baseline
    the deltas are read against. 100 is the natural ceiling -- `keyword_top_k`
    is exactly inert above it, for the same RRF discount reason.
    """
    sem = dict(semantic_top_k=100, weight_semantic=0.3)
    out = {"swap_off": RetrievalConfig(**_KW, **sem, fusion_mode="rrf",
                                       structured_top_k=0,
                                       enable_entity_swap=False)}
    for k in (10, 30, 100):
        out[f"swap_k={k}"] = RetrievalConfig(
            **_KW, **sem, fusion_mode="rrf", structured_top_k=0,
            enable_entity_swap=True, entity_swap_keyword_k=k)
    return out


def _weight_grid(values) -> dict[str, RetrievalConfig]:
    """`weight_semantic` alone: rrf + the semantic view, every other view off.

    One axis at a time, because the answer key has to attribute the gain to
    this field and nothing else. The depth is 100, matching the foundation
    recipe, so the optima are valid for the state that card produces -- and
    only for it.
    """
    return {f"w_sem={w}": RetrievalConfig(
        **_KW, fusion_mode="rrf", semantic_top_k=100, weight_semantic=w,
        structured_top_k=0, enable_entity_swap=False) for w in values}


def grid_weight() -> dict[str, RetrievalConfig]:
    return _weight_grid((0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0))


def grid_weight_edge() -> dict[str, RetrievalConfig]:
    """Past both ends of grid_weight. A peak at a grid boundary is not a peak:
    COLIEE peaked at the low end (0.1) and LEGAR_stricter at the high end
    (2.0), so neither had been bracketed."""
    return _weight_grid((0.02, 0.05, 0.25, 3.0, 4.0, 5.0))


GRIDS = {"classes": grid_classes, "fusion": grid_fusion,
         "weight": grid_weight, "weight-edge": grid_weight_edge,
         "swap-depth": grid_swap_depth,
         "depth": grid_depth, "wstruct": grid_wstruct}


def run_datasets(grid, datasets, split, emb_tag, out_path):
    """Score `grid` on each dataset and print the delta against theta_0.

    The index is built and dropped per dataset: four corpora at 8192 tokens
    do not sit in memory together.
    """
    from evaluate import evaluate, weak_config
    out = {}
    for ds in datasets:
        cases = json.load(open(f"{CASE_DIR}/{ds}_cases.json", encoding="utf-8"))
        qs = json.load(open(f"{CASE_DIR}/{ds}_queries.json", encoding="utf-8"))
        index = L.build_index(ds, cases, qs, emb_tag=emb_tag)
        t0 = evaluate(ds, weak_config(), split, 30, index=index,
                      quiet=True)[0][PRIMARY]
        row = {"theta0": round(t0, 4)}
        print(f"[{ds}] split={split}  theta_0 {t0:.4f}", flush=True)
        for name, cfg in grid.items():
            v = evaluate(ds, cfg, split, 30, index=index,
                         quiet=True)[0][PRIMARY]
            row[name] = round(v, 4)
            print(f"  {name:20s} {v:.4f}  {v - t0:+.4f}", flush=True)
        out[ds] = row
        del index
        if out_path:
            json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    if out_path:
        print(f"\n  -> {out_path}")
    return out


def _axis_key(q, a) -> str:
    """The class label a per-category run groups by.

    `--coarse` folds Axis A's 8 labels into 3 legal groups
    (`legal_taxonomy.COARSE_CLASSES`). It exists to separate "one setting per
    legal area buys nothing" from "the per-class fold was too small to fit
    anything", which the 8-class run cannot tell apart.
    """
    lab = q["legal_class"]
    return TAX.coarse_class(lab, a.dataset) if getattr(a, "coarse", False) else lab


def fit_apply(a, qs, labels, pool, index):
    """Per-class settings are only worth it if they survive the split.

    An oracle gain measured on the fitting data is optimistic by construction,
    so the per-class choice is made on train and then scored on test, which is
    what per_category_overrides actually does at inference time.
    """
    cfgs = grid_classes()
    names = list(cfgs)

    def key(q):
        if a.axis == "legal":
            return _axis_key(q, a)

    def score(split):
        rows = [q for q in qs if q["query_id"] in labels and in_split(q, split)]
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for name, cfg in cfgs.items():
            for q in rows:
                ranked = L.search(index, q, cfg,
                                  pool=pool.get(q["query_id"]) if pool else None, top_n=30)
                v = L.MBR.compute_query_metrics(ranked, labels[q["query_id"]], EVAL_K)[PRIMARY]
                per[key(q)][name].append(v)
        return per, rows

    tr, tr_rows = score("train")
    te, te_rows = score("test")
    tr_overall = {n: st.mean(v for c in tr for v in tr[c][n]) for n in names}
    gbest = max(names, key=lambda n: tr_overall[n])

    # --- the per-class choice -------------------------------------------
    # `--admit` applies THIS PROJECT'S OWN acceptance rule inside each class:
    # paired delta against the global best, CI95 lower bound > 0, and delta
    # over the class's own n-corrected floor. Without it the choice is a bare
    # argmax over 5 noisy class means, which is selection bias by
    # construction -- and that is what the 8-class numbers show, the sign
    # flipping between datasets (+0.0049 / -0.0031 / +0.0015). Every other
    # admission in this repo goes through the bar; this one did not.
    chosen, why = {}, {}
    for c in tr:
        n_c = len(tr[c][names[0]])
        if n_c < a.min_n:
            continue
        if not a.admit:
            chosen[c] = max(names, key=lambda n: st.mean(tr[c][n]))
            continue
        floor_c, _ = RL.noise_floor(a.dataset, n=n_c)
        best, best_d = gbest, 0.0
        for n in names:
            if n == gbest:
                continue
            d = [y - x for x, y in zip(tr[c][gbest], tr[c][n])]
            lo, _hi = RL.bootstrap_ci(d)
            dm = st.mean(d)
            if lo > 0 and dm > floor_c and dm > best_d:
                best, best_d = n, dm
        chosen[c] = best
        why[c] = (n_c, floor_c, best_d)
    n_over = sum(1 for c in chosen if chosen[c] != gbest)
    print(f"  fitted on train: global={gbest}, "
          f"{n_over}/{len(chosen)} classes overridden"
          + ("  [admission bar: CI95>0 and delta>floor]" if a.admit else
             "  [bare argmax -- no bar]"))
    for c in sorted(why, key=lambda c: -why[c][0]):
        n_c, floor_c, d = why[c]
        if chosen[c] != gbest:
            print(f"    {c:22s} n={n_c:5d} floor={floor_c:.5f} -> "
                  f"{chosen[c]} (train delta {d:+.4f})")

    # --- the test reading -------------------------------------------------
    # Two numbers, because they are two quantities. The ALL-QUERY mean is the
    # effect times the coverage: a class that was not overridden contributes
    # a hard zero and pulls it toward the floor. The ACTED-UPON mean is the
    # effect itself, on the queries an override actually applied to. Reporting
    # only the first is what made the per-class result look like a small
    # uniform gain instead of a large gain on a small slice (or no gain).
    glob, perclass, n_cov = [], [], 0
    acted = []
    for c in te:
        use = chosen.get(c, gbest)
        glob += te[c][gbest]
        perclass += te[c][use]
        n_cov += len(te[c][gbest]) if c in chosen else 0
        if use != gbest:
            acted += [y - x for x, y in zip(te[c][gbest], te[c][use])]
    print(f"  test n={len(te_rows)} (covered by a fitted class: {n_cov}, "
          f"acted upon by an override: {len(acted)})")
    print(f"  global best        {PRIMARY}={st.mean(glob):.4f}")
    print(f"  per-class override {PRIMARY}={st.mean(perclass):.4f}  "
          f"({st.mean(perclass)-st.mean(glob):+.4f})   <- all queries "
          f"(= effect x coverage)")
    if acted:
        lo, hi = RL.bootstrap_ci(acted)
        floor_a, _ = RL.noise_floor(a.dataset, n=len(acted))
        print(f"  on the {len(acted)} acted-upon queries: {st.mean(acted):+.4f}  "
              f"CI95[{lo:+.4f},{hi:+.4f}]  floor={floor_a:.5f}  "
              f"{'ADMITTED' if lo > 0 and st.mean(acted) > floor_a else 'not admitted'}")
    else:
        print("  no override survived, so there is nothing acted upon")


DATASETS = ["LeCaRDv2", "LeCaRD", "COLIEE", "LEGAR_stricter"]


def _cli_sweep():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="classes", choices=sorted(GRIDS),
                    help="classes: per-class winner on ONE dataset (needs "
                         "--dataset). fusion / weight / weight-edge: a delta "
                         "table per setting over --datasets")
    ap.add_argument("--dataset", help="required for --grid classes")
    ap.add_argument("--datasets", nargs="*", default=DATASETS,
                    help="for the dataset-level grids")
    ap.add_argument("--out", default=None, help="write the table as JSON")
    ap.add_argument("--split", default="train")
    ap.add_argument("--axis", default="legal", choices=("legal",))
    ap.add_argument("--admit", action="store_true",
                    help="require the project's acceptance bar inside each "
                         "class (paired CI95>0 and delta>class floor) instead "
                         "of a bare argmax over class means")
    ap.add_argument("--coarse", action="store_true",
                    help="fold Axis A's 8 labels into 3 legal groups "
                         "(legal_taxonomy.COARSE_CLASSES) -- the granularity "
                         "control for the per-category transfer result")
    ap.add_argument("--min-n", type=int, default=15, help="skip classes smaller than this")
    ap.add_argument("--emb-tag", default="m3", help="which embedding set to use")
    ap.add_argument("--fit-apply", action="store_true",
                    help="pick the best config per class on train, then score it on test")
    ap.add_argument("--use-pool", action="store_true",
                    help="restrict retrieval to each query's candidate pool "
                         "(LeCaRD's official re-ranking protocol); off by default")
    a = ap.parse_args()

    if a.grid != "classes":
        run_datasets(GRIDS[a.grid](), a.datasets, a.split, a.emb_tag, a.out)
        return
    if not a.dataset:
        ap.error("--grid classes needs --dataset")

    cases = json.load(open(f"{CASE_DIR}/{a.dataset}_cases.json", encoding="utf-8"))
    qs = json.load(open(f"{CASE_DIR}/{a.dataset}_queries.json", encoding="utf-8"))
    labels = L.MBR.load_qrels(QRELS.format(ds=a.dataset))
    pool = load_pool(a.dataset) if a.use_pool else None
    index = L.build_index(a.dataset, cases, qs, emb_tag=a.emb_tag)
    rows = [q for q in qs if q["query_id"] in labels and in_split(q, a.split)]
    if a.fit_apply:
        fit_apply(a, qs, labels, pool, index)
        return
    print(f"[{a.dataset}] split={a.split} n={len(rows)}", flush=True)

    def key(q):
        if a.axis == "legal":
            return _axis_key(q, a)

    per: dict[str, dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list))
    overall: dict[str, list[float]] = collections.defaultdict(list)
    for name, cfg in grid_classes().items():
        for q in rows:
            ranked = L.search(index, q, cfg,
                              pool=pool.get(q["query_id"]) if pool else None, top_n=30)
            v = L.MBR.compute_query_metrics(ranked, labels[q["query_id"]], EVAL_K)[PRIMARY]
            per[key(q)][name].append(v)
            overall[name].append(v)
        print(f"  {name:12s} overall {PRIMARY}={st.mean(overall[name]):.4f}", flush=True)

    names = list(grid_classes())
    gbest = max(names, key=lambda n: st.mean(overall[n]))
    print(f"\n  global best: {gbest} ({st.mean(overall[gbest]):.4f})")
    print(f"\n  {'class':34s} {'n':>5s}  {'best':12s} {'best':>8s} {'global':>8s} {'gain':>7s}")
    gain_total, n_total, n_diff = 0.0, 0, 0
    for k in sorted(per, key=lambda k: -len(per[k][names[0]])):
        n = len(per[k][names[0]])
        if n < a.min_n:
            continue
        best = max(names, key=lambda nm: st.mean(per[k][nm]))
        bv, gv = st.mean(per[k][best]), st.mean(per[k][gbest])
        gain_total += (bv - gv) * n
        n_total += n
        n_diff += (best != gbest)
        print(f"  {k:34s} {n:5d}  {best:12s} {bv:8.4f} {gv:8.4f} {bv-gv:+7.4f}")
    if n_total:
        print(f"\n  classes preferring a non-global config: {n_diff}")
        print(f"  oracle per-class gain over global best: {gain_total/n_total:+.4f} {PRIMARY}")


# ======================================================================
# measure.py strip — Which part of the strip list costs the -0.0170 on LeCaRDv2?
# ======================================================================

def strip(text: str, spans) -> str:
    out = text
    for sp in sorted(spans, key=len, reverse=True):
        out = out.replace(sp, "")
    return re.sub(r"\s+", " ", out).strip(" ?.,")


def components(row, text, lang):
    """The four sources, kept apart instead of unioned.

    org/place come from `legal_meta.extract_incidentals(by_kind=True)` -- the
    real code path. An earlier version of this script re-ran the regexes
    itself and the copy kept a first-character deictic test after the module
    had moved to a whole-span one, so a fix to the extractor did not reach
    the measurement at all (JOURNAL 41).
    """
    parties = [p for p in L.parties_of(row) if L.is_party_name(p, lang)]
    kinds = LM.extract_incidentals(text, lang, by_kind=True)
    loc = str(row.get("location") or "").strip()
    court = [loc] if len(loc) >= 2 else []
    keep = lambda xs: [x.strip() for x in xs if len(x.strip()) >= 2]
    return {"parties": keep(parties), "org": keep(kinds["org"]),
            "place": keep(kinds["place"]), "court": court}


def _cli_strip_components():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+",
                    help="one or more datasets. Absorbed strip_primary.py on "
                         "2026-11-12: its two variants ('parties only',"
                         " 'parties+org+place') are the first and last rows "
                         "of the component table below, measured from the "
                         "same theta_0, so it was a strict subset")
    ap.add_argument("--spans", type=int, default=12,
                    help="how many worst-hurt queries to print spans for")
    a = ap.parse_args()
    for ds in a.datasets:
        _one(ds, a.spans)


def _one(ds: str, n_spans: int) -> None:
    lang = LANG_OF[ds]

    index, rows, labels = load_fold(ds, "train")
    cfg = weak_config()
    comp = {q["query_id"]: components(q, q["text"], lang) for q in rows}

    def run(pick):
        """pick: which component names to delete."""
        out, used = [], 0
        for q in rows:
            sp = [s for k in pick for s in comp[q["query_id"]][k]]
            used += bool(sp)
            r = {**q, "text": strip(q["text"], sp)} if sp else q
            ranked = L.search(index, r, cfg, top_n=30)
            out.append(L.MBR.compute_query_metrics(
                ranked, labels[q["query_id"]], EVAL_K)[PRIMARY])
        return out, used

    base, _ = run([])
    thr, _ = RL.noise_floor(ds)
    print(f"\n[{ds}] train n={len(rows)}  theta_0 = {st.fmean(base):.4f}  "
          f"noise floor {thr:.4f}")
    print(f"  {'삭제 대상':28s} {'점수':>7s} {'Δ':>9s}  {'CI95':>22s}  적용률")
    results = {}
    for name, pick in [
        ("parties", ["parties"]),
        ("parties+court", ["parties", "court"]),
        ("parties+org", ["parties", "org"]),
        ("parties+place", ["parties", "place"]),
        ("parties+org+place+court", ["parties", "org", "place", "court"]),
    ]:
        v, used = run(pick)
        d = [y - x for x, y in zip(base, v)]
        lo, hi = RL.bootstrap_ci(d)
        results[name] = (v, d)
        mark = "악화" if hi < 0 else ("개선" if lo > 0 else "구분 불가")
        print(f"  {name:28s} {st.fmean(v):7.4f} {st.fmean(d):+9.4f}  "
              f"[{lo:+.4f},{hi:+.4f}]  {used}/{len(rows)}  {mark}")

    if n_spans:
        # the place-only variant is the one under suspicion
        _, d = results["parties+place"]
        order = sorted(range(len(rows)), key=lambda i: d[i])[:n_spans]
        print(f"\n  가장 많이 떨어진 {n_spans}건 — place로 지워진 span")
        for i in order:
            q = rows[i]
            pl = comp[q["query_id"]]["place"]
            if not pl:
                continue
            print(f"   Δ={d[i]:+.4f}  place={pl}")
            before = q["text"][:90].replace("\n", " ")
            after = strip(q["text"], comp[q["query_id"]]["parties"] + pl)[:90]
            print(f"      전: {before}")
            print(f"      후: {after}")
    del index


# ── one entry point ───────────────────────────────────────────────────────
STAGES = {"floor": None, "rules": None, "bundles": None,
          "rerank": None, "swap": None, "prior-g0": None,
          "prior-g1": None, "prior-g2": None, "expand-g0": None,
          "expand-g0b": None, "expand-g0c": None,
          "expand-g0d": None, "expand-g1": None, "expand-g2": None,
          "grid": _cli_sweep, "strip": _cli_strip_components}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        print(__doc__)
        return 2
    stage, rest = sys.argv[1], sys.argv[2:]
    if stage in ("floor", "rules", "bundles", "rerank", "swap",
                 "prior-g0", "prior-g1", "prior-g2", "expand-g0",
                 "expand-g0b", "expand-g0c", "expand-g0d",
                 "expand-g1", "expand-g2"):
        sys.argv = [f"measure.py {stage}", stage] + rest
        return _cli_measure()
    sys.argv = [f"measure.py {stage}"] + rest
    STAGES[stage]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())