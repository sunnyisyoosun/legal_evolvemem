"""Rewrite a case fact pattern into a retrieval query, and merge with the original.

A LeCaRD query is a narrative: names, addresses, plate numbers, dates and exact
amounts, interleaved with the conduct that actually decides which precedents are
alike. BM25 spends its weight on the incidental half. This is the same failure
entity-swap exploits by deleting party names, generalised: the model is asked to
keep the conduct and the legal issue and drop the rest.

EvolveMem's own intent_planning was measured at -0.088 here -- decomposing a fact
pattern into LoCoMo-style multi-hop sub-questions does not fit case law -- so the
rewrite is a single normalised query rather than a set of sub-questions, and it is
fused with the original by RRF so a bad rewrite cannot cost more than it gains.
"""
from __future__ import annotations
import argparse, json, os, sys, time, collections, statistics as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legal_retriever as L
import registry as REG
from evolvemem.multi_retriever import RetrievalConfig
from evaluate import CASE_DIR, QRELS, EVAL_K, weak_config

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "rewrite")

# The rewrite prompt is no longer a constant: it is assembled from the Rule
# pool (recipes.RULES), the third recipe type. A Rule is text, not a field --
# `query_rewrite_repeat` is the only trace rewriting had in RetrievalConfig,
# and an integer cannot say WHAT to rewrite. METHODOLOGY 3 ("세 타입").
#
# With the single seed rule the assembled string is byte-identical to the
# constant that used to live here, which is what keeps cache/rewrite/*.json
# attributable: the cache is keyed by query id, so a changed prompt would
# silently leave old rewrites in place under a new rule. verify.py asserts
# the identity, and `cache_stamp()` is what a new pool must write beside the
# cache so the two cannot drift unnoticed.
PROMPTS = {lang: REG.assemble_rewrite_prompt(lang) for lang in ("zh", "ko", "en")}


def cache_stamp(lang: str, model: str = "", max_chars: int | None = None) -> str:
    """Identity of what produced a cache, for the sidecar.

    `rules|lang|prompt-hash|model`. The model is the field this episode
    added: LeCaRDv2's cache was generated on 2026-10-22 and nothing recorded
    WHICH model wrote it, so "rewrite helps here and not there" could not be
    separated from "a different model wrote the two caches". A rewrite is an
    LLM's output; the LLM is part of the input.

    The first three fields identify the RULE and are what a measurement
    checks; the model is provenance, reported rather than enforced, because
    a cache from another model is not invalid -- it is a different condition,
    and the only wrong move is not knowing.
    """
    import hashlib
    names = ",".join(r.name for r in REG.RULES)
    digest = hashlib.sha256(PROMPTS[lang].encode("utf-8")).hexdigest()[:12]
    tail = f"|{model}" if model else ""
    # max_chars is part of what produced the cache: the same prompt over a
    # different slice of the query is a different input. It goes after the
    # model so the rule-identity prefix (rules|lang|digest) is unchanged.
    return (f"{names}|{lang}|{digest}" + tail
            + (f"|chars{max_chars}" if max_chars else ""))


# Completion budget for one rewrite.
#
# The rewrite itself is short -- 40 to 70 characters of legal terms. 300
# tokens looked generous and was the value here until 2026-11-23, when a
# reasoning model made it wrong: gpt-oss-120b spends 500-900 characters of
# REASONING before the answer, and reasoning tokens come out of the same
# budget. Measured on three LeCaRD queries at max_tokens=300: two finished
# with `finish_reason=length` and returned 4 and 14 characters of content.
# At 2000 all three finished with `stop` and used 218-321 completion tokens.
#
# The failure is worse than it looks. An over-budget call does not raise --
# it returns a truncated string, or an empty one, and the cache stores that
# as the rewrite. 59% of LeCaRD and 70% of LEGAR came back empty before this
# was caught.
MAX_COMPLETION = 2000

# How much of a query the rewriter is allowed to see, PER DATASET.
#
# This is a tier-(1) decision taken on 2026-11-23, and it is the one place
# where the four datasets are deliberately NOT run under the same condition.
# The flat 2500 that preceded it truncated 91% of COLIEE queries and 43% of
# LEGAR's, while touching 0% of LeCaRD and 2% of LeCaRDv2 -- so "the same
# number for everyone" was already producing four different conditions, just
# invisibly. Query length (characters):
#
#            p50      p75      p90      max
#   LeCaRD    377      556      877     1524
#   LeCaRDv2  372      642     1147     2995
#   COLIEE   9634    17165    29812   273897
#   LEGAR    2159     3882     6759   159768
#
# Each limit covers that corpus's p75 (COLIEE's is capped below it: 17k
# characters is ~5k input tokens per query across 1678 queries, and the tail
# reaches 274k). The cost of this choice is stated plainly: a rewrite lever
# that behaves differently on COLIEE than on LeCaRDv2 can no longer be
# attributed to the corpus alone, because the rewriter saw a different
# fraction of the query. METHODOLOGY 0.3 is the rule this bends; it is bent
# knowingly, recorded here and in the stamp.
MAX_CHARS = {"LeCaRD": 2500, "LeCaRDv2": 3000,
             "COLIEE": 12000, "LEGAR_stricter": 8000}
DEFAULT_MAX_CHARS = 2500


def rewrite_all(llm, dataset: str, rows: list[dict], lang: str,
                max_chars: int | None = None, cache_path: str | None = None,
                model: str = "") -> dict:
    if max_chars is None:
        max_chars = MAX_CHARS.get(dataset, DEFAULT_MAX_CHARS)
    cache = {}
    if cache_path and os.path.exists(cache_path):
        cache = json.load(open(cache_path, encoding="utf-8"))
    # An EMPTY cached value is not a done query. The membership test used to
    # be `not in cache`, so a failed call cached "" and every later run
    # skipped it -- the cache looked complete and the lever was silently
    # inert for those queries. Retry anything that is empty or whitespace.
    todo = [r for r in rows if not str(cache.get(r["query_id"], "")).strip()]
    print(f"  cached {len(cache)}, to rewrite {len(todo)}, "
          f"max_chars={max_chars}", flush=True)
    for i, r in enumerate(todo):
        msg = [{"role": "user",
                "content": PROMPTS[lang].format(text=r["text"][:max_chars])}]
        out = (llm(msg, MAX_COMPLETION, 0.0) or "").strip()
        cache[r["query_id"]] = out
        if cache_path and (i + 1) % 50 == 0:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"    {i+1}/{len(todo)}", flush=True)
    blank = [k for k, v in cache.items() if not str(v).strip()]
    if blank:
        print(f"  WARNING {len(blank)} empty rewrite(s) remain; they are "
              f"cached as empty and the lever is inert for those queries. "
              f"Re-run to retry them.", flush=True)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)
        # Which rule produced this cache. The cache is keyed by query id, so
        # a pool change leaves every old rewrite in place under a new rule
        # and nothing notices; measure.py (rules) refuses to attribute a
        # measurement to a rule the stamp does not name.
        with open(os.path.splitext(cache_path)[0] + ".stamp", "w",
                  encoding="utf-8") as f:
            f.write(cache_stamp(lang, model, max_chars) + "\n")
        # The one-line stamp carries identity only. The rest of the
        # condition -- temperature, how long the values are, how many are
        # empty -- goes beside it, because those decide what the cache can
        # support: a cache with 30% empties measures the rule on 70% of the
        # corpus and reports the diluted mean (the coverage gate exists for
        # exactly that).
        import statistics as _st
        import legal_retriever as _L
        vals = [str(v) for v in cache.values()]
        full = [v for v in vals if v.strip()]
        _L.write_cache_meta(
            cache_path, "query_rewrite",
            stamp=cache_stamp(lang, model, max_chars),
            produced_by={"model": model or "(unrecorded)",
                         "temperature": 0.0,
                         "max_completion_tokens": MAX_COMPLETION,
                         "note": "temperature 0 does not make a hosted "
                                 "endpoint reproducible; see sigma_run"},
            rule={"names": [r.name for r in REG.RULES],
                  "lang": lang,
                  "prompt_sha256_12": cache_stamp(lang).split("|")[2],
                  "max_chars_of_query": max_chars},
            content={"entries": len(cache), "empty": len(vals) - len(full),
                     "median_chars": (round(_st.median([len(v) for v in full]))
                                      if full else 0),
                     "min_chars": min((len(v) for v in full), default=0),
                     "max_chars": max((len(v) for v in full), default=0)},
            how_used="legal_retriever.expand_query appends the value to the "
                     "BM25 query text; the semantic view is pinned to the "
                     "row text and never sees it")
    return cache


def rrf(lists: list[list[str]], k: int = 60, top_n: int = 30) -> list[str]:
    score: dict[str, float] = collections.defaultdict(float)
    for lst in lists:
        for rank, d in enumerate(lst):
            score[d] += 1.0 / (k + rank)
    return [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])][:top_n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--api-key", default="EMPTY",
                    help="for a hosted endpoint. Read it from a config file "
                         "and pass it in; never hard-code it here.")
    a = ap.parse_args()

    from legal_evolve import make_llm_call
    from legal_meta import LANG_OF
    lang = LANG_OF[a.dataset]
    cases = json.load(open(f"{CASE_DIR}/{a.dataset}_cases.json", encoding="utf-8"))
    qs = json.load(open(f"{CASE_DIR}/{a.dataset}_queries.json", encoding="utf-8"))
    labels = L.MBR.load_qrels(QRELS.format(ds=a.dataset))
    rows = [q for q in qs if q["query_id"] in labels
            and q["split"] == a.split][:a.limit]

    t0 = time.time()
    rw = rewrite_all(make_llm_call(a.base_url, a.model, api_key=a.api_key,
                               repair_json=False),
                     a.dataset, rows, lang,
                     cache_path=f"{CACHE}/{a.dataset}.json", model=a.model)
    print(f"  rewrite {time.time()-t0:.0f}s", flush=True)
    shown = next((r for r in rows if rw.get(r["query_id"])), None)
    if shown:
        print(f"\n  원쿼리({len(shown['text'])}자): {shown['text'][:110]}")
        print(f"  재작성({len(rw[shown['query_id']])}자): {rw[shown['query_id']][:200]}\n")

    index = L.build_index(a.dataset, cases, qs)
    cfg = weak_config()
    def run_text(q, text):
        row = dict(q); row["text"] = text
        return L.search(index, row, cfg, top_n=30)

    res = collections.defaultdict(list)
    for q in rows:
        gold = labels[q["query_id"]]
        r = rw.get(q["query_id"]) or ""
        runs = {"원쿼리": L.search(index, q, cfg, top_n=30)}
        if r:
            runs["재작성 단독"] = run_text(q, r)
            # Expansion: the rewrite is appended to the original rather than
            # replacing it, repeated to weight its terms more heavily.
            for n in (1, 2, 4):
                runs[f"확장 x{n}"] = run_text(q, q["text"] + (" " + r) * n)
            runs["RRF(원+재작성)"] = rrf([runs["원쿼리"], runs["재작성 단독"]])
            runs["RRF(원+확장x2)"] = rrf([runs["원쿼리"], runs["확장 x2"]])
        for name, lst in runs.items():
            res[name].append(L.MBR.compute_query_metrics(lst, gold, EVAL_K)["NDCG@30"])
    print(f"[{a.dataset}] split={a.split} n={len(rows)}")
    base = st.mean(res["원쿼리"])
    for k, v in sorted(res.items(), key=lambda kv: -st.mean(kv[1])):
        m = st.mean(v)
        print(f"  {k:16s} NDCG@30={m:.4f}  ({m-base:+.4f})")


if __name__ == "__main__":
    main()
