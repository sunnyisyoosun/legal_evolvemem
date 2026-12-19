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
import credential as CRED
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

# The expansion pool (registry.EXPAND_RULES) rides the same generator: the
# retry/backoff/sidecar machinery here is pool-agnostic because it only ever
# stores a string per query id. What differs is the prompt, the cache
# directory and which pool the stamp names -- and those three must move
# TOGETHER, which is why they are one table rather than three flags.
CACHE_EXPAND = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "cache", "expand")
EXPAND_PROMPTS = {lang: REG.assemble_expand_prompt(lang)
                  for lang in ("zh", "ko", "en")}
POOLS = {
    "rewrite": {"prompts": PROMPTS, "cache": CACHE, "rules": REG.RULES},
    "expand": {"prompts": EXPAND_PROMPTS, "cache": CACHE_EXPAND,
               "rules": REG.EXPAND_RULES},
}


def cache_stamp(lang: str, model: str = "", max_chars: int | None = None,
                pool: str = "rewrite") -> str:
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
    P = POOLS[pool]
    names = ",".join(r.name for r in P["rules"])
    digest = hashlib.sha256(
        P["prompts"][lang].encode("utf-8")).hexdigest()[:12]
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
# The endpoint and model every run has actually used since 2026-11-23. The
# old default was a local vLLM on :8000, which has not been running for
# weeks: a command without flags would silently fail to connect, or worse,
# reach whatever happened to be listening on that port. Defaults should name
# the thing in use. The key still comes from the environment -- never a
# literal, and never argv, which is world-readable in `ps`.
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"

MAX_CHARS = {"LeCaRD": 2500, "LeCaRDv2": 3000,
             "COLIEE": 12000, "LEGAR_stricter": 8000}
DEFAULT_MAX_CHARS = 2500


def rewrite_all(llm, dataset: str, rows: list[dict], lang: str,
                max_chars: int | None = None, cache_path: str | None = None,
                model: str = "", workers: int = 1, retries: int = 4,
                pool: str = "rewrite") -> dict:
    """Generate one rewrite per query, concurrently.

    The loop used to be strictly sequential, and every one of those ~3.9
    seconds per query was round-trip WAIT: no CPU, no GPU. Regenerating all
    four caches came to 9-11 hours of doing nothing. With a pool it is one
    pass of about half an hour, which is the difference between "we cannot
    afford to align the prompts" and "we align them now".

    Two things the pool must not break.

    An empty value is not a done query (`todo` tests for whitespace, not
    membership) because a failed call used to cache "" and every later run
    skipped it -- the cache read as complete while the lever was silently
    inert on those queries. Concurrency makes failures MORE likely, not
    less: more simultaneous calls means rate limiting. So a call that fails
    is retried with backoff, and only a call that fails every attempt caches
    empty and is reported.

    And the periodic save rewrites the whole file, so it happens under a
    lock. Without one, two threads serialising the same dict at once lose
    whichever rewrites landed in between.
    """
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
    import random as _rnd
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    lock = threading.Lock()
    done = [0]
    failed = []
    # Bound here, not read inside `one()`: the ThreadPoolExecutor below is
    # also named `pool`, and reading POOLS[pool] from the closure picked up
    # the executor instead of the pool name.
    _prompts = POOLS[pool]["prompts"]

    def one(r):
        msg = [{"role": "user",
                "content": _prompts[lang].format(
                    text=r["text"][:max_chars])}]
        for attempt in range(retries):
            try:
                out = (llm(msg, MAX_COMPLETION, 0.0) or "").strip()
            except Exception as e:          # noqa: BLE001 -- any transport error
                out, err = "", repr(e)[:120]
            else:
                err = ""
            if out:
                return r["query_id"], out, ""
            if attempt < retries - 1:
                # Jittered backoff: a rate limit hits every worker at once,
                # so retrying in lockstep reproduces the burst that caused it.
                time.sleep((2 ** attempt) + _rnd.random())
        return r["query_id"], "", err or "empty response"

    # NOT named `pool`: that is this function's pool-NAME argument, and
    # `with ... as pool` rebinds it for the rest of the scope, so the stamp
    # written afterwards received an executor.
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futs = [executor.submit(one, r) for r in todo]
        for fut in as_completed(futs):
            qid, out, err = fut.result()
            with lock:
                cache[qid] = out
                done[0] += 1
                if err:
                    failed.append((qid, err))
                if cache_path and done[0] % 50 == 0:
                    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                    json.dump(cache, open(cache_path, "w", encoding="utf-8"),
                              ensure_ascii=False)
                    print(f"    {done[0]}/{len(todo)}"
                          + (f"  실패 {len(failed)}" if failed else ""),
                          flush=True)
    if failed:
        print(f"  {len(failed)} call(s) failed every one of {retries} "
              f"attempts; first: {failed[0]}", flush=True)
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
            f.write(cache_stamp(lang, model, max_chars, pool) + "\n")
        # The one-line stamp carries identity only. The rest of the
        # condition -- temperature, how long the values are, how many are
        # empty -- goes beside it, because those decide what the cache can
        # support: a cache with 30% empties measures the rule on 70% of the
        # corpus and reports the diluted mean (the coverage gate exists for
        # exactly that).
        import statistics as _st
        import legal_retriever as _L
        # A re-run that CALLS NOTHING must not erase what the calls recorded.
        # `llm.served` is filled by the transport, so a run whose `todo` is
        # empty leaves it blank and the endpoint identity would be
        # overwritten with "(unrecorded)" -- which is how fixing the `rule`
        # block on 2026-12-19 nearly cost the served model and provider of
        # three caches. Carry the previous values forward when this run
        # learned nothing new, and say that it did.
        _prev = {}
        _mp = os.path.splitext(cache_path)[0] + ".meta.json"
        if os.path.exists(_mp):
            try:
                _prev = (json.load(open(_mp, encoding="utf-8"))
                         .get("produced_by") or {})
            except (OSError, ValueError):
                _prev = {}
        vals = [str(v) for v in cache.values()]
        full = [v for v in vals if v.strip()]
        _L.write_cache_meta(
            cache_path, f"query_{pool}",
            stamp=cache_stamp(lang, model, max_chars, pool),
            produced_by={"model": model or "(unrecorded)",
                         "temperature": 0.0,
                         "max_completion_tokens": MAX_COMPLETION,
                         # Concurrency is part of the condition: a cache
                         # generated while rate-limited is not the same
                         # cache as one generated calmly, and retries can
                         # leave a value from a later attempt.
                         "workers": workers, "retries_per_call": retries,
                         "failed_after_retries": len(failed),
                         # Requested above; SERVED below. The two can differ
                         # on a hosted router and nothing else in this
                         # project would notice.
                         "served_model": (
                             (getattr(llm, "served", {}) or {}).get("model")
                             or _prev.get("served_model")
                             or "(unrecorded)"),
                         "served_provider": (
                             (getattr(llm, "served", {}) or {}).get("provider")
                             or _prev.get("served_provider") or ""),
                         # True when this run generated nothing: the values
                         # above are inherited, not observed now.
                         "served_carried_forward": bool(
                             not (getattr(llm, "served", {}) or {}).get("model")
                             and _prev.get("served_model")),
                         "note": "temperature 0 does not make a hosted "
                                 "endpoint reproducible; see sigma_run"},
            # POOL-AWARE, and it was not until 2026-12-19. Both of these
            # read the rewrite pool unconditionally, so every
            # cache/expand/*.meta.json was written claiming
            # `strip_normalize` and that rule's prompt digest -- while the
            # `.stamp` beside it correctly said `legal_element_expand`. The
            # two disagreed, and the meta is the ONLY record of what a
            # measurement rests on (.gitignore keeps it for exactly that
            # reason while dropping the 5 MB body). A provenance file that
            # names the wrong rule is worse than none: it reads as checked.
            rule={"names": [r.name for r in POOLS[pool]["rules"]],
                  "pool": pool,
                  "lang": lang,
                  "prompt_sha256_12": cache_stamp(
                      lang, model=model, max_chars=max_chars,
                      pool=pool).split("|")[2],
                  "max_chars_of_query": max_chars},
            content=content_fingerprint(cache),
            how_used=(
                "legal_retriever.expand_query appends the value to the BM25 "
                "query text; the semantic view is pinned to the row text and "
                "never sees it"
                + ("; the expansion pool's value is a JSON array of terms, "
                   "tokenised and filtered to corpus tokens not already in "
                   "the query (legal_retriever.expansion_tokens)"
                   if pool == "expand" else "")))
    return cache


def content_fingerprint(cache: dict) -> dict:
    """The `content` block of a rewrite cache's .meta.json.

    Factored out so verify.py's gate 4c12 recomputes it with the SAME
    arithmetic the writer used. A copy of the formula drifts: `int()`
    instead of `round()` on an even-length median differs by one, and the
    gate then reports a mismatch that is its own.
    """
    import statistics as _s
    vals = [str(v) for v in cache.values()]
    full = [v for v in vals if v.strip()]
    return {"entries": len(cache), "empty": len(vals) - len(full),
            "median_chars": (round(_s.median([len(v) for v in full]))
                             if full else 0),
            "min_chars": min((len(v) for v in full), default=0),
            "max_chars": max((len(v) for v in full), default=0)}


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
    ap.add_argument("--base-url", default=os.environ.get(
        "OPENAI_API_BASE", DEFAULT_BASE_URL))
    ap.add_argument("--model", default=os.environ.get(
        "EVOLVE_MODEL", DEFAULT_MODEL))
    ap.add_argument("--out-tag", default="",
                    help="write cache/rewrite/<ds>__<tag>.json instead of the "
                         "live slot. A different WRITER is a different "
                         "measurement, so the old cache has to survive for "
                         "the two to be compared at all.")
    ap.add_argument("--pool", default="rewrite", choices=sorted(POOLS),
                    help="which rule pool writes the cache. `expand` is the "
                         "VACANT (expand, bm25) cell: it ADDS terms and "
                         "deletes nothing, so it must never share a cache "
                         "directory or a stamp with `rewrite`")
    ap.add_argument("--no-eval", action="store_true",
                    help="write the cache and stop; skip the retrieval demo")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent LLM calls. Recorded in the sidecar: a "
                         "cache generated under rate limiting is not the "
                         "same condition as one generated without.")
    # Default to the environment, not to argv. A key passed as `--api-key`
    # sits in /proc/<pid>/cmdline, which is world-readable: on a shared
    # machine every other user can read it out of `ps`. The environment of a
    # process is readable only by its owner and root.
    def _key_from_config() -> str:
        """`config.py`'s key, the way `listwise_rerank.py` reads it.

        Going through the shell (`export VAR="$(python -c ...)"`) produced
        401 "Missing Authentication header" twice: whatever the subshell
        captured was not the credential. Importing the module here removes
        the shell as a link in the chain, and keeps the key out of argv,
        where `/proc/<pid>/cmdline` would expose it on a shared machine.
        """
        return CRED.api_key()

    ap.add_argument("--api-key",
                    default=_key_from_config() or "EMPTY",
                    help="prefer the OPENROUTER_API_KEY / OPENAI_API_KEY "
                         "environment variable; passing it on the command "
                         "line exposes it in ps. Never hard-code it.")
    a = ap.parse_args()

    # Check the credential BEFORE touching anything. A remote endpoint with
    # an empty key raises inside the OpenAI client, and on 2026-12-02 that
    # happened after a wrapper had already emptied all four live caches to
    # force regeneration: four caches gone, zero rewrites made. Nothing here
    # should start without the one thing it cannot proceed without.
    if ("localhost" not in a.base_url and "127.0.0.1" not in a.base_url
            and (not a.api_key or a.api_key == "EMPTY")):
        print(f"no API key for {a.base_url}. Pass --api-key "
              f'"$(cat <path>)" or set OPENAI_API_KEY; nothing was written.',
              file=sys.stderr)
        return 2

    from legal_evolve import make_llm_call
    from legal_meta import LANG_OF
    lang = LANG_OF[a.dataset]
    cases = json.load(open(f"{CASE_DIR}/{a.dataset}_cases.json", encoding="utf-8"))
    qs = json.load(open(f"{CASE_DIR}/{a.dataset}_queries.json", encoding="utf-8"))
    labels = L.MBR.load_qrels(QRELS.format(ds=a.dataset))
    # `--split all` means every split, including test. Generating a rewrite
    # is not scoring -- the same distinction the rerank test cache rests on
    # -- but it still reads test queries, so it is gated on ALLOW_TEST being
    # set explicitly rather than inferred.
    if a.split == "all":
        if os.environ.get("ALLOW_TEST") != "1":
            print("--split all includes the test fold. Set ALLOW_TEST=1 to "
                  "generate (generation is not scoring); nothing was written.",
                  file=sys.stderr)
            return 2
        rows = [q for q in qs if q["query_id"] in labels][:a.limit]
    else:
        rows = [q for q in qs if q["query_id"] in labels
                and q["split"] == a.split][:a.limit]
    print(f"  rows {len(rows)} (split={a.split})", flush=True)

    t0 = time.time()
    rw = rewrite_all(make_llm_call(a.base_url, a.model, api_key=a.api_key,
                               repair_json=False),
                     a.dataset, rows, lang,
                     cache_path=(f"{POOLS[a.pool]['cache']}/{a.dataset}"
                                 + (f"__{a.out_tag}" if a.out_tag else "")
                                 + ".json"), model=a.model,
                     workers=a.workers, pool=a.pool)
    print(f"  rewrite {time.time()-t0:.0f}s", flush=True)
    shown = next((r for r in rows if rw.get(r["query_id"])), None)
    if shown:
        print(f"\n  원쿼리({len(shown['text'])}자): {shown['text'][:110]}")
        print(f"  재작성({len(rw[shown['query_id']])}자): {rw[shown['query_id']][:200]}\n")

    if a.no_eval:
        # The demo comparison below re-retrieves every row twice. That is a
        # few seconds on 107 queries and a long detour on 5803 when all we
        # asked for is the cache.
        print("  --no-eval: cache written, skipping the retrieval demo",
              flush=True)
        return 0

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
