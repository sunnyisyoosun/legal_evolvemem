"""Pool-aware, multilingual retrieval wrapper around EvolveMem's multi-view index.

`retrieve_multiview` carries the fusion, time-decay, per-category override and
entity-swap logic that the evolution engine tunes, so it is reused unchanged.
Three things it assumes do not hold for legal case retrieval, and each is
patched at its own seam rather than by forking the function:

1. BM25 tokenisation is `content.lower().split()`, which makes a whole Chinese
   document a single token and leaves Korean particles attached. The index is
   rebuilt here with the same per-language tokenisers the BM25 baseline uses,
   so EvolveMem and the baseline tokenise identically.
2. Query analysis detects entities by capitalisation (multi_retriever.py:482),
   which does not exist in Chinese or Korean. `analyze_query` is swapped for one
   that reads the metadata precomputed by build.py cases.
3. There is no notion of a per-query candidate pool, which LeCaRD's official
   re-ranking protocol requires. Every view honours an index-level mask.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math as _math
import importlib.util
import os
import pickle
import sys
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

EVOLVEMEM = "/home/yoosun/legal/SimpleMem/EvolveMem"
LEGAL_DIR = "/home/yoosun/legal"
sys.path.insert(0, EVOLVEMEM)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evolvemem.multi_retriever as MR  # noqa: E402
from evolvemem.multi_retriever import MultiViewIndex, RetrievalConfig  # noqa: E402
from legal_meta import LANG_OF, is_party_name  # noqa: E402
import legal_meta as LM  # noqa: E402
import registry as REG  # noqa: E402

_BM25_LANG = {"zh": "zh_v1", "ko": "ko", "en": "en"}


def _baseline_module():
    """The project's existing BM25 script, reused for tokenisers and metrics."""
    spec = importlib.util.spec_from_file_location(
        "mbr", f"{LEGAL_DIR}/multilingual_bm25_recall.py")
    mod = importlib.util.module_from_spec(spec)
    cwd = os.getcwd()
    os.chdir(LEGAL_DIR)          # its stopword paths are relative
    try:
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cwd)
    return mod


MBR = _baseline_module()
_STOPWORD_PATH = {"LeCaRD": "data/LeCaRD/others/stopword.txt",
                  "LeCaRDv2": "data/LeCaRDv2/others/stopword.txt"}


# jieba caches its prefix dict in tempfile.gettempdir(), where /tmp/jieba.cache
# already belongs to another user at mode 0600 -- unreadable and unwritable for
# us. jieba then rebuilt the dict from dict.txt on every process start (0.42s)
# and raised a PermissionError traceback into every log. Segmentation was always
# correct, but that traceback is noise of exactly the kind that hid a real
# BadRequestError once (METHODOLOGY 12), so point jieba at a directory we own.
# Fed to the live tokenizer so its identity lands in the token-cache digest.
# It carries Chinese, Korean and English so the lemmatiser, the noun extractor
# and a regex fallback all produce visibly different output.
# mecab and spaCy fall back to a regex tokenizer when they fail to import,
# printing one warning and carrying on. The closure the baseline module hands
# back names the engine unambiguously, so we can refuse to run on a fallback
# instead of silently producing (and caching) different tokens.
_EXPECTED_ENGINE = {"zh_v1": "jieba", "zh_v2": "jieba",
                    "ko": "mecab.mecab.MeCab",
                    "en": "spacy.lang.en.English"}


# Set by --allow-tokenizer-fallback. Off by default: a degraded tokenizer must
# be chosen, never inherited from a broken import.
ALLOW_TOKENIZER_FALLBACK = False


def _engine_of(tok) -> str:
    # Unwrap the FAST_RESCORE memo first. `get_tokenizer` sets
    # `cached.__wrapped__ = tok` with the comment "`_engine_of` inspects the
    # original" -- and this function never looked at it, so for the whole
    # fast path (the DEFAULT: FAST_RESCORE=1) the probe ran on the wrapper.
    # `cached` carries the real tokenizer as a DEFAULT ARGUMENT, not a free
    # variable, so `co_freevars` is empty, `__closure__` is None, and the
    # probe returned "unknown" for every dataset. Consequence measured
    # 2026-12-14: every `cache/<ds>_<digest>.engine.json` on disk says
    # "unknown", so the comparison in `_tokenised_corpus` was
    # "unknown" == "unknown" and the cache-rejection guard -- the whole point
    # of the sidecar -- could not fire. A regex-fallback run adopted a
    # spaCy-built COLIEE token cache with no warning, and only the QUERY
    # tokens changed; the contaminated score (0.2368) sat between the two
    # real ones (spaCy 0.2378, regex 0.2451).
    tok = getattr(tok, "__wrapped__", tok)
    if "jieba" in tok.__code__.co_freevars:
        return "jieba"
    for c in tok.__closure__ or ():
        t = type(c.cell_contents)
        if t is not set:
            return f"{t.__module__}.{t.__name__}"
    return "unknown"


def _human_chars(n: int) -> str:
    """`131Mchars` -- a size a person can read in a file name."""
    for unit, step in (("G", 1_000_000_000), ("M", 1_000_000), ("k", 1_000)):
        if n >= step:
            return f"{n // step}{unit}chars"
    return f"{n}chars"


def _write_engine_side(side: str, engine: str) -> None:
    try:
        with open(side, "w", encoding="utf-8") as f:
            json.dump({"engine": engine}, f)
    except OSError:
        pass

_JIEBA_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            ".cache", "jieba")


def _set_jieba_cache() -> None:
    import jieba
    os.makedirs(_JIEBA_CACHE, exist_ok=True)
    jieba.dt.tmp_dir = _JIEBA_CACHE


# Both of these are OFF unless `FAST_RESCORE=1`.
#
# A profile of 60 LeCaRDv2 queries put the time at: BM25 keyword 64% (scipy
# csr_matvec 47%, jieba 14%), semantic 21%, fusion 9%. `report_final.py`
# re-scores ~41,000 queries and takes 40 minutes, so the cost is worth
# attacking -- but the evolution runs in flight must not change path
# mid-protocol, and a flag that defaults off is the only way to add this
# while 20 runs are going.
#
# Neither changes a number. The token cache is keyed on the exact text and
# returns the same list the tokenizer would. The GPU semantic path was
# checked against the CPU path on all 576 LeCaRDv2 train queries: NDCG@30
# identical for every one of them (0/576 differ), even though the raw
# semantic top-30 order differs for 196/200 -- the reordering happens among
# documents whose scores differ by <2.4e-4 and RRF consumes RANKS, so the
# swaps do not survive fusion and truncation to 30.
#
# They are still gated, because "does not change a number" is a measurement
# that was made on one config and one dataset, not a theorem.
# Default ON from 2026-12-04. The 20 runs finished on 12-03 used the CPU
# path, so the flag has to appear in each run's recorded condition --
# `config.yaml` writes it -- or a later comparison cannot tell which
# path produced which number. Metric equality is measured, not assumed:
# NDCG@30 identical on 576/576 LeCaRDv2 train queries and on LeCaRD's
# whole final table, while the raw semantic top-30 order differs for
# 196/200 (score gap 2.45e-04, the float16 accumulation limit, the same
# on two corpora). RRF consumes RANKS, so the swaps do not survive
# fusion. What is NOT verified is the per-view evidence table the
# diagnosis prompt shows the LLM: the semantic view's returned SET
# matched in only 15/200, so a run on this path can see different
# evidence and propose differently. Same scores, possibly different
# trajectory -- which is why the path is recorded rather than hidden.
#
# 2026-12-14: THE COUNTEREXAMPLE ARRIVED, exactly where the paragraph above
# said to look -- "a measurement that was made on one config and one dataset,
# not a theorem". On COLIEE, at {fusion_mode: rrf, semantic_top_k: 100}, the
# two paths do NOT agree: fast 0.237800, slow 0.235829, a gap of +0.001971
# against a train floor of 0.00286. LeCaRD at the same base agrees to
# 0.000006. The equality was verified on the two CHINESE corpora; COLIEE is
# English, 5,452 judgments, and was never checked. This is also the entire
# answer to the open question "why does COLIEE's recorded base 0.2358 not
# reproduce": it reproduces exactly, on the path it was measured on.
#
# FAST_RESCORE=1 IS THE CANONICAL PATH from 2026-12-14. Not because it is
# the more accurate of the two -- neither is "true"; they differ in float
# accumulation order and the reordering happens among documents whose scores
# sit inside that limit -- but because every live number in `measurements/`
# and every run in `evolution_final/` was produced on it, and a benchmark
# whose numbers come from two paths is not comparable with itself. A
# measurement taken off this path must say so in its own file: that is what
# `rescore_path()` below is for.

# ── the chapter filter: hard mask, or soft demotion ──────────────────────
# `enable_chapter_filter` restricts a query to documents of its own taxonomy
# class by REMOVING everything else (`_emit` drops what is not in `_mask`).
# The per-category experiment of 2026-12-14 localised what that costs: on
# LEGAR's `A_금융및보험` the filtered config is WORSE than the unfiltered one
# by a train delta of 0.1668, because financial/insurance judgments cite
# across chapters, so the filter deletes the gold outright. That class is 38
# train queries, and turning the filter off for it alone is capped at
# effect x coverage (+0.0706 on 16 test queries = +0.0010 overall). A class
# where the gold is out-of-chapter is not an exception to be special-cased;
# it is evidence that a HARD mask is the wrong instrument.
#
# CHAPTER_SOFT > 0 demotes out-of-chapter documents instead of deleting
# them: their score is multiplied by this factor and the view re-sorted, so
# the chapter remains a strong prior while an out-of-chapter gold can still
# surface. 0.0 keeps the hard mask -- the behaviour every recorded number
# was measured on -- so this is off unless asked for.
#
# The POOL mask is never softened. A candidate pool is the benchmark's own
# protocol (LeCaRD's re-ranking task), not a prior of ours; demoting instead
# of excluding there would answer a different task.
CHAPTER_SOFT = float(os.environ.get("CHAPTER_SOFT", "0") or 0)
# Whether a document may belong to more than one chapter. Separate from
# CHAPTER_SOFT because they repair different halves: SOFT changes what the
# filter DOES with a non-member, MULTI changes who counts as a member.
CHAPTER_MULTI = os.environ.get("CHAPTER_MULTI", "0") == "1"

FAST_RESCORE = os.environ.get("FAST_RESCORE", "1") == "1"


CANONICAL_RESCORE_PATH = "fast"


def rescore_path() -> str:
    """"fast" or "slow" -- the re-scoring path this process is on.

    Recorded in every measurement file. The two paths disagree on COLIEE by
    +0.0020, so a number without this field cannot be compared with one that
    has it.
    """
    return "fast" if FAST_RESCORE else "slow"
def _pick_device() -> str:
    """The emptiest GPU, or CPU if there is none.

    `cuda:0` as a default is wrong on a shared machine: on this one another
    user holds 85 of its 98 GB, and a 113 MB matrix landing there competes
    for SMs with their job -- and ours fails if they fill it. Ask the driver
    instead of guessing, once, at import.
    """
    override = os.environ.get("SEMANTIC_DEVICE")
    if override:
        return override
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
        free = []
        for i in range(torch.cuda.device_count()):
            f, _total = torch.cuda.mem_get_info(i)
            free.append((f, i))
        return f"cuda:{max(free)[1]}" if free else "cpu"
    except Exception:                       # noqa: BLE001
        return "cpu"


SEMANTIC_DEVICE = _pick_device()
_TOKCACHE: dict[tuple[int, str], list] = {}


def get_tokenizer(dataset: str):
    lang = LANG_OF[dataset]
    if _BM25_LANG[lang] in ("zh_v1", "zh_v2"):
        _set_jieba_cache()
    cwd = os.getcwd()
    os.chdir(LEGAL_DIR)
    try:
        tok = MBR._get_tokenizer(_BM25_LANG[lang], _STOPWORD_PATH.get(dataset))
    finally:
        os.chdir(cwd)
    want = _EXPECTED_ENGINE[_BM25_LANG[lang]]
    got = _engine_of(tok)
    if got != want and not ALLOW_TOKENIZER_FALLBACK:
        raise RuntimeError(
            f"{dataset}: expected the {want} tokenizer, got {got}. The "
            f"baseline module falls back to a regex tokenizer on import "
            f"failure with only a printed warning, which silently changes "
            f"every BM25 score. Fix the dependency, or pass "
            f"--allow-tokenizer-fallback to accept the fallback knowingly.")
    if not FAST_RESCORE:
        return tok

    # Memoise per (tokenizer identity, text). Re-scoring runs the same query
    # strings through jieba once per round per replicate -- 14% of the time
    # spent re-deriving a pure function of text that never changes.
    def cached(text, _t=tok, _k=id(tok)):
        key = (_k, text if isinstance(text, str) else str(text))
        v = _TOKCACHE.get(key)
        if v is None:
            v = _t(key[1])
            _TOKCACHE[key] = v
        return list(v)
    cached.__wrapped__ = tok          # `_engine_of` inspects the original
    return cached


# ── Query analysis override ────────────────────────────────────────────────
_CURRENT: dict = {}


def _legal_analyze_query(query: str) -> dict:
    """Replacement for MR.analyze_query, fed by precomputed query metadata.

    `keywords` is handed back as the single untokenised query string; the
    index's keyword_search tokenises it with the language-aware tokeniser.
    """
    row = _CURRENT.get("row") or {}
    return {
        "keywords": [query],
        # Engine-side key names; see "Our vocabulary vs the engine's".
        "persons": parties_of(row),
        "entities": legal_refs_of(row),
        # What the party-strip view deletes. Separate from `persons` on
        # purpose: the metadata view scores party overlap and must keep
        # seeing names only, while the strip list is wider than names.
        #
        # Extracted from the ROW's original text, not from `query`. `query`
        # is what `expand_query` produced, so with `enable_query_rewrite` on
        # the spans were being read out of the rewrite as well -- and the
        # rewrite is a legal-term summary whose prompt already orders names
        # and places removed, so what the regexes found there was clause
        # debris: `行为人系公司` ("the actor is a company") and the like, on
        # 37 of 300 LeCaRDv2 queries.
        #
        # Same principle as `semantic_query`: the strip list is a property of
        # the CASE, not of how the query happens to be encoded for BM25. It
        # also makes the list stable per row, which is what lets a strip text
        # be precomputed at all.
        "incidentals": incidentals_of(row, row.get("text") or query,
                                      _CURRENT.get("dataset", "")),
    }



# ── Our vocabulary vs the engine's ────────────────────────────────────────
# EvolveMem's memory dicts carry `persons` and `entities` — names from
# conversational memory, where an "entity" is a topic someone mentioned.
# Ours hold court-case metadata, so this layer speaks its own names and the
# engine's two appear only in the adapters below, which is the single place
# the vocabularies meet.
#
#   parties      당사자 — defendant / victim / plaintiff names  (engine: persons)
#   legal_refs   법조문·죄명 참조                                (engine: entities)
#
# View names follow the same split:
#   metadata view     — scores by shared legal_refs      (engine: "structured")
#   party-strip view  — deletes parties, re-searches     (engine: "entity-swap")
#
# RetrievalConfig knob names keep the engine's spelling because they ARE the
# engine's action space and the evolution loop tunes them by those names:
#   structured_top_k / weight_structured      → metadata view
#   enable_entity_swap / entity_swap_*_k      → party-strip view


def parties_of(row: dict) -> list:
    """Party names, accepting either vocabulary (older memory files)."""
    return list(row.get("parties") or row.get("persons") or [])


_INCIDENTALS: dict = {}

# Ablation switch, not a tuned dimension. The strip list defines what the
# party-strip view *is*, so it stays out of RetrievalConfig: putting it in
# the action space would let one class evolve a different definition of the
# view than another and make the per-class numbers incomparable.
# Default OFF: measured on train (the fold the evolution loop scores on) the
# wider strip list cost -0.0017 / -0.0014 / -0.0002 on LeCaRDv2 / COLIEE /
# LEGAR. Three datasets, all negative. The val numbers that first looked
# positive were small-fold noise -- see METHODOLOGY 16.
# Scope of the party-strip deletion list. `parties` is the original list;
# the wider scopes add the spans `extract_incidentals` finds.
#   parties                 -- defendant/victim/plaintiff names only
#   parties+org+place       -- DEFAULT. adds company/bank names and
#                              province/city/district/village names
#   parties+org+place+court -- also the deciding court (`location`)
#
# The default is NOT the score-maximising choice and that is deliberate.
# Measured on train, widening costs -0.0060 (org) and -0.0136 (place) on
# LeCaRDv2, and every dataset is negative. The reason is a property of the
# benchmarks, not of the retriever: gold documents share the query's party
# names +16pp and its place names +51pp more often than random ones, so the
# metric rewards a signal the task definition says is not relevance -- two
# cases in the same district are not similar cases. We optimise the task
# definition over the metric here, and report both numbers.
# See METHODOLOGY 4 / JOURNAL 41, 47.
STRIP_SCOPE = os.environ.get("STRIP_SCOPE", "parties+org+place")
_SCOPES = ("parties", "parties+org+place", "parties+org+place+court")
if STRIP_SCOPE not in _SCOPES:
    raise ValueError(f"STRIP_SCOPE={STRIP_SCOPE!r} not in {_SCOPES}")


def incidentals_of(row: dict, text: str, dataset: str) -> list:
    """Every case-specific span the party-strip view removes.

    Parties were the original strip list, and they are not the whole of it:
    a judgment also names the company, the bank, the city and the district,
    and those identify this case just as narrowly as a defendant's name does
    while saying nothing about what kind of case it is. The court
    (`location`) is in the widest scope only; it stays in the metadata
    view, where the same-court signal is useful.

    Cached per query: the evolution loop re-runs every query each round, and
    the spans depend only on the query text.
    """
    if STRIP_SCOPE == "parties":
        return parties_of(row)
    lang = LANG_OF.get(dataset, "zh")
    key = (dataset, str(row.get("query_id", "")) or id(row))
    if key not in _INCIDENTALS:
        spans = [p for p in parties_of(row) if is_party_name(p, lang)]
        spans += LM.extract_incidentals(text, lang)
        if STRIP_SCOPE.endswith("court"):
            loc = str(row.get("location") or "").strip()
            if len(loc) >= 2:
                spans.append(loc)
        seen, out = set(), []
        for sp in spans:
            sp = sp.strip()
            if len(sp) >= 2 and sp not in seen:
                seen.add(sp)
                out.append(sp)
        # Longest first: the spans nest, and removing "北碚区" before
        # "重庆市北碚区" would leave "重庆市" behind as a fragment.
        _INCIDENTALS[key] = sorted(out, key=len, reverse=True)
    return _INCIDENTALS[key]


def legal_refs_of(row: dict) -> list:
    """Statute and charge references, accepting either vocabulary."""
    return list(row.get("legal_refs") or row.get("entities") or [])


def to_engine_keys(cases: list[dict]) -> list[dict]:
    """Repo boundary: expose our fields under the names MultiViewIndex reads.

    Set in place rather than copied — the corpus is 55k dicts and is
    re-indexed every evolution round.
    """
    for m in cases:
        if "persons" not in m:
            m["persons"] = parties_of(m)
        if "entities" not in m:
            m["entities"] = legal_refs_of(m)
    return cases


MR.analyze_query = _legal_analyze_query


@contextmanager
def query_context(row: dict, dataset: str = ""):
    prev, prev_ds = _CURRENT.get("row"), _CURRENT.get("dataset")
    _CURRENT["row"], _CURRENT["dataset"] = row, dataset
    try:
        yield
    finally:
        _CURRENT["row"], _CURRENT["dataset"] = prev, prev_ds


# ── Index ──────────────────────────────────────────────────────────────────
class LegalIndex(MultiViewIndex):
    """MultiViewIndex with language-aware BM25, pool masking and doc ids."""

    CACHE_DIR = "/home/yoosun/legal/evolve_legal/cache"

    def __init__(self, cases: list[dict], dataset: str, embedder=None,
                 metadata_use_parties: bool = False, use_cache: bool = True,
                 embeddings=None, query_embeddings: dict | None = None):
        # Precomputed embeddings are passed in rather than letting the base
        # class encode: the corpus is re-indexed on every evolution round and
        # re-encoding 55k documents each time would dominate the runtime.
        super().__init__(to_engine_keys(cases),
                         None if embeddings is not None else embedder)
        if embeddings is not None:
            self.embeddings = np.asarray(embeddings, dtype=np.float32)
            self.embedder = embedder
        self._qvec = dict(query_embeddings or {})
        self.dataset = dataset
        self.tokenize = get_tokenizer(dataset)
        self.doc_ids = [str(m.get("doc_id") or m.get("memory_id") or i)
                        for i, m in enumerate(cases)]
        self.docid2idx = {d: i for i, d in enumerate(self.doc_ids)}
        self.metadata_use_parties = metadata_use_parties
        self._mask: set[int] | None = None
        self._pool_mask: set[int] | None = None
        self._chapter_mask: set[int] | None = None   # soft mode only

        # Documents grouped by the penal-code chapter they belong to, for the
        # taxonomy filter. Built once; a query restricts to its own chapter.
        from legal_taxonomy import doc_chapter, doc_chapters
        self.doc_chapter = [doc_chapter(m, dataset) for m in cases]
        self.chapter_docs: dict[str, set[int]] = {}
        # CHAPTER_MULTI: a document belongs to EVERY chapter it cites, not
        # only the first (see legal_taxonomy.doc_chapters). Off by default,
        # so `chapter_docs` is what every recorded number was measured with.
        if CHAPTER_MULTI:
            for i, m in enumerate(cases):
                for ch in doc_chapters(m, dataset):
                    self.chapter_docs.setdefault(ch, set()).add(i)
        else:
            for i, ch in enumerate(self.doc_chapter):
                self.chapter_docs.setdefault(ch, set()).add(i)

        # Rebuild BM25 over properly tokenised content. Tokenising is by far
        # the slowest step (spaCy over the full COLIEE corpus takes ~14 min),
        # so the token lists are cached against a digest of the inputs.
        self.bm25_corpus = self._tokenised_corpus(use_cache)
        self._vocab: set | None = None
        self.bm25 = MBR.FastBM25Okapi(self.bm25_corpus, self.doc_ids,
                                      **bm25_params(dataset))
        # Passing the parameters is not enough on its own: the guarantee is
        # that the object actually HOLDS them, because they are baked into
        # the matrix and a mismatch is silent.
        self.bm25_aligned = align_bm25(self.bm25, dataset)


    def _tokenised_corpus(self, use_cache: bool) -> list[list[str]]:
        if not use_cache:
            return [self.tokenize(c) for c in self.contents]
        h = hashlib.sha1()
        h.update(self.dataset.encode())
        h.update(str(len(self.contents)).encode())
        for c in self.contents:
            h.update(str(len(c)).encode())
        # The file name carries the digest AND what the digest is of, because
        # `cache/COLIEE_864600d84ce1.pkl` tells a human nothing: COLIEE has
        # two corpus builds (`_cases.json` and `_cases_Fact.json`) and the
        # only way to tell which cache belonged to which was to score both.
        # Documents and total characters are exactly what the digest hashes,
        # so the readable part cannot drift from the identity part.
        digest = h.hexdigest()[:12]
        chars = sum(len(c) for c in self.contents)
        path = os.path.join(
            self.CACHE_DIR,
            f"{self.dataset}__{len(self.contents)}docs"
            f"_{_human_chars(chars)}__{digest}.pkl")
        # One-time migration of the digest-only names. A rename, never a
        # rebuild: the digest is unchanged, so the bytes are still valid and
        # re-tokenising would cost ~14 minutes per corpus for nothing.
        _old = os.path.join(self.CACHE_DIR, f"{self.dataset}_{digest}.pkl")
        if os.path.exists(_old) and not os.path.exists(path):
            try:
                os.replace(_old, path)
                if os.path.exists(_old[:-4] + ".engine.json"):
                    os.replace(_old[:-4] + ".engine.json",
                               path[:-4] + ".engine.json")
                print(f"  [tokenizer] cache renamed: "
                      f"{os.path.basename(_old)} -> {os.path.basename(path)}",
                      flush=True)
            except OSError:
                path = _old          # keep working on the old name
        # The engine behind the tokenizer is recorded beside the cache rather
        # than mixed into the digest. Mixing it in would make a mismatch look
        # exactly like a cold cache -- the same silent-degradation shape that
        # hid two dead evolution rounds (METHODOLOGY 13) -- and would discard
        # every existing cache for a change that is almost never a mismatch.
        side = path[:-4] + ".engine.json"
        engine = _engine_of(self.tokenize)
        if os.path.exists(path):
            was = None
            if os.path.exists(side):
                try:
                    was = json.load(open(side, encoding="utf-8")).get("engine")
                except (OSError, ValueError):
                    was = None
            # "unknown" is not a recorded engine: it is what the broken
            # probe above wrote for every cache built while FAST_RESCORE was
            # on. Treating it as a real value would reject every existing
            # cache the moment the probe started working -- a 14-minute
            # re-tokenisation per corpus for a mismatch nobody has evidence
            # of. It is adopted and overwritten, exactly like a missing
            # sidecar.
            if was == "unknown":
                was = None
            if was is not None and was != engine:
                print(f"  [tokenizer] CACHE REJECTED: {os.path.basename(path)} "
                      f"was built with {was}, this run uses {engine}. "
                      f"Re-tokenising.", flush=True)
            else:
                if was is None:          # adopt a cache from before the probe
                    _write_engine_side(side, engine)
                with open(path, "rb") as f:
                    return pickle.load(f)
        corpus = [self.tokenize(c) for c in self.contents]
        os.makedirs(self.CACHE_DIR, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(corpus, f, protocol=4)
        _write_engine_side(side, engine)
        return corpus

    # -- pool masking --
    def set_pool(self, doc_ids) -> None:
        """Restrict every view to these documents; None searches the corpus."""
        self._pool_mask = None if doc_ids is None else {
            self.docid2idx[d] for d in map(str, doc_ids) if d in self.docid2idx}
        self._mask = self._pool_mask
        self._chapter_mask = None
        if CHAPTER_SOFT > 0 and self._pool_mask is not None:
            # `keyword_search` has a separate branch for a non-empty `_mask`
            # that returns WITHOUT going through `_emit`, so a demotion would
            # apply to the semantic view and silently not to the keyword one.
            # Refuse rather than score two views under different rules.
            raise RuntimeError(
                "CHAPTER_SOFT and a candidate pool together are not "
                "implemented: the keyword view bypasses _emit when a pool "
                "mask is set. Measure the soft filter without --use-pool, or "
                "route the pooled keyword branch through _emit first.")

    def set_chapter(self, chapter: str | None) -> None:
        """Further restrict to one taxonomy class.

        Falls back to the unrestricted set when the class is unknown or has no
        documents, so a query the taxonomy cannot place is still answered.
        """
        docs = self.chapter_docs.get(chapter) if chapter else None
        self._chapter_mask = None
        if not docs:
            self._mask = self._pool_mask
            return
        sel = docs if self._pool_mask is None else (docs & self._pool_mask)
        if not sel:
            self._mask = self._pool_mask
            return
        if CHAPTER_SOFT > 0:
            # Soft mode: the chapter is a PRIOR, not a gate. `_mask` goes back
            # to the pool (hard, always) and the chapter selection is carried
            # separately for `_emit` to demote against.
            self._mask = self._pool_mask
            self._chapter_mask = sel
        else:
            self._mask = sel

    def _fetch_depth(self, top_k: int) -> int:
        """How deep the semantic view fetches before masking or demoting.

        Over-fetch before masking, or a pool of 100 is usually missed. The
        expression was written out at three call sites; it has to count the
        SOFT chapter mask too -- in soft mode `_mask` goes back to the pool
        (often None), so reading `_mask` alone would fetch only `top_k`,
        giving the soft filter a shallower candidate list than the hard one
        and confounding the comparison it exists for.
        """
        restricted = self._mask is not None or self._chapter_mask is not None
        return max(top_k * 20, 2000) if restricted else top_k

    def _emit(self, pairs, top_k):
        if self._mask is not None:
            pairs = [(i, s) for i, s in pairs if i in self._mask]
        if self._chapter_mask is not None:
            # Demote, then re-sort: the caller slices the head, so a penalty
            # that does not reorder would change nothing. Scores are positive
            # in every view that reaches here (the semantic floor is 0.05 and
            # BM25 emits only > 0), so multiplying is monotone.
            cm = self._chapter_mask
            pairs = sorted(((i, s if i in cm else s * CHAPTER_SOFT)
                            for i, s in pairs), key=lambda t: -t[1])
        return pairs[:top_k]

    # -- views --
    def encode_query(self, query: str):
        v = self._qvec.get(query)
        if v is None:
            v = self.embedder.encode([query], normalize_embeddings=True)[0]
            self._qvec[query] = v
        return np.asarray(v, dtype=np.float32)

    def semantic_query(self, handed: str) -> str:
        """The text the semantic view actually uses for `handed`.

        One implementation, two callers: `semantic_search` and the collector
        in `verify.py`. Written twice, the gate would check a
        different string than the search uses -- the duplication that cost
        two bugs on 2026-11-12 (JOURNAL 39, 41).
        """
        if not SEMANTIC_USES_ROW_TEXT:
            return handed
        row = _CURRENT.get("row") or {}
        return row.get("text") or handed

    def semantic_search(self, query: str, top_k: int = 20):
        if self.embeddings is None:
            return []
        # A request for zero documents is not a view going dark, and
        # `_SEM_MISS` must not report it as either health or darkness.
        #
        # The party-strip view calls this unconditionally -- vendored
        # `multi_retriever` asks for `cfg.entity_swap_semantic_k` whenever the
        # stripped query is longer than 10 characters -- and
        # `resolve_config` pins that field to 0 while SEMANTIC_USES_ROW_TEXT
        # is True. So the call arrives with top_k=0, cannot return anything,
        # and used to increment `hit` because the counter sits above the
        # top_k slice. Measured on LeCaRD train: 155 hits for 79 queries,
        # i.e. one real search and one empty one each.
        #
        # That made the instrument read BACKWARDS across the pin. With the
        # constant True the dead call counted as a hit (the view looks
        # healthy); with it False the same dead call counted as a miss (the
        # view looks dark). Both conditions contribute exactly nothing --
        # the two NDCG vectors are identical to every decimal -- so neither
        # label was true. `_SEM_MISS` exists to name a view that went dark
        # rather than swallow it; a call that asked for nothing never had a
        # view to lose, and counting it either way hides the real thing.
        if top_k <= 0:
            return []
        query = self.semantic_query(query)
        if self.embedder is None and query not in self._qvec:
            # Named, not swallowed. See _SEM_MISS.
            _SEM_MISS["miss"] += 1
            if _SEM_MISS["sample"] is None:
                _SEM_MISS["sample"] = query[:120]
            return []
        _SEM_MISS["hit"] += 1
        hit = _SEMTOPK.get((id(self.embeddings), query))
        if hit is not None:
            idx_c, val_c, depth_c = hit
            depth0 = self._fetch_depth(top_k)
            if depth0 <= depth_c:
                # Slice FIRST, filter second -- the order the direct call
                # uses. Filtering before slicing would let a document ranked
                # past `depth0` into the result.
                i_s, v_s = idx_c[:depth0], val_c[:depth0]
                keep = v_s > 0.05
                return self._emit([(int(i), float(v))
                                   for i, v in zip(i_s[keep], v_s[keep])],
                                  top_k)
        qe = self.encode_query(query)
        if FAST_RESCORE:
            try:
                import semantic_gpu as _SG
                depth0 = self._fetch_depth(top_k)
                ids, sc = _SG.topk_torch(self.embeddings, qe, depth0,
                                         device=SEMANTIC_DEVICE)
                return self._emit([(int(i), float(v))
                                   for i, v in zip(ids, sc)], top_k)
            except Exception as e:               # noqa: BLE001
                # Fall back loudly rather than silently scoring differently.
                print(f"!! FAST_RESCORE semantic path failed ({e!r}); "
                      f"using numpy", flush=True)
        scores = self.embeddings @ qe
        # Over-fetch before masking, or a pool of 100 is usually missed.
        depth = self._fetch_depth(top_k)
        order = np.argsort(-scores)[:depth]
        return self._emit([(int(i), float(scores[i])) for i in order
                           if scores[i] > 0.05], top_k)

    def bm25_vocab(self) -> set:
        """Every token BM25 actually scores, built once.

        Not `self.bm25.idf`: that is the scorer's own table and the expansion
        filter must agree with the TOKENISED CORPUS, which is what decides
        whether a term can be matched at all. Built from the same list the
        offline arms in measure.py read, so the two cannot drift.
        """
        if self._vocab is None:
            v: set = set()
            for toks in self.bm25_corpus:
                v.update(toks)
            self._vocab = v
        return self._vocab

    def keyword_search(self, keywords: list[str], top_k: int = 8):
        if not keywords:
            return []
        tokens = self.tokenize(" ".join(str(k) for k in keywords))
        if not tokens:
            return []
        if self._mask is not None:
            pool = [self.doc_ids[i] for i in sorted(self._mask)]
            scores, valid = self.bm25.get_scores_subpool(tokens, pool)
            if len(scores) == 0:
                return []
            order = np.argsort(-scores)[:top_k]
            return [(self.docid2idx[valid[j]], float(scores[j])) for j in order
                    if scores[j] > 0]
        scores = self.bm25.get_scores(tokens)
        order = np.argsort(-scores)[:top_k]
        return self._emit([(int(i), float(scores[i])) for i in order
                           if scores[i] > 0], top_k)

    def structured_search(self, persons=None, location=None, entities=None,
                          top_k: int = 5):
        """The metadata view: score by how many legal_refs a document shares.

        Signature keeps the engine's parameter names because the engine calls
        it; `persons`/`entities` here are our parties/legal_refs.

        The base implementation intersects the two and returns a flat 1.0,
        which does not transfer: party names are incidental in case law, so
        an intersection empties the result set, and a constant score gives
        the fusion step nothing to rank on.
        """
        parties, legal_refs = persons, entities
        counts: dict[int, float] = {}
        for e in legal_refs or []:
            for i in self.entity_index.get(str(e).lower(), ()):  # exact
                counts[i] = counts.get(i, 0.0) + 1.0
        if self.metadata_use_parties:
            for p in parties or []:
                for i in self.person_index.get(str(p).lower(), ()):
                    counts[i] = counts.get(i, 0.0) + 0.25
        if location:
            ll = str(location).lower()
            for key, docs in self.location_index.items():
                if ll in key or key in ll:
                    for i in docs:
                        counts[i] = counts.get(i, 0.0) + 0.25
        if not counts:
            return []
        ranked = sorted(counts.items(), key=lambda kv: -kv[1])
        return self._emit(ranked, top_k)

    # -- result mapping --
    def resolve(self, retrieved) -> list[str]:
        """Doc ids of the hits, in rank order."""
        return [r.doc_id for r in retrieved if r.doc_id]


# ── Query rewrite lookup ──────────────────────────────────────────────────
REWRITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "cache", "rewrite")
_REWRITES: dict = {}


def load_rewrites(dataset: str) -> dict:
    """Precomputed LLM rewrites, keyed by query id. Empty when none exist."""
    if dataset not in _REWRITES:
        path = f"{REWRITE_DIR}/{dataset}.json"
        try:
            with open(path, encoding="utf-8") as f:
                _REWRITES[dataset] = json.load(f)
        except (OSError, ValueError):
            _REWRITES[dataset] = {}
    return _REWRITES[dataset]


# A rewrite cache that covers only part of the corpus is not a live lever.
# `expand_query` falls back to the untouched query whenever this query's id is
# missing or its value is empty, so a 28%-covered cache measures the rule on
# 28% of the queries and reports the diluted mean as the rule's effect -- a
# judgement on top of an unmeasured default (R3). The gate is coverage, not
# existence: 1650 of 5803 is as unjudgeable as 0 of 5803, and only a
# file-existence proxy cannot tell them apart.
MIN_REWRITE_COVERAGE = 0.95


def rewrite_coverage(dataset: str, qids) -> tuple[int, int, float]:
    """(covered, asked, fraction) of these query ids with a non-empty rewrite.

    `qids` is the ids actually being evaluated, not the cache's own keys: a
    cache may hold ids from another fold, and those cover nothing here.
    """
    rw = load_rewrites(dataset)
    asked = [str(q) for q in qids]
    covered = sum(1 for q in asked if str(rw.get(q, "")).strip())
    return covered, len(asked), (covered / len(asked) if asked else 0.0)


def write_cache_meta(cache_path: str, kind: str, **fields) -> str:
    """Provenance beside a cache, as JSON. One writer for every cache.

    The `.stamp` sidecar is one pipe-delimited line and `measure.py` checks
    it with `startswith`, so it cannot carry anything but identity. That was
    enough while the only cache was the rewrite one and the only question
    was "which rule". It is not enough now: a rerank cache is the output of
    a TRAINED MODEL, and "which checkpoint, trained on what" decides whether
    a number means anything.

    What goes in is the condition, not a description: the model, the file it
    came from with its size and mtime, how the score was computed, what the
    candidates were, and how much of the fold is covered. A cache whose
    provenance is unknown is a measurement nobody can repeat -- the
    2026-10-22 rewrite cache had exactly that problem (nothing recorded
    which LLM wrote it).
    """
    import datetime as _dt
    # A rerank cache MUST say which dataset's labels its model learned from.
    # R8 is enforced by reading `trained_on.dataset`, so a writer that omits
    # the field disarms the gate silently -- which is what happened on
    # 2026-12-02: `hardneg_cache.py` did not write it, and the epoch-3
    # checkpoint was recorded with NINE admitted cells (100@0.5 +3.10pp) on
    # the fold it had trained on. The gate passed, because the gate only
    # looks at the live cache and that one was flagged. A guard that depends
    # on every writer remembering is not a guard.
    #
    # `None` is a legitimate answer and means "this model never saw our
    # qrels" (a public checkpoint). What is not allowed is silence.
    if kind == "rerank":
        t = fields.get("trained_on")
        if not isinstance(t, dict) or "dataset" not in t:
            raise ValueError(
                f"{cache_path}: a rerank cache must record "
                f"trained_on.dataset (None for a model that never saw our "
                f"qrels). R8 is read from that field; omitting it makes the "
                f"contamination gate pass on a contaminated cache.")
        # WHICH labels, not just whose. `trained_on.dataset` alone makes the
        # check dataset-wide, and that is wrong in both directions. `ft` saw
        # LeCaRDv2 *train* only, so LeCaRDv2 test is clean for it -- the
        # dataset-wide veto threw that estimate away. `hardneg_ep3` saw
        # train+val, so val is dirty for it -- nothing would have caught that,
        # because only `--split train` has been run. Both facts WERE in the
        # sidecars, as prose (`"splits": "train+val"`), which no code reads.
        #
        # So a cache that saw our labels must say which rows: `seen_splits`
        # (fold names) or `seen_query_ids`. Absent on the caches written
        # before this guard, and `cache_seen` answers "unknown" for those --
        # which `measure.py` reads as dataset-wide, the old behaviour. New
        # writers do not get that fallback.
        if t.get("dataset") is not None and not (
                t.get("seen_splits") or t.get("seen_query_ids")):
            raise ValueError(
                f"{cache_path}: this model saw {t['dataset']!r} labels, so "
                f"the cache must declare WHICH rows -- trained_on."
                f"seen_splits (e.g. [\"train\"]) or trained_on."
                f"seen_query_ids. A dataset-wide flag blocks the folds the "
                f"model never saw and misses the folds it did.")
    meta = {"kind": kind,
            "written": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **fields}
    p = cache_path.rsplit(".json", 1)[0] + ".meta.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return p


def file_fingerprint(path: str) -> dict:
    """Size and mtime of a file a cache depends on, or why it is missing."""
    import datetime as _dt
    try:
        st = os.stat(path)
        return {"path": path, "bytes": st.st_size,
                "mtime": _dt.datetime.fromtimestamp(st.st_mtime)
                .strftime("%Y-%m-%d %H:%M")}
    except OSError as e:
        return {"path": path, "error": str(e)}


RERANK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "cache", "rerank")
_RERANK: dict = {}


def load_reranks(dataset: str) -> dict:
    """Cross-encoder scores per query, keyed by query id then doc id.

    The score depends on the (query, document) pair and NOTHING in the
    config, so it caches exactly like the rewrite cache: one pass up front,
    then every `rerank_top_k` the loop wants to try is free. That is what
    keeps the inner loop at zero GPU calls per round, the same property the
    rewrite cache buys for the rewrite lever.
    """
    if dataset not in _RERANK:
        try:
            with open(f"{RERANK_DIR}/{dataset}.json", encoding="utf-8") as f:
                _RERANK[dataset] = json.load(f)
        except (OSError, ValueError):
            _RERANK[dataset] = {}
    return _RERANK[dataset]


def rerank_coverage(dataset: str, qids) -> tuple[int, int, float]:
    """(covered, asked, fraction) of these query ids with any score."""
    rk = load_reranks(dataset)
    asked = [str(q) for q in qids]
    covered = sum(1 for q in asked if rk.get(q))
    return covered, len(asked), (covered / len(asked) if asked else 0.0)


def apply_rerank(ranked: list, query_row: dict, cfg: RetrievalConfig,
                 dataset: str) -> list:
    """Reorder the top `rerank_top_k` of a FUSED ranking by cached scores.

    Separate from RRF on purpose, because the two cannot do the same work.
    RRF combines ranks: a document's weight is 1/(60+rank), so one deep in
    every view (500th: 4/560 = 0.0071) cannot outrank one that is first in
    any single view (1/61 = 0.0164). It is structurally unable to promote a
    deep candidate. Measured consequence: `keyword_top_k` above 100 is inert
    (JOURNAL 42). A cross-encoder has no such discount -- it reads the pair
    and can move a 900th-ranked document to the top.
    #
    That is where the headroom is. On LeCaRDv2 train the fused top-30 holds
    10.8 of 27.9 gold while depth 1000 holds 23.8, and perfect reordering of
    those candidates scores 0.8760 against the 0.4090 we report.

    Scores absent for a document leave it where it was, BELOW every scored
    one -- a missing score is not evidence of irrelevance, so it must not be
    read as a low score.
    #
    `rerank_alpha` decides how much of the fused order survives. At 1.0 the
    cross-encoder score replaces it outright, which is what every row in
    `rerank_lifts.json` was measured under and therefore the default. Below
    1.0 the fused rank stays as a prior:

        s(d) = (1-a)/(60 + fused_rank) + a/(60 + rerank_rank)

    Two things are worth saying plainly about that form. It helps -- LeCaRDv2
    depth 100 gives +0.0152 train / +0.0130 val at a=0.25 against -0.0475 /
    -0.0611 at a=1.0, and at a<=0.5 the gain GROWS with depth, which is the
    deep-candidate promotion the paragraph above says RRF cannot do. And it
    is no longer a separate stage: weighting by 1/(60+rank) makes the
    reranker a fifth RRF view, so it re-imposes half of the rank discount it
    was brought in to escape. A reranker that needs a<1 to help is one too
    weak to stand on its own, and that is a finding about our checkpoint, not
    a solution.
    """
    k = int(getattr(cfg, "rerank_top_k", 0) or 0)
    if not getattr(cfg, "enable_rerank", False) or k <= 0:
        return ranked
    scores = load_reranks(dataset).get(str(query_row.get("query_id", "")))
    if not scores:
        return ranked
    head, tail = ranked[:k], ranked[k:]
    a = float(getattr(cfg, "rerank_alpha", 1.0) or 0.0)
    if a >= 1.0:
        scored = [d for d in head if str(d) in scores]
        unscored = [d for d in head if str(d) not in scores]
        scored.sort(key=lambda d: -float(scores[str(d)]))
        return scored + unscored + tail
    if a <= 0.0:
        return ranked
    fused = {d: i for i, d in enumerate(head)}
    by_model = sorted(head, key=lambda d: -float(scores.get(str(d), -1e18)))
    model = {d: i for i, d in enumerate(by_model)}
    worst = max(len(head) - 1, 0)
    def _blend(d):
        # An unscored document gets the worst model rank, not a zero score:
        # it keeps the fused term and loses only the reranker's vote.
        m = model[d] if str(d) in scores else worst
        return (1.0 - a) / (60 + fused[d] + 1) + a / (60 + m + 1)
    return sorted(head, key=lambda d: -_blend(d)) + tail


def cache_trained_on(dataset: str, variant: str = "") -> str | None:
    """Which dataset's LABELS this cache's model learned from, or None.

    R8: a lever that learns from labels cannot be judged on the fold it
    learned from. Every other lever in this project is label-free -- a
    config field, a rewriting rule, a bundle -- so "which fold did we
    measure on" was never part of a verdict. A reranker is the first lever
    trained on qrels, and the three admission gates (CI over zero, mean over
    floor, endpoint over theta_0) cannot see contamination: on 2026-12-02 the
    pointwise reranker was ADMITTED on seven settings of the LeCaRDv2 train
    fold it had memorised, while the same checkpoint scored -0.0019 to
    -0.0137 on LeCaRD, which no model had seen.
    """
    suffix = f"__{variant}" if variant else ""
    try:
        with open(f"{RERANK_DIR}/{dataset}{suffix}.meta.json",
                  encoding="utf-8") as f:
            return (json.load(f).get("trained_on") or {}).get("dataset")
    except (OSError, ValueError):
        return None


def cache_seen(dataset: str, variant: str = "") -> dict:
    """이 캐시의 모델이 **어느 행의** 라벨을 봤는가.

    반환 {"dataset": str|None, "splits": list|None, "query_ids": set|None}.
    `splits` 와 `query_ids` 가 둘 다 None 이면 "선언되지 않음" 이고, 호출자는
    그것을 데이터셋 전체로 읽어야 한다(이 가드 이전에 쓰인 캐시의 보수적
    기본값). `dataset` 이 None 이면 우리 qrels 를 본 적이 없다.
    """
    suffix = f"__{variant}" if variant else ""
    try:
        with open(f"{RERANK_DIR}/{dataset}{suffix}.meta.json",
                  encoding="utf-8") as f:
            t = json.load(f).get("trained_on") or {}
    except (OSError, ValueError):
        return {"dataset": None, "splits": None, "query_ids": None}
    if not isinstance(t, dict):
        return {"dataset": None, "splits": None, "query_ids": None}
    qids = t.get("seen_query_ids")
    sp = t.get("seen_splits")
    return {"dataset": t.get("dataset"),
            "splits": list(sp) if isinstance(sp, (list, tuple)) else None,
            "query_ids": {str(x) for x in qids} if isinstance(qids, (list, tuple, set)) else None}


def contaminated_rows(dataset: str, variant: str, split: str,
                      query_ids) -> tuple[bool, str]:
    """(오염인가, 이유). R8 을 **채점할 행 기준** 으로 판정한다.

    순서가 중요하다. 다른 데이터셋을 학습했으면 깨끗하다 -- 오염은 "채점할
    질의의 라벨을 봤는가" 이지 "같은 코퍼스인가" 가 아니다. 같은 데이터셋이면
    선언을 본다: query_ids 가 있으면 교집합, splits 가 있으면 fold 이름,
    둘 다 없으면 데이터셋 전체로 본다.
    """
    seen = cache_seen(dataset, variant)
    if seen["dataset"] is None:
        return (False, "모델이 우리 qrels 를 본 적이 없다")
    if seen["dataset"] != dataset:
        return (False, f"{seen['dataset']} 를 학습했고 {dataset} 를 채점한다")
    if seen["query_ids"] is not None:
        overlap = seen["query_ids"] & {str(q) for q in query_ids}
        if overlap:
            return (True, f"채점할 {len(query_ids)} 행 중 {len(overlap)} 행의 "
                          f"라벨을 봤다")
        return (False, f"{dataset} 를 학습했지만 이 {len(query_ids)} 행과는 "
                       f"겹치지 않는다")
    if seen["splits"] is not None:
        if split in seen["splits"]:
            return (True, f"{dataset} {'+'.join(seen['splits'])} 를 학습했고 "
                          f"{split} 를 채점한다")
        return (False, f"{dataset} {'+'.join(seen['splits'])} 를 학습했고 "
                       f"{split} 는 보지 않았다")
    return (True, f"{dataset} 를 학습했고 어느 fold 인지 선언되지 않았다 "
                  f"-- 데이터셋 전체를 본 것으로 본다")


def cache_stamp(dataset: str, kind: str = "rerank") -> str:
    """The `stamp` field of a cache's sidecar, or "" when there is none.

    A verdict keyed by depth alone is a verdict about WHATEVER checkpoint
    happened to be in the cache when it was measured. Swap the file and the
    refusal silently transfers to a different model -- the same error as
    judging on top of an unmeasured default (R3), one level up: judging on
    top of an unmeasured INPUT. So the stamp enters the key.
    """
    d = {"rerank": RERANK_DIR, "rewrite": REWRITE_DIR}.get(kind, RERANK_DIR)
    try:
        with open(f"{d}/{dataset}.meta.json", encoding="utf-8") as f:
            return str(json.load(f).get("stamp") or "")
    except (OSError, ValueError):
        return ""


# ── Expansion lever: (expand, bm25, in-place) ─────────────────────────────
# The registry's VACANT cell, filled. Terms come from `cache/expand/<ds>.json`
# (registry.EXPAND_RULES, one LLM call per query at cache-build time, zero at
# retrieval time -- the `cache/rewrite` arrangement).
#
# IN-PLACE, not a separate view, and that is a measurement rather than a
# convenience. The cell was DECLARED `view`; measured as a view -- the terms
# alone as their own BM25 candidate list, RRF-fused -- every non-leaking arm
# on all three datasets came out significantly NEGATIVE (JOURNAL 66). A list
# built from 20 terms has no anchor to the case, so it promotes whatever
# document uses that vocabulary most, and RRF gives its rank-1 the same
# 1/(60+1) as the real rank-1. Appending to the query keeps the original as
# the anchor and lets the terms act as a tf reweighting, which is what works.
#
# Appending here reaches BM25 ONLY: the semantic view reads the row text
# (SEMANTIC_USES_ROW_TEXT), so no query transform touches it. That is what
# makes `scorer=bm25` true of this lever rather than merely likely.
EXPAND_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "cache", "expand")
_EXPAND: dict[str, dict] = {}
_EXPAND_TOK: dict[tuple, list] = {}


def load_expansions(dataset: str) -> dict:
    """Cached term lists, by query id. Missing file -> the lever is inert."""
    if dataset not in _EXPAND:
        p = os.path.join(EXPAND_CACHE, f"{dataset}.json")
        try:
            _EXPAND[dataset] = json.load(open(p, encoding="utf-8"))
        except OSError:
            _EXPAND[dataset] = {}
    return _EXPAND[dataset]


def parse_expansion(raw: str) -> list[str]:
    """The model is asked for a JSON array; accept less without inventing.

    Prose or a fence around the array still contains the array. No array at
    all contributes NOTHING -- it is not turned into one long term, which
    would score a sentence as if the rule had asked for one.
    """
    s = (raw or "").strip()
    if not s:
        return []
    i, j = s.find("["), s.rfind("]")
    if i < 0 or j <= i:
        return []
    try:
        arr = json.loads(s[i:j + 1])
    except Exception:                    # noqa: BLE001 -- malformed JSON
        return []
    return [str(x).strip() for x in arr
            if isinstance(x, (str, int, float)) and str(x).strip()]


def expansion_tokens(query_row: dict, cfg_terms: int, dataset: str,
                     index=None) -> list[str]:
    """The corpus tokens this query's expansion contributes.

    Two filters, both load-bearing and both measured:

      not in the query   a piece the query already has adds tf to a term
                         BM25 is already scoring; on COLIEE 48.7% of the
                         model's terms are wholly redundant this way
                         (JOURNAL 67), and counting them would make the
                         lever look like it fired when it did not.
      in the corpus      a token no document contains cannot be matched.

    The model's OWN order is kept. Re-ranking its terms by IDF was measured
    and is worse on the one dataset where the lever works (-0.0059 at m5,
    JOURNAL 67): rare is not the same as useful.
    """
    if cfg_terms <= 0 or index is None:
        return []
    key = (dataset, str(query_row.get("query_id", "")), int(cfg_terms))
    if key in _EXPAND_TOK:
        return _EXPAND_TOK[key]
    terms = parse_expansion(
        load_expansions(dataset).get(str(query_row.get("query_id", ""))))
    qterms = set(index.tokenize(query_row.get("text", "")))
    vocab = index.bm25_vocab()
    out: list[str] = []
    for term in terms[:cfg_terms]:
        out += [p for p in index.tokenize(term)
                if p in vocab and p not in qterms]
    _EXPAND_TOK[key] = out
    return out


def expansion_coverage(dataset: str, qids) -> tuple[int, int, float]:
    """(covered, asked, fraction) of these ids with at least one term.

    Same shape and same reason as `rewrite_coverage`: `qids` is the ids
    being evaluated, not the cache's own keys, because a cache may hold ids
    from another fold and those cover nothing here. The predicate is the
    cache's CONTENT -- a row whose JSON array parsed empty covers nothing,
    and a file-existence proxy would pass it.
    """
    cache = load_expansions(dataset)
    asked = [str(q) for q in qids]
    covered = sum(1 for q in asked if parse_expansion(cache.get(q, "")))
    return covered, len(asked), (covered / len(asked) if asked else 0.0)


def expand_query(text: str, query_row: dict, cfg: RetrievalConfig,
                 dataset: str, index=None) -> str:
    """Append this query's rewrite and/or expansion terms.

    Order matters only for readability: both are appended, and BM25 sums
    over the token list, so concatenation is commutative here.
    """
    if getattr(cfg, "enable_query_rewrite", False):
        rw = load_rewrites(dataset).get(str(query_row.get("query_id", "")))
        if rw:
            text = text + (" " + rw) * max(
                1, int(getattr(cfg, "query_rewrite_repeat", 1)))
    n = int(getattr(cfg, "expand_top_terms", 0) or 0)
    if n > 0:
        toks = expansion_tokens(query_row, n, dataset, index)
        if toks:
            text = text + " " + " ".join(toks)
    return text


_DATE_FMTS = ("%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y/%m/%d", "%Y/%m/%d (%a) %H:%M",
              "%d %B %Y")


def _parse_date(s):
    """Same format list the engine's decay uses, so the two agree on what a
    parseable date is. 94-99% of our corpus dates parse (JOURNAL 42)."""
    if not s:
        return None
    t = str(s).strip().strip("'\"")
    for f in _DATE_FMTS:
        try:
            return _dt.datetime.strptime(t, f)
        except (ValueError, TypeError):
            continue
    return None



# ── Eq. 1 structured prior ────────────────────────────────────────────────
# WHICH `legal_refs` the prior is allowed to read. A query's stored
# `legal_refs` include whatever `query_crime_metadata` derives from the
# annotated `Crime` field (build.build_queries), which is an annotation, not
# something extracted from the question text. G0 measured what that is
# worth: on LeCaRDv2 it is the WHOLE signal (AUC 0.626 full vs 0.519
# text-only), on COLIEE and LEGAR it contributes nothing (0.000 / 0.003),
# because `Crime` there is an area-of-law label and a charge name rather
# than article numbers (JOURNAL 61).
#
# So the default reads the question only. `full` exists to measure the
# annotation's contribution, not to be tuned: it is a leakage arm, and a
# number taken under it is a number about the benchmark's annotation.
PRIOR_REF_SCOPE = os.environ.get("PRIOR_REF_SCOPE", "text_only")
_PRIOR_SCOPES = ("text_only", "full")
if PRIOR_REF_SCOPE not in _PRIOR_SCOPES:
    raise ValueError(f"PRIOR_REF_SCOPE={PRIOR_REF_SCOPE!r} not in {_PRIOR_SCOPES}")

_DOC_REFS: dict = {}
_QUERY_REFS: dict = {}


def doc_prior_refs(dataset: str) -> dict:
    """doc_id -> frozenset(legal_refs), read once per dataset."""
    if dataset not in _DOC_REFS:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "corpus", f"{dataset}_cases.json")
        try:
            with open(path, encoding="utf-8") as f:
                cases = json.load(f)
        except (OSError, ValueError):
            cases = []
        _DOC_REFS[dataset] = {c["doc_id"]: frozenset(c.get("legal_refs") or [])
                              for c in cases if c.get("doc_id")}
    return _DOC_REFS[dataset]


def query_prior_refs(row: dict, dataset: str) -> frozenset:
    """The query-side ref set, under PRIOR_REF_SCOPE, cached per query.

    Computed here rather than at fold load because five loaders build rows
    and a sixth would have to be remembered; cached because evolution
    re-searches the same queries every round and this is a regex pass.
    """
    key = (dataset, row.get("query_id"), PRIOR_REF_SCOPE)
    if key not in _QUERY_REFS:
        full = set(row.get("legal_refs") or [])
        if PRIOR_REF_SCOPE == "text_only":
            cm = LM.query_crime_metadata(row.get("crime") or [],
                                         LM.LANG_OF.get(dataset, "zh"),
                                         dataset) or {}
            full -= set(cm.get("legal_refs") or [])
        _QUERY_REFS[key] = frozenset(full)
    return _QUERY_REFS[key]


def prior_overlap(doc_id: str, row: dict, dataset: str) -> int:
    """|query refs  doc refs|. The quantity g() transforms."""
    return len(query_prior_refs(row, dataset)
               & doc_prior_refs(dataset).get(doc_id, frozenset()))


_REF_IDF: dict = {}


def ref_idf(dataset: str) -> dict:
    """ref -> log(N / df), over the document corpus. Built once.

    Refs the corpus never uses are ABSENT from this map rather than carrying
    a maximal weight. They cannot be matched by any document, so including
    them would only add a per-query handicap to the denominator of g_idf --
    a term that varies by query for no modelled reason. `dict.get(r, 0.0)`
    below therefore drops them from numerator and denominator alike.
    """
    if dataset not in _REF_IDF:
        docs = doc_prior_refs(dataset)
        n = len(docs) or 1
        df: dict = {}
        for refs in docs.values():
            for r in refs:
                df[r] = df.get(r, 0) + 1
        _REF_IDF[dataset] = {r: _math.log(n / c) for r, c in df.items() if c}
    return _REF_IDF[dataset]


def _prior_g_sets(qref: frozenset, dref: frozenset, idf: dict,
                  den: float, shape: str) -> float:
    """g in `score += w * top * g`, from the two ref sets.

    Both shapes land in [0, 1] on purpose: one value of `prior_ref_weight`
    then means the same size of bonus whichever shape is in use, so the
    sweep's lambda axis is comparable across the two.

      bin  -- 1 if the query and the document share any ref.
      idf  -- the share of the query's ref MASS that the document covers.
              This is the thing `bin` cannot say: a match on 형법 제30조
              (in most judgments) and a match on a rare provision are the
              same event to `bin` and are not the same evidence.
    """
    inter = qref & dref
    if not inter:
        return 0.0
    if shape == "bin":
        return 1.0
    if shape == "idf":
        if den <= 0:
            return 0.0
        return sum(idf.get(r, 0.0) for r in inter) / den
    raise ValueError(f"prior_ref_shape={shape!r} not in (bin, idf)")


def prior_signal(row: dict, doc_id: str, dataset: str,
                 shape: str = "bin") -> float:
    """g for one (query, document). The slow, self-contained path.

    `apply_priors` does not call this -- it hoists the per-query work out of
    the document loop -- but the G1 monotonicity check does, and both must
    compute the same number or the check is checking something else.
    """
    qref = query_prior_refs(row, dataset)
    idf = ref_idf(dataset) if shape == "idf" else {}
    den = sum(idf.get(r, 0.0) for r in qref) if shape == "idf" else 0.0
    return _prior_g_sets(qref, doc_prior_refs(dataset).get(doc_id, frozenset()),
                         idf, den, shape)


def apply_priors(hits, cfg: RetrievalConfig, query_row: dict,
                 dataset: str = ""):
    """Paper Eq. 1's `+ λ_r · rec(m)` term, applied AFTER fusion.

    The engine never had it. Its only recency path multiplies per-view
    scores before `_fuse`, and `_fuse`'s rrf branch replaces scores with
    1/(60+rank) -- so that path cannot act under rrf or first_found, which
    is why `time_decay_half_life_days` measured inert (JOURNAL 42). Adding
    the term here, to the fused score, is what the paper describes.

    Two deviations, both forced and both recorded:

    1. **The paper does not give λ_r a scale, and the fusion modes differ by
       two orders of magnitude.** Under rrf a fused score is at most
       1/(60+0) = 0.017; under weighted_sum it is a sum of normalised scores
       and runs to ~2. A fixed λ_r would be invisible in one mode and
       dominant in the other. So λ_r is applied RELATIVE to this query's own
       top fused score: `score += recency_weight * max_score * rec(m)`.
       `recency_weight = 1.0` therefore means "a document of age 0 gets a
       bonus the size of the best relevance score", which is comparable
       across fusion modes and across datasets.
    2. **ι (importance) and ρ (entity reinforcement) are omitted**, because
       both come from the consolidation passes of paper section 3.1 and a
       fixed document corpus runs none of them. Omitted, not approximated.

    rec(m) = exp(-age_days / half_life), the same shape the engine's decay
    uses. A hit with no parseable date keeps its score unchanged rather than
    being treated as infinitely old -- a missing date is missing
    information, not evidence of age.

    **This stays OFF for this task** (`recency_weight = 0.0`, and the field
    is not in the action space). Recency is not a relevance signal here: the
    labels say whether two cases are ALIKE, and a judgment is not more alike
    for being recent. The paper's rubric reaches for recency because LoCoMo
    asks temporal questions over a conversation whose turns are ordered in
    time; our query asks which precedents resemble a fact pattern, and the
    date of the precedent does not enter that judgement.

    It is implemented rather than deleted for two reasons: the term's
    absence was a silent divergence from the paper that had to be named
    (JOURNAL 45), and a practitioner's version of this task might well want
    recency -- a statute amended after a judgment can make it bad law. That
    is a different objective from the one these benchmarks score, and if it
    is ever adopted the lever is here and its scale is documented.
    """
    hl = cfg.time_decay_half_life_days
    w_rec = getattr(cfg, "recency_weight", 0.0) or 0.0
    w_ref = getattr(cfg, "prior_ref_weight", 0.0) or 0.0
    rec_on = bool(hl and hl > 0 and w_rec)
    # LOAD-BEARING. `hits` is not guaranteed to arrive sorted by score (the
    # rrf branch writes rank contributions, the party-strip union appends),
    # so falling through to the sort below with every weight at zero would
    # reorder a configuration that is switched OFF. G1(a) is this line.
    if not rec_on and not w_ref:
        return hits
    # ONE snapshot, shared by both terms. Taking `top` again after the
    # recency term would compound the two in whichever order they run.
    top = max((h.score for h in hits), default=0.0)
    if top <= 0:
        return hits
    if rec_on:
        ref = _parse_date(query_row.get("timestamp")) or _dt.datetime.now()
        scale = w_rec * top
        for h in hits:
            ts = _parse_date(h.timestamp)
            if ts is None:
                continue
            age = max(0.0, (ref - ts).total_seconds() / 86400.0)
            h.score += scale * _math.exp(-age / hl)
    if w_ref:
        qref = query_prior_refs(query_row, dataset)
        if qref:
            drefs = doc_prior_refs(dataset)
            shape = getattr(cfg, "prior_ref_shape", "bin")
            # Per-query work, hoisted out of the document loop: the idf map
            # is per dataset and the denominator is per query.
            idf = ref_idf(dataset) if shape == "idf" else {}
            den = sum(idf.get(r, 0.0) for r in qref) if shape == "idf" else 0.0
            scale = w_ref * top
            for h in hits:
                g = _prior_g_sets(qref, drefs.get(h.doc_id, frozenset()),
                                  idf, den, shape)
                if g:
                    h.score += scale * g
    # Stable sort: hits that tie keep the fused order they arrived in.
    return sorted(hits, key=lambda h: -h.score)


def resolve_config(config: RetrievalConfig, category) -> RetrievalConfig:
    """Apply this query's per-class override and clear the map.

    Clearing the map matters: the engine resolves overrides again from the
    same field, and applying them twice on top of an already-flattened config
    would be a silent no-op at best and wrong when a later recipe edits one
    of the overridden fields.
    """
    ov = (config.per_category_overrides or {}).get(category) \
        or (config.per_category_overrides or {}).get(str(category))
    cfg = replace(config, **{k: v for k, v in ov.items()
                             if hasattr(config, k)}) if ov else config
    if cfg.per_category_overrides:
        cfg = replace(cfg, per_category_overrides={})
    # The party-strip view's semantic half is OFF while the semantic view reads the
    # row text (SEMANTIC_USES_ROW_TEXT). Redirecting it to the row would make it
    # ask for the SAME vector as the main semantic view, and `_fuse` would then
    # count that one ranking twice -- the swap view would stop being a second
    # opinion and become a weight multiplier on the first.
    #
    # The settled reason is not that one, though, and not the missing
    # vectors either (182/182 on LeCaRDv2 returned nothing, which is why
    # `entity_swap_semantic_k` measured inert in two places and why section
    # 42 was wrong to call those two measurements independent evidence).
    #
    # It is that DELETION IS A LEXICAL ACT. BM25 gives a rare token its own
    # weight, so a shared place name lifts an unrelated case; an embedding
    # represents the sentence, and a name shifts it slightly instead of
    # dominating it. So the views divide by what they are for:
    #
    #   BM25         <- the query as written          (lexical)
    #   party-strip  <- parties + orgs + places cut   (lexical)
    #   semantic     <- the query as written, always  (meaning)
    #   metadata     <- legal_refs                    (structure)
    #
    # party-strip is the lexical twin of BM25, so it has no semantic half to
    # precompute vectors for. The pin is what the design says, not a
    # leftover.
    #
    # Pinned here rather than removed from RetrievalConfig: the field belongs
    # to the engine's dataclass, and `cfg.entity_swap_semantic_k` is read by
    # vendored code we do not fork. It is not in the action space, so nothing
    # proposes it.
    if SEMANTIC_USES_ROW_TEXT and cfg.entity_swap_semantic_k:
        cfg = replace(cfg, entity_swap_semantic_k=0)
    return cfg


# Retrieval budget. Every comparison in this project is really a comparison
# of COST: a manual grid and the evolution loop can reach similar numbers,
# and the only claim the loop can make is reaching them while touching less
# of the space -- without being told which axes matter. That claim needs a
# counter, and until now nothing recorded one: a sweep's cost sat in its log
# as wall-clock, and a run's cost nowhere at all.
#
# The unit is one (query, config) scoring, because that is what both paths
# spend. A six-value sweep of one axis on four datasets is 24 x n_queries;
# seven rounds with a guard re-score is 14 x n_queries on one dataset. Both
# are counted here, in the one function both paths call.
# Dense-view misses, counted rather than swallowed.
#
# `build_index` loads PRECOMPUTED query vectors keyed by the query TEXT and
# leaves `embedder=None`, so evaluation needs no encoder in memory. The cost
# is that any query whose text differs from the stored one has no vector, and
# `semantic_search` used to return [] for it -- silently.
#
# Two live paths change the text:
#   * `enable_query_rewrite` appends the rewrite, so turning that lever ON
#     ALSO TURNS THE DENSE VIEW OFF. The card's measured +0.88 pp on
#     LeCaRDv2 was a bundle of two changes, one of them invisible.
#   * the party-strip view searches the name-stripped query, which is never
#     in the cache either -- 182/182 on LeCaRDv2. That view has only ever
#     been BM25-only, which is why `entity_swap_semantic_k` measured inert
#     in two independent places (JOURNAL 42).
#
# `inert_report` cannot see this: the lever DID act (the BM25 text changed)
# while a DIFFERENT view went dark. And `view_report` would print the semantic
# view as "on, 0% share", which reads as "the semantic view is useless" -- the
# opposite of the truth. So the miss gets a name and a count, and the prompt
# says what it means.
# The semantic view's input is the ROW's original query text, always.
#
# Two levers transform the query, and both exist for a LEXICAL reason:
# `enable_query_rewrite` was built because "BM25 spends its weight on the
# incidental half" (query_rewrite.py), and party-strip because a name splits
# BM25's score across every case sharing it (section 16). A embedding encoder
# already generalises over surface form, so neither transform has a stated
# purpose for it.
#
# What the transforms DID to the semantic view was turn it off: vectors are
# precomputed per original query text, so a changed text had none and
# `semantic_search` returned nothing (JOURNAL 43). `enable_query_rewrite`
# darkened the main path entirely (40/40 on LeCaRDv2) and party-strip its own
# half (182/182). The rewrite card's measured +0.88 pp was therefore a bundle
# of "expand the BM25 text" and "switch the semantic view off", with the second
# half invisible in its `proposal`.
#
# So the split is made explicit instead: the transforms reach BM25, the semantic
# view reads the row. That costs no encoding, removes the hidden bundle, and
# makes each lever mean what it says.
#
# The settled reason is stronger than cost, though: DELETION IS A LEXICAL
# ACT. BM25 gives a rare token its own weight, so one shared place name
# lifts an unrelated case; an embedding represents the sentence, and a name
# shifts it rather than dominating it. The semantic view is the meaning
# view, so it reads the query as written -- always. party-strip is BM25's
# lexical twin and therefore has no semantic half at all.
#
# Flipping this to False would reopen the question "would a name-free DENSE
# query help?", and would need vectors for the transformed texts. Evidence
# says it is unlikely to pay anyway: gold documents share the query's party
# names (+16/+17 pp vs random) and its place names (+37/+51 pp), so
# removing them is not a generalisation the labels reward (JOURNAL 41).
# `_SEM_MISS` below is what catches the darkness if anyone does flip it.
# BM25 의 (k1, b, epsilon) -- 아무도 고른 적 없는 기본값이다.
#
# rank_bm25 의 기본값 1.5/0.75/0.25 를 그대로 쓰고 있고, 이 벤치마크에서
# 한 번도 측정된 적이 없다. BM25 는 계산의 64% 이고 RRF 의 주 view 이며,
# 판례는 길이 편차가 극단적이므로 길이 정규화 b 가 가장 유망한 미탐색
# 차원이다. 그래도 상수로 둔다 -- 범위를 여는 것은 ① 의 일이고, 넷을
# 일괄로 한 값으로 바꾸면 기본값을 다른 기본값으로 바꾸는 것에 그친다(R3).
# 딕셔너리인 것이 그 설계다: b 는 토큰 길이로 정규화하고, 토큰화가
# 데이터셋마다 다르므로(한국어만 명사 한정, 불용어 746 대 119/149) 한
# 데이터셋의 b 가 다른 데이터셋에서 같은 뜻이 아니다.
BM25_PARAMS: dict[str, tuple[float, float, float]] = {
    "LeCaRD": (1.5, 0.75, 0.25),
    "LeCaRDv2": (1.5, 0.75, 0.25),
    "COLIEE": (1.5, 0.75, 0.25),
    "LEGAR_stricter": (1.5, 0.75, 0.25),
}


def bm25_params(dataset: str) -> dict:
    k1, b, eps = BM25_PARAMS.get(dataset, (1.5, 0.75, 0.25))
    return {"k1": k1, "b": b, "epsilon": eps}


def align_bm25(index, dataset: str) -> str:
    """인덱스가 실제로 들고 있는 (k1,b,epsilon) 을 요청값과 맞춘다.

    k1/b 는 `FastBM25Okapi._build` 에서 **행렬에 구워진다**. 그래서
    파라미터를 어딘가에서 바꿔도 인덱스가 다른 값으로 구워져 있으면
    점수는 옛 값으로 남고, 라운드 기록에는 "새 값을 시도했고 효과 0" 으로
    남는다. `entity_swap_semantic_k` 의 구조적 무효와 같은 모양이고,
    그때는 레버가 안 듣는다고 읽었다.

    맞으면 아무 일도 안 하고, 다르면 rescale 하고(수식이 동일하므로
    새로 빌드한 것과 비트 단위로 같다) 무엇을 했는지 돌려준다. rescale
    할 수 없는 인덱스는 거부한다 -- 조용히 통과시키는 것이 바로 그 결함이다.
    """
    want = bm25_params(dataset)
    got = index.params() if hasattr(index, "params") else {
        "k1": getattr(index, "k1", None), "b": getattr(index, "b", None),
        "epsilon": getattr(index, "epsilon", None)}
    if got == want:
        return "ok"
    if not (hasattr(index, "rescale") and getattr(index, "can_rescale", bool)()):
        raise RuntimeError(
            f"BM25 인덱스가 {got} 로 구워져 있는데 {dataset} 는 {want} 를 "
            f"요청한다. 이 인덱스는 rescale 할 수 없다(원시 tf/doc_lens "
            f"없음). 그대로 쓰면 요청한 값이 적용된 것처럼 보이면서 점수는 "
            f"구워진 값으로 남는다 -- 재색인이 필요하다")
    index.rescale(**want)
    return f"rescaled {got} -> {want}"


# Prefetched semantic top-k, keyed by (embedding matrix, query text).
#
# The semantic view's ranking is a function of (query vector, depth) ALONE:
# no other config field enters it. So one scoring pass over a fold can
# compute every query's top-k in a single batched matmul instead of one
# matmul and one sort per query, and every later round reuses it.
#
# Why it is worth a cache rather than a faster per-query call: profiled on
# LeCaRDv2 train with four GPUs at 100% utilisation from other tenants,
#
#   numpy (CPU)                20.83 ms/query
#   topk_torch one at a time   46.02 ms/query   <- 2.2x SLOWER than numpy
#   topk_torch_batch            0.18 ms/query   <- 118x faster than numpy
#
# and the per-query GPU cost splits as matmul 0.63 / topk 0.44 / mask 0.10
# / query upload 9.96 / device-to-host 40.63 ms. The 40.63 is NOT transfer:
# measured in isolation a 55,192-element copy is 0.040 ms. `.cpu()`
# synchronises, so it absorbs the wait for OUR kernels to be scheduled on a
# saturated GPU. Batching pays that wait once per fold instead of once per
# query, which is why 0.18 ms/query survives the same contention.
_SEMTOPK: dict[tuple, tuple] = {}


def semantic_cache_clear() -> None:
    _SEMTOPK.clear()


def semantic_prefetch(index, queries: list[str], depth: int) -> int:
    """Fill the cache for these queries in one batched call. Returns the
    number of entries added.

    Queries with no precomputed vector are skipped, not invented: a missing
    vector is the `_SEM_MISS` condition and the caller must keep seeing it.
    """
    if index.embeddings is None or not FAST_RESCORE or depth <= 0:
        return 0
    want = []
    for q in queries:
        qq = index.semantic_query(q)
        if (id(index.embeddings), qq) in _SEMTOPK:
            continue
        if index.embedder is None and qq not in index._qvec:
            continue
        want.append(qq)
    if not want:
        return 0
    seen, uniq = set(), []
    for qq in want:
        if qq not in seen:
            seen.add(qq)
            uniq.append(qq)
    import numpy as _np
    try:
        import semantic_gpu as _SG
        qmat = _np.stack([index.encode_query(q) for q in uniq])
        d = min(depth, int(index.embeddings.shape[0]))
        idx, vals = _SG.topk_torch_batch_raw(index.embeddings, qmat, d,
                                             device=SEMANTIC_DEVICE)
    except Exception as e:                                   # noqa: BLE001
        print(f"!! semantic_prefetch failed ({e!r}); per-query path stays",
              flush=True)
        return 0
    for row, qq in enumerate(uniq):
        _SEMTOPK[(id(index.embeddings), qq)] = (idx[row], vals[row], d)
    return len(uniq)


SEMANTIC_USES_ROW_TEXT = True

_SEM_MISS = {"miss": 0, "hit": 0, "sample": None}


def semantic_misses() -> dict:
    return dict(_SEM_MISS)


def reset_semantic_misses() -> None:
    _SEM_MISS.update(miss=0, hit=0, sample=None)


_BUDGET = {"searches": 0}


def budget() -> int:
    """(query, config) scorings since the last reset."""
    return _BUDGET["searches"]


def reset_budget() -> None:
    _BUDGET["searches"] = 0


def search(index: LegalIndex, query_row: dict, config: RetrievalConfig,
           pool=None, category: int | None = None, top_n: int = 100) -> list[str]:
    """Run one query through EvolveMem's retriever and return ranked doc ids.

    Per-class overrides are resolved here, not inside retrieve_multiview,
    because the chapter filter and the query rewrite below need the resolved
    config too. `resolve_config` clears the override map afterwards so the
    engine does not apply it a second time, and the query's real category is
    passed through unchanged.
    """
    _BUDGET["searches"] += 1
    cat = query_row.get("category") if category is None else category
    cfg = resolve_config(config, cat)

    # Forbidden states, as declared data rather than an inline `if`.
    #
    # `recipes.CONSTRAINTS` is half of the third recipe type: a Constraint
    # says which configurations are illegal and which fields to move together
    # to leave them. Refusing here costs no round -- the alternative is to
    # score the state, let elitist revert it, and have the next diagnosis
    # read "tried, rejected" for a config that never should have run
    # (METHODOLOGY 3). The vendor default `fusion_mode='first_found'` is the
    # standing example: silently -0.115, now a refusal.
    for _c in REG.CONSTRAINTS:
        _msg = _c.check(cfg)
        if _msg:
            raise ValueError(f"[{_c.name}] {_msg}")

    # `max_context` truncates the fused ranking BEFORE this function slices it
    # to top_n (multi_retriever.py: `fused[:cfg.max_context]`). When it sits
    # below top_n the scored window is silently short: measured on LeCaRDv2
    # train, 30 and 50 change nothing (we score top-30) while 20 costs
    # -0.0498 and 10 costs -0.1358. The probe that built the action space
    # recorded this field as "measured inert" because it was tested at a
    # value above the scoring depth (JOURNAL 42).
    #
    # It is excluded from the action space, so the LLM cannot lower it -- but
    # nothing stopped a human from setting 90 and nothing would stop a later
    # top_n of 100 from being truncated to it. The only honest state is that
    # the field is not a degree of freedom at all, so it is asserted rather
    # than trusted. Raising top_n above max_context is the likelier mistake
    # of the two, and it fails here instead of returning a short list.
    if getattr(cfg, "max_context", 0) < top_n:
        raise ValueError(
            f"max_context={cfg.max_context} < top_n={top_n}: the fused "
            f"ranking is cut to {cfg.max_context} before this function "
            f"slices it, so the scored window would be short by "
            f"{top_n - cfg.max_context} documents. Raise max_context (it is "
            f"not a tuned dimension -- it must simply not bind) or lower "
            f"top_n.")

    index.set_pool(pool)
    index.set_chapter(query_row.get("legal_class") if cfg.enable_chapter_filter else None)
    text = expand_query(query_row["text"], query_row, cfg, index.dataset,
                        index)
    with query_context(query_row, index.dataset):
        hits = MR.retrieve_multiview(
            index, text, config=cfg, category=cat,
            reference_date=query_row.get("timestamp") or None,
        )
    hits = apply_priors(hits, cfg, query_row, index.dataset)
    # Reranking happens AFTER fusion and BEFORE the top_n slice: the stage
    # exists to pull candidates up from below top_n, so slicing first would
    # remove the only thing it can act on.
    ranked = apply_rerank(index.resolve(hits), query_row, cfg,
                          index.dataset)
    return ranked[:top_n]


# ── Index construction with the semantic view attached ────────────────────
EMB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "embeddings")


def _check_embedding_text(mpath: str, cases: list[dict], dataset: str) -> None:
    """Refuse vectors built from text the corpus no longer holds.

    The count check above passes whenever the number of documents is
    unchanged, which is exactly the case when the INDEXED SECTIONS change
    (Fact -> Fact+Reason+Result). BM25 would then read the full judgment
    while the semantic view scored vectors made from the fact section alone,
    and nothing would say so: the run would simply be worse. The sidecar
    written by build_embeddings records the character count of what was
    encoded, which moves by a factor of three on that change.

    A missing sidecar is a pre-existing embedding file, so it is allowed with
    a warning rather than blocking work -- but it is not silent.
    """
    side = mpath[:-4] + ".meta.json"
    if not os.path.exists(side):
        print(f"[embeddings] {dataset}: no .meta.json beside the vectors; "
              f"cannot verify they were built from the current corpus text",
              flush=True)
        return
    try:
        with open(side, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return
    want = sum(len(_embed_text_len(c)) for c in cases)
    got = int(meta.get("chars", 0))
    if got and abs(want - got) > max(1000, 0.02 * got):
        raise ValueError(
            f"{dataset}: embeddings were built from {got:,} characters but the "
            f"corpus now holds {want:,} ({want / max(1, got):.1f}x). The "
            f"indexed text changed -- re-run build.py embed before using "
            f"the semantic view, or pass semantic=False.")


def _embed_text_len(m: dict) -> str:
    """Same text build_embeddings.embed_text produces, for the char count."""
    parts = [m.get("content", "")]
    ent = m.get("legal_refs") or m.get("entities") or []
    if ent:
        parts.append("Entities: " + ", ".join(str(e) for e in ent[:8]))
    if m.get("topic"):
        parts.append(f"Topic: {m['topic']}")
    return " | ".join(parts)


def build_index(dataset: str, cases: list[dict], queries: list[dict] | None = None,
                semantic: bool = True, emb_tag: str = "m3", **kw) -> LegalIndex:
    """LegalIndex with precomputed bge-m3 vectors when they exist on disk.

    Query vectors are loaded too, so evaluation needs no encoder in memory;
    an unseen query would still require one and is handled by encode_query.
    """
    emb = qmap = None
    if semantic:
        mpath = f"{EMB_DIR}/{dataset}_cases_{emb_tag}.npy"
        if not os.path.exists(mpath):
            # ASKED FOR and MISSING is not the same as not asked for.
            #
            # This used to fall through to `emb = None`, which disables the
            # semantic view and returns an index that scores. On 2026-12-05
            # that produced a published row: LeCaRD's `_Fact` vectors had not
            # been built (OOM, retried at a smaller batch), and the plateau
            # measurement reported theta_0@Fact == plateau@Fact == 0.6683,
            # gap +0.0000 -- which reads as "the loop gains nothing under
            # Fact" when the truth is that its semantic view never ran.
            #
            # The fingerprint check below guards MISMATCHED vectors; nothing
            # guarded absent ones. A caller that can live without the view
            # passes `semantic=False` and says so.
            raise FileNotFoundError(
                f"{dataset}: no `{emb_tag}` document vectors at {mpath}. "
                f"Run `build.py embed --dataset {dataset} --tag {emb_tag}` "
                f"(add `--suffix` for a corpus variant), or pass "
                f"semantic=False if the caller does not need the view -- "
                f"silently dropping it returns an index that still scores.")
        emb = np.load(mpath)
        if len(emb) != len(cases):
            raise ValueError(
                f"{dataset}: {len(emb)} vectors vs {len(cases)} cases — "
                "rebuild embeddings after changing the memory file")
        _check_embedding_text(mpath, cases, dataset)
        qpath = f"{EMB_DIR}/{dataset}_queries_{emb_tag}.npy"
        if queries and os.path.exists(qpath):
            qv = np.load(qpath)
            qmap = {q["text"]: qv[i] for i, q in enumerate(queries)}
    return LegalIndex(cases, dataset, embeddings=emb, query_embeddings=qmap, **kw)
