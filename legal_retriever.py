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
    if "jieba" in tok.__code__.co_freevars:
        return "jieba"
    for c in tok.__closure__ or ():
        t = type(c.cell_contents)
        if t is not set:
            return f"{t.__module__}.{t.__name__}"
    return "unknown"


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
FAST_RESCORE = os.environ.get("FAST_RESCORE", "1") == "1"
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

        # Documents grouped by the penal-code chapter they belong to, for the
        # taxonomy filter. Built once; a query restricts to its own chapter.
        from legal_taxonomy import doc_chapter
        self.doc_chapter = [doc_chapter(m, dataset) for m in cases]
        self.chapter_docs: dict[str, set[int]] = {}
        for i, ch in enumerate(self.doc_chapter):
            self.chapter_docs.setdefault(ch, set()).add(i)

        # Rebuild BM25 over properly tokenised content. Tokenising is by far
        # the slowest step (spaCy over the full COLIEE corpus takes ~14 min),
        # so the token lists are cached against a digest of the inputs.
        self.bm25_corpus = self._tokenised_corpus(use_cache)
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
        path = os.path.join(self.CACHE_DIR, f"{self.dataset}_{h.hexdigest()[:12]}.pkl")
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

    def set_chapter(self, chapter: str | None) -> None:
        """Further restrict to one taxonomy class.

        Falls back to the unrestricted set when the class is unknown or has no
        documents, so a query the taxonomy cannot place is still answered.
        """
        docs = self.chapter_docs.get(chapter) if chapter else None
        if not docs:
            self._mask = self._pool_mask
            return
        self._mask = docs if self._pool_mask is None else (docs & self._pool_mask)
        if not self._mask:
            self._mask = self._pool_mask

    def _emit(self, pairs, top_k):
        if self._mask is not None:
            pairs = [(i, s) for i, s in pairs if i in self._mask]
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
            depth0 = (top_k if self._mask is None
                      else max(top_k * 20, 2000))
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
                depth0 = (top_k if self._mask is None
                          else max(top_k * 20, 2000))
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
        depth = top_k if self._mask is None else max(top_k * 20, 2000)
        order = np.argsort(-scores)[:depth]
        return self._emit([(int(i), float(scores[i])) for i in order
                           if scores[i] > 0.05], top_k)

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


def expand_query(text: str, query_row: dict, cfg: RetrievalConfig,
                 dataset: str) -> str:
    """Append this query's rewrite when the dimension is on and one exists."""
    if not getattr(cfg, "enable_query_rewrite", False):
        return text
    rw = load_rewrites(dataset).get(str(query_row.get("query_id", "")))
    if not rw:
        return text
    return text + (" " + rw) * max(1, int(getattr(cfg, "query_rewrite_repeat", 1)))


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


def apply_recency(hits, cfg: RetrievalConfig, query_row: dict):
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
    if not hl or hl <= 0 or not getattr(cfg, "recency_weight", 0.0):
        return hits
    ref = _parse_date(query_row.get("timestamp")) or _dt.datetime.now()
    top = max((h.score for h in hits), default=0.0)
    if top <= 0:
        return hits
    scale = cfg.recency_weight * top
    for h in hits:
        ts = _parse_date(h.timestamp)
        if ts is None:
            continue
        age = max(0.0, (ref - ts).total_seconds() / 86400.0)
        h.score += scale * _math.exp(-age / hl)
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
    text = expand_query(query_row["text"], query_row, cfg, index.dataset)
    with query_context(query_row, index.dataset):
        hits = MR.retrieve_multiview(
            index, text, config=cfg, category=cat,
            reference_date=query_row.get("timestamp") or None,
        )
    hits = apply_recency(hits, cfg, query_row)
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
