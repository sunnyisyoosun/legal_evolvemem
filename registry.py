"""The registry: what a lever is, and the three kinds of recipe.

METHODOLOGY 3. One module because the two halves share one invariant -- a
Rule declares the lever coordinate it creates, and that coordinate has to
exist here. Split across two files that invariant was a convention; together
it is a lookup.

Part 1, LEVERS: every retrieval lever, declared by its coordinates. Five
separate-looking faults found on 2026-11-16 -- `fusion_mode` was not an axis,
`first_found` hid in a vendor default, `Recipe.proposal` had the same type as
the diagnosis LLM's `parameter_suggestions`, query-rewrite turned out to be
party-strip by another implementation, and the fusion delta came from a
single slice -- are one defect: nothing declared what a lever IS, so a
non-axis could enter as an axis and the same operation could enter twice.

A lever is a cell of a grid, not a name:

    (input, scorer) + combine

    input   -- what the query is turned into before searching
    scorer  -- what produces the score
    combine -- how the result joins the ranking: a separate candidate list
               fused with the others ("view"), or merged into the query text
               itself ("in-place"). RECORDED, NOT IDENTIFYING: see
               `coordinate()`.

Same (input, scorer) == same lever, whatever it is called and however it is
implemented. A regex and an LLM that both delete party names are ONE lever
(R2); that is how `enable_query_rewrite` and `enable_entity_swap` turned out
to be the same move, which section 5 had already measured (corr +0.524,
Jaccard 0.463) without drawing the conclusion.

Part 2, the recipe types: the vendor's `Recipe` is one dataclass carrying
`proposal: dict`, the same type the diagnosis LLM already emits as
`parameter_suggestions`. Two channels with the same type, the same budget and
the same prompt menu are not two layers. And that one dataclass was being
asked to carry three different jobs:

    (2)  what value a field takes            -> the action space. Stays a dict.
    (3)  which fields have to move TOGETHER  -> Bundle. An edge, not a value.
    (3') how the query is rewritten          -> Rule. Text. No field exists.

The third has no home in RetrievalConfig at all, so it was flattened into the
integer `query_rewrite_repeat` -- and it is exactly what the comparison paper
("When Rules Learn", Tao et al. 2026) evolves: a rewriting rule, seeded with
one human-written rule.

Why the split is in the types and not in a convention: a Bundle that cannot
hold a value cannot hand the loop a dataset's own optimum (JOURNAL 33 found
`0.3`, LeCaRDv2's train optimum, sitting inside a card and pointing the wrong
way for LEGAR). It is not a rule someone has to remember; it is a field that
does not exist.

Admission differs per type, which is why one `admit()` could not serve both:

    Bundle -- 2x2 interaction term != 0. Defined only because a bundle has
              two or more fields to factor.
    Rule   -- the effect itself (paired bootstrap CI lower bound > 0, mean >
              that dataset's measured noise floor, endpoint > theta_0). A
              rule has no fields, so no interaction is definable.

Nothing in part 1 runs during retrieval; it is data, so verify.py can check
the rules mechanically instead of a human re-reading a markdown table.
"""
from __future__ import annotations
from dataclasses import dataclass, field


# ── Coordinate vocabularies ────────────────────────────────────────────────
# Closed sets on purpose. A new value is a claim that the system gained an
# axis, and that claim should be visible in a diff rather than arriving as a
# free-form string.
# There is deliberately no "strip+compress" value. Query-rewrite deletes the
# same spans party-strip deletes and then restates what is left in legal
# terms; giving the pair of operations its own coordinate would let a lever
# escape R2 by naming its side effect, and the compression half has never been
# measured apart from the deletion. It stays `strip` -- colliding, waived and
# printed on every gate run -- until someone measures compression alone.
INPUTS = ("original", "strip", "expand")
# `cross-encoder` is a fourth way to score, not a fourth view: it reads the
# (query, document) pair jointly and produces no candidates of its own.
SCORERS = ("bm25", "embedding", "metadata", "cross-encoder")
# `rerank` is a third way to combine: it reorders a ranking that fusion has
# already produced. `mmr_diversity_weight` belongs to the same layer.
COMBINES = ("view", "in-place", "rerank")

# Lifecycle. `vacant` rows carry no implementation: they are cells of the grid
# that nothing fills, kept here because an empty cell is a finding (the
# expansion row below), not an omission.
# `pending` = implemented in the pipeline, off by default, NOT proposable.
# See PENDING below for why that is a state of its own.
STATUSES = ("active", "retired", "vacant", "pending")


@dataclass(frozen=True)
class Lever:
    name: str
    input: str
    scorer: str
    combine: str
    status: str
    # RetrievalConfig fields this lever OWNS. A field is owned once; see
    # `shares` for the one field two levers read.
    fields: tuple[str, ...] = ()
    # Fields this lever reads but does not own. `weight_semantic` is here for
    # party-strip because multi_retriever.retrieve_multiview hardcodes
    # `"swap": cfg.weight_semantic` -- the strip view has NO weight of its
    # own, so every depth measurement for it (JOURNAL 47) was taken with its
    # weight tied to the semantic view's.
    shares: tuple[str, ...] = ()
    # Non-empty: this lever duplicates another lever's coordinate and we know
    # it. The gate reports it instead of failing, because the resolution is a
    # decision about what the lever should BE, not a typo to fix. An empty
    # waiver on a duplicate coordinate is a hard failure.
    coord_waiver: str = ""
    note: str = ""


LEVERS: tuple[Lever, ...] = (
    Lever(
        name="legal-element expansion", input="expand", scorer="bm25",
        # DECLARED `view` until 2026-12-17, and that declaration was wrong.
        # Measured as a view -- the terms alone as their own BM25 candidate
        # list, RRF-fused -- all 12 non-leaking arms across three datasets
        # came out significantly NEGATIVE (JOURNAL 66/67): LeCaRDv2's LLM arm
        # went +0.0113 -> -0.1292. The oracle arm ROSE under `view`
        # (COLIEE +0.041 -> +0.376), which is not a ceiling but leakage
        # amplification -- a terms-only list built from gold terms is a gold
        # detector. In place it keeps the original query as the anchor and
        # acts as a tf reweighting, and that is the version that works.
        # Which makes this lever and `rewrite` the same shape,
        # (?, bm25, in-place), differing only in the input coordinate -- the
        # shortest true statement of what this lever is.
        combine="in-place",
        status="active",
        fields=("expand_top_terms",),
        # Left PENDING 2026-12-19 after G2. The field is proposable, and
        # what keeps it from being offered where it does not work is the
        # per-dataset drop in legal_evolve (coverage, then
        # `admitted_expansion`), which is the same pair of gates the rewrite
        # and reranking levers get.
        note="Was the registry's EMPTY CELL and its largest finding: both "
             "query-transforming levers DELETE, nothing adds, and BM25 can "
             "only match terms present in the document, so deletion alone "
             "cannot raise recall -- which is why rewrite measures +0.0009 "
             "CI∋0 and why query decomposition (subsets of the query, so "
             "input=strip) is a third instance of the same thing rather than "
             "a counterexample. Filled 2026-12-17 by registry.EXPAND_RULES, "
             "which expands from the query TEXT only: expanding from the "
             "annotated `Crime` field would double-count the metadata lever "
             "and raise the leakage question noted there. G0 found the gap "
             "IS vocabulary (unreached gold covers 0.09 of query IDF mass vs "
             "0.23 reached) and the oracle ceiling is real on all three "
             "(+0.037/+0.041/+0.040 NDCG@30, every cell over 2x floor). PRF "
             "recovers under 13% of it; the LLM arm recovers 30.4% on "
             "LeCaRDv2 (+0.0113) and a measured ZERO on COLIEE (-0.0004) and "
             "LEGAR (-0.00003). Three repairs were measured and all three "
             "failed: separate view, IDF reordering of the terms, and "
             "raising the added IDF mass ratio by tf boost -- COLIEE at "
             "LeCaRDv2's working ratio of 0.376 got WORSE, so mass ratio is "
             "not the explanatory variable. So it is a LeCaRDv2 lever until "
             "something explains the other three, and m5 beat m20 in all 12 "
             "cells (JOURNAL 64-67).",
    ),

    Lever(
        name="keyword", input="original", scorer="bm25", combine="view",
        status="active",
        fields=("keyword_top_k", "weight_keyword"),
        note="theta_0 and the strongest single view in this domain "
             "(LeCaRDv2 test 0.3948 vs semantic 0.2797). Never swept: both "
             "fields sit at 100/1.0 on no evidence (JOURNAL 25).",
    ),
    Lever(
        name="semantic", input="original", scorer="embedding", combine="view",
        status="active",
        fields=("semantic_top_k", "weight_semantic"),
        note="The only consistently positive lever across all four datasets. "
             "Optimal weight spans 0.1~2.0 -- a 20x spread -- which is the "
             "per-dataset value the loop is supposed to reach on its own. "
             "Its input is pinned to the row's original text "
             "(SEMANTIC_USES_ROW_TEXT), so no query transform reaches it.",
    ),
    Lever(
        name="metadata", input="original", scorer="metadata", combine="view",
        status="active",
        fields=("structured_top_k", "weight_structured"),
        note="Scores overlap of `legal_refs`. Harmful alone, contributing as "
             "a complement (JOURNAL 49). NOTE: a query's legal_refs include "
             "the annotated `Crime` field (build_cases.build_queries), not "
             "only terms extracted from the query text -- so this lever reads "
             "an annotation, which is a leakage question nobody has written "
             "down. METHODOLOGY 3.",
    ),
    Lever(
        name="party-strip", input="strip", scorer="bm25", combine="view",
        status="active",
        fields=("enable_entity_swap", "entity_swap_keyword_k"),
        shares=("weight_semantic",),
        note="Deletes person/org/place spans and searches the remainder. "
             "Neutral at depth 100; the earlier 'dead' verdict was taken at "
             "depth 30, an old-corpus leftover (R3, JOURNAL 47).",
    ),
    Lever(
        name="rewrite", input="strip", scorer="bm25", combine="in-place",
        status="active",
        fields=("enable_query_rewrite",),
        coord_waiver=(
            "R2: same deletion as party-strip. query_rewrite.PROMPTS line 1 "
            "is literally the strip list (names, places, plate numbers, "
            "dates, amounts); what remains that party-strip cannot do is the "
            "compression into legal terms, and that has never been measured "
            "apart from the deletion. §5 measured the overlap (corr +0.524, "
            "Jaccard 0.463, 90 queries harmed by both) and kept both levers. "
            "Resolution is a decision, not a fix: either retire this lever, "
            "or move its input coordinate to `expand` by deleting the "
            "deletion instruction from the prompt. Until then the +0.0009 "
            "CI[-0.0021,+0.0037] is a joint measurement, not this lever's."),
        note="Appended to the original query, so with a deletion-style "
             "rewrite it can introduce no term the original lacks: it is a "
             "term-frequency reweighting of a subset. Cached for LeCaRDv2 "
             "only; dropped from the action space elsewhere.",
    ),
    Lever(
        name="cross-encoder rerank", input="original", scorer="cross-encoder",
        combine="rerank",
        status="active",
        # The coordinate below is TRUE ONLY AT `rerank_alpha == 1.0`. Below
        # 1.0 the cross-encoder score is combined as 1/(60+rank) alongside
        # the fused rank, which is this table's `view` combine, not `rerank`
        # -- and every significant cell measured so far is at alpha < 1
        # (LeCaRDv2 depth 100-200: +0.0152/+0.0167 train, +0.0130/+0.0108
        # val; alpha=1 is negative at every depth). A coordinate that is a
        # function of a field value is something this registry cannot
        # express. Nothing is admitted yet, so the declared coordinate still
        # matches the live pipeline; if only the blend survives, this lever
        # moves to `view` and is renamed.
        fields=("enable_rerank", "rerank_top_k", "rerank_alpha"),
        note=("Reorders the FUSED ranking, so it is not a view: it adds no "
              "candidate and its ceiling is the candidate set it is handed. "
              "A separate coordinate because RRF cannot do this work -- its "
              "weight is 1/(60+rank), so a document deep in every view "
              "(500th: 4/560 = 0.0071) cannot outrank one first in any "
              "single view (1/61 = 0.0164); `keyword_top_k` above 100 being "
              "inert is that discount (JOURNAL 42). A cross-encoder has no "
              "such discount. "
              "Scores come from `cache/rerank/<dataset>.json`, which depends "
              "on the (query, document) pair and NOTHING in the config -- so "
              "one pass up front makes every `rerank_top_k` free and the "
              "inner loop keeps its zero GPU calls per round. The model is "
              "trained outside this repo (`train_bert_aux.py`); the engine "
              "reads its output, never loads it. Inert without a cache. "
              "Admission is measured separately (`measure.py rerank` -> "
              "`rerank_lifts.json`): the first checkpoint we tried, trained "
              "on another candidate distribution, measured -0.0238 on our "
              "top-30."),
    ),
)


# Proposable fields that are not levers. They configure the combine stage or
# run after fusion, so they have no (input, scorer) coordinate -- listing them
# here is what lets the gate demand that EVERY proposable field is accounted
# for exactly once. Three of twelve being non-levers is itself worth seeing.
NON_LEVER_FIELDS: dict[str, str] = {
    "fusion_mode": (
        "The combine axis itself, not a lever. Its enum held three different "
        "kinds of operation, so the values were not levels of one axis (R1, "
        "METHODOLOGY 2). `first_found` -- concatenation in a fixed view order "
        "with no sort -- is REMOVED (R7, four places plus the gate). "
        "`*_only` is still accepted and is a separate question from fusion: "
        "it gates which views even RUN, so it belongs to the view-mask axis, "
        "and whether it duplicates a depth-0 mask (R6) is settled by "
        "comparing run files, not by scoring."),
    "enable_chapter_filter": (
        "A candidate-set filter applied before scoring, not a view. Measured "
        "harmful; the default was already False, which JOURNAL 48 "
        "misread as a finding (R3)."),
    "mmr_diversity_weight": (
        "Post-fusion diversity rerank. Operates on the fused ranking, so it "
        "has no scorer of its own. Unexplored."),
}



# 은퇴·공석은 LEVERS 에서 빼서 활성 목록을 읽을 때 섞이지 않게 한다. 다만
# 지우지는 않는다 -- 좌표를 점유해야 R2(좌표 유일성)가 그 칸을 지킨다.
# 비어 있으면 누군가 같은 자리에 새 레버를 넣어도 충돌이 잡히지 않는다.
# `all_levers()` 가 셋을 합쳐 돌려주고 좌표 검사는 그것을 쓴다.
RETIRED: tuple[Lever, ...] = (
    Lever(
        name="strip-semantic", input="strip", scorer="embedding",
        combine="view",
        status="retired",
        note="entity_swap_semantic_k pinned to 0. Retired because the main "
             "semantic view reads the same original text, so this counted one "
             "ranking twice (JOURNAL 44). Second reason found in code on "
             "2026-11-16: the swap view is built as `sw_sem + sw_kw` with no "
             "sort, so under RRF the BM25 half starts at rank "
             "entity_swap_semantic_k -- switching this on silently penalises "
             "the lexical half it exists to serve.",
    ),
)

VACANT: tuple[Lever, ...] = ()
# EMPTY after 2026-12-17. The one cell this tuple ever held is now
# implemented (below), and the registry's largest finding is kept as a note
# on the lever rather than deleted with the tuple.


# Cells that EXIST in the pipeline but are not in the action space. Neither
# active (the loop cannot propose them) nor vacant (the code is there), and
# the distinction is not cosmetic: a field in the vendor dataclass that no
# tuple names is invisible to the drift check, which is exactly the state
# `prior_ref_weight` sat in from JOURNAL 61 until today.
#
# Entry condition: G1 passed -- the field is off by default and provably
# inert when off. Exit condition: G2/G4 measured it on all four datasets and
# it earned a value or an interval. Until then the loop must not see it,
# because every one of these is known to work on SOME datasets and not
# others, and a global knob would hand the loop a value that is wrong on the
# rest.
PENDING: tuple[Lever, ...] = (
    Lever(
        name="Eq. 1 structured prior", input="original",
        # NOT a scorer of its own, and the attempt to give it one is what
        # exposed the duplicate. It reads the query's and the document's
        # `legal_refs` and scores their overlap -- that IS the metadata
        # scorer. And it is applied after fusion and before rerank, which is
        # the declared meaning of `rerank`: it reorders a ranking fusion has
        # already produced. So it lands exactly on the `metadata` lever's
        # coordinate, which is the duplicate G4 was already expected to
        # resolve (JOURNAL 62) rather than a new discovery.
        scorer="metadata", combine="rerank",
        status="pending",
        coord_waiver="Duplicates (original, metadata) with the `metadata` "
                     "lever, knowingly. Both read `legal_refs`; they differ "
                     "only in WHERE the overlap enters -- metadata as a "
                     "fused view, this as an additive post-fusion term. G4 "
                     "decides whether they are one lever with two combines "
                     "or two levers, and that is a decision about what the "
                     "lever should BE, which is the case this waiver exists "
                     "for.",
        note="Implemented since JOURNAL 61 and registered NOWHERE until "
             "today, which is the hole this tuple closes. G0-G2 measured it: "
             "admitted on LEGAR only, as an INTERVAL 0.25-0.5 rather than a "
             "point (precedent rerank_alpha_range). The leakage arm G3 is "
             "dead -- it was already absorbed into G0, which read the "
             "`Crime`-derived refs separately and found the dataset with the "
             "largest leak (LeCaRDv2, AUC 0.626 full vs 0.519 text-only) "
             "admitted nothing while the one that admitted had none "
             "(LEGAR +0.003). G4 -- registering it in the action space with "
             "`prior_ref_shape` in measurement.ENUMS -- is open and "
             "unstarted (JOURNAL 62).",
    ),
)

# field -> owning pending lever. Kept beside PENDING rather than inside the
# Lever type because `fields` means "owned AND proposable" everywhere else
# and overloading it would make the gate's accounting ambiguous.
PENDING_FIELDS: dict[str, str] = {
    "prior_ref_weight": "Eq. 1 structured prior",
    "prior_ref_shape": "Eq. 1 structured prior",
}


def all_levers() -> tuple[Lever, ...]:
    """활성 + 은퇴 + 공석 + 대기. 좌표 불변식은 넷 전부에 걸린다.

    대기 칸도 포함한다 -- 구현된 레버가 좌표 검사 밖에 있으면 R2 가 막으려던
    바로 그 일(같은 칸을 두 레버가 차지하는 것)이 조용히 일어난다.
    """
    return LEVERS + RETIRED + VACANT + PENDING

def coordinate(lever: Lever) -> tuple[str, str]:
    """Identity is (input, scorer). `combine` is recorded, not identifying.

    Two levers that feed the same scorer with the same transformed query
    carry the same information; whether one fuses a separate candidate list
    and the other merges terms into the query is HOW that information enters,
    which is the "implementation is not a coordinate" clause of R2. Including
    `combine` in the identity would have let party-strip (strip, bm25, view)
    and rewrite (strip, bm25, in-place) pass as distinct levers -- the exact
    pair the rule exists to catch.
    """
    return (lever.input, lever.scorer)


def coordinates() -> set[tuple[str, str]]:
    """Every coordinate the registry knows, vacant cells included.

    A Rule (recipes.Rule) declares the coordinate it creates; a rule pointing
    at a cell nobody registered would widen tier (1) without the registry
    recording it, which is the one thing the rule type is allowed to do and
    therefore the one thing that has to stay visible.
    """
    return {coordinate(l) for l in all_levers()}


def active() -> tuple[Lever, ...]:
    return tuple(l for l in LEVERS if l.status == "active")


def owned_fields() -> dict[str, str]:
    """field -> owning lever name, for levers that own fields."""
    out: dict[str, str] = {}
    for l in LEVERS:
        for f in l.fields:
            out[f] = l.name
    return out


# ── (3) Bundle: an edge over fields. No values. ────────────────────────────
@dataclass(frozen=True)
class Bundle:
    name: str
    # Two or more, always: one field is not an edge, and "a card whose
    # proposal is a single field" is something the diagnosis LLM can write
    # itself. JOURNAL 33 removed four cards for being scalar-only and left
    # the boolean-only ones because the criterion was written as "scalar";
    # `len(fields) >= 2` is that criterion with no wording to get wrong.
    fields: frozenset[str]
    rationale: str
    # Predicate over the current config. Unlike the vendor trigger this never
    # sees a proposal, because a Bundle has nothing to propose.
    trigger: Callable[[dict], bool] = lambda cfg: True

    def __post_init__(self):
        if len(self.fields) < 2:
            raise ValueError(
                f"Bundle {self.name!r} has {len(self.fields)} field(s): an "
                f"edge needs two. A single-field move is an action-space "
                f"proposal, not a bundle (METHODOLOGY 3).")


# ── (3) Constraint: a forbidden state. ─────────────────────────────────────
@dataclass(frozen=True)
class Constraint:
    name: str
    forbids: Callable[[object], bool]   # (resolved cfg) -> True when illegal
    message: str                        # why, with the measurement
    repair_hint: str                    # which fields to move together

    def check(self, cfg) -> str:
        """Empty string when legal, else the full refusal text."""
        try:
            bad = bool(self.forbids(cfg))
        except Exception:                # a predicate that cannot evaluate
            return ""                    # is not evidence of an illegal state
        return f"{self.message} {self.repair_hint}" if bad else ""


# ── (3') Rule: a query-rewriting instruction. Text, no fields. ─────────────
@dataclass(frozen=True)
class Rule:
    name: str
    # Per corpus language. The rewrite LLM is prompted in the corpus language
    # for the same reason the diagnosis LLM is (JOURNAL 29).
    text: dict[str, str]
    # The lever coordinate this rule creates, as levers.py spells it. This is
    # the field that makes a Rule different in kind from the other two: a
    # rule can ADD a cell to the registry, which no config field can do. It
    # is also the only legitimate route by which tier (2) widens tier (1),
    # and the gate checks that the coordinate exists.
    coordinate: tuple[str, str]
    rationale: str
    # True for the one rule whose text IS the historical prompt. The rewrite
    # cache on disk was produced by that exact string; assembling a different
    # one while reusing the cache would mean the measured numbers came from a
    # prompt nobody can reconstruct. verify.py asserts the identity.
    legacy: bool = False


# ── Pools ──────────────────────────────────────────────────────────────────
# Migrated from RECIPES_LEGAL (5 hand-written cards) on 2026-11-16.
#
#   lexical_first_light_semantic -> BUNDLE + CONSTRAINT (values 0.3/100 dropped)
#   query_rewrite_append_once    -> RULE (the card switched on a rewrite whose
#                                   actual content is the prompt below)
#   entity_swap_shallow          -> dropped: depth scalar, one field
#   undo_structured_view         -> dropped: one field, the loop can undo it
#   undo_chapter_filter          -> dropped: the default was already False;
#                                   reading its lift as a finding was JOURNAL 48
BUNDLES: tuple[Bundle, ...] = (
    Bundle(
        name="semantic_needs_score_fusion",
        fields=frozenset({"fusion_mode", "semantic_top_k",
                          "weight_semantic"}),
        rationale=(
            "Switching the semantic view on without moving fusion off a "
            "non-scoring mode measured -0.115: under `first_found` the views "
            "are concatenated in a fixed order and the first one fills "
            "max_context. The two fields are not independent, so spending "
            "one step-cap slot on each leaves an intermediate state that "
            "elitist reverts -- which is the whole reason the bundle exists "
            "(METHODOLOGY 3, 'it opens a path, it does not widen the "
            "space'). NOTE: `first_found` is now refused outright, so what "
            "survives here is the weaker dependency between depth and "
            "fusion, and whether that still earns a bundle is the 2x2 this "
            "section specifies. "
            "`weight_semantic` JOINED THE SET on 2026-11-23, because the "
            "2x2 said so: measured on LeCaRD train, fusion alone is "
            "+0.0000, depth alone is +0.0000, and the two together are "
            "-0.1068. The pair is non-additive, but in the wrong direction "
            "-- moving both lands on theta_0's unchosen `weight_semantic` "
            "of 1.0, where semantic scores drown the BM25 ranking. The "
            "rationale had been telling the LLM to set that field in the "
            "same round, in prose; a dependency stated in prose is a "
            "dependency the step cap does not know about."),
        trigger=lambda cfg: int(cfg.get("semantic_top_k") or 0) == 0,
    ),
)

CONSTRAINTS: tuple[Constraint, ...] = (
    Constraint(
        name="no_first_found",
        forbids=lambda cfg: getattr(cfg, "fusion_mode", "") == "first_found",
        message=(
            "fusion_mode='first_found' is not supported in legal retrieval: "
            "multi_retriever._fuse concatenates the views in the fixed order "
            "(semantic, keyword, structured, swap), dedupes and does NOT "
            "sort, and the only cut is fused[:max_context] at the end. So "
            "with semantic_top_k >= max_context the first view takes every "
            "slot and BM25 contributes exactly nothing -- measured on "
            "LeCaRDv2 test, first_found (semantic 100 + BM25 100) scores "
            "0.2797, identical to semantic_only, against keyword_only "
            "0.3948. The fixed order assumes semantic is the strongest view, "
            "true for LoCoMo and backwards here."),
        repair_hint=(
            "Use 'rrf' or 'weighted_sum'. Note that RetrievalConfig's own "
            "default is 'first_found', so a config built without naming the "
            "mode lands here."),
    ),
)

# The seed rule. Its text is the historical query_rewrite.PROMPTS verbatim --
# changing a character would silently decouple cache/rewrite/*.json from the
# prompt that produced it, and the cache is keyed by query id, not by prompt.
#
# Its coordinate is ("strip", "bm25"), which is party-strip's coordinate: this
# rule DELETES (names, places, plate numbers, dates, amounts) and restates
# what is left. That collision is the R2 waiver standing in levers.py, and it
# is why the lever measures +0.0009 CI∋0 -- appended to the original query, a
# deletion-style rewrite introduces no term the original lacks, so it can only
# reweight term frequencies. The cell that is empty is ("expand", "bm25").
SEED_REWRITE = Rule(
    name="strip_normalize",
    coordinate=("strip", "bm25"),
    legacy=True,
    rationale=(
        "The original hand-written rewrite: drop case-specific spans, keep "
        "the conduct and the legal issue, restate in legal terms. Kept as "
        "the seed because 'When Rules Learn' also seeds with one "
        "human-written rule and says a new benchmark should be given an "
        "appropriate one; an empty repository measured 32 proposals and 0 "
        "admissions (JOURNAL 23)."),
    # 2026-12-02: the three languages were ALIGNED. They had diverged four
    # ways -- deletion targets zh 6 / ko 5 / en 4, preservation targets
    # different in each (en alone had `area of law`, zh alone had
    # 情节特征), en prose against two numbered lists, and zh/ko declaring
    # the case CRIMINAL while en stayed neutral (COLIEE is Japanese civil
    # case law, so "criminal" was simply wrong there). Four rule verdicts
    # rested on four different instructions, and the one that passed was the
    # loosest.
    #
    # The aligned text takes the UNION on both sides (6 deletions, 5
    # preservations) and drops the case-type claim. A union is the only
    # choice that privileges no language; picking one language's list would
    # make that language the standard. It is also the conservative direction
    # here, since the admitted arm was the loosest one.
    #
    # Changing this text changes the prompt digest, so caches generated
    # before today keep the old digest and `measure.py rules` refuses to
    # attribute them to this rule. That refusal is the point: the old rows
    # are not measurements of this prompt.
    text={
        "zh": """你是法律检索助手。下面是一份案件的事实描述。

请改写成一个用于检索相似判例的查询，要求：
1. 删除所有当事人姓名、地名、车牌号、身份证号、具体日期和具体金额数字
2. 保留犯罪手段、行为方式、情节特征、法律领域、法律争点
3. 用简洁的法律术语表述，不要叙事

事实描述：
{text}

只输出改写后的查询，不要解释。""",
        "ko": """다음은 사건의 사실관계입니다.

유사 판례 검색용 질의로 바꾸세요:
1. 당사자 이름, 지명, 차량번호, 신분증·주민등록번호, 구체적 날짜, 구체적 금액은 모두 제거
2. 행위 수법, 행위 유형, 정상(가중·감경) 요소, 법률 영역, 법적 쟁점은 유지
3. 서사가 아닌 간결한 법률 용어로

사실관계:
{text}

변환된 질의만 출력하세요.""",
        "en": """Below are the facts of a case.

Rewrite them into a query for retrieving similar cases:
1. Remove every party name, place name, vehicle registration number,
   identity or registration number, specific date and specific amount
2. Keep the conduct and its method, the manner of the act, the aggravating
   and mitigating circumstances, the area of law, and the legal issues
3. Use concise legal terms, not narrative

Case facts:
{text}

Output only the rewritten query.""",
    },
)

RULES: tuple[Rule, ...] = (SEED_REWRITE,)


# ── The expansion pool, SEPARATE FROM `RULES` ON PURPOSE ───────────────────
#
# `assemble_rewrite_prompt` returns the historical constant only while
# `RULES` holds exactly one rule AND that rule is `legacy`. Appending the
# expansion rule to `RULES` would flip it to the skeleton branch, change the
# prompt digest, and make all four `cache/rewrite/*.json` unattributable --
# `verify.py` asserts that identity and would fail. The caches on disk were
# produced by a string that would no longer exist.
#
# The separation is not only mechanical. These two rules do not produce the
# same KIND of output: SEED_REWRITE returns a rewritten query, this returns
# a LIST OF TERMS. A pool is a set of instructions assembled into one
# prompt; instructions whose outputs have different types cannot be
# assembled into one prompt.
#
# And they occupy different registry cells, which is the whole point:
# SEED_REWRITE is `(strip, bm25)` and carries a coord_waiver for colliding
# with party-strip. This one is `(expand, bm25)` -- the VACANT cell -- and
# it is what that waiver's own text says the resolution looks like:
# "move its input coordinate to `expand` by deleting the deletion
# instruction from the prompt."
#
# SO THE PROMPT MUST NOT DELETE ANYTHING. If it strips names or dates it is
# back in party-strip's cell and R2 fires. The original query is kept whole
# and terms are ADDED to it; that is also what G0(b)/G0(c) measured, so the
# three arms stay on one axis.
#
# Measured before this rule existed (JOURNAL 64, 65): with terms taken from
# the gold documents the ceiling is NDCG@30 +0.037~+0.041 over a
# no-new-terms control on three datasets; with terms taken from the top of
# the original run (PRF) only 13.2% of that is recovered on LeCaRDv2 and
# nothing on COLIEE or LEGAR. The query text is the only source left
# between those two, and this rule is it.
LEGAL_ELEMENT_EXPAND = Rule(
    name="legal_element_expand",
    coordinate=("expand", "bm25"),
    rationale=(
        "Fills the VACANT cell. Both existing query transforms DELETE, and "
        "BM25 cannot match a term the document does not contain, so "
        "deletion cannot raise recall -- measured: party-strip neutral, "
        "rewrite +0.0009 CI∋0, decomposition negative. JOURNAL 64 showed "
        "the residual miss IS lexical and that RRF union recovers it when "
        "the terms are supplied. This rule supplies them from the query "
        "text, which is the only non-leaking source."),
    text={
        "zh": """下面是一份案件的事实描述。

请列出用于检索相似判例的补充检索词，要求：
1. 识别事实中在法律上有争议的问题和应当适用的法理
2. 用裁判文书中的规范法律术语表述每一个争点，即使原文没有出现该表述
3. 只写简短名词短语，最多20个，按重要性排序

事实描述：
{text}

只输出 JSON 字符串数组，例如 ["术语1", "术语2"]，不要解释。""",
        "ko": """다음은 사건의 사실관계입니다.

유사 판례 검색에 보탤 검색어를 나열하세요:
1. 사실관계에서 법적으로 다투어지는 쟁점과 적용될 법리를 식별합니다
2. 각 쟁점을 판결문에 쓰이는 규범적 법률 용어로 적습니다, 원문에 그 표현이 없어도 됩니다
3. 짧은 명사구만, 최대 20개, 중요한 순서대로

사실관계:
{text}

JSON 문자열 배열만 출력하세요. 예: ["용어1", "용어2"]. 설명하지 마세요.""",
        "en": """Below are the facts of a case.

List additional search terms for retrieving similar cases:
1. Identify the legally contested issues in the facts and the doctrines
   that would apply
2. State each issue in the normative legal terminology a judgment would
   use, even where the facts do not contain that wording
3. Short noun phrases only, at most 20, most important first

Case facts:
{text}

Output only a JSON array of strings, e.g. ["term1", "term2"]. No
explanation.""",
    },
)

EXPAND_RULES: tuple[Rule, ...] = (LEGAL_ELEMENT_EXPAND,)


def assemble_expand_prompt(lang: str,
                           rules: tuple[Rule, ...] = EXPAND_RULES) -> str:
    """The prompt the expansion LLM receives.

    Single-rule pools render as that rule's text, so the first cache is
    attributable to one named rule. A multi-rule pool renders as a skeleton,
    the same shape `assemble_rewrite_prompt` uses -- and, as there, changing
    the pool changes the digest and the old cache stops being a measurement
    of the new pool.
    """
    if len(rules) == 1:
        return rules[0].text[lang]
    head = {
        "zh": "你是法律检索助手。请按下列规则，从事实描述中提取补充检索词。",
        "ko": "다음 사실관계에서 아래 규칙에 따라 보탤 검색어를 뽑으세요.",
        "en": "Extract additional search terms from the case facts below, "
              "following every rule.",
    }[lang]
    tail = {
        "zh": "事实描述：\n{text}\n\n只输出 JSON 字符串数组。",
        "ko": "사실관계:\n{text}\n\nJSON 문자열 배열만 출력하세요.",
        "en": "Case facts:\n{text}\n\nOutput only a JSON array of strings.",
    }[lang]
    body = "\n".join(f"{i}. {r.text[lang]}" for i, r in enumerate(rules, 1))
    return f"{head}\n\n{body}\n\n{tail}"


def check_rule_texts(rules=None) -> None:
    """Raise unless a Rule says the same thing in all three languages.

    The three strings are INDEPENDENT entries in `Rule.text`, which is how
    they drifted apart: by 2026-12-02 `strip_normalize` deleted 6 kinds of
    span in zh, 5 in ko and 4 in en, preserved different things in each, was
    prose in en against numbered lists elsewhere, and asserted the case was
    CRIMINAL in zh and ko -- wrong for COLIEE, which is Japanese civil case
    law. Four rule verdicts rested on four different instructions and the
    one that passed was the loosest.

    Aligning them fixed that instance. Nothing stopped the next one: edit a
    single language and the texts diverge again, silently, because each
    dataset only ever sees one of them. `diagnosis_prompts.check_blocks()`
    guards the runtime blocks this way already; rule texts had no equivalent.

    What is compared is structure, not wording -- a translation is supposed
    to differ. Item count, because that is what "delete 6 things" versus
    "delete 4 things" was. The `{text}` placeholder, because a rule without
    it silently drops the query. And the declared case type, because naming
    one is a claim about the corpus that only some corpora satisfy.
    """
    import re as _re
    rules = RULES if rules is None else rules
    langs = ("zh", "ko", "en")
    # Case-type words that a charge-neutral rule must not contain. A rule
    # that names one is making a claim about every dataset it is used on.
    CASE_TYPE = ("刑事", "형사", "criminal", "民事", "민사", "civil")
    bad = []
    for r in rules:
        missing = [lg for lg in langs if not str(r.text.get(lg, "")).strip()]
        if missing:
            bad.append(f"{r.name}: missing {missing}")
            continue
        for lg in langs:
            if "{text}" not in r.text[lg]:
                bad.append(f"{r.name}/{lg}: no {{text}} placeholder -- the "
                           f"query would never reach the model")
        # Numbered items: "1." / "2." at a line start in any script.
        items = {lg: len(_re.findall(r"(?m)^\s*\d+[.)]", r.text[lg]))
                 for lg in langs}
        if len(set(items.values())) > 1:
            bad.append(f"{r.name}: numbered items differ {items} -- one "
                       f"language is instructing for more or fewer things")
        named = {lg: [w for w in CASE_TYPE if w in r.text[lg]] for lg in langs}
        if any(named.values()):
            bad.append(f"{r.name}: names a case type {named}. COLIEE is "
                       f"civil and LeCaRD is criminal; a rule used on both "
                       f"cannot assert either")
    if bad:
        raise ValueError("rule texts are not aligned:\n  " + "\n  ".join(bad))


def assemble_rewrite_prompt(lang: str, rules: tuple[Rule, ...] = RULES) -> str:
    """The prompt the rewrite LLM receives, built from the rule pool.

    One legacy rule renders byte-identically to the historical constant, so
    an existing cache stays attributable. Any other pool renders as a
    skeleton plus numbered rules.
    """
    if len(rules) == 1 and rules[0].legacy:
        return rules[0].text[lang]
    head = {
        "zh": "你是法律检索助手。请按下列规则改写事实描述，用于检索相似判例。",
        "ko": "다음 사실관계를 아래 규칙에 따라 유사 판례 검색용 질의로 바꾸세요.",
        "en": "Rewrite the case facts below into a query for retrieving "
              "similar cases, following every rule.",
    }[lang]
    tail = {
        "zh": "事实描述：\n{text}\n\n只输出改写后的查询，不要解释。",
        "ko": "사실관계:\n{text}\n\n변환된 질의만 출력하세요.",
        "en": "Case facts:\n{text}\n\nOutput only the rewritten query.",
    }[lang]
    body = "\n".join(
        f"{i}. {r.text[lang]}" for i, r in enumerate(rules, 1))
    return f"{head}\n\n{body}\n\n{tail}"


BUNDLE_WIRING = ("wired: --recipes bundles installs shims; "
                 "LegalEvolutionEngine widens the cap by the bundle fields "
                 "the LLM proposed")


# ── Reaching the loop ──────────────────────────────────────────────────────
# A Bundle cannot be handed to the vendor engine as a `Recipe`: `proposal` is
# exactly the values a Bundle refuses to carry. What it CAN use is the one
# property of that path we want -- the engine already treats an invoked
# recipe's fields as exempt from the per-round step cap.
#
# So a Bundle enters as a SHIM: a vendor Recipe with `proposal={}`. The
# engine then resolves the name (so we learn which bundle the LLM chose) and
# merges nothing (so no value is injected). The cap widening is done on our
# side, in LegalEvolutionEngine, because the vendor would otherwise charge a
# whole slot for a recipe that set nothing.
#
# `_already_rejected({})` returns False by construction -- it short-circuits
# on an empty scalar set -- which is the right semantics: a bundle is not a
# move, so it cannot have been tried and rejected.
def bundle_by_name(name: str | None) -> Bundle | None:
    if not name:
        return None
    for b in BUNDLES:
        if b.name == name:
            return b
    return None


def as_vendor_shims(bundles: tuple[Bundle, ...] = BUNDLES) -> list:
    """Vendor `Recipe` objects that carry a Bundle's name and nothing else."""
    from evolvemem.evolution_cookbook import Recipe
    out = []
    for b in bundles:
        out.append(Recipe(
            name=b.name,
            description=(
                "BUNDLE. This card sets nothing. Invoking it lets you change "
                "the fields it names in the SAME round without each one "
                "costing a step-cap slot, because they are not independent: "
                + b.rationale + " Fields: " + ", ".join(sorted(b.fields))
                + ". You choose every value yourself."),
            # The vendor trigger signature is (report_fields, config, history);
            # a Bundle's own predicate reads the config alone, because an edge
            # between fields does not depend on this round's failures.
            trigger=(lambda rf, cfg, hist, _b=b: _b.trigger(cfg)),
            proposal={},
            benchmark="legal_retrieval",
        ))
    return out
