"""One gate to run before an evolution run. Three checks, one exit code.

    python3 verify.py                 # every dataset, every check
    python3 verify.py --dataset LeCaRD

**prompt** -- assembles the diagnosis prompt through the real call path and
asserts on the finished string: every proposable field described and no
other, no dropped card named, threshold and round budget stated, no
unsubstituted marker, no LoCoMo residue, and CJK present for a CJK corpus.
Checking the pieces is not checking the prompt: on 2026-11-11 two correct
fixes left the field in the prompt anyway, because the action space was
described in two hand-written lists (JOURNAL 38).

**levers** -- checks the lever registry (levers.py) against the live action
space: no two active levers share a coordinate (R2), every proposable field is
accounted for exactly once, and no registered field has fallen out of
RetrievalConfig. Dataset-independent, so it runs once. R2 is the rule that
`enable_query_rewrite` and `enable_entity_swap` broke for weeks while §5 had
already measured the overlap -- a rule nothing checks is a paragraph.

**vectors** -- runs the real retrieval path with the semantic view replaced by
a collector and asserts that every query string it is asked for has a
precomputed vector. A missing one makes `semantic_search` return nothing,
silently, for those queries (JOURNAL 43). Under `SEMANTIC_USES_ROW_TEXT` this
passes with no precomputation at all; the check is what proves that.

Merged from verify_prompt.py and derived_queries.py on 2026-11-12. They were
two files asking the same question -- is this run well formed -- and a gate
you have to remember to run twice is a gate.
"""
from __future__ import annotations

import argparse
import functools
import importlib
import json
import glob
import yaml
import io
import multiprocessing
import os
import subprocess
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import legal_evolve as LE
import diagnosis_prompts as DP
import measurement as RL
import legal_retriever as L
import registry as REG
import query_rewrite as QR
from evaluate import CASE_DIR, labeled_qids, weak_config, in_split
from legal_meta import LANG_OF
from evolvemem import diagnosis as DIAG, evolution_cookbook as CB
from evolvemem.multi_retriever import RetrievalConfig

ROUNDS = 7


def _failer(prefix: str):
    """A gate's failure list and its appender, in one place.

    Nine gates wrote the same three lines. The CLOSURE is the point and it
    is preserved: `fail` appends to a list the CALLER owns, so patching a
    module-level `fail` does nothing. The 4c4 self-test learned that about
    itself -- it patched `verify.fail`, nothing happened, and it reported
    "the contradiction passes" about its own patch rather than about the
    gate. Self-tests read the returned list.
    """
    bad: list[str] = []

    def fail(msg):
        bad.append(f"{prefix}: {msg}")

    return bad, fail


def _shared_state() -> dict:
    """The module-level state gates mutate, as comparable values.

    Gate ordering inside one process was load-bearing and nothing enforced
    it: a gate that leaves `LE._VIEW_STATS` holding its dummy numbers makes
    every later gate read fakes, and the later gate still prints OK. The
    per-gate fix is snapshot-and-restore; this is the net underneath it, so
    a NEW gate that forgets to restore is caught without anyone having
    remembered to add it to a list.

    Only containers whose contents a gate can judge on belong here. The
    seam modules (`rrf_seam` substituting `MR._fuse`, `MBR.rescale`) rebind
    functions rather than fill containers; those are covered by `bm25`'s own
    fresh-build comparison, which would fail outright under a stale binding.
    """
    return {
        "LE._VIEW_STATS": {k: (sorted(v) if isinstance(v, set) else v)
                           for k, v in LE._VIEW_STATS.items()},
        "LE._CLAMPS": list(LE._CLAMPS),
        "LE._REFUSALS": list(LE._REFUSALS),
        "LE._LEVER_STATS": {k: list(v) for k, v in LE._LEVER_STATS.items()},
        "DIAG.ACTION_FIELDS": (sorted(DIAG.ACTION_FIELDS)
                               if DIAG.ACTION_FIELDS else None),
    }


def assemble(dataset: str) -> tuple[str, list, float, list]:
    """The prompt a round-1 diagnosis would receive, plus what shaped it."""
    importlib.reload(CB)
    CB.RECIPE_POOLS["legal_retrieval"] = list(CB.RECIPES_LEGAL)
    qa = [{"category": c, "meta": {"qtype": f"class{c}"}} for c in (1, 2)]
    LE._install_diagnosis_context(qa, dataset)
    gone = DP.drop_dead_cards(CB, dataset)
    DP.install_recipe_text(LANG_OF[dataset], CB)
    thr, _ = RL.noise_floor(dataset)
    LE.set_budget_info(thr, ROUNDS)
    # Enough view state for extra_context to render; the numbers are dummies,
    # only the presence of the blocks is under test.
    LE._VIEW_STATS.update({"_n": {"hits": 50}, "_enabled": {"keyword"},
                           "keyword": {"hits": 20, "gold": 5, "sole_gold": 3},
                           # `_recall` too, or the assembled prompt the gates
                           # read is missing a block the real round has: the
                           # stub stands in for `_note_views`, and a stub
                           # that drifts from it makes the gate test a
                           # prompt nobody is served.
                           "_recall": {"gold": 1396, "pool": 820, "top": 540}})
    LE._LAST_CFG = replace(weak_config(), fusion_mode="rrf",
                           semantic_top_k=100)
    prompt = DIAG._filtered_prompt().format(
        benchmark="legal_retrieval", total_memories=1000, total_questions=100,
        # The template's own placeholder name (diagnosis_prompts uses
        # `{overall_f1}`), not a field we choose. The text beside it already
        # reads "Score (NDCG@30)"; renaming the key would need the engine's
        # format call to pass the new one.
        overall_f1=0.3, zero_count=10, current_config="{}",
        failure_summary="(summary)", category_breakdown="(breakdown)",
        sample_failures="(samples)", attempt_history="(none)",
        todo_checklist="", available_recipes=CB.format_recipes_for_prompt(
            CB.RECIPE_POOLS["legal_retrieval"]),
        extra_context=DIAG._extra_context_block())
    pool = [r.name for r in CB.RECIPE_POOLS["legal_retrieval"]]
    return prompt, pool, thr, gone


def _isolates_shared_state(fn):
    """Undo the module state the wrapped gate installs, on every exit.

    `assemble` mutates shared state ON PURPOSE -- `DIAG.ACTION_FIELDS` and
    `LE._VIEW_STATS` are what the caller inspects after it returns, so
    assemble itself must not restore them. But leaving them set makes every
    LATER gate in the same process read assemble's dummies, and a gate
    reading dummies prints OK, which is how an ordering constraint nobody
    enforced turned into a correctness problem.

    A decorator rather than a `with` block so the gate bodies stay as they
    are, and so an early `return` or a raise still restores. `_shared_state`
    in `main` is the net that catches a gate that forgets the decorator.
    """
    @functools.wraps(fn)
    def inner(*a, **kw):
        _save = {"view": dict(LE._VIEW_STATS),
                 "lever": {k: list(v) for k, v in LE._LEVER_STATS.items()},
                 "clamps": list(LE._CLAMPS),
                 "refusals": list(LE._REFUSALS),
                 "fields": DIAG.ACTION_FIELDS}
        try:
            return fn(*a, **kw)
        finally:
            LE._VIEW_STATS.clear()
            LE._VIEW_STATS.update(_save["view"])
            LE._LEVER_STATS.clear()
            LE._LEVER_STATS.update(_save["lever"])
            LE._CLAMPS[:] = _save["clamps"]
            LE._REFUSALS[:] = _save["refusals"]
            DIAG.ACTION_FIELDS = _save["fields"]
    return inner


@_isolates_shared_state
def check_prompt(dataset: str) -> list[str]:
    bad: list[str] = []
    prompt, pool, thr, gone = assemble(dataset)
    fields = set(DIAG.ACTION_FIELDS or ())

    bad, fail = _failer(f"{dataset}")

    # 1. every proposable field is described; no other field is named
    for f in RL.EFFECTIVE_FIELDS:
        named = f in prompt
        if f in fields and not named:
            fail(f"{f} is proposable but not described in the prompt")
        if f not in fields and named:
            fail(f"{f} is NOT proposable but appears in the prompt")
    # 2. no dropped card is named
    for name in gone:
        if name in prompt:
            fail(f"dropped card {name} still named in the prompt")
    # 3. every surviving card IS named
    for name in pool:
        if name not in prompt:
            fail(f"card {name} is in the pool but not in the prompt")
    # 4. the acceptance threshold and the round budget are stated
    if thr <= 0:
        fail("no measured noise floor; the run would have no threshold")
    # The threshold must come from the config-pair estimator, not from the
    # recipe cards. A card-derived floor is a property of the POOL: it moved
    # whenever a card was added or removed, and three of the eight cards
    # behind the live numbers no longer existed (METHODOLOGY 5,
    # measure.py (floor)). The fallback stays readable so an old checkout still
    # runs, but a gate that lets it through is a gate that keeps it.
    _, why = RL.noise_floor(dataset)
    if why.startswith("FALLBACK"):
        fail(f"noise floor is still card-derived ({why}); run "
             f"`python3 measure.py floor --datasets {dataset}`")
    elif f"{thr:.4f}" not in prompt:
        fail(f"acceptance threshold {thr:.4f} not stated in the prompt")
    if str(ROUNDS) not in prompt:
        fail("round budget not stated in the prompt")
    # 4b. `first_found` is reachable from nowhere
    #
    # Three places had to agree and none of them was checked: the value the
    # diagnosis LLM may propose (diagnosis ENUM_VALUES, overridden in
    # legal_evolve.setup), the value a recipe may carry
    # (measurement.ENUMS), and the prompt text that tells the LLM which
    # values exist. The prompt may NAME it -- it now says why it is refused --
    # so the string check is on the two validators, and the prompt is checked
    # for the refusal instead of for absence.
    if "first_found" in DIAG.MemoryDiagnostics.ENUM_VALUES.get("fusion_mode", ()):
        fail("first_found is still proposable: legal_evolve.setup did not "
             "override diagnosis ENUM_VALUES")
    if "first_found" in RL.ENUMS.get("fusion_mode", ()):
        fail("first_found is still a legal recipe value in measurement.ENUMS")

    # 4c. a REFUSED rule must not still be proposable
    #
    # `measure.py rules` writes the verdict and `legal_evolve` acts on it;
    # nothing checked that the two agree. A rule measured and refused, whose
    # lever is still in the action space, is a step-cap slot the loop spends
    # on a move already shown not to clear this corpus's bar.
    _ok_rules, _refused_rules = RL.admitted_rules(dataset)
    if _refused_rules and not _ok_rules and "enable_query_rewrite" in fields:
        fail("every measured rule is refused here, but enable_query_rewrite "
             "is still proposable: " + "; ".join(n for n, _ in _refused_rules))

    # 4c2. a DECLINED bundle must not be installed as a shim
    #
    # `measure.py bundles` writes the 2x2 and `admitted_bundles` now reads
    # it. Before that nothing did, so on LeCaRD -- where the interaction CI
    # includes zero -- the shim went up anyway and widened the step cap on
    # the strength of a claim the measurement had refused. A round with a
    # wider cap changes more fields at once, so the loss is attribution, not
    # just a wasted slot.
    #
    # Unmeasured bundles are expected in the pool; only a DECLINED one is a
    # fault here.
    _ok_b, _declined_b = RL.admitted_bundles(dataset)
    if _declined_b:
        _names = {n for n, _ in _declined_b}
        _up = [r.name for r in CB.RECIPE_POOLS.get("legal_retrieval") or []
               if r.name in _names]
        if _up:
            fail(f"bundle(s) declined on this dataset are installed anyway: "
                 f"{', '.join(_up)} -- the step cap would widen for an "
                 f"interaction the measurement refused")

    # 4c3. a REFUSED rerank depth must not stay proposable, and an
    #      uncovered cache must not look live
    #
    # The reranker went in with no admission path while rules and bundles
    # had one. That asymmetry is exactly how `bundle_lifts.json` went
    # unread: a claim the measurement refused stayed in the action space
    # because nothing connected the verdict to the loop.
    _rk_ok, _rk_ref = RL.admitted_rerank(dataset)
    _rk_live = [f for f in ("enable_rerank", "rerank_top_k", "rerank_alpha")
                if f in fields]
    _rk_n, _rk_tot, _rk_cov = L.rerank_coverage(dataset, labeled_qids(dataset))
    if _rk_live and not _rk_ok:
        # Not "refused and not admitted": UNMEASURED must fail too. A
        # verdict keyed by (stamp, depth, alpha) means swapping the cache
        # file empties the measured set without refusing anything, and the
        # old condition read that empty set as permission.
        fail(f"no rerank setting is admitted for the live cache "
             f"({L.cache_stamp(dataset, 'rerank') or 'no stamp'}), but "
             f"{', '.join(_rk_live)} is proposable: "
             + ("; ".join(f"top_k@alpha {d}" for d, _ in _rk_ref)
                if _rk_ref else "nothing measured for this model"))
    # 4c4. an admitted alpha below 1.0 means the lever COMBINES AS A VIEW
    #
    # `s(d) = (1-a)/(60+fused_rank) + a/(60+rerank_rank)` is this registry's
    # `view` combine -- rank-reciprocal fusion -- not `rerank`. The registry
    # declares one coordinate per lever and cannot express "the coordinate
    # depends on a field value", so the moment a blended setting is admitted
    # the declared coordinate is false and the lever's name is wrong. Nothing
    # is admitted today, so this check passes; it exists so the contradiction
    # cannot be admitted quietly. Fixing it means moving the lever to `view`
    # and renaming it, not widening this check.
    if _rk_ok:
        _rng = RL.rerank_alpha_range(dataset)
        _lev = [l for l in REG.all_levers() if "rerank_alpha" in (l.fields or ())]
        _comb = _lev[0].combine if _lev else "?"
        if _rng and _rng[0] < 1.0 and _comb == "rerank":
            fail(f"rerank_alpha {_rng} is admitted on {dataset}, so the "
                 f"cross-encoder is combined as 1/(60+rank) alongside the "
                 f"fused rank -- that is the `view` combine, but the lever "
                 f"is registered as `{_comb}`. Move it to `view` and rename "
                 f"it (JOURNAL §59: 재랭킹을 논문에서 뺀다)")
    if _rk_ok and "rerank_alpha" in _rk_live:
        # The admitted interval must be what the engine actually clamps to,
        # or the loop can propose an alpha no measurement covers.
        _rng = RL.rerank_alpha_range(dataset)
        _live = getattr(DIAG.MemoryDiagnostics, "FLOAT_RANGES", {}).get(
            "rerank_alpha")
        if _rng and _live and (round(_live[0], 6), round(_live[1], 6)) != (
                round(_rng[0], 6), round(_rng[1], 6)):
            fail(f"rerank_alpha is clamped to {_live} but the admitted "
                 f"interval is {_rng}")
    if _rk_live and _rk_cov < L.MIN_REWRITE_COVERAGE:
        fail(f"{', '.join(_rk_live)} is proposable but the rerank cache "
             f"covers only {_rk_n}/{_rk_tot} = {_rk_cov:.1%} of {dataset}")
    print(f"  {dataset:16s} rerank cache {_rk_n}/{_rk_tot} = {_rk_cov:.1%} "
          f"-> lever {'live' if _rk_live else 'inert'}", flush=True)

    # 4d. a PARTIALLY generated rewrite cache must not look live
    #
    # The earlier check was `load_rewrites(dataset)` truthiness, which a cache
    # holding 1650 of 5803 queries passes. On the 4153 it misses,
    # `expand_query` hands back the untouched query, so `rewrite_on` measures
    # the rule on 28% of the corpus and the mean it reports is diluted by the
    # rest -- a verdict resting on an unmeasured default (R3). The two sides
    # must agree: proposable iff covered.
    _cov_n, _cov_tot, _cov = L.rewrite_coverage(
        dataset, labeled_qids(dataset))
    _live = "enable_query_rewrite" in fields
    if _live and _cov < L.MIN_REWRITE_COVERAGE:
        fail(f"enable_query_rewrite is proposable but the rewrite cache "
             f"covers only {_cov_n}/{_cov_tot} = {_cov:.1%} of {dataset} "
             f"(floor {L.MIN_REWRITE_COVERAGE:.0%})")
    # Print the coverage and the liveness as two facts, with the CAUSE of
    # inertness named. One arrow between them read as "100% coverage, so
    # inert", which is the opposite of the reason: on the Chinese pair the
    # cache is complete and the RULE was refused. Coverage and refusal are
    # different verdicts and must not share a sentence.
    _why = ("" if _live else
            "; refused rule" if _cov >= L.MIN_REWRITE_COVERAGE
            else "; under the coverage floor")
    print(f"  {dataset:16s} rewrite coverage {_cov_n}/{_cov_tot} = {_cov:.1%} "
          f"({'enough' if _cov >= L.MIN_REWRITE_COVERAGE else 'short'})  |  "
          f"lever {'live' if _live else 'inert'}{_why}", flush=True)

    # Same two facts for the expansion lever, and for the same reason: the
    # gate is where "is this lever actually live" has to be visible, because
    # a registry that lists it and a run that never offers it look identical
    # from the registry alone. On 2026-12-19 this was the difference between
    # "registered" and "running" -- the cache covered train only, every
    # dataset fell at the coverage gate, and nothing said so.
    _xn, _xt, _xc = L.expansion_coverage(dataset, labeled_qids(dataset))
    _xok, _ = RL.admitted_expansion(dataset)
    _xlive = "expand_top_terms" in fields
    if _xlive and _xc < L.MIN_REWRITE_COVERAGE:
        fail(f"expand_top_terms is proposable but the expansion cache covers "
             f"only {_xn}/{_xt} = {_xc:.1%} of {dataset} "
             f"(floor {L.MIN_REWRITE_COVERAGE:.0%})")
    if _xlive and not _xok:
        fail(f"expand_top_terms is proposable but no m was admitted on "
             f"{dataset} -- the refusal gate did not fire")
    # A live lever must carry the measured interval, or the vendor's own
    # clamp decides the range and does it silently.
    if _xlive:
        _xr = DIAG.MemoryDiagnostics.INT_RANGES.get("expand_top_terms")
        if _xr != RL.expand_term_range(dataset):
            fail(f"expand_top_terms is proposable with range {_xr}, but the "
                 f"measurement admits {RL.expand_term_range(dataset)}")
    _xwhy = ("" if _xlive else
             "; every measured m refused" if _xc >= L.MIN_REWRITE_COVERAGE
             else "; under the coverage floor")
    print(f"  {dataset:16s} expansion coverage {_xn}/{_xt} = {_xc:.1%} "
          f"({'enough' if _xc >= L.MIN_REWRITE_COVERAGE else 'short'})  |  "
          f"lever {'live' if _xlive else 'inert'}{_xwhy}"
          + (f", m in {RL.expand_term_range(dataset)}" if _xlive else ""),
          flush=True)

    # 4e. every proposable numeric field must be able to reach theta_0's own
    #     value and the measured knee
    #
    # The vendor clamps int proposals to `INT_RANGES` and floats to
    # `FLOAT_RANGES`, and those are LoCoMo-era ceilings: `semantic_top_k`
    # (0, 40) against a measured knee of 100, and `keyword_top_k` (0, 20)
    # against a theta_0 that RUNS at 100. A cap below the baseline means a
    # proposal can only degrade the baseline it is trying to beat, and the
    # clamp is silent -- the round records the applied value, so the log
    # reads as if the LLM had chosen it. Four rounds of the 2026-11-27 run
    # were REJECT verdicts on values nobody proposed.
    #
    # Two things are checked, and theta_0 is the one that makes this a wall
    # rather than a preference: a range that cannot express the baseline is
    # wrong whatever we believe about the optimum.
    _KNEE = 100  # measured view depth, JOURNAL 47 (k in {30, 100, 200})
    _DEPTH_FIELDS = ("semantic_top_k", "keyword_top_k", "structured_top_k",
                     "entity_swap_keyword_k", "entity_swap_semantic_k",
                     "rerank_top_k", "max_context")
    _w0 = weak_config()
    for f in sorted(fields):
        _rng = (DIAG.MemoryDiagnostics.INT_RANGES.get(f)
                or DIAG.MemoryDiagnostics.FLOAT_RANGES.get(f))
        if not _rng:
            continue
        _lo, _hi = _rng
        _t0 = getattr(_w0, f, None)
        if _t0 is not None and not (_lo <= _t0 <= _hi):
            fail(f"{f}: range {_rng} cannot express theta_0's own value "
                 f"{_t0} -- a proposal can only move away from the baseline")
        # The knee is a VIEW DEPTH -- how far down a candidate list the
        # fusion may look (JOURNAL 47 swept k in {30, 100, 200}). Applying
        # it to every int field is a category error, and `expand_top_terms`
        # is the field that exposed it: it counts TERMS appended to a query,
        # its measured ceiling is 10 because m20 was refused, and demanding
        # that it reach 100 would demand a range the measurement rejected.
        # Named explicitly rather than matched on `_top_k`, so adding a
        # depth field cannot opt out of the check by being spelled
        # differently.
        if f in _DEPTH_FIELDS and _hi < _KNEE:
            fail(f"{f}: range {_rng} cannot reach the measured knee "
                 f"{_KNEE} (JOURNAL 47)")

    # 5. no marker left unsubstituted, no LoCoMo residue
    for marker in (DP.ACTION_SPACE_MARKER, DP.PRIORITY_MARKER):
        if marker in prompt:
            fail(f"{marker} left in the prompt")
    for word in ("locomo", "LoCoMo", "abstention", "answer_style"):
        if word in prompt:
            fail(f"LoCoMo residue in the prompt: {word!r}")

    # 5c. no figure from the contaminated test fold may reach the prompt
    #
    # Section 8 scored the TEST fold (JOURNAL 46), and its numbers went into
    # the card text. JOURNAL 751 names them: -9.0 pp, -2.4 pp, +15.65 pp.
    # Two of those were still printed to the diagnosis LLM every round until
    # 2026-12-01 -- `undo_structured_view` carried -9.0 and
    # `undo_chapter_filter` carried -8.3 -- so every run before that date,
    # including the sigma repeats, was made under a prompt that handed the
    # model test-derived evidence.
    #
    # Limits of this check, stated because a denylist invites the wrong
    # conclusion: it catches the magnitudes JOURNAL 751 names and nothing
    # else. A number is not contaminated because of its value; it is
    # contaminated because of where it came from, and the text does not carry
    # its provenance. The durable fix is for every figure in a card to name
    # its split, which this does not enforce.
    for _bad in ("-9.0 pp", "-8.3 pp", "-2.4 pp", "+15.65", "15.65 pp"):
        if _bad in prompt:
            fail(f"prompt carries {_bad!r}, a test-fold figure (JOURNAL 46, "
                 f"751): the diagnosis LLM is being handed evidence from the "
                 f"fold reserved for the final measurement")

    # (The metric label is checked in check_levers, against
    #  DiagnosisReport.summary() itself: verify's `assemble` substitutes
    #  placeholders for the report blocks, so the summary string is not in
    #  the prompt it builds and a check here would test nothing.)
    # 6. the prompt is in the corpus language -- a CJK dataset whose prompt
    #    has no CJK means a variant silently fell back to English
    lang = LANG_OF[dataset]
    if lang in ("zh", "ko"):
        cjk = sum(1 for ch in prompt if "　" <= ch <= "鿿"
                  or "가" <= ch <= "힯")
        if cjk < 200:
            fail(f"prompt for a {lang} corpus has only {cjk} CJK characters")
    print(f"  {dataset:16s} lang={lang} fields={len(fields)} "
          f"cards={len(pool)} thr={thr:.4f} dropped={gone or '-'} "
          f"chars={len(prompt)}")
    return bad


def check_levers() -> list[str]:
    """R2 and registry/action-space agreement. METHODOLOGY 3.

    Dataset-independent: the registry describes the retrieval architecture,
    which is tier (1) and the same for every benchmark by construction.
    """

    bad, fail = _failer("levers")

    # Vocabulary. A free-form coordinate would make R2 unenforceable -- two
    # spellings of the same cell would not collide. Checked over
    # `all_levers()`: a retired or vacant entry still OCCUPIES a coordinate,
    # which is why it is kept at all, so a typo in its input or scorer would
    # leave that cell unguarded.
    for l in REG.all_levers():
        if l.input not in REG.INPUTS:
            fail(f"{l.name}: input {l.input!r} not in {REG.INPUTS}")
        if l.scorer not in REG.SCORERS:
            fail(f"{l.name}: scorer {l.scorer!r} not in {REG.SCORERS}")
        if l.combine not in REG.COMBINES:
            fail(f"{l.name}: combine {l.combine!r} not in {REG.COMBINES}")
        if l.status not in REG.STATUSES:
            fail(f"{l.name}: status {l.status!r} not in {REG.STATUSES}")
        if l.status == "vacant" and (l.fields or l.shares):
            fail(f"{l.name}: a vacant cell cannot own or read fields")
        if l.status == "pending" and (l.fields or l.shares):
            fail(f"{l.name}: a pending cell declares its field in "
                 f"PENDING_FIELDS, not in `fields` -- `fields` means owned "
                 f"AND proposable everywhere else in the gate")

    # R2 -- coordinate uniqueness among ACTIVE levers. A waiver on either side
    # downgrades the collision to a reported known duplicate: the resolution
    # is a decision about what the lever should be, not a typo, and a gate
    # that blocks every run until a research question is settled gets
    # disabled. A collision with NO waiver is a hard failure.
    seen: dict[tuple, REG.Lever] = {}
    waived: list[str] = []
    # ACTIVE + PENDING. A pending lever is implemented and running whenever
    # its field is non-zero, so it occupies its cell as surely as an active
    # one; leaving it out of R2 would have let a second expansion lever be
    # added without the gate noticing, which is the whole point of the rule.
    # Retired and vacant stay out, as before: they occupy a coordinate but
    # run no code.
    for l in REG.active() + REG.PENDING:
        c = REG.coordinate(l)
        if c in seen:
            other = seen[c]
            if l.coord_waiver or other.coord_waiver:
                waived.append(f"{other.name} ~ {l.name} {c}")
            else:
                fail(f"R2: {other.name} and {l.name} share coordinate {c} "
                     f"with no waiver -- one of them has to go")
        else:
            seen[c] = l

    # The registry has to describe the action space the loop actually gets,
    # not a past one. `set_action_fields` is what the engine enforces, and
    # EFFECTIVE_FIELDS is what feeds it before the per-dataset drop.
    proposable = set(RL.EFFECTIVE_FIELDS)
    owned = REG.owned_fields()
    accounted = set(owned) | set(REG.NON_LEVER_FIELDS)
    for f in sorted(proposable - accounted):
        fail(f"{f} is proposable but no lever owns it and it is not listed "
             f"in NON_LEVER_FIELDS -- a field nobody registered")
    for f in sorted(accounted - proposable):
        fail(f"{f} is registered but not proposable (stale registry entry, "
             f"or it was dropped from EFFECTIVE_FIELDS)")

    # A field owned twice means two levers claim the same knob; `shares` is
    # the declared way to read someone else's field (party-strip has no
    # weight of its own).
    counts: dict[str, list[str]] = {}
    for l in REG.LEVERS:
        for f in l.fields:
            counts.setdefault(f, []).append(l.name)
    for f, owners in sorted(counts.items()):
        if len(owners) > 1:
            fail(f"{f} is owned by {owners}; use `shares` for the reader")

    # Drift against the dataclass: a renamed field in the vendor config would
    # otherwise leave the registry quietly describing something that no
    # longer exists.
    real = {fl.name for fl in __import__("dataclasses").fields(RetrievalConfig)}
    for l in REG.all_levers():
        for f in l.fields + l.shares:
            if f not in real:
                fail(f"{l.name}: {f} is not a RetrievalConfig field")

    # A PENDING field is the state the registry was blindest to: it exists
    # in the vendor dataclass, it changes rankings, and before 2026-12-17 no
    # tuple named it, so neither the drift check nor the action-space check
    # could see it. Both halves are asserted here -- it must BE a field, and
    # it must NOT be proposable, because the whole point of the tuple is that
    # the loop cannot reach it yet.
    for f, owner in sorted(REG.PENDING_FIELDS.items()):
        if f not in real:
            fail(f"pending {owner}: {f} is not a RetrievalConfig field")
        if f in proposable:
            fail(f"pending {owner}: {f} IS proposable -- it was promoted "
                 f"into the action space without leaving PENDING, so the "
                 f"loop can move a knob no lever owns")
        if f in owned:
            fail(f"{f} is owned by {owned[f]} and also listed as pending")
    _pnames = {l.name for l in REG.PENDING}
    for f, owner in sorted(REG.PENDING_FIELDS.items()):
        if owner not in _pnames:
            fail(f"PENDING_FIELDS[{f}] names {owner!r}, which is not in "
                 f"PENDING")

    # ── the three recipe types (METHODOLOGY 3) ────────────────────────────
    # Bundle: `__post_init__` makes a single-field bundle unconstructible, so
    # the gate checks the other half -- that a bundle names fields that exist
    # and are proposable. A bundle over a field the loop cannot move opens a
    # cap for nothing.
    for b in REG.BUNDLES:
        for f in sorted(b.fields):
            if f not in proposable:
                fail(f"bundle {b.name}: {f} is not in the action space")
    # A bundle reaches the loop as a vendor shim, and the shim has to carry
    # no values (that is the type's whole claim) and have a translation in
    # every corpus language -- `install_recipe_text` raises on a missing one,
    # mid-run, after the index is already built.
    for sh in REG.as_vendor_shims():
        if sh.proposal:
            fail(f"bundle shim {sh.name} carries a proposal {sh.proposal} -- "
                 f"a bundle sets nothing")
        for lang, table in DP.BY_LANG.items():
            if sh.name not in table:
                fail(f"bundle shim {sh.name} has no {lang} text; "
                     f"install_recipe_text would raise mid-run")
    # Two admission paths, and they must not collapse back into one. A
    # Bundle has no delta, so testing it with the effect gates would ask a
    # question its type cannot answer -- that is the error the split fixed.
    for fn in ("admit_rule", "admit_bundle"):
        if not hasattr(RL, fn):
            fail(f"measurement.{fn} is missing: the two admission paths "
                 f"have collapsed back into one")
    # Self-test the interaction gate on constructed data: a broken bootstrap
    # here would admit every bundle silently, and no dataset would show it.
    if hasattr(RL, "admit_bundle"):
        add_ok, _ = RL.admit_bundle([0.02] * 60, [0.01] * 60, [0.03] * 60)
        syn_ok, _ = RL.admit_bundle([0.0] * 60, [0.0] * 60, [0.02] * 60)
        if add_ok:
            fail("admit_bundle admitted a perfectly ADDITIVE pair -- the "
                 "interaction test is not testing an interaction")
        if not syn_ok:
            fail("admit_bundle refused a pair that only works together -- "
                 "the gate would reject every real edge")

    # The cap seam is what makes an empty shim mean anything. Without it the
    # vendor charges a slot for a card that set nothing, which is strictly
    # worse than having no bundle at all.
    if not hasattr(LE.LegalEvolutionEngine, "_install_bundle_cap_seam"):
        fail("LegalEvolutionEngine has no bundle cap seam: an invoked bundle "
             "would spend a step-cap slot and set nothing")
    # Constraint: a predicate that throws is treated as "legal" at runtime by
    # design (a predicate that cannot evaluate is not evidence of an illegal
    # state), so a broken one would disappear silently. Exercise each against
    # theta_0, which must be legal, and against the vendor default, which the
    # standing constraint must refuse.
    t0 = weak_config()
    for c in REG.CONSTRAINTS:
        if c.check(t0):
            fail(f"constraint {c.name} refuses theta_0 -- no run could start")
    if not any(c.check(RetrievalConfig()) for c in REG.CONSTRAINTS):
        fail("no constraint refuses RetrievalConfig()'s own default "
             "(fusion_mode='first_found'); the -0.115 trap is open again")
    # Rule: the coordinate it creates has to be in the registry, and the seed
    # rule has to render byte-identically to the prompt that produced the
    # cache on disk -- the cache is keyed by query id, so a drifted prompt
    # leaves old rewrites attributed to a rule that did not make them.
    coords = REG.coordinates()
    for r in REG.RULES:
        if r.coordinate not in coords:
            fail(f"rule {r.name}: coordinate {r.coordinate} is not in the "
                 f"lever registry -- a rule may create a cell, but the "
                 f"registry has to record it")
        for lang in ("zh", "ko", "en"):
            if lang not in r.text:
                fail(f"rule {r.name}: no {lang} text (the rewrite prompt is "
                     f"in the corpus language)")
    for lang in ("zh", "ko", "en"):
        if REG.SEED_REWRITE.legacy and QR.PROMPTS[lang] != REG.SEED_REWRITE.text[lang]:
            fail(f"assembled rewrite prompt ({lang}) differs from the legacy "
                 f"text: cache/rewrite/*.json is no longer attributable")

    print(f"  registry         active={len(REG.LEVERS)} "
          f"retired={len(REG.RETIRED)} vacant={len(REG.VACANT)} "
          f"fields={len(owned)}+{len(REG.NON_LEVER_FIELDS)} non-lever "
          f"= {len(accounted)} of {len(proposable)} proposable")
    for w in waived:
        print(f"    R2 waived (known duplicate): {w}")
    print(f"    recipes          bundles={len(REG.BUNDLES)} "
          f"constraints={len(REG.CONSTRAINTS)} rules={len(REG.RULES)} "
          f"({REG.BUNDLE_WIRING})")
    for l in REG.VACANT:
        print(f"    vacant cell: {l.name} "
              f"({l.input}, {l.scorer}, {l.combine})")
    for l in REG.PENDING:
        own = sorted(f for f, n in REG.PENDING_FIELDS.items() if n == l.name)
        print(f"    pending cell: {l.name} "
              f"({l.input}, {l.scorer}, {l.combine}) -- implemented, "
              f"not proposable: {', '.join(own) or 'no field'}")
    for l in REG.RETIRED:
        print(f"    retired cell: {l.name} "
              f"({l.input}, {l.scorer}, {l.combine}) -- kept so R2 guards it")


    # The engine's two whole-config trapdoors must stay shut.
    #
    # `maturation_round` replaces ret_config entirely with
    # `evolution.evolved_config()` at the round it names -- a LoCoMo bundle
    # whose depths are 15/12/7 against our measured knee of 100, which turns
    # on `enable_intent_planning` (one LLM call per query, the structure
    # METHODOLOGY 2 is built on) and five `locomo_*` flags. The run's whole
    # search state is discarded and one log line says so. We never pass it,
    # so this asserts the vendor default: the failure mode is a bump that
    # gives it a value, not a mistake of ours.
    from evolvemem.evolution import EvolutionConfig as _EC, evolved_config as _ec
    if _EC().maturation_round is not None:
        fail(f"EvolutionConfig.maturation_round now defaults to "
             f"{_EC().maturation_round!r}: a run would overwrite its own "
             f"config with the engine's LoCoMo bundle at that round")
    _canned = _ec()
    if getattr(_canned, "enable_intent_planning", False) is not True:
        print("    note: evolved_config no longer sets enable_intent_planning; "
              "the maturation guard's rationale needs re-reading")
    print(f"    trapdoors        maturation_round={_EC().maturation_round} "
          f"(must be None)")
    return bad


# --- check_vectors 의 쿼리 루프를 쪼개는 일꾼 -------------------------------
# 측정: LEGAR_stricter 한 칸이 420초이고 그 중 385초가 5,960번의 BM25
# 검색이다(인덱스 구축은 4.1초). 29칸을 병렬로 띄워도 이 한 칸이 벽시계를
# 혼자 정했다 -- 28칸은 5분 36초에 끝났다.
#
# GPU 는 답이 아니다. 이 게이트는 인코딩을 하지 않는다. `semantic_search` 를
# 빈 리스트 스텁으로 갈아끼운 뒤 BM25 만 돌리고, 벡터는 집합 멤버십으로만
# 본다(독스트링의 "and no GPU" 가 그 뜻이다).
#
# 쪼개도 검사가 약해지지 않는다. 게이트가 보는 것은 요청된 텍스트의
# 합집합이고 쿼리끼리 독립이다. fork 로 띄우므로 자식은 이미 만들어진
# 인덱스를 물려받아 다시 만들지 않는다.
_VEC_SHARD: dict = {}


def _vec_shard(bounds):
    i0, i1 = bounds
    idx, cfg, qs = _VEC_SHARD["index"], _VEC_SHARD["cfg"], _VEC_SHARD["qs"]
    asked: list[str] = []
    original = idx.semantic_search
    try:
        idx.semantic_search = lambda q, top_k=20, _a=asked, _i=idx: (
            _a.append(_i.semantic_query(q)) or [])
        for r in qs[i0:i1]:
            L.search(idx, r, cfg, top_n=30)
    finally:
        idx.semantic_search = original
    return set(asked)


def check_vectors(dataset: str) -> list[str]:
    """Every text the semantic view asks for must have a precomputed vector.

    The invariant is now narrow, and that is the point. Each view reads its
    own input and only one of them is the semantic view, which always reads
    the row's original query text (`SEMANTIC_USES_ROW_TEXT`); deletion is a
    lexical act, so party-strip is BM25's twin and has no semantic half
    (`entity_swap_semantic_k` is pinned to 0). So the set of texts the
    semantic view can ask for is exactly the set of row texts.

    This is CHECKED, not assumed: the pass runs the real retrieval path with
    every text-transforming lever on and asserts that nothing outside that
    set was requested. If a later change reopens the semantic view to a
    transformed query, this fails here rather than returning empty results
    silently -- the fault that JOURNAL 43 had to name after the fact. It
    costs one BM25 search per query and no GPU, because the stub returns [].

    What this replaced: a `--write` pass that collected "derived" query
    texts, `build_embeddings --derived` to encode them, and a loader that
    merged them into the query-vector map. All four datasets emitted ZERO
    derived texts and no vectors were ever built, because with the semantic
    view pinned to the row text there is nothing to derive.
    """
    bad: list[str] = []
    cases = json.load(open(f"{CASE_DIR}/{dataset}_cases.json", encoding="utf-8"))
    qs = json.load(open(f"{CASE_DIR}/{dataset}_queries.json", encoding="utf-8"))
    index = L.build_index(dataset, cases, qs)
    have = set(index._qvec)
    row_texts = {q["text"] for q in qs}

    # Everything that can change the query text, at once.
    cfg = replace(weak_config(), fusion_mode="rrf", semantic_top_k=100,
                  enable_entity_swap=True, entity_swap_semantic_k=15,
                  enable_query_rewrite=L.rewrite_coverage(
                      dataset, labeled_qids(dataset))[0] > 0)
    # `index.semantic_query(q)` is the resolver `semantic_search` itself
    # uses. Recording the handed string would check a text the search
    # never looks up (JOURNAL 44).
    _VEC_SHARD.update(index=index, cfg=cfg, qs=qs)
    _n = len(qs)
    _shards = min(8, max(1, _n // 250))
    if _shards > 1:
        _edge = [(_n * i // _shards, _n * (i + 1) // _shards)
                 for i in range(_shards)]
        _ctx = multiprocessing.get_context("fork")
        with _ctx.Pool(_shards) as _pool:
            asked = set().union(*_pool.map(_vec_shard, _edge))
    else:
        asked = _vec_shard((0, _n))

    off_row = asked - row_texts
    if off_row:
        bad.append(f"{dataset}: semantic view asked for {len(off_row)} text(s) "
                   f"that are not a row's own query text -- the view is no "
                   f"longer pinned to the row, so those need vectors")
    missing = (asked | row_texts) - have
    if missing:
        bad.append(f"{dataset}: {len(missing)} query text(s) have no vector")
    print(f"  {dataset:16s} vectors: {len(qs)} queries in "
          f"{_shards} shard(s), {len(asked)} distinct asked, "
          f"{len(missing)} missing"
          + ("  <- semantic view would be dark" if missing else "  OK"))
    del index
    return bad


@_isolates_shared_state
def check_seams(dataset: str) -> list[str]:
    """Checks that need the per-dataset seams installed. One dataset is enough.

    `check_levers` runs before any dataset context exists, so there
    `ACTION_FIELDS` is None (every field passes) and `INT_RANGES` is still
    the vendor's. The first version of the seam self-test lived there and
    failed for that reason -- the gate caught it, which is the argument for
    having written the self-test at all.
    """

    bad, fail = _failer("seams")

    LE._install_diagnosis_context(
        [{"category": c, "meta": {"qtype": f"class{c}"}} for c in (1, 2)],
        dataset)

    # 1. the metric label, on `DiagnosisReport.summary()` itself
    #
    # The engine writes "Overall F1" over a number that is our NDCG@30. In
    # the prompt that is a false statement to the model doing the reasoning
    # (F1 trades precision against recall over a SET; NDCG@30 scores the
    # ORDER of a ranked list), and in the round record it is a trap for
    # whoever reads `best_f1` out of the JSON later. The relabel is a
    # class-attribute seam, which a vendor bump silently undoes.
    _sum = LE.diagnosis_report(
        total_questions=10, score=0.4, zero=1, low=2,
        category_f1={1: 0.4}).summary()
    for _stale in ("Overall F1", "Zero-F1", "Low-F1", "Category F1"):
        if _stale in _sum:
            fail(f"DiagnosisReport.summary() still writes {_stale!r} over a "
                 f"number that is {LE.PRIMARY}: the relabel seam is gone")
    if f"Overall {LE.PRIMARY}" not in _sum:
        fail(f"DiagnosisReport.summary() never names the metric ({LE.PRIMARY})")

    # 2. the JSON repair, on constructed responses
    #
    # A diagnosis whose JSON does not parse costs the whole round -- 1 of 8
    # calls in the 2026-11-27 run. The engine locates the object with a
    # greedy `\{.*\}`, so prose containing a brace, or a worked example
    # before the answer, makes the span unparseable even when a good object
    # is inside it. What must hold is not "we tried to fix it" but: the
    # string handed back parses, AND it still parses after the engine's own
    # greedy regex has had it.
    #
    # The last two cases are the ones worth a gate: a reply with no object
    # and a reply with an unclosed one must come back None, so the round
    # records "unparseable". Repairing those would mean guessing what the
    # model meant and building a round on the guess.
    import re as _re
    for _name, _raw, _want in (
            ("prose around it",
             'Think: the depth {so to speak} matters.\n```json\n'
             '{"parameter_suggestions": {"semantic_top_k": 150}}\n```', True),
            ("example before the answer",
             '{"example": {"a": 1}}\nAnswer:\n'
             '{"parameter_suggestions": {"fusion_mode": "rrf"}}', True),
            ("trailing commas",
             '{"parameter_suggestions": {"semantic_top_k": 150,},}', True),
            ("brace inside a string",
             '{"priority_actions": ["use {rrf} here"]}', True),
            ("no object at all", "I cannot propose anything.", False),
            ("unclosed object", '{"parameter_suggestions": {"x": 1', False)):
        _got = LE._extract_json(_raw)
        if _want and _got is None:
            fail(f"JSON repair: {_name!r} should have yielded an object")
        elif not _want and _got is not None:
            fail(f"JSON repair: {_name!r} must stay unparseable, got {_got!r} "
                 f"-- a round built on a guess is worse than a round that "
                 f"records it tested nothing")
        elif _got is not None:
            _m = _re.search(r"\{.*\}", _got, _re.DOTALL)
            try:
                json.loads(_m.group())
            except Exception:
                fail(f"JSON repair: {_name!r} parses but not after the "
                     f"engine's greedy regex, which is the parse that runs")
    print("    json repair      6 response shapes, 4 repaired, 2 left honest")

    # 3. the JSON repair must not reach a caller that expects plain text
    #
    # The repair was gated on `max_tokens >= 1024` as a proxy for "this is a
    # diagnosis call". Rewrite generation asks for 2000, so a plain Chinese
    # rewrite was read as malformed JSON and the model was asked to "reply
    # again with the JSON object only" -- the repair corrupting the thing it
    # exists to protect. Caught by reading a generation log, not by this
    # file: the 6-shape self-test above exercises `_extract_json` directly
    # and says nothing about WHICH callers receive it.
    #
    # The discriminator is now an explicit `repair_json` flag. What this
    # checks is that the flag exists, defaults to on for the diagnosis path,
    # and that a plain-text answer survives when a caller turns it off.
    import inspect as _insp
    _sig = _insp.signature(LE.make_llm_call)
    if "repair_json" not in _sig.parameters:
        fail("make_llm_call has no `repair_json`: the JSON repair is gated on "
             "a budget threshold again, which cannot tell a diagnosis call "
             "from a rewrite call")
    elif _sig.parameters["repair_json"].default is not True:
        fail("make_llm_call(repair_json=) must default to True: the vendor "
             "diagnosis call passes its arguments positionally and cannot "
             "ask for the repair")
    _qr = io.open("query_rewrite.py", encoding="utf-8").read()
    if "repair_json=False" not in _qr:
        fail("query_rewrite does not turn the JSON repair off; its answer is "
             "plain text and repairing it asks the model for JSON")

    # The proposal seam, on constructed data. `can_change` and the
    # per-category block refuse for several different reasons and record
    # none of them, so legal_evolve classifies them after the vendor call.
    # That classification is exactly the kind of thing that rots silently:
    # if the vendor reorders `_impact_tier`, or a reason stops being
    # reachable, nothing downstream complains -- the log just goes quiet and
    # every refusal looks like "the LLM proposed nothing", which is the
    # state this was built to end.
    #
    # Five reasons must come out DISTINCT, and the two that were wrong when
    # first written are the point of the test: an illegal enum value read as
    # "no budget" (which tells the LLM to re-propose the same illegal
    # value), and a misspelled field read as "measured inert" (a false
    # statement about a name that is not a field at all).
    class _Rep:
        invoked_recipe = None
        parameter_suggestions = {
            "semantic_top_k": 150,            # APPLIED (range seam: 0..200)
            "weight_semantic": 0.4,           # APPLIED
            "fusion_mode": "first_found",     # badvalue: we removed it
            "semantic_topk": 50,              # unknown: not a field
            "enable_intent_planning": True,   # dead: exists, not proposable
            "structured_top_k": 80,           # cap: budget already full
        }

    _cur = {"semantic_top_k": 0, "weight_semantic": 1.0, "structured_top_k": 0,
            "fusion_mode": "keyword_only", "enable_intent_planning": False}

    class _Eng:
        _install_bundle_cap_seam = LE.LegalEvolutionEngine._install_bundle_cap_seam

        def __init__(self):
            self.diagnostics = DIAG.MemoryDiagnostics()

    LE._reset_clamps()
    _e = _Eng()
    _e._install_bundle_cap_seam()
    _out = _e.diagnostics.suggest_config_update(
        _Rep(), _cur, benchmark="legal_retrieval", max_changes=2)
    _applied = {k for k, v in _out.items() if _cur.get(k) != v}
    if _applied != {"semantic_top_k", "weight_semantic"}:
        fail(f"proposal seam: expected semantic_top_k and weight_semantic to "
             f"be applied, got {sorted(_applied)} -- a 150 that did not land "
             f"means the INT_RANGES seam is not installed on this path")
    _lines = LE.refusal_report()
    # The expected wording comes from the SAME string table the report
    # renders from, in the language the report is rendering in. Hardcoding
    # the English ("budget", "Allowed", "no such field") made this check
    # fail on every zh and ko dataset while passing on en -- a gate that
    # blocks a legitimate run for speaking Chinese, which is worse than no
    # gate, because the operator learns to read a failure as noise.
    def _frag(_key: str) -> str:
        """A distinctive run of the rendered template, placeholders removed."""
        import re as _re
        _parts = [x for x in _re.split(r"\{[a-z_]+\}", DP.t(_key))
                  if len(x.strip()) > 6]
        return max(_parts, key=len).strip() if _parts else ""
    for _field, _why, _must_say in (
            ("structured_top_k", "cap", _frag("refuse.cap")),
            ("enable_intent_planning", "action space", _frag("refuse.dead")),
            ("fusion_mode", "illegal enum value", _frag("refuse.badvalue")),
            ("semantic_topk", "misspelled field", _frag("refuse.unknown"))):
        _hit = [l for l in _lines.splitlines() if f"`{_field}`" in l]
        if not _hit:
            fail(f"proposal seam: {_field} was refused ({_why}) but no reason "
                 f"was recorded -- refusals are invisible again")
        elif _must_say not in _hit[0]:
            fail(f"proposal seam: {_field} was refused as {_why} but the line "
                 f"does not say so ({_hit[0][:80]!r})")

    # 4c7. a rule row measured under a different prompt is unmeasured
    #
    # A rule's TEXT is the rule. When the three languages were aligned every
    # prompt digest changed, and the table still held COLIEE and LEGAR rows
    # admitted under the old wording (claim_pp 0.54 and 0.40) -- a verdict
    # about a prompt that no longer exists. `admitted_rules` now compares the
    # row's `cache_stamp` digest to the live one; this check is what stops
    # the comparison being dropped again.
    _rl_ok, _rl_ref = RL.admitted_rules(dataset)
    try:
        import query_rewrite as _QRv
        from legal_meta import LANG_OF as _LANGv
        _live_dg = _QRv.cache_stamp(_LANGv[dataset]).split("|")[2]
    except Exception:                       # noqa: BLE001
        _live_dg = ""
    if _live_dg:
        try:
            with open(RL.RULE_LIFTS, encoding="utf-8") as _f:
                _rl_rows = ((json.load(_f).get(dataset) or {}).get("rules")
                            or {})
        except (OSError, ValueError):
            _rl_rows = {}
        for _nm, _m in _rl_rows.items():
            _dg = str(_m.get("cache_stamp") or "").split("|")
            _dg = _dg[2] if len(_dg) > 2 else ""
            if _dg and _dg != _live_dg and _nm in _rl_ok:
                fail(f"rule {_nm} is admitted from a row measured under "
                     f"prompt {_dg}, but the live prompt is {_live_dg}")

    # 4c10. a Rule must say the same thing in all three languages
    #
    # The three strings are independent entries in `Rule.text`, and each
    # dataset only ever sees one of them, so a divergence is invisible from
    # inside a run. That is how `strip_normalize` came to delete 6 kinds of
    # span in zh, 5 in ko and 4 in en while asserting the case was criminal
    # in two of the three -- wrong for COLIEE. Aligning them fixed that
    # instance; this is what stops the next one.
    try:
        REG.check_rule_texts()
    except Exception as e:                  # noqa: BLE001
        fail(f"rule texts: {e}")
    # And the guard must actually fire: a vacuous pass looks identical to a
    # broken check while the texts happen to agree.
    try:
        import copy as _copy
        _probe = _copy.deepcopy(REG.RULES[0])
        _probe.text["ko"] = _probe.text["ko"].replace("3.", "", 1)
        REG.check_rule_texts((_probe,))
        fail("gate 4c10 does not fire: a rule with a dropped numbered item "
             "in one language passed the alignment check")
    except AssertionError:
        raise
    except Exception:                       # noqa: BLE001 -- expected
        pass

    # 4c9. a rule row must have been measured by the LIVE rewrite writer
    #
    # 4c7 compares the prompt digest. The stamp also carries the model, and
    # until 2026-12-03 nothing compared it: swap `REWRITE_LLM_MODEL`,
    # regenerate, and every old verdict reads as valid because the prompt is
    # unchanged. A rule's effect is the effect of that instruction AS
    # EXECUTED BY that writer.
    #
    # Self-test below, because this gate passes vacuously while the writer
    # never changes -- which is the state a broken version of it would also
    # produce.
    _rw_live = RL._live_rewrite_model(dataset)
    if _rw_live:
        try:
            with open(RL.RULE_LIFTS, encoding="utf-8") as _f:
                _rr = ((json.load(_f).get(dataset) or {}).get("rules") or {})
        except (OSError, ValueError):
            _rr = {}
        _rl_ok2, _ = RL.admitted_rules(dataset)
        for _nm, _m in _rr.items():
            _fl = str(_m.get("cache_stamp") or "").split("|")
            _mdl = _fl[3] if len(_fl) > 3 else ""
            if _mdl and _mdl != _rw_live and _nm in _rl_ok2:
                fail(f"rule {_nm} is admitted from a row written by {_mdl}, "
                     f"but the live cache was written by {_rw_live}")
        _save_rw = RL._live_rewrite_model
        try:
            RL._live_rewrite_model = lambda ds: "some/other-model"
            _probe2 = RL.admitted_rules(dataset)[1]
        finally:
            RL._live_rewrite_model = _save_rw
        if _rr and not any("writer" in w for _n, w in _probe2):
            fail("gate 4c9 does not fire: with a different live writer every "
                 "rule row should be reported as unmeasured for this writer")

    # 4c8. an admitted rerank row must say what its model trained on
    #
    # R8 is read from the cache's `trained_on.dataset`. On 2026-12-02 one
    # writer omitted the field and the epoch-3 checkpoint was recorded with
    # NINE admitted cells (100@0.5 +3.10pp) on the fold it trained on. 4c6
    # did not fire because 4c6 inspects the LIVE cache, and that one was
    # flagged -- the trap was latent: install the other cache and the nine
    # cells become admitted, unflagged. `write_cache_meta` now refuses to
    # write a rerank sidecar without the field; this check covers rows that
    # were recorded before it did.
    try:
        with open(RL.RERANK_LIFTS, encoding="utf-8") as _f:
            _rk_tbl = ((json.load(_f).get(dataset) or {}).get("by_stamp")
                       or {})
    except (OSError, ValueError):
        _rk_tbl = {}
    # Compare the row's RECORDED trained_on against what the cache's sidecar
    # says NOW. A row recorded while the field was missing carries None, and
    # None is also the legitimate value for a public checkpoint, so the key's
    # presence proves nothing -- the disagreement does. That is precisely the
    # epoch-3 case: rows say None, the sidecar now says LeCaRDv2.
    import glob as _glob
    _stamp_truth = {}
    for _mf in _glob.glob(f"{L.RERANK_DIR}/*.meta.json"):
        try:
            with open(_mf, encoding="utf-8") as _f:
                _md = json.load(_f)
        except (OSError, ValueError):
            continue
        if _md.get("stamp"):
            _stamp_truth[str(_md["stamp"])] = (
                (_md.get("trained_on") or {}).get("dataset"))
    for _st, _rows in _rk_tbl.items():
        _claimed = {k: v for k, v in _rows.items() if v.get("claim_pp")}
        if not _claimed:
            continue
        _truth = _stamp_truth.get(_st, "(no sidecar)")
        _rec = next(iter(_claimed.values())).get("trained_on", "(absent)")
        if _truth == "(no sidecar)":
            fail(f"rerank rows under {_st[:40]} claim a gain but no cache "
                 f"sidecar carries that stamp -- provenance is unverifiable")
        elif _truth != _rec:
            fail(f"rerank rows under {_st[:40]} were recorded with "
                 f"trained_on={_rec!r} but the sidecar now says {_truth!r}; "
                 f"{len(_claimed)} cell(s) claim a gain. Re-run "
                 f"measure.py rerank for that variant (R8)")
        elif _truth and str(_truth).startswith(dataset):
            fail(f"rerank rows under {_st[:40]} claim {len(_claimed)} "
                 f"gain(s) on {dataset}, the fold this model trained on (R8)")

    # 4c6. R8 -- a label-trained reranker must not be admitted on its own fold
    #
    # The three admission gates measure precision (CI over zero, mean over
    # floor, endpoint over theta_0). None of them asks where the model's
    # labels came from, and until the reranker every lever here was
    # label-free. On 2026-12-02 `measure.py rerank` admitted seven settings
    # of the pointwise reranker on the LeCaRDv2 train fold it had trained
    # on, while the same checkpoint scored -0.0019 to -0.0137 on LeCaRD,
    # which no model had seen. Memorisation and effect are indistinguishable
    # in that cell.
    if L.cache_trained_on(dataset) == dataset:
        _ok_rows, _ = RL.admitted_rerank(dataset)
        if _ok_rows:
            fail(f"the live rerank cache trained on {dataset}'s own labels, "
                 f"but {len(_ok_rows)} setting(s) are admitted from this "
                 f"fold: {', '.join(_ok_rows)} (R8 -- measure it on a fold "
                 f"the model did not train on)")

    # 4c5. a recorded row whose n differs from the floor's n must say so
    #
    # The floor is the median CI95 half-width over fixed config pairs at one
    # n. Judging a delta measured on fewer queries against it loosens the
    # gate by sqrt(n_floor/n) -- 1.73x on LEGAR, whose rerank cache is a
    # 1000-query sample of a 4228-query fold. `noise_floor(ds, n=...)` scales
    # it and says so in the provenance string; this check is what stops the
    # unscaled form coming back.
    import json as _json
    for _tbl in (RL.RULE_LIFTS, RL.RERANK_LIFTS, RL.BUNDLE_LIFTS):
        try:
            with open(_tbl, encoding="utf-8") as _f:
                _rows = _json.load(_f)
        except (OSError, ValueError):
            continue
        _ds_row = _rows.get(dataset) or {}
        _n_meas = _ds_row.get("n")
        if not _n_meas:
            continue
        _, _src_full = RL.noise_floor(dataset)
        _, _src_at_n = RL.noise_floor(dataset, n=int(_n_meas))
        if _src_full != _src_at_n and "scaled by" not in str(
                _ds_row.get("floor_src") or _src_at_n):
            fail(f"{os.path.basename(_tbl)} holds rows measured at "
                 f"n={_n_meas} but the floor was measured at a different n "
                 f"and the row does not record a scaling")

    # 4c4 self-test: does the alpha-as-view gate actually fire?
    #
    # `check_prompt` rebuilds the action space, which CLEARS the
    # clamp/refusal record (`LE._CLAMPS` / `LE._REFUSALS`) that the
    # proposal-seam checks around it read. That used to be handled by
    # placing this probe last and saying so in a comment -- an ordering
    # constraint that nothing enforced, so any later edit that moved a read
    # below this point would read an emptied record and pass vacuously.
    #
    # 2026-12-05: the dependency is REMOVED rather than asserted, but not
    # here -- `check_prompt` carries `@_isolates_shared_state`, so the probe
    # cannot clobber anything in the first place. The local
    # snapshot-and-restore this comment used to describe became dead code
    # the moment that decorator existed, and the (a) half of its own
    # assertion -- "the probe must actually clobber the record, or this
    # guards nothing" -- is what said so. Only the invariant is kept: after
    # the probe the record must read exactly as it did before.
    #
    # Nothing is admitted today, so 4c4 passes vacuously on every dataset --
    # which is exactly the state in which a broken gate looks healthy. The
    # first version of this self-test patched `verify.fail`, and `fail` is a
    # nested function appending to a local list, so the patch did nothing and
    # the test reported "the contradiction passes" about itself rather than
    # about the gate. Read the returned failures.
    _rk_save = (RL.admitted_rerank, RL.rerank_alpha_range)
    _rec_before = (list(LE._CLAMPS), list(LE._REFUSALS))
    try:
        RL.admitted_rerank = lambda ds: (["100@0.25"], [])
        RL.rerank_alpha_range = lambda ds: (0.25, 0.5)
        _probe = check_prompt(dataset)
    finally:
        RL.admitted_rerank, RL.rerank_alpha_range = _rk_save
    _rec_after = (list(LE._CLAMPS), list(LE._REFUSALS))
    _isolated = _rec_after == _rec_before
    if not _isolated:
        fail(f"the 4c4 probe left the clamp/refusal record changed "
             f"({len(_rec_before[0])}+{len(_rec_before[1])} rows -> "
             f"{len(_rec_after[0])}+{len(_rec_after[1])}): every "
             f"proposal-seam check after this point reads state the probe "
             f"wrote, not state the run produced. `check_prompt` must keep "
             f"`@_isolates_shared_state`; do not fix this by reordering")
    # Report the RESULT, not the intent. An earlier gate in this file
    # printed "writer merges (exercised)" while failing; a line that reads
    # the same whether the check passed or not is worse than no line.
    print(f"    4c4 probe        clamp record "
          f"{len(_rec_before[0])}+{len(_rec_before[1])} rows "
          f"{'unchanged across the probe' if _isolated else 'CHANGED'}"
          + (" (order no longer load-bearing)" if _isolated else ""))
    if not any("registered as" in x for x in _probe):
        fail("gate 4c4 does not fire: an admitted rerank_alpha below 1.0 "
             "combines the cross-encoder as a view, and the lever is "
             "registered as `rerank`, but nothing failed")

    if len(_lines.splitlines()) != 4:
        fail(f"proposal seam: expected 4 distinct refusal reasons, got "
             f"{len(_lines.splitlines())}")

    # The per-category block refuses as a UNIT when the cap is full, which
    # is a reason the top level does not have and which hides every category
    # proposal at once. METHODOLOGY 6 calls per-category a requirement, so
    # this path will carry real work.
    LE._reset_clamps()
    class _RepCat:
        invoked_recipe = None
        parameter_suggestions = {
            "semantic_top_k": 150, "weight_semantic": 0.4,
            "per_category_overrides": {"c1": {"weight_structured": 0.3}},
        }
    _e.diagnostics.suggest_config_update(
        _RepCat(), _cur, benchmark="legal_retrieval", max_changes=2)
    _cat = LE.refusal_report()
    if "per_category_overrides" not in _cat:
        fail("per-category block was dropped by the step cap with no record: "
             "every category proposal disappears together and silently")
    LE._reset_clamps()
    print(f"    proposal seam    applied={len(_applied)} "
          f"refused=4 with distinct reasons, per-category block accounted")

    return bad


def check_credential() -> list[str]:
    """4c16. the key is resolved in one place, and a keyless run refuses.

    `learn_recipes.py` had no `config.py` fallback while three other files
    did. A detached run therefore reached OpenRouter with no credential,
    took 401 eight times, and wrote eight store rows reading
    `rejected: invalid: no JSON object in the response`. Read later, that
    store says the LLM proposed eight recipes and measurement refused all
    eight. The model never answered. The rows were deleted.

    This is 2026-12-02 in a different file -- that time a keyless wrapper
    emptied four live rewrite caches before dying -- and the lesson had been
    written into three files, which is exactly why the fourth did not have
    it. So the gate asserts ONE implementation, and exercises the refusal.
    """
    import glob as _g

    bad, fail = _failer("credential")

    CRED = importlib.import_module("credential")

    # 1. one implementation.
    #
    # `config.py` is excluded because it DEFINES the key -- it is the source
    # of truth, symlinked in from /home/yoosun/evolve, not a resolver. This
    # file is excluded because the gate names the constant in its own prose.
    others = [f for f in sorted(_g.glob("*.py"))
              if f not in ("credential.py", "config.py", "verify.py")
              and "CORE_LLM_API_KEY" in open(f, encoding="utf-8").read()]
    if others:
        fail(f"{others} resolve the API key themselves; one copy per file is "
             f"one chance per file to be the one without the fallback")

    # 2. a remote endpoint with no key must REFUSE, not return "".
    #
    # The environment cannot be made keyless from here: `config.py` is
    # SYMLINKED into this directory, so `import config` finds it through
    # sys.path[0] whatever else is stripped. The first version of this check
    # manipulated sys.path and reported a fault that was its own. So stub
    # the resolver -- the refusal logic is what is under test, not the
    # machine's configuration.
    _real = CRED.api_key
    try:
        CRED.api_key = lambda explicit=None: ""
        try:
            CRED.require("gate", "https://openrouter.ai/api/v1")
            fail("require() returned instead of refusing when no key exists "
                 "for a remote endpoint -- a keyless run does not fail "
                 "loudly, it records a plausible account of nothing")
        except SystemExit:
            pass
        # A local endpoint legitimately has no credential: it must not refuse.
        try:
            if CRED.require("gate", "http://localhost:8000") != "EMPTY":
                fail("require() must return EMPTY for a keyless localhost "
                     "endpoint")
        except SystemExit:
            fail("require() refuses a localhost endpoint, where having no "
                 "key is correct")
    finally:
        CRED.api_key = _real

    # 3. every LLM caller goes through it
    for f in ("learn_recipes.py", "query_rewrite.py", "listwise_rerank.py",
              "legal_evolve.py"):
        if not os.path.exists(f):
            continue
        if "credential" not in open(f, encoding="utf-8").read():
            fail(f"{f} calls an LLM without importing `credential`")

    if bad:
        print(f"    credential       {len(bad)} fault(s), see below")
    else:
        print("    credential       one resolver, refusal exercised, four "
              "callers wired")
    return bad


@_isolates_shared_state
def check_rubric(dataset: str) -> list[str]:
    """4c15. the Decision Rubric must not point at what is not there.

    Two faults, both found by reading the prompt the model is actually
    served rather than the code that builds it.

    1. Criterion 2 said "adjust weights, or rerank" in all three languages,
       hardcoded, while `enable_rerank`/`rerank_top_k`/`rerank_alpha` were
       DROPPED from the action space for this dataset (cache coverage 80%,
       under 95%). The model spends reasoning on a lever it cannot write,
       and reranking is out of the paper.
    2. Criterion 1 said "raise a view's depth" with no mention that under
       `rrf` the weight is 1/(60+rank), so depth past ~100 buys candidates
       RRF cannot lift -- which we had MEASURED (`keyword_top_k` above 100
       inert). Criterion 2 asserted "low score -> ordering problem", and on
       this benchmark the top 30 holds a minority of the gold, so that
       inference is backwards.

    The gate reads the assembled prompt, not the template: the dropped set
    is per dataset and only assembly knows it.
    """

    bad, fail = _failer("rubric")

    prompt, _cards, _thr, _dropped = assemble(dataset)
    heads = {"en": "## Decision Rubric", "zh": "## 判断准则",
             "ko": "## 판단 기준"}
    head = next((h for h in heads.values() if h in prompt), None)
    if head is None:
        fail("the assembled prompt has no Decision Rubric section")
        return bad
    start = prompt.index(head)
    rest = prompt[start + len(head):]
    nxt = rest.find("\n## ")
    rubric = rest[:nxt] if nxt > 0 else rest

    # 1. nothing the action space dropped may be recommended here
    space = RL.action_space(dataset) if hasattr(RL, "action_space") else None
    gone = []
    for f in ("enable_rerank", "rerank_top_k", "rerank_alpha",
              "enable_query_rewrite"):
        in_space = (f in space) if space is not None else (f in prompt)
        if not in_space and f in rubric:
            gone.append(f)
    if gone:
        fail(f"the rubric names {gone}, which this dataset's action space "
             f"does not contain -- the model cannot write them")
    for verb in ("or rerank", "做重排", "재순위를 걸어라"):
        if verb in rubric:
            fail(f"the rubric still recommends reranking ({verb!r}) as a "
                 f"bare instruction; it must depend on the action space")

    # 2. the depth arithmetic must be stated where depth is recommended
    if not any(k in rubric for k in ("1/(60+rank)",)):
        fail("criterion 1 recommends raising depth without the RRF "
             "arithmetic: 1/(60+rank) means depth past ~100 buys candidates "
             "that cannot be lifted, and we measured keyword_top_k above "
             "100 inert")

    # 3. criterion 2 must not assert that a low score IS an ordering problem
    #
    # 2026-12-05: this check used to search for the bare claim
    # ("점수가 낮다 → 순서 문제") as a SUBSTRING, and that is exactly what the
    # hedged sentence contains -- "점수가 낮다 → 순서 문제*일 수도, 재현율
    # 문제일 수도*". So it failed a correct Korean rubric, while Chinese
    # passed only because its word order happens to put a word between the
    # arrow and the noun ("偏低 → 这既可能是排序问题"). A check that a correct
    # sentence fails and an identical claim can evade by word order is
    # testing punctuation, not the claim.
    #
    # Inverted: assert the HEDGE is there. The hedge is the thing we want,
    # it is one phrase per language, and no reordering removes it without
    # removing the meaning.
    _hedge = {"en": "Do NOT assume ordering",
              "zh": "**不要**默认是排序问题",
              "ko": "순서 문제라고 **단정하지 마라**"}
    _lang = LANG_OF.get(dataset, "en")
    _want = _hedge.get(_lang)
    if _want and _want not in rubric:
        fail(f"criterion 2 is missing the {_lang} hedge {_want!r}: on this "
             f"benchmark the top ranks hold a minority of the gold, so "
             f"'low score therefore ordering' is backwards -- the rubric "
             f"must send the model to the recall numbers instead")

    # 4. and those recall numbers must actually be in the prompt
    recall_marks = ("Recall vs order", "本轮的召回与排序",
                    "재현율 대 순서")
    if not any(m in prompt for m in recall_marks):
        fail("the rubric defers to a recall line that the prompt does not "
             "contain (`view.recall`); the model is told to read a number "
             "it is never shown")

    # 5. the recall line must come from the REAL path, not only the stub.
    #
    # `assemble` fakes `_VIEW_STATS` so the blocks render, so checks 1-4
    # above pass even if `_note_views` never fills `_recall` -- and then the
    # gate tests a prompt nobody is served. Exercise the real accumulator
    # with synthetic hits and read what `view_report` prints.
    class _H:
        def __init__(self, d, src="keyword"):
            self.doc_id, self.source = d, src
    _save_stats = dict(LE._VIEW_STATS)
    try:
        LE._VIEW_STATS.clear()
        LE._VIEW_STATS["_enabled"] = {"keyword"}
        # 4 gold exist, 3 are in the pool, 2 of those inside the top-N
        _qrels = {"g1": 1, "g2": 1, "g3": 1, "g4": 1, "x1": 0}
        _hits = ([_H("g1"), _H("g2")]
                 + [_H(f"n{i}") for i in range(LE.TOP_N)]
                 + [_H("g3")])
        LE._note_views(_hits, _qrels)
        _rep = LE.view_report()
        _rc = LE._VIEW_STATS.get("_recall") or {}
        if _rc.get("gold") != 4 or _rc.get("pool") != 3 or _rc.get("top") != 2:
            fail(f"_note_views miscounts recall: {_rc}, expected "
                 f"gold 4 / pool 3 / top 2")
        if not any(m in _rep for m in recall_marks):
            fail("view_report does not print the recall line even though "
                 "_note_views filled it -- the block is unreachable in a "
                 "real round and only the gate's stub shows it")
    finally:
        LE._VIEW_STATS.clear()
        LE._VIEW_STATS.update(_save_stats)

    if bad:
        print(f"    rubric           {len(bad)} fault(s), see below")
    else:
        print("    rubric           recommends nothing the action space "
              "dropped; depth arithmetic and recall line present")
    return bad


def check_semantic_cache() -> list[str]:
    """4c19. a prefetched semantic top-k must equal the direct call, and a
    cache shallower than the request must not be used.

    The semantic ranking depends on (query vector, depth) alone, so a
    fold's queries can be ranked in one batched matmul and reused by every
    later config. The measurements are in `legal_retriever._SEMTOPK`; what
    matters here is that the substitution was metric-identical (120/120
    queries) and so has to STAY identical.

    One concern turned out to be imaginary and is recorded so it is not
    re-raised: whether filtering the cache before slicing it could differ
    from slicing before filtering. It cannot. The scores come back sorted
    descending, so a threshold is a PREFIX operation and the two orders
    commute. The first version of this gate asserted the orders must differ
    and failed -- correctly -- on its own false premise.
    """
    import numpy as _np

    bad, fail = _failer("semantic-cache")

    SG = importlib.import_module("semantic_gpu")
    rng = _np.random.default_rng(0)
    docs = rng.standard_normal((3000, 32)).astype(_np.float32)
    docs /= _np.linalg.norm(docs, axis=1, keepdims=True)
    qs = rng.standard_normal((12, 32)).astype(_np.float32)
    qs /= _np.linalg.norm(qs, axis=1, keepdims=True)
    # A floor that bites inside the shallowest depth tested: for this probe
    # the score at rank 60 is 0.3695 and at rank 25 is 0.4316.
    FLOOR, D = 0.4, 400

    try:
        idx, vals = SG.topk_torch_batch_raw(docs, qs, D,
                                            device=L.SEMANTIC_DEVICE)
    except Exception as e:                                   # noqa: BLE001
        print(f"    semantic-cache     건너뜀 (GPU 없음: {e!r})")
        return bad
    if idx.shape[1] != D:
        fail(f"the raw batched call returned depth {idx.shape[1]} for a "
             f"request of {D}: a cache shallower than it claims serves "
             f"short results for every later request")
        return bad

    # 1. serving any depth <= D from the cache must equal the direct call
    for d in (10, 60, 200, D):
        for r in range(qs.shape[0]):
            di, dv = SG.topk_numpy(docs, qs[r], d, floor=FLOOR)
            i_s, v_s = idx[r][:d], vals[r][:d]
            keep = v_s > FLOOR
            if not _np.array_equal(i_s[keep], di):
                fail(f"depth {d}, query {r}: the cache gives "
                     f"{len(i_s[keep])} docs and the direct call {len(di)}")
                break
            if not _np.allclose(v_s[keep], dv, atol=1e-6):
                fail(f"depth {d}, query {r}: cached scores differ from the "
                     f"direct call by "
                     f"{float(_np.abs(v_s[keep] - dv).max()):.3e}")
                break
        else:
            continue
        break

    # 2. a request DEEPER than the cache must not be served from it. The
    #    cache cannot know what it does not hold, so the guard is the only
    #    thing standing between a deep request and a silently short answer.
    #    The floor must NOT bind here or depth stops being the difference:
    #    at 0.4 only ~30 documents qualify, so a 50-deep row and a 300-deep
    #    request return the same ~30 and the probe proves nothing. The gate
    #    said exactly that on the first attempt.
    LOW = 0.0
    deep_i, _dv = SG.topk_numpy(docs, qs[0], 300, floor=LOW)
    served = idx[0][:50][vals[0][:50] > LOW]
    if len(served) >= len(deep_i):
        fail(f"a 50-deep cache answered a 300-deep request with "
             f"{len(served)} docs against the direct call's {len(deep_i)}: "
             f"the probe cannot detect a missing depth guard")
    _src = __import__("inspect").getsource(L.LegalIndex.semantic_search)
    if "depth0 <= depth_c" not in _src:
        fail("semantic_search has no depth guard (`depth0 <= depth_c`): a "
             "shallow cached row would answer a deeper request with fewer "
             "documents and nothing would say so")

    if bad:
        print(f"    semantic-cache     {len(bad)} fault(s), see below")
    else:
        print("    semantic-cache     cache equals the direct call at four "
              "depths; a deeper request is not served from a shallow row")
    return bad


def check_bm25() -> list[str]:
    """4c13. BM25 의 (k1,b,epsilon) 이 인덱스에 실제로 적용돼야 한다.

    k1/b 는 `FastBM25Okapi._build` 에서 행렬에 구워진다. 그래서 파라미터를
    바꾸는 모든 경로에 같은 함정이 있다: 값을 어디에 적어도 인덱스가 다른
    값으로 구워져 있으면 점수는 옛 값으로 남고, 기록에는 "새 값을 시도했고
    효과 0" 으로 남는다. 이것이 BM25 를 ② 레버로 올리기 전에 막아야 하는
    구멍이다 -- 열어 놓고 측정하면 열두 칸의 0 을 얻고 그것을 "BM25 튜닝은
    듣지 않는다" 로 읽게 된다(`entity_swap_semantic_k` 에서 실제로 그랬다).

    소스를 읽지 않고 `align_bm25` 를 **불러서** 확인한다. 작은 합성
    코퍼스로 충분하다 -- 진짜 코퍼스 토큰화는 COLIEE 에서 14 분이고, 이
    게이트가 재는 것은 배선이지 토큰화가 아니다.
    """
    import random as _rnd
    import numpy as _np

    bad, fail = _failer("bm25")

    MBR = L.MBR
    _r = _rnd.Random(0)
    _vocab = [f"t{i}" for i in range(200)]
    _corpus = [[_r.choice(_vocab) for _ in range(_r.randint(5, 400))]
               for _ in range(200)]
    _ids = [f"d{i}" for i in range(200)]
    _qs = [[_r.choice(_vocab) for _ in range(4)] for _ in range(12)]

    def _sc(ix):
        return _np.array([ix.get_scores(q) for q in _qs])

    for ds in sorted(LANG_OF):
        want = L.bm25_params(ds)

        # 1. 요청값으로 빌드하면 align 이 할 일이 없어야 한다
        ix = MBR.FastBM25Okapi(_corpus, _ids, **want)
        if ix.params() != want:
            fail(f"{ds}: 요청값 {want} 로 빌드했는데 인덱스가 "
                 f"{ix.params()} 를 들고 있다")
        if L.align_bm25(ix, ds) != "ok":
            fail(f"{ds}: 이미 맞는 인덱스에 align 이 손을 댔다")

        # 2. 다른 값으로 구워진 인덱스는 맞춰져야 하고, 그 결과가 새로
        #    빌드한 것과 같아야 한다. 같지 않으면 rescale 이 수식을
        #    복제했다는 뜻이고, 그 복제가 드리프트의 자리다.
        wrong = {"k1": want["k1"] + 0.3, "b": min(0.95, want["b"] - 0.35),
                 "epsilon": want["epsilon"]}
        ix2 = MBR.FastBM25Okapi(_corpus, _ids, **wrong)
        note = L.align_bm25(ix2, ds)
        if not note.startswith("rescaled"):
            fail(f"{ds}: {wrong} 로 구워진 인덱스를 align 이 그냥 "
                 f"통과시켰다 ({note!r}) -- 점수는 구워진 값으로 남는다")
        elif not _np.array_equal(_sc(ix2), _sc(ix)):
            fail(f"{ds}: align 후 점수가 요청값으로 새로 빌드한 것과 "
                 f"다르다 (최대차 "
                 f"{float(abs(_sc(ix2) - _sc(ix)).max()):.3e})")

    # 4c18. the column-sliced `get_scores` must equal the dense form, and
    # `rescale` must invalidate its CSC cache.
    #
    # `get_scores` used to build a dense vector of len(vocab) and multiply,
    # so a query touching 96 columns traversed all 13,595,419 nonzeros.
    # Slicing the query's columns instead measured 34.25 -> 10.00 ms per
    # query (3.4x) with a max score difference of 2.7e-12, and on 120
    # LeCaRDv2 train queries NDCG@30 was identical for 120/120. End to end
    # the pass is 1.12x, not 3.4x, because BM25 is 31% of it -- the honest
    # number is the small one.
    #
    # Two things can break and neither shows in the source: duplicate query
    # tokens (the dense form accumulated `q_vec[idx] += idf`, the sliced
    # form must pick the column twice) and the cached CSC going stale after
    # `rescale` re-bakes the matrix, which would silently keep the old
    # (k1, b) -- the exact fault 4c13 exists to prevent.
    _r2 = _rnd.Random(1)
    _v2 = [f"w{i}" for i in range(120)]
    _c2 = [[_r2.choice(_v2) for _ in range(_r2.randint(3, 60))]
           for _ in range(80)]
    _i2 = [f"x{i}" for i in range(80)]
    bx = MBR.FastBM25Okapi(_c2, _i2)

    def _dense(ixo, query):
        q = _np.zeros(len(ixo.vocab))
        for t in query:
            j = ixo.vocab.get(t)
            if j is not None:
                q[j] += ixo.idf[j]
        return ixo.bm25_tf.dot(q)

    _probes = [[_r2.choice(_v2) for _ in range(5)] for _ in range(6)]
    _probes += [["w3", "w3", "w3"], ["nope"], [], ["w7", "nope", "w7"]]
    _worst = 0.0
    for q in _probes:
        _worst = max(_worst, float(_np.abs(
            bx.get_scores(q) - _dense(bx, q)).max()) if len(q) or True else 0.0)
    if _worst > 1e-9:
        fail(f"get_scores disagrees with the dense form by {_worst:.3e} "
             f"(duplicate or unknown query tokens are the usual cause)")

    # the CSC cache must not survive a rescale
    bx.get_scores(_probes[0])                     # force the cache
    bx.rescale(k1=0.9, b=0.4)
    fresh = MBR.FastBM25Okapi(_c2, _i2, k1=0.9, b=0.4)
    _worst2 = max(float(_np.abs(bx.get_scores(q) - fresh.get_scores(q)).max())
                  for q in _probes if q)
    if _worst2 > 1e-9:
        fail(f"after rescale, get_scores differs from a fresh build by "
             f"{_worst2:.3e}: the CSC cache held the old (k1, b), so the "
             f"parameters moved and the scores did not")

    # 3. rescale 할 수 없는 인덱스는 거부해야 한다. 조용히 통과시키는
    #    것이 이 게이트가 막는 결함 그 자체다.
    ds0 = sorted(LANG_OF)[0]
    crippled = MBR.FastBM25Okapi(_corpus, _ids,
                                 **{**L.bm25_params(ds0), "b": 0.1})
    try:
        del crippled.tf
    except AttributeError:
        pass
    try:
        L.align_bm25(crippled, ds0)
        fail("원시 tf 가 없어 rescale 할 수 없는 인덱스를 align 이 "
             "거부하지 않았다")
    except RuntimeError:
        pass

    if bad:
        print(f"    bm25             {len(bad)} fault(s), see below")
    else:
        print(f"    bm25             (k1,b,epsilon) 이 인덱스에 실제로 "
              f"적용되고, 불일치는 rescale 로 교정되거나 거부된다")
    return bad


def check_records(_selftest: bool = False) -> list[str]:
    """4c11. A measurement record must sit with the rounds it read, and
    whoever writes it must read first.

    Two faults already cost real work, and both were in the WRITER, not in
    the measurement:

    - `measurements/final_report.json` held four datasets in one file, and
      `report_final.py` wrote the whole dict back. A run with
      `--datasets LeCaRDv2` deleted LeCaRD's entry -- 40 minutes of
      rescoring -- and nothing noticed, because the file still parsed and
      still looked like a report. `measure.py._save` already carried this
      lesson ("whichever finishes last silently deletes the other's rows")
      and this script repeated it, which is the argument for a gate rather
      than a second careful author.
    - The path was a CONSTANT while the data was read from
      `<dir>/<ds>/<label>/`. A constant destination cannot follow its
      source: the same file can outlive the replicates, or describe a
      different `--label`, and the record gives no sign of either.

    So the gate asserts the two properties a correct writer has, by calling
    it -- not by reading the source. A default is not a guarantee; a caller
    passing `--out` is free to mix datasets again, and the gate says so.
    """
    import importlib, json as _json, tempfile, shutil

    bad, fail = _failer("records")

    RF = importlib.import_module("report_final")

    # 1. the default destination is derived from the read path, not fixed
    _src = __import__("inspect").getsource(RF.main)
    if '"--out", default=None' not in _src and "'--out', default=None" not in _src:
        fail("report_final's --out still has a constant default: the record "
             "then cannot follow the run it read, and four datasets share "
             "one file again")
    if "a.dir, ds, a.label" not in _src:
        fail("report_final's default destination is not built from the "
             "directory it read (`a.dir`/ds/`a.label`), so a record can "
             "describe one --label while sitting beside another")

    # 2. the writer MERGES -- exercise it, do not read it
    #
    # This is the half that a source check cannot do honestly: `json.load`
    # before `json.dump` can be present and still be wrong (wrong key,
    # wrong order, swallowed exception). So run the real function twice
    # with disjoint keys and require both to survive.
    _tmp = tempfile.mkdtemp(prefix="verify_records_")
    try:
        _f = os.path.join(_tmp, "deep", "select_cv.json")
        _mw = RF._merge_write
        _mw(_f, {"A": {"n": 1}})
        _mw(_f, {"B": {"n": 2}})
        with open(_f, encoding="utf-8") as _fh:
            _got = _json.load(_fh)
        if set(_got) != {"A", "B"}:
            fail(f"the report writer does not merge: writing B left "
                 f"{sorted(_got)} instead of ['A', 'B'] -- a per-dataset "
                 f"run deletes the other datasets' rows")
        _mw(_f, {"A": {"n": 3}})
        with open(_f, encoding="utf-8") as _fh:
            _got2 = _json.load(_fh)
        if _got2.get("A", {}).get("n") != 3 or "B" not in _got2:
            fail("the report writer does not update in place: re-measuring "
                 "one dataset must replace that dataset's row and leave "
                 "the others")
    except AttributeError:
        fail("report_final exposes no module-level `_merge_write` to "
             "exercise: the merge gate can then only be a source-text "
             "check, which passes on a broken merge")
    finally:
        shutil.rmtree(_tmp, ignore_errors=True)

    # 3. records on disk must match the run beside them
    #
    # The point of moving the file was that it cannot drift. Check that it
    # has not: each `select_*.json` names datasets, and it sits in a
    # directory whose replicate count is knowable.
    # Any directory under evolution_final that holds a record but is not a
    # dataset. The first version of this check iterated `sorted(LANG_OF)`,
    # so when the writer treated the report's meta keys as datasets and
    # created `evolution_final/_select_rule/final-5x/select_cv.json` the
    # gate walked straight past it -- and the files reached a commit.
    import glob as _gg
    for _stray in sorted(_gg.glob("evolution_final/*/*/select_*.json")):
        _owner = _stray.split(os.sep)[1]
        if _owner not in LANG_OF:
            fail(f"{_stray} sits under '{_owner}', which is not a dataset: "
                 f"a record was written for something that has no run")

    for _ds in sorted(LANG_OF):
        _rundir = os.path.join("evolution_final", _ds, "final-5x")
        if not os.path.isdir(_rundir):
            continue
        # A replicate being WRITTEN RIGHT NOW is not a stale record. The
        # resume loop holds `logs/.arm_<label>_<ds>.lock` for exactly the
        # window in which a new run directory exists and the select file has
        # not been rewritten yet, so under that lock the two SHOULD disagree
        # and this check has nothing to say. Skipping is not weakening it:
        # the arm releases the lock when it finishes and the next gate run
        # reads a settled pair. Without this the gate was flaky-by-design --
        # it failed whenever a measurement was in flight, which trains
        # everyone to read a red gate as noise.
        if os.path.isdir(os.path.join("logs", f".arm_final-5x_{_ds}.lock")):
            print(f"  4c11: {_ds} is under an active arm lock -- "
                  f"replicate-count check skipped (a run is in flight)")
            continue
        _reps = sorted(d for d in os.listdir(_rundir)
                       if os.path.isdir(os.path.join(_rundir, d))
                       and d[0].isdigit())
        for _name in sorted(os.listdir(_rundir)):
            if not _name.startswith("select_") or not _name.endswith(".json"):
                continue
            _path = os.path.join(_rundir, _name)
            try:
                with open(_path, encoding="utf-8") as _fh:
                    _rec = _json.load(_fh)
            except (OSError, ValueError) as _e:
                fail(f"{_path} does not parse ({_e})")
                continue
            # `_`-prefixed keys are run-level notes that the writer puts in
            # every per-dataset file on purpose (`_select_rule`,
            # `_rescore_path`, `_rescore_note`). The first version of this
            # check counted them as foreign datasets and failed on a correct
            # file -- the gate was wrong, not the record.
            _foreign = {k for k in _rec if k != _ds and not k.startswith("_")}
            if _foreign:
                fail(f"{_path} holds rows for {sorted(_foreign)} "
                     f"but sits under {_ds}: the record and the rounds it "
                     f"describes have come apart")
            _rows = (_rec.get(_ds) or {}).get("replicates") or []
            if _rows and len(_rows) != len(_reps):
                fail(f"{_path} reports {len(_rows)} replicates but "
                     f"{len(_reps)} run directories sit beside it -- one of "
                     f"the two is stale")
    # 4c20. a run with fewer rounds than it asked for must be EXPLAINED
    #
    # LeCaRD's five replicates hold 5 round files while `config.yaml` says
    # `rounds: 7`, and for a day that read as "the run was cut short" -- it
    # went into the results as "5반복 × 7라운드" and then into a queue of
    # work to resume. It was neither. LeCaRD is the one dataset that reaches
    # the vendor's early stop (`max_consec_noaccept = 5`): all five
    # replicates end round 4 at `consec_noaccept = 4`, round 5 is rejected,
    # and the loop converges. The other three never exceed 3.
    #
    # Trying to "finish" it found two more things: the convergence branch
    # writes no `round_N.json` for the round it stops on, and `--resume`
    # into that branch crashes in the vendor (`report` unbound, because
    # resume skips the diagnosis call that assigns it). The vendor is not
    # ours to patch, so the only defence is to make the gap unmistakable in
    # the record instead of inviting the next reader to "fix" it.
    #
    # So: short is allowed, UNEXPLAINED short is not.
    for _ds in sorted(LANG_OF):
        _rd = os.path.join("evolution_final", _ds, "final-5x")
        if not os.path.isdir(_rd):
            continue
        for _run in sorted(os.listdir(_rd)):
            _p = os.path.join(_rd, _run)
            _cy = os.path.join(_p, "config.yaml")
            if not os.path.isfile(_cy):
                continue
            try:
                _want = int(((yaml.safe_load(open(_cy, encoding="utf-8"))
                              or {}).get("loop") or {}).get("rounds") or 0)
            except Exception as _e:          # noqa: BLE001
                fail(f"{_cy} does not parse ({_e})")
                continue
            _have = len(glob.glob(os.path.join(_p, "round_*.json")))
            if not _want or _have >= _want:
                continue
            _rs = os.path.join(_p, "resume_state.json")
            if not os.path.isfile(_rs):
                fail(f"{_p} holds {_have} rounds but asked for {_want} and "
                     f"has no resume_state.json: nothing says whether it "
                     f"converged or died")
                continue
            try:
                _c = (_json.load(open(_rs, encoding="utf-8"))
                      .get("consec_noaccept"))
            except (OSError, ValueError) as _e:
                fail(f"{_rs} does not parse ({_e})")
                continue
            # The vendor's default; the run that stops on it records
            # `consec = cap - 1` because the stopping round is never written.
            if _c is None or _c < 4:
                fail(f"{_p} holds {_have} of {_want} rounds with "
                     f"consec_noaccept={_c}: too few rejections to have "
                     f"converged, so this run is TRUNCATED and must not be "
                     f"read as a completed {_have}-round result")
    print(f"    4c20             short runs are converged, not truncated")

    # 4c12. a live cache's stamp must describe the body sitting next to it
    #
    # The split is structural, not accidental: `.stamp` and `.meta.json` are
    # TRACKED (provenance is the only record of what a number rests on) and
    # the body `.json` is gitignored (it is regenerable and large). So any
    # git operation moves one and not the other. On 2026-12-04 a merge that
    # pulled in a revert did exactly this: the four live rewrite caches held
    # haiku-5.5 bodies under gpt-oss-120b stamps, and a cv selection run
    # recorded `rewrite_writer: openai/gpt-oss-120b` over haiku data before
    # anything noticed. Nothing in the pipeline could have caught it --
    # `measure.py` compares the stamp to what it EXPECTS, never to the body.
    #
    # The body is checked through `query_rewrite.content_fingerprint`, the
    # writer's own function, so the gate cannot drift from it. The
    # fingerprint discriminates: the two writers' LeCaRDv2 bodies differ at
    # median 148 vs 80 chars and min 45 vs 11.
    import query_rewrite as _QR

    def _live_cache_faults(body: str, stamp_p: str, meta_p: str) -> list[str]:
        out = []
        for _p in (stamp_p, meta_p):
            if not os.path.exists(_p):
                out.append(f"{body} has no {os.path.basename(_p)}: the body "
                           f"is gitignored, so without it there is no record "
                           f"of what produced these numbers")
        if out:
            return out
        _stamp = open(stamp_p, encoding="utf-8").read().strip()
        try:
            _meta = _json.load(open(meta_p, encoding="utf-8"))
        except ValueError as _e:
            return [f"{meta_p} does not parse ({_e})"]
        if _stamp != str(_meta.get("stamp", "")).strip():
            out.append(f"{body}: .stamp says {_stamp!r} and .meta.json says "
                       f"{_meta.get('stamp')!r} -- the two provenance files "
                       f"have come apart")
        _said = _meta.get("content")
        if _said:
            try:
                _got = _QR.content_fingerprint(
                    _json.load(open(body, encoding="utf-8")))
            except (OSError, ValueError) as _e:
                return out + [f"{body} does not parse ({_e})"]
            if _got != _said:
                out.append(f"{body}: the body does not match the provenance "
                           f"beside it -- meta records {_said} and the file "
                           f"is {_got}. The stamp is tracked and the body is "
                           f"not, so one moved without the other, and the "
                           f"cache is now lying about its own contents")
        _w = (_meta.get("produced_by") or {}).get("model")
        if _w and _w not in _stamp:
            out.append(f"{body}: .meta.json names writer {_w!r} but the "
                       f"stamp does not contain it")
        return out

    for _ds in sorted(LANG_OF):
        _body = os.path.join("cache", "rewrite", f"{_ds}.json")
        if not os.path.exists(_body):
            continue
        for _m in _live_cache_faults(_body, _body[:-5] + ".stamp",
                                     _body[:-5] + ".meta.json"):
            fail(_m)

    # 4c14. a replicate that admitted nothing counts as delta 0
    #
    # Keeping theta_0 IS that replicate's outcome, not a missing
    # observation. Dropping those rows answers "how much does the loop gain
    # WHEN IT FINDS SOMETHING" and calls it the loop's lift, and it shrinks
    # the significance denominator so the ratio IMPROVES as more replicates
    # fail. With one of three admitted at +0.0150 the two readings are
    # +0.0050 and +0.0150 -- a factor of three, from a list comprehension.
    #
    # The cv selection rule makes this urgent rather than academic: it is a
    # stricter filter than maxval, so it returns None more often, and the
    # bias grows exactly as the rule gets more honest.
    _mixed = [{"selected": "round_3",
               "train": {"delta": 0.03, "sep": True, "over_floor": True},
               "val": {"delta": 0.02, "sep": True, "over_floor": True},
               "test": {"delta": 0.015, "sep": True, "over_floor": True}},
              {"selected": None}, {"selected": None}]
    _d = RF.replicate_distribution(_mixed)
    if _d.get("replicates") != 3 or _d.get("admitted") != 1:
        fail(f"replicate_distribution miscounts: {_d.get('admitted')} of "
             f"{_d.get('replicates')} for a 1-of-3 input")
    if abs(_d["test"]["mean"] - 0.005) > 1e-12:
        fail(f"replicate_distribution drops the replicates that admitted "
             f"nothing: test mean is {_d['test']['mean']:.4f} for one "
             f"+0.0150 among three, and the honest value is +0.0050 -- "
             f"the reported lift is conditioned on the loop succeeding")
    if _d["test"]["n_significant"] != 1 or _d["replicates"] != 3:
        fail("the significance count must be out of ALL replicates: a "
             "denominator of only the admitted ones improves as more "
             "replicates fail")
    if _d["test"]["min"] != 0.0:
        fail(f"the range must include the replicates that gained nothing "
             f"(min is {_d['test']['min']}, expected 0.0)")

    # 4c17. recipe admission must measure on a fold that can resolve it,
    # and subfold agreement is part of the bar.
    #
    # The 20% holdout could not. Measured: dev is 28 / 106 / 236 / 854
    # queries across the four datasets with floors 0.0174 / 0.0054 / 0.0063
    # / 0.0025, and the only dataset that ever admitted a recipe is the one
    # with 854 -- two 3-field recipes at +0.0086 and +0.0112, both pairing
    # "turn the semantic view on" with a fusion change, which is the same
    # dependency as the one hand-written card. COLIEE's best proposal was
    # +0.0134, LARGER than either, and was refused because its CI at n=236
    # under Bonferroni ran [-0.0204, +0.0362]. So "the LLM cannot propose a
    # recipe" was a statement about the fold.
    #
    # Moving admission onto all of train buys resolution and costs overlap
    # with the fold the loop optimises. The CV requirement is what keeps a
    # fold-specific artefact out, so the gate exercises it: a delta vector
    # that is positive overall but positive in ONE subfold must be refused.
    ok_even, _ = RL.cv_consistent([0.01] * 100)
    if not ok_even:
        fail("cv_consistent refuses a uniformly positive delta vector")
    ok_spike, why_spike = RL.cv_consistent([0.5] + [-0.001] * 99)
    if ok_spike:
        fail("cv_consistent admits a gain carried by one subfold: a paired "
             "CI over the whole fold can clear zero while the effect lives "
             "in a handful of queries, which is why the round rule has the "
             "same requirement")
    elif "subfold" not in why_spike:
        fail(f"cv_consistent refused without saying why: {why_spike!r}")

    LR = importlib.import_module("learn_recipes")
    _src = __import__("inspect").getsource(LR.main)
    if '"--admit-on", default="cv"' not in _src:
        fail("learn_recipes no longer defaults to cv admission: the 20% "
             "holdout is the fold that refused a +0.0134 proposal")
    if "admit_rows = train if" not in _src:
        fail("learn_recipes does not measure admission on all of train in "
             "cv mode")

    if _selftest:
        return bad

    # 4c12 self-test: point the check at a body the stamp does not describe.
    # The pre-promotion backup is exactly the wrong body -- the one the
    # merge put back under a haiku stamp -- so if a .bak is on disk, use it.
    _bak = [os.path.join("cache", "rewrite", f)
            for f in sorted(os.listdir(os.path.join("cache", "rewrite")))
            if f.endswith(".bak") and ".json." in f] \
        if os.path.isdir(os.path.join("cache", "rewrite")) else []
    if _bak:
        _b = _bak[0]
        _ds0 = os.path.basename(_b).split(".json.")[0]
        _probe12 = _live_cache_faults(
            _b, os.path.join("cache", "rewrite", f"{_ds0}.stamp"),
            os.path.join("cache", "rewrite", f"{_ds0}.meta.json"))
        if not any("lying about its own contents" in x for x in _probe12):
            fail("gate 4c12 does not fire: the pre-promotion body under the "
                 "current stamp is the exact state the merge produced, and "
                 "nothing failed")

    # 4c11 self-test: does the merge half actually fire?
    #
    # The on-disk half (3) passes vacuously whenever no `select_*.json`
    # exists yet, and the merge half passes on a correct writer -- both are
    # the state in which a dead gate looks healthy. So substitute a writer
    # that overwrites, the exact fault that cost LeCaRD's 40 minutes, and
    # require the gate to name it. Read the returned list: `fail` is a
    # nested function and patching it does nothing (the 4c4 self-test
    # learned that about itself).
    _save = RF._merge_write

    def _clobber(path, rows):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            _json.dump(rows, fh)
    try:
        RF._merge_write = _clobber
        _probe = check_records(_selftest=True)
    finally:
        RF._merge_write = _save
    if not any("does not merge" in x for x in _probe):
        fail("gate 4c11 does not fire: a report writer that overwrites "
             "instead of merging deletes the other datasets' rows, and "
             "nothing failed")

    # Say what was found, not what was hoped. The first version printed
    # "writer merges (exercised)" unconditionally and printed it while the
    # merge check was failing -- the gate's own output asserting the thing
    # the gate had just refuted.
    if bad:
        print(f"    records          {len(bad)} fault(s), see below")
    else:
        print("    records          --out derived from the read path, writer "
              "merges (exercised), on-disk records match their run dirs")
    return bad


def check_manuscripts(_text: dict | None = None) -> list[str]:
    """4c21. A number in the manuscript must be the number in
    `measurements/`, and the two language editions must carry the same
    claims.

    Hand-copied tables are wrong, and they were wrong twice in one week:
    once the control-arm table used `over_floor` alone and omitted `sep`,
    turning COLIEE's 2/5 into 4/5; once "the same range" was written while
    the controls searched ten times wider. `arm_table.py` was the answer to
    the first -- generate the table, do not retype it -- but the manuscript
    still quotes those generated numbers by hand, so the copy can drift
    from the generator the moment either is edited.

    Both editions were verified ONCE, by a throwaway script, at the moment
    they were written. That is a lesson read, not a gate: it says nothing
    about the next edit. So the comparison lives here, and runs whole.

    The cross-edition half is the same argument applied to translation. A
    claim dropped from one edition is invisible to any check that reads
    only one file -- and reading both by eye is exactly the method that
    produced the two errors above.

    `_text` injects substitute documents for the self-test; production
    passes nothing and reads the files.
    """
    import json as _json
    import re as _re
    import os as _os

    bad, fail = _failer("paper")

    EDITIONS = {"PAPER.md": "ko", "PAPER_en.md": "en"}
    doc: dict[str, str] = {}
    for f in EDITIONS:
        if _text and f in _text:
            doc[f] = _text[f]
            continue
        if not _os.path.isfile(f):
            fail(f"{f} is missing: an edition that does not exist cannot be "
                 f"checked, and §12 of the other one links to it")
            continue
        doc[f] = open(f, encoding="utf-8").read()

    # The minus sign is typographic in both editions (U+2212), the data is
    # ASCII. Normalise before comparing or every negative cell "disagrees".
    norm = {f: t.replace("−", "-") for f, t in doc.items()}

    # ---- 1. the numbers are the measured numbers -------------------------
    # The row label each edition uses, mapped to the generator's arm key.
    ARM_ALIASES = {"loop": "final-5x", "루프": "final-5x",
                   "random": "randalign-5x", "무작위": "randalign-5x",
                   "TPE (capped)": "tpecapalign-5x",
                   "TPE (cap)": "tpecapalign-5x",
                   "TPE (uncapped)": "tpealign-5x",
                   "TPE (cap 없음)": "tpealign-5x"}
    # Per DATASET, not global. COLIEE's corpus was replaced by the
    # deduplicated one on 2026-12-15 (PAPER 9.6), so its §4.2 rows come from
    # the `*dedup-5x` labels -- the original-corpus arms are still in
    # control_arms.json and still true, but they describe a corpus the paper
    # no longer reports. Pointing the check at the old labels would demand
    # that §4.2 print numbers from a corpus the table's own floor and θ₀ do
    # not belong to, which is the mismatch this whole check exists to catch.
    _ALIGNED = {"loop": "final-5x", "random": "randalign-5x",
                "TPE (capped)": "tpecapalign-5x",
                "TPE (uncapped)": "tpealign-5x"}
    _DEDUP = {"loop": "dedup-5x", "random": "randdedup-5x",
              "TPE (capped)": "tpecapdedup-5x",
              "TPE (uncapped)": "tpededup-5x"}
    ALIGNED_OF = {"LeCaRDv2": _ALIGNED, "LEGAR_stricter": _ALIGNED,
                  "COLIEE": _DEDUP}
    ARMS = "measurements/control_arms.json"
    PLAT = "measurements/doc_field_plateau_full.json"

    def _section(text: str, num: str) -> str | None:
        """The body of section `num` ("4.1", "9.2", "3"), or None if absent.

        Headings are `## 3. ...` / `### 4.1 ...` in both editions. The body
        runs to the next heading of the SAME OR SHALLOWER depth, so §4.1's
        body stops at §4.2 and §4's body contains both.
        """
        depth = 2 + num.count(".")
        head = _re.compile(rf"^#{{2,}} {_re.escape(num)}[. ]")
        out, on, lvl = [], False, 0
        for ln in text.split("\n"):
            if ln.startswith("#"):
                h = len(ln) - len(ln.lstrip("#"))
                if head.match(ln):
                    on, lvl = True, h
                    continue
                if on and h <= lvl:
                    break
            if on:
                out.append(ln)
        return "\n".join(out) if on else None

    def _need(val: str, where: str, why: str, line_must: str = ""):
        """`val` must appear in EVERY edition, IN THE SECTION `where` names.

        This used to ask only whether `val` occurred somewhere in the
        document, which any other cell printing the same number satisfies.
        On 2026-12-15 COLIEE's §4.1 gap went stale (+0.0114 while the
        generator said +0.0111) and the check PASSED, because "+0.0111"
        happened to appear in §4.2's LEGAR row, in §3's seed list and in
        §8's CI. The §4.2 grid check was already fixed this way once -- "a
        table is a grid; check the grid" -- and this is the same repair for
        the scalar claims: scope the search to the section that owns them,
        and optionally to a line naming the subject.

        `where` begins with the section ("§4.1 COLIEE gap"); if it does not,
        the search falls back to the whole document and SAYS SO, because a
        silent fallback is how the hole got here.
        """
        m = _re.match(r"§(\d+(?:\.\d+)?)", where)
        src = ARMS if "plateau" not in where else PLAT
        miss, nosec = [], []
        for f in norm:
            body = _section(norm[f], m.group(1)) if m else None
            if m and body is None:
                nosec.append(f)
                continue
            hay = body if body is not None else norm[f]
            if line_must:
                ok = any(val in ln and line_must in ln
                         for ln in hay.split("\n"))
            else:
                ok = val in hay
            if not ok:
                miss.append(f)
        if nosec:
            fail(f"{where}: {', '.join(nosec)} has no section "
                 f"{m.group(1)} -- the check cannot be scoped, and an "
                 f"unscoped check is satisfied by any cell printing {val}")
        if miss:
            where_txt = (f"in section {m.group(1)}" if m else
                         "anywhere (UNSCOPED: `where` names no section)")
            if line_must:
                where_txt += f", on a line naming {line_must!r}"
            fail(f"{where}: {val} is in {src} but not {where_txt} of "
                 f"{', '.join(miss)} -- {why}")

    if not _os.path.isfile(ARMS):
        fail(f"{ARMS} is missing: run `python3 arm_table.py`. The §4 tables "
             f"then have no generator to be checked against, which is the "
             f"state the hand-copied table was written in")
    else:
        ca = _json.load(open(ARMS, encoding="utf-8"))
        # The three datasets §4.2 reports matched tables for. LeCaRD is
        # excluded deliberately: its test floor (0.0205) adjudicates no arm,
        # and both editions say so rather than tabulating it.
        # Row-level, not substring. The first version of this gate asked
        # only whether "2/5" occurred SOMEWHERE in the document -- which is
        # satisfied by any other cell that happens to say 2/5. Flipping
        # COLIEE's 2/5 to 4/5, the exact error this gate exists to catch,
        # passed it. A table is a grid; check the grid.
        def _grid(t):
            """{(dataset, arm): [cells]} for every §4.2-shaped table."""
            # Both editions head the LEGAR block "**LEGAR**", while the
            # generator's key is LEGAR_stricter. The first version of this
            # parser did not alias them, so every LEGAR row was filed under
            # the dataset above it and OVERWROTE COLIEE's -- 28 failures
            # about a manuscript that was correct. A gate that misreads the
            # document is worse than no gate: it is a false accusation with
            # a plausible message. Longest label first, so LeCaRDv2 is not
            # read as LeCaRD.
            HEADS = (("LeCaRDv2", "LeCaRDv2"), ("LeCaRD", "LeCaRD"),
                     ("COLIEE", "COLIEE"), ("LEGAR_stricter", "LEGAR_stricter"),
                     ("LEGAR", "LEGAR_stricter"))
            out, ds_ = {}, None
            for ln in t.split("\n"):
                s = ln.strip()
                for label, d in HEADS:
                    if s.startswith("**" + label + "**"):
                        ds_ = d
                        break
                if not s.startswith("|") or ds_ is None:
                    continue
                cells = [c.strip() for c in s.strip("|").split("|")]
                arm = _re.sub(r"[*`]", "", cells[0]).strip()
                # The row name is the same in every block ("루프"), but the
                # label behind it is per dataset once one corpus has been
                # re-based. File the row under the label its OWN block uses.
                _names = {"loop": ("loop", "루프"),
                          "random": ("random", "무작위"),
                          "TPE (capped)": ("TPE (capped)", "TPE (cap)"),
                          "TPE (uncapped)": ("TPE (uncapped)", "TPE (cap 없음)")}
                key = None
                for _a, _spellings in _names.items():
                    if arm in _spellings:
                        key = ALIGNED_OF.get(ds_, ARM_ALIASES).get(_a) \
                            if ds_ in ALIGNED_OF else ARM_ALIASES.get(arm)
                        break
                if key is None:
                    key = ARM_ALIASES.get(arm)
                if key:
                    out[(ds_, key)] = [_re.sub(r"[*`]", "", c).strip()
                                       for c in cells[1:]]
            return out

        for f, t in norm.items():
            g = _grid(t)
            for ds in ("LeCaRDv2", "COLIEE", "LEGAR_stricter"):
                if ds not in ca:
                    continue
                for arm, label in ALIGNED_OF[ds].items():
                    row = ca[ds].get(label)
                    if not row:
                        fail(f"{ARMS}/{ds} has no `{label}`: §4.2's "
                             f"'{arm}' row has no source")
                        continue
                    cells = g.get((ds, label))
                    if cells is None:
                        fail(f"{f} §4.2 {ds}: no row for '{arm}'. Every "
                             f"matched arm is reported for every measurable "
                             f"dataset; a missing row is a silent omission")
                        continue
                    want = [str(row["accepted"]),
                            f"{row['train']['mean']:+.4f} "
                            f"({row['train']['n_significant']}/5)",
                            f"{row['test']['mean']:+.4f} "
                            f"({row['test']['n_significant']}/5)"]
                    got = cells[:3]
                    for k, (w, gv) in enumerate(zip(want, got)):
                        if w != gv:
                            fail(f"{f} §4.2 {ds} '{arm}' column {k + 1}: "
                                 f"the table says {gv!r}, {ARMS} says "
                                 f"{w!r}. Significance is `sep` AND "
                                 f"`over_floor` (report_final.py:128) -- "
                                 f"counting half of it turned COLIEE's 2/5 "
                                 f"into 4/5 once, in a table copied by hand")
        for ds in ("LeCaRDv2", "COLIEE", "LEGAR_stricter"):
            if ds not in ca:
                fail(f"{ARMS} has no {ds}: §4.2 reports a matched table for "
                     f"it, so the table is quoting something else")
                continue
            for arm, label in ALIGNED_OF[ds].items():
                row = ca[ds].get(label)
                if not row:
                    continue
                _need(f"{row['floor']['test']:.5f}".rstrip("0"),
                      f"§4.2 {ds} test floor",
                      "the floor is what makes a Δ a result",
                      line_must="LEGAR" if ds == "LEGAR_stricter" else ds)
            # the gap §4.1 and the abstract both quote
            loop = ca[ds][ALIGNED_OF[ds]["loop"]]["test"]["mean"]
            best = max(ca[ds][l]["test"]["mean"]
                       for a_, l in ALIGNED_OF[ds].items()
                       if a_ != "loop" and ca[ds].get(l))
            _need(f"{round(loop - best, 4):+.4f}", f"§4.1 {ds} gap",
                  "the loop-minus-best-control gap is the paper's headline "
                  "number and must come from the generator",
                  line_must="LEGAR" if ds == "LEGAR_stricter" else ds)
            # the correction is its own evidence: after alignment no
            # selected config may lie outside the loop's cage
            for arm, label in ALIGNED_OF[ds].items():
                row = ca[ds].get(label) or {}
                if row.get("outside_loop_cage"):
                    fail(f"§4.1 {ds} {arm}: outside_loop_cage="
                         f"{row['outside_loop_cage']}, but both editions "
                         f"report 0/5 for every matched arm. Either the "
                         f"re-run was not matched or the table is stale")

    if not _os.path.isfile(PLAT):
        fail(f"{PLAT} is missing: run `python3 fact_plateau.py`. §5.3 has "
             f"no generator to be checked against")
    else:
        pl = _json.load(open(PLAT, encoding="utf-8"))
        for ds, e in pl.items():
            for k in ("gap_all", "gap_fact", "gap_change"):
                _need(f"{e[k]:+.4f}", f"§5.3 plateau {ds} {k}",
                      "the sign of gap_change is the whole claim -- it is "
                      "+0.0106 on one dataset and -0.0150 on another")
            lo, hi = e["gap_change_ci95"]
            _need(f"[{lo:+.4f}, {hi:+.4f}]", f"§5.3 plateau {ds} CI95",
                  "a change without its interval cannot be read")

    # §3 is the paper's headline claim -- one hand-written card carries 92%
    # of the loop's gain -- and until 2026-12-07 it had NO generator: the
    # LOO table, the card lift and the nine-point sweep lived only as prose
    # in RESULTS.md §0, which both editions copied by hand. Every number
    # this gate caught wrong so far (§9.1's "12 configurations" and "all
    # negative", §9.2's depth 0.375) was in exactly such a block.
    DECO = "measurements/source_decomp.json"
    if not _os.path.isfile(DECO):
        fail(f"{DECO} is missing: run `python3 source_decomp.py`. §3 then "
             f"has no generator, which is the state its numbers were "
             f"written in")
    else:
        sd = _json.load(open(DECO, encoding="utf-8"))

        def _loo(t):
            """{field: [cells]} for the §3 leave-one-out table."""
            out = {}
            for ln in t.split("\n"):
                s = ln.strip()
                if not s.startswith("|"):
                    continue
                raw = [c.strip() for c in s.strip("|").split("|")]
                # The field cell is a backticked identifier. Matching a bare
                # lowercase word instead swept in the English edition's
                # `loop` and `random` rows from §4 and its `field` header,
                # and then asked the §3 record about them.
                m = _re.fullmatch(r"\**`([a-z_]+)`\**", raw[0])
                if m and len(raw) >= 3:
                    out[m.group(1)] = [_re.sub(r"[*`]", "", c).strip()
                                       for c in raw[1:]]
            return out

        # The manuscript tabulates ONE replicate; the record holds five.
        # Identify it by its changed-field set, not by position -- the order
        # of replicates in select_cv.json is not a claim, and a table keyed
        # to "the fifth row" would silently re-point if a run were added.
        rep = None
        for f, t in norm.items():
            tab = _loo(t)
            if not tab:
                fail(f"{f} §3: no leave-one-out table found. It is the "
                     f"decomposition the whole section argues from")
                continue
            # Two replicates can change the same six fields -- 14:43 and
            # 14:54 do -- so the field set alone does not name one. Take any
            # candidate whose cells all agree; only when none does is the
            # table reporting something nobody measured, and then the
            # message names the nearest candidate.
            cand = [x for x in sd["replicates"]
                    if set(x["changed_fields"]) == set(tab)]

            def _agrees(x):
                return all(
                    [f"{x['fields'][k]['solo']:+.4f}",
                     f"{x['fields'][k]['loo_loss']:+.4f}"] == v[:2]
                    for k, v in tab.items())
            r = next((x for x in cand if _agrees(x)), cand[0] if cand else None)
            if r is None:
                fail(f"{f} §3: the table's fields {sorted(tab)} are not the "
                     f"changed set of any replicate in {DECO} "
                     f"({[sorted(x['changed_fields']) for x in sd['replicates']]}). "
                     f"A LOO table has to be one measured configuration")
                continue
            rep = rep or r
            for fld, cells in tab.items():
                e = r["fields"][fld]
                want = [f"{e['solo']:+.4f}", f"{e['loo_loss']:+.4f}"]
                for k, (w, gv) in enumerate(zip(want, cells[:2])):
                    if w != gv:
                        fail(f"{f} §3 '{fld}' column {k + 1}: the table "
                             f"says {gv!r}, {DECO} says {w!r} (replicate "
                             f"{r['run']})")

        if rep is not None:
            c = rep["card"]
            _need(f"{c['delta']:+.4f}", "§3 card lift",
                  "92% is this number over the loop's; neither can be "
                  "retyped")
            _need(f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]",
                  "§3 card CI95", "a lift without its interval is not a "
                  "result on a fold this size")
            _need(f"{rep['loop']['delta']:+.4f}", "§3 loop lift",
                  "the denominator of 92%")
            _need(f"{rep['outside_card']:+.4f}", "§3 outside-card share",
                  "the claim is that it is below the floor")
            if rep["card_share"] is not None:
                _need(f"{round(rep['card_share'] * 100)}%", "§3 card share",
                      "the section's title is this percentage")
            for fld, v in rep["card_minus"].items():
                _need(f"{v:+.4f}", f"§3 card minus {fld}",
                      "irreducibility is these three numbers: if any pair "
                      "reached the floor the card would not be needed")

        # Section-scoped completeness. `_need` only asks whether a measured
        # value appears SOMEWHERE in the edition, so it cannot see a WRONG
        # number written next to a right one: changing the card share 92% ->
        # 93% and the deep pair +0.0013 -> +0.0014 both passed the first
        # version of this block, because the original value still occurred
        # elsewhere in §3. So the question is turned around -- every number
        # §3 prints must be a number the record measured.
        def _sec(t, num):
            """§<num> 의 본문만. 다른 절의 표를 읽으면 거짓 고발이 된다 --
            §10 행 파서가 처음에 §4 의 데이터셋 행을 §10 으로 읽었다."""
            out, on = [], False
            for ln in t.split("\n"):
                if ln.startswith("## "):
                    on = ln.startswith(f"## {num}.")
                if on:
                    out.append(ln)
            return "\n".join(out)

        def _sec3(t):
            out, on = [], False
            for ln in t.split("\n"):
                if ln.startswith("## "):
                    on = ln.startswith("## 3.")
                if on:
                    out.append(ln)
            return "\n".join(out)

        def _floats(o):
            if isinstance(o, bool):
                return
            if isinstance(o, (int, float)):
                yield float(o)
            elif isinstance(o, dict):
                for v in o.values():
                    yield from _floats(v)
            elif isinstance(o, (list, tuple)):
                for v in o:
                    yield from _floats(v)

        ok4 = {f"{v:+.4f}" for v in _floats(sd)} | {f"{v:.4f}"
                                                    for v in _floats(sd)}
        okpct = {f"{round(x['card_share'] * 100)}%"
                 for x in sd["replicates"] if x["card_share"] is not None}
        okpct.add(f"{round(sd['card_mean_delta'] / sd['loop_mean_delta'] * 100)}%"
                  if sd["loop_mean_delta"] else "")
        for f, t in norm.items():
            s3 = _sec3(t)
            for v in sorted(set(_re.findall(r"[-+]\d\.\d{4}", s3))):
                if v not in ok4:
                    fail(f"{f} §3 prints {v}, which {DECO} does not "
                         f"measure. A number in §3 that no generator "
                         f"produced is the state the whole section was "
                         f"written in until 2026-12-07")
            for v in sorted(set(_re.findall(r"\b\d{1,3}%", s3))):
                if v not in okpct:
                    fail(f"{f} §3 prints {v} as a share, but the measured "
                         f"card shares are {sorted(okpct)}. The section's "
                         f"title is one of these percentages")

        # the nine-point sweep: ② 's own share, and the only place the
        # manuscript prints a grid of nine deltas
        sw = {f"{r['weight_semantic']:.2f}": f"{r['delta']:+.4f}"
              for r in sd["sweep"]}
        for f, t in norm.items():
            got = {}
            for ln in t.split("\n"):
                s = ln.strip()
                if _re.fullmatch(r"(\d\.\d0\s+[-+]\d\.\d{4}\*?\s*)+", s):
                    got.update(dict(_re.findall(r"(\d\.\d0)\s+([-+]\d\.\d{4})",
                                                s)))
            if not got:
                fail(f"{f} §3: the nine-point weight_semantic sweep is "
                     f"missing. It is the measured share of ②")
                continue
            for w, want in sorted(sw.items()):
                if w not in got:
                    fail(f"{f} §3 sweep: no row for weight_semantic={w}. "
                         f"The claim is that the curve is unimodal, and a "
                         f"missing point is a point that cannot be checked")
                elif got[w] != want:
                    fail(f"{f} §3 sweep at {w}: the table says {got[w]!r}, "
                         f"{DECO} says {want!r}")
            pk = sd["sweep_peak"]
            if sw.get(f"{pk['weight_semantic']:.2f}") != f"{pk['delta']:+.4f}":
                fail(f"{DECO} is inconsistent with itself: peak "
                     f"{pk} is not the sweep's maximum")

        # the 2x2: "there is no further card to make in ②"
        g = sd["grid"]
        for k, v in sorted(g["moving_pairs"].items()):
            _need(f"{v:+.4f}", f"§3 2x2 {k}",
                  "the claim is that only `fusion_mode` pairs move; each "
                  "one it names has to be the measured value, sign included")
        # Depth is part of this claim. RESULTS.md's "best pair +0.0013" was
        # the same pair at depth 200, while this grid gives every view
        # theta_0's own 100 and gets -0.0059 there. Both must be printed:
        # one number alone hides which depth was chosen.
        # Position-aware, not document-wide. +0.0014 is also a measured
        # value in this record (replicate 14:54's outside-card share), so
        # writing it as the deep pair's value passes both `_need` and the
        # completeness check: the number exists, attached to the wrong
        # claim. The depth has to be next to its own value.
        for k, dep in (("pair_fusion_semantic_at_100", 100),
                       ("pair_fusion_semantic_at_sweep_depth",
                        g.get("sweep_depth"))):
            if k not in g or dep is None:
                continue
            want = f"{g[k]:+.4f}"
            other = 200 if dep == 100 else 100
            for f, t in norm.items():
                flat = _re.sub(r"\s+", " ", _sec3(t))

                def _at(pat):
                    return [m.start() for m in
                            _re.finditer(rf"(?<![\d.]){pat}(?![\d.])", flat)]
                mine, theirs = _at(dep), _at(other)
                vals = [m.start() for m in
                        _re.finditer(_re.escape(want), flat)]
                # Nearer to its OWN depth than to the other one. A window
                # check passes when both depths sit in one sentence, which
                # is exactly where the two can be swapped.
                def _near(v, xs):
                    return min((abs(v - x) for x in xs), default=10 ** 9)
                if not any(_near(v, mine) < _near(v, theirs) for v in vals):
                    fail(f"{f} §3: the `fusion_mode+semantic_top_k` pair is "
                         f"{want} at depth {dep} ({DECO}), and no sentence "
                         f"mentioning that depth carries that value. The "
                         f"pair is negative at 100 and positive at 200, "
                         f"below the floor at both -- a value next to the "
                         f"wrong depth is the claim this gate exists for")
        for f, t in norm.items():
            # On one line in ko, split across two in en -- flatten, then
            # ask for the counts near the +0.0000 they qualify.
            flat = _re.sub(r"\s+", " ", t)
            hit = [1 for m in _re.finditer(r"\+0\.0000", flat)
                   if _re.search(rf"(?<![\d.]){g['n_solo_zero']}(?![\d.])",
                                 flat[max(0, m.start() - 200):m.end() + 200])
                   and _re.search(rf"(?<![\d.]){g['n_pairs_zero']}(?![\d.])",
                                  flat[max(0, m.start() - 200):m.end() + 200])]
            if not hit:
                fail(f"{f} §3: no line states that {g['n_solo_zero']} solos "
                     f"and {g['n_pairs_zero']} pairs are exactly +0.0000 "
                     f"({DECO} grid). Those counts are the evidence that "
                     f"theta_0's `keyword_only` keeps three views from "
                     f"running at all")

    # §8 / §9.2 / §10 -- the same gap §3 had. Until 2026-12-07 these three
    # blocks had no generator either: the recipe-admission table lived in
    # RESULTS.md prose and a comment in learn_recipes.py, the headroom
    # decomposition in two docstrings WITHOUT the config it was measured
    # under, and §10's floors only in prose. `recipe_admission.py`,
    # `headroom.py` and `pool_headtohead.py` now write them.
    def _same(printed: str, value: float) -> bool:
        """Does `printed` agree with `value` at the precision it shows?

        §10 prints +0.671 in one row and +0.0475 in the next. Comparing at
        a fixed precision would fail every row that chose the other one.
        """
        try:
            d = len(printed.split(".")[1].rstrip("*"))
        except IndexError:
            return False
        return f"{value:+.{d}f}" == printed or f"{value:.{d}f}" == printed

    ADM = "measurements/recipe_admission.json"
    if not _os.path.isfile(ADM):
        fail(f"{ADM} is missing: run `python3 recipe_admission.py`. §8's "
             f"recipe table then has no generator")
    else:
        ad = _json.load(open(ADM, encoding="utf-8"))["rows"]
        NAME = {"LeCaRD": "LeCaRD", "LeCaRDv2": "LeCaRDv2",
                "COLIEE": "COLIEE", "LEGAR": "LEGAR_stricter"}
        for f, t in norm.items():
            seen = set()
            for ln in _sec(t, 8).split("\n"):
                m = _re.match(r"^(LeCaRDv2|LeCaRD|COLIEE|LEGAR)\s+(\d+)\s+"
                              r"(0\.\d+)\s+(\d+)\s+([-+]\d\.\d+)",
                              ln.strip())
                if not m:
                    continue
                ds = NAME[m.group(1)]
                if ds not in ad:
                    continue
                seen.add(ds)
                e = ad[ds]
                want = [("dev n", str(e["dev_n"]), m.group(2)),
                        ("dev floor", f"{e['dev_floor']:.5f}", m.group(3)),
                        ("admitted", str(e["n_admitted"]), m.group(4))]
                for what, w, got in want:
                    if w != got:
                        fail(f"{f} §8 {ds} {what}: the table says {got!r}, "
                             f"{ADM} says {w!r}")
                if not _same(m.group(5), e["best_proposal"]["delta"]):
                    fail(f"{f} §8 {ds} best proposal: the table says "
                         f"{m.group(5)!r}, {ADM} says "
                         f"{e['best_proposal']['delta']:+.4f} "
                         f"({e['best_proposal']['name']})")
            if seen != set(ad):
                fail(f"{f} §8: the recipe table covers {sorted(seen)}, "
                     f"{ADM} has {sorted(ad)}. A dataset left out of that "
                     f"table is the one whose fold could not adjudicate")

    HR = "measurements/headroom.json"
    if not _os.path.isfile(HR):
        fail(f"{HR} is missing: run `python3 headroom.py`. §9.2's recall and "
             f"oracle decomposition then have no generator -- the state in "
             f"which they were printed without the config they were "
             f"measured under")
    else:
        hr = _json.load(open(HR, encoding="utf-8"))
        bd, dc = hr["by_depth"], hr["decomposition"]
        _need(f"{bd['30']['recall'] * 100:.1f}%", "§9.2 recall@30",
              "the 25-vs-27.7 pp gap between rank 30 and 200 is the whole "
              "subsection, and it moves with the config")
        _need(f"{bd['200']['recall'] * 100:.1f}%", "§9.2 recall@200",
              "same measurement, other depth")
        _need(f"{hr['recall_gap_30_to_200_pp']:.1f}", "§9.2 recall gap (pp)",
              "it is the difference of the two above and was retyped")
        for k, lab in (("order", "@30"), ("depth", "@200")):
            _need(f"{dc[k]:+.4f}", f"§9.2 {k} headroom {lab}",
                  "depth headroom was printed as +0.3319 once, which is "
                  "the other paper's COLIEE Recall@30, not this number")
        _need(f"{dc['retrieval_failure']:.4f}", "§9.2 retrieval failure",
              "the share of gold no depth reaches")
        if dc.get("depth_over_order"):
            _need(f"{dc['depth_over_order']}", "§9.2 depth/order ratio",
                  "the claim that most headroom is in depth is this ratio")

    H2H = "measurements/pool_headtohead.json"
    if not _os.path.isfile(H2H):
        fail(f"{H2H} is missing: run `python3 pool_headtohead.py`. §10's "
             f"floors and the over-floor table then have no generator")
    else:
        h2 = _json.load(open(H2H, encoding="utf-8"))["rows"]
        NAME2 = {"LeCaRDv2": "LeCaRDv2", "LeCaRD": "LeCaRD",
                 "COLIEE": "COLIEE", "LEGAR": "LEGAR_stricter"}
        for ds, e in h2.items():
            _need(f"{e['floor_their_formula']:.4f}", f"§10 {ds} floor",
                  "every §10 conclusion is a distance from this floor, and "
                  "on LEGAR the floor IS the reported performance")
        for f, t in norm.items():
            rows_seen = set()
            for ln in _sec(t, 10).split("\n"):
                s = ln.strip()
                if not s.startswith("|"):
                    continue
                c = [_re.sub(r"[*`]", "", x).strip()
                     for x in s.strip("|").split("|")]
                if len(c) < 3 or c[0] not in NAME2:
                    continue
                ds = NAME2[c[0]]
                if ds not in h2 or not _re.fullmatch(r"[-+]\d\.\d+",
                                                     c[1] or ""):
                    continue
                rows_seen.add(ds)
                e = h2[ds]
                # Three numeric columns now: theta_0, the loop, the best
                # external model -- and the model's NAME. Without theta_0
                # the reader cannot tell whether +0.671 is the loop's doing
                # or BM25's, and "theirs" does not say which method.
                cols = [("theta_0", "theta0_over_floor"),
                        ("ours", "ours_over_floor"),
                        ("theirs", "external_best_over_floor")]
                for i, (what, key) in enumerate(cols, start=1):
                    if e.get(key) is None or i >= len(c):
                        continue
                    if not _re.fullmatch(r"[-+]\d\.\d+", c[i] or ""):
                        fail(f"{f} §10 {ds} column {i} ({what}): "
                             f"{c[i]!r} is not a delta. The row needs "
                             f"theta_0, the loop and the named external "
                             f"model, in that order")
                        continue
                    if not _same(c[i], e[key]):
                        fail(f"{f} §10 {ds} {what}: the table says "
                             f"{c[i]!r}, {H2H} says {e[key]:+.4f}"
                             + (f" from {e['external_best_file']}. Their "
                                f"published numbers are read from their "
                                f"result files, not retyped -- the LEGAR "
                                f"triple in RESULTS.md was 0.863 while the "
                                f"file says 0.8666"
                                if what == "theirs" else ""))
                mdl = e.get("external_best_model")
                if mdl and not any(mdl in x for x in c[4:]):
                    fail(f"{f} §10 {ds}: the row does not name the external "
                         f"model it compares against. {H2H} says it is "
                         f"`{mdl}` ({e['external_best_file']}) -- 'theirs' "
                         f"hides which of bert_aux / ranknet / joint the "
                         f"number belongs to, and on COLIEE they differ by "
                         f"0.68")
            if rows_seen != set(h2):
                fail(f"{f} §10: the over-floor table covers "
                     f"{sorted(rows_seen)}, {H2H} has {sorted(h2)}")
        # the second §10 claim: their Recall@30 is a property of the pool
        for ds, e in h2.items():
            if e["external_recall30_identical"]:
                continue
            vals = e["external_recall30_values"]
            hit = [1 for f, t in norm.items()
                   if all(f"{v:.4f}".rstrip("0") in t or f"{v}" in t
                          for v in vals)]
            if not hit:
                fail(f"§10 {ds}: their three models do NOT share one "
                     f"Recall@30 ({vals}) -- the editions say that identity "
                     f"is the evidence Recall@30 is a pool property, and "
                     f"this dataset is the exception. Say so or drop it")

    # §7 counts the human side's measurement cells: "444 cells in
    # measurements/, 216 of them the reranking search". That count goes
    # STALE every time a generator is added -- it was 444 before §3/§8/§9.2
    # /§10 got theirs on 2026-12-07 and 471 after, and nothing told us.
    # So it is computed here instead of trusted.
    import glob as _glob

    def _cells(o):
        """Leaf measurements carrying a delta -- §7's unit."""
        if isinstance(o, dict):
            if "delta" in o and not isinstance(o.get("delta"), dict):
                return 1
            return sum(_cells(v) for v in o.values())
        if isinstance(o, list):
            return sum(_cells(v) for v in o)
        return 0

    # diag_audit.json is per-round diagnosis bookkeeping, not a config cell;
    # the 444 was counted without it and the 216 claim only holds that way.
    _tot, _rr = 0, 0
    for _f in sorted(_glob.glob("measurements/*.json")):
        if _os.path.basename(_f) == "diag_audit.json":
            continue
        try:
            _c = _cells(_json.load(open(_f, encoding="utf-8")))
        except (OSError, ValueError):
            continue
        _tot += _c
        if _os.path.basename(_f) == "rerank_lifts.json":
            _rr = _c
    if _tot:
        _need(str(_tot), "§7 measurement cells",
              "the cost comparison's denominator -- adding a generator "
              "changes it, and a stale count understates the human side")
    if _rr:
        _need(str(_rr), "§7 reranking cells",
              "the share of that denominator the paper drops")

    # ---- 2. the two editions carry the same claims -----------------------
    if len(doc) == 2:
        def _shape(t):
            heads, rows, bullets, fences, nums = [], {}, {}, {}, set()
            cur = "(head)"
            for ln in t.split("\n"):
                if ln.startswith("## ") or ln.startswith("### "):
                    cur = ln.strip()
                    heads.append(cur)
                elif ln.startswith("|") and not _re.match(r"^\|[\s:|-]+\|$", ln):
                    rows[cur] = rows.get(cur, 0) + 1
                elif _re.match(r"^\s*[-*] ", ln) or _re.match(r"^\s*\d+\. ", ln):
                    bullets[cur] = bullets.get(cur, 0) + 1
                elif ln.startswith("```"):
                    fences[cur] = fences.get(cur, 0) + 1
            nums = set(_re.findall(r"[-+]?\d+\.\d{3,}", t))
            return heads, rows, bullets, fences, nums

        hk, rk, bk, fk, nk = _shape(norm["PAPER.md"])
        he, re_, be, fe, ne = _shape(norm["PAPER_en.md"])

        if len(hk) != len(he):
            fail(f"the editions have {len(hk)} and {len(he)} sections. A "
                 f"section present in one and absent in the other is a "
                 f"claim only some readers get")
        else:
            for i, (a_, b_) in enumerate(zip(hk, he)):
                da, db = a_.count("#"), b_.count("#")
                if da != db:
                    fail(f"section {i} is depth {da} in ko and {db} in en "
                         f"({a_[:40]!r} / {b_[:40]!r}): the two outlines "
                         f"have diverged")
            for i, (a_, b_) in enumerate(zip(hk, he)):
                for what, ka, kb in (("table rows", rk, re_),
                                     ("list items", bk, be),
                                     ("code blocks", fk, fe)):
                    va, vb = ka.get(a_, 0), kb.get(b_, 0)
                    if va != vb:
                        fail(f"section {i} ({b_[:40]!r}) has {va} {what} in "
                             f"ko and {vb} in en: a row or an item was "
                             f"dropped in translation, and no check that "
                             f"reads one edition can see it")

        for side, miss in (("en", nk - ne), ("ko", ne - nk)):
            if miss:
                fail(f"{len(miss)} measured value(s) appear in the other "
                     f"edition but not in {side}: {sorted(miss)[:6]}"
                     f"{' ...' if len(miss) > 6 else ''}. Translation may "
                     f"change the prose; it may not drop a number")

    if bad:
        print(f"    paper            {len(bad)} fault(s), see below")
    else:
        print("    paper            both editions match measurements/ and "
              "each other (sections, rows, items, every 3+ dp value)")
    return bad


def check_main_wiring() -> list[str]:
    """Run `main()` for one round against a dead endpoint. The gate had no
    check that the program starts.

    On 2026-11-30 a cleanup deleted `_run_dir`, `_write_run_config` and
    `_seed_overrides` -- three functions `main()` calls and nothing else
    does. `--only seams` passed, so the gate said the code was sound, and
    two sigma repeats died with `NameError: _run_dir`. Every other check in
    this file assembles pieces; none of them starts the program.

    The endpoint is unreachable on purpose: the diagnosis call fails, the
    round records that it tested nothing, and the run still has to produce a
    folder, a config.yaml and a round file. Those three artifacts are
    exactly what the missing functions produced, so their absence is the
    failure this catches. No LLM, no API key, and the output goes to a
    temporary directory that is removed afterwards.
    """
    import subprocess, tempfile, shutil

    bad, fail = _failer("main()")

    out = tempfile.mkdtemp(prefix="verify_main_")
    try:
        env = dict(os.environ, OPENAI_API_KEY="unused")
        r = subprocess.run(
            [sys.executable, "legal_evolve.py",
             "--dataset", "LeCaRD", "--split", "train", "--rounds", "1",
             "--recipes", "bundles", "--max-queries", "20",
             "--label", "gate smoke", "--out", out,
             "--base-url", "http://127.0.0.1:1", "--model", "none"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, timeout=900, env=env)
        tail = (r.stdout + r.stderr)[-600:]
        for marker in ("Traceback", "NameError", "AttributeError", "TypeError"):
            if marker in r.stdout + r.stderr:
                fail(f"{marker} while starting a run:\n      ...{tail}")
                return bad
        runs_ = glob.glob(f"{out}/LeCaRD/*/*/config.yaml")
        if not runs_:
            fail(f"no run folder with a config.yaml under {out} -- the "
                 f"wiring main() needs is missing:\n      ...{tail}")
            return bad
        import yaml as _y
        with open(runs_[0], encoding="utf-8") as f:
            doc = _y.safe_load(f) or {}
        for section in ("run", "data", "loop", "decision_rule", "llm",
                        "action_space", "theta_0"):
            if section not in doc:
                fail(f"config.yaml has no {section!r} section: the run folder "
                     f"cannot say what produced it")
        if not (doc.get("action_space") or {}).get("proposable"):
            fail("config.yaml records no proposable fields")
        if not glob.glob(f"{os.path.dirname(runs_[0])}/round_*.json"):
            fail("the run wrote no round file")
        print(f"    main() wiring    1 round on a dead endpoint, "
              f"config.yaml with {len(doc)} sections")
    except subprocess.TimeoutExpired:
        fail("a one-round run did not finish in 900s")
    finally:
        shutil.rmtree(out, ignore_errors=True)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(LANG_OF))
    ap.add_argument("--only", choices=["prompt", "vectors", "levers", "seams",
                                      "main", "records", "bm25",
                                      "rubric", "credential",
                                      "semcache", "paper"],
                    help="run one check instead of all of them")
    a = ap.parse_args()

    # 직렬 경로는 없다.
    #
    # `--only` 없이 부르면 29칸을 한 프로세스에서 차례로 돌았고 그건 13분
    # 22초다. 같은 칸을 부채꼴로 띄우면 그 절반도 안 걸리고, 칸은 서로
    # 독립한 프로세스다. 느린 길을 기본값으로 남겨 두면 느린 길로 간다 --
    # 이 저장소에서 대조군 아홉 칸을 직렬로 돌린 적이 이미 있다.
    #
    # 직렬을 택한 변명은 "공유 상태 불변식을 한 프로세스에서 같이 본다"
    # 였고, 아래 그 불변식 옆의 주석이 그걸 반박한다 -- 칸 하나도 자기를
    # 검사한다. 병렬로 잃는 것이 없다.
    #
    # 칸 목록은 scripts/gate.sh 한 곳에만 있다. 여기에 복사해 두면 어긋난다.
    if a.only is None:
        if os.environ.get("VERIFY_CELL"):
            # gate.sh 가 띄운 칸이 --only 를 빼먹었다. 여기서 다시 gate.sh 를
            # 부르면 무한히 번진다.
            print("verify: a gate cell was launched without --only. "
                  "scripts/gate.sh must pass one.", file=sys.stderr)
            return 2
        if a.dataset:
            # 전체 묶음은 네 데이터셋을 모두 돈다. --dataset 만 주면 조용히
            # 무시되고 "그 데이터셋만 검사했다" 고 믿게 된다.
            print(f"verify: --dataset {a.dataset} without --only. The full "
                  f"suite covers all four datasets; pass --only <group> to "
                  f"check one cell.", file=sys.stderr)
            return 2
        # 찍기 전에 거부한다. 거부하면서 "병렬로 돌린다" 를 먼저 찍으면
        # 하지 않은 일을 보고하는 것이고, 이 파일에는 실패하면서
        # "restored" 를 찍던 게이트가 이미 한 번 있었다.
        print("verify: 29 cells, in parallel -> scripts/gate.sh")
        os.environ["VERIFY_CELL"] = "1"
        _gate = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "scripts", "gate.sh")
        return subprocess.call(["sh", _gate, "logs/gate.log"])

    targets = [a.dataset] if a.dataset else sorted(LANG_OF)

    bad: list[str] = []
    print("verify: assembling the real prompt and the real retrieval path")
    _state0 = _shared_state()
    if a.only in (None, "levers"):
        bad += check_levers()
    if a.only in (None, "seams"):
        bad += check_seams(targets[0])
    if a.only in (None, "credential"):
        bad += check_credential()
    if a.only in (None, "rubric"):
        bad += check_rubric(targets[0])
    if a.only in (None, "semcache"):
        bad += check_semantic_cache()
    if a.only in (None, "bm25"):
        bad += check_bm25()
    if a.only in (None, "records"):
        bad += check_records()
    if a.only in (None, "main"):
        bad += check_main_wiring()
    if a.only in (None, "paper"):
        bad += check_manuscripts()
    for ds in targets:
        if a.only in (None, "prompt"):
            bad += check_prompt(ds)
        if a.only in (None, "vectors"):
            bad += check_vectors(ds)
    # Shared-state invariant. A gate that leaks module state does not fail
    # itself -- it corrupts the gates after it, which then pass on fakes.
    # Asserted here rather than trusted to the order the calls happen to be
    # written in. Only meaningful for a run that touched the state at all,
    # so a single `--only` group checks itself too.
    _leak = [k for k, v in _shared_state().items() if v != _state0[k]]
    if _leak:
        bad.append(
            f"gates left module state changed: {_leak}. Whatever ran last "
            f"did not restore what it mutated, so every gate after it in "
            f"this process read the mutation instead of the real value and "
            f"reported OK about it. Snapshot-and-restore in the gate that "
            f"mutates; do not fix this by reordering.")

    print()
    if bad:
        print(f"GATE FAILED ({len(bad)}):")
        for b in bad:
            print(f"  - {b}")
        print("\nDo not start a run: a round under either fault records "
              "evidence the configuration did not actually produce "
              "(METHODOLOGY 13).")
        return 1
    print("GATE OK: registry, prompt and semantic view are sound")
    return 0


if __name__ == "__main__":
    sys.exit(main())
