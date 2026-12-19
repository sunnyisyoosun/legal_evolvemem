"""Run EvolveMem's self-evolution loop on legal case retrieval.

The engine is built for QA: it retrieves, generates an answer, and scores the
answer with token-F1. Legal case retrieval has no answer to generate -- the
ranking itself is the output, scored with NDCG@30. Three seams are used so the
engine's own loop (diagnose -> propose -> guard -> revert) stays untouched:

1. `evolution.MultiViewIndex` is replaced by a factory returning the prebuilt
   LegalIndex, which carries the language-aware BM25, the precomputed
   embeddings and the pool mask.
2. `_generate_answer` is overridden to emit the ranked doc ids instead of
   calling an LLM. This removes answer generation from the loop entirely,
   which is most of its cost.
3. The adapter scores those ids against qrels with the project's own metric
   function, so evolution optimises the same number the baselines report.

Usage:
    python legal_evolve.py --dataset LeCaRDv2 --rounds 7 \
        --base-url https://openrouter.ai/api/v1 --model openai/gpt-oss-120b
"""
from __future__ import annotations

import argparse
import logging
import glob, json, os, sys, time
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legal_retriever as L               # patches analyze_query on import
import registry as REG                    # levers + Bundle/Constraint/Rule
import evolvemem.diagnosis as DIAG
import evolvemem.evolution as EV
from evolvemem.benchmarks import BenchmarkAdapter, BenchmarkSample, register_adapter
from evolvemem.evolution import EvolutionConfig, EvolutionEngine
from evolvemem.multi_retriever import RetrievalConfig
from evaluate import (CASE_DIR, QRELS, load_pool, EVAL_K, weak_config,
                      in_split, labeled_qids)
from legal_meta import LANG_OF           # dataset -> corpus language

PRIMARY = "NDCG@30"
TOP_N = 30


# ── Adapter ───────────────────────────────────────────────────────────────
class LegalRetrievalAdapter(BenchmarkAdapter):
    """Scores a ranked list of doc ids against graded relevance judgements."""

    name = "legal_retrieval"
    primary_metric = PRIMARY
    subcategory_keys = ("category",)

    def load(self, path: str, **kw) -> list[BenchmarkSample]:  # pragma: no cover
        raise NotImplementedError("queries are built by build_qa_pairs()")

    def score(self, prediction: str, reference: str, qa: dict) -> float:
        return self.score_all(prediction, reference, qa)[self.primary_metric]

    def score_all(self, prediction: str, reference: str, qa: dict) -> dict:
        qrels = (qa.get("meta") or {}).get("extras", {}).get("qrels") or {}
        ranked = [d for d in str(prediction).split() if d]
        if not qrels:
            return {self.primary_metric: 0.0}
        return L.MBR.compute_query_metrics(ranked, qrels, EVAL_K)


def build_qa_pairs(dataset: str, split: str, use_pool: bool = False,
                   legal_class: str | None = None) -> list[dict]:
    """QA pairs in the engine's shape, carrying qrels and the query row.

    `answer` is unused -- nothing is generated -- but the engine expects the
    key to exist.
    """
    queries = json.load(open(f"{CASE_DIR}/{dataset}_queries.json", encoding="utf-8"))
    labels = L.MBR.load_qrels(QRELS.format(ds=dataset))
    cases = json.load(open(f"{CASE_DIR}/{dataset}_cases.json", encoding="utf-8"))
    docmeta = {m["doc_id"]: m for m in cases}
    pool = load_pool(dataset) if use_pool else None
    out = []
    for q in queries:
        if q["query_id"] not in labels:
            continue
        if not in_split(q, split):
            continue
        if legal_class is not None and q.get("legal_class") != legal_class:
            continue
        gold = [d for d, rel in labels[q["query_id"]].items() if rel > 0][:3]
        out.append({
            "question": q["text"],
            # Unused for scoring -- that comes from qrels -- but it is the
            # field the failure log prints as the reference, so it carries a
            # digest of what a correct case looks like for this query.
            "answer": "GOLD " + " ; ".join(f"{d}[{_describe(docmeta.get(d, {}))}]"
                                           for d in gold),
            "category": int(q.get("category", 0)),
            "meta": {"qid": q["query_id"],
                     "qtype": q.get("legal_class", ""),
                     "extras": {"qrels": labels[q["query_id"]],
                                "row": q,
                                "pool": pool.get(q["query_id"]) if pool else None}},
        })
    return out


# ── Engine ────────────────────────────────────────────────────────────────
class LegalEvolutionEngine(EvolutionEngine):
    """EvolutionEngine whose 'answer' is the ranking itself."""

    def __init__(self, *a, index: L.LegalIndex, **kw):
        super().__init__(*a, **kw)
        self.index = index
        self._install_bundle_cap_seam()
        self._install_history_seam()

    def _install_history_seam(self) -> None:
        """Make `attempt_history`'s delta the quantity the rule actually used.

        The engine records `delta = overall_f1 - best_f1` for every round,
        including under `--update-rule paper`, where the accept decision is
        `(prev_f1 - overall_f1) <= tau_rev` -- a drop against the PREVIOUS
        round, not a gain against the best. So in paper mode the history the
        LLM reads reports a different quantity from the one that decided the
        round it is reading about. A round kept because it barely dropped
        from the previous one can appear in the history as `delta=-0.0400`,
        and the LLM's reasonable conclusion ("that move failed badly") is
        about a number the rule never consulted.

        `attempt_history` reaches the model only when `elitist` is set, and
        paper mode branches INSIDE the elitist block, so this is live
        whenever that rule is chosen -- not a dormant path.

        Under the default `elitist` rule the recorded delta is already the
        deciding quantity, so this seam does nothing and says nothing.
        """
        inner = self.diagnostics.diagnose

        def wrapper(*a, attempt_history=None, **kw):
            if (attempt_history
                    and getattr(self.config, "update_rule", "") == "paper"):
                prev = None
                for entry in attempt_history:
                    after = entry.get("f1_after")
                    if prev is not None and after is not None:
                        # The deciding quantity, with the engine's own number
                        # kept beside it rather than overwritten: the round
                        # record and this history must stay reconcilable.
                        entry["delta_vs_best"] = entry.get("delta")
                        entry["delta"] = after - prev
                        entry["delta_is"] = "drop from the previous round (tau_rev rule)"
                    prev = after if after is not None else prev
            return inner(*a, attempt_history=attempt_history, **kw)

        self.diagnostics.diagnose = wrapper

    def _install_bundle_cap_seam(self) -> None:
        """A Bundle widens this round's step cap instead of spending a slot.

        The vendor path for an invoked recipe does two things: it merges the
        recipe's `proposal` and it charges one slot for the whole card. A
        Bundle has no proposal -- that is the point of the type -- so under
        the vendor rule it would cost a slot and set nothing.

        What a Bundle means is narrower: *these fields are not independent,
        so moving them together must not cost one slot each*. So the seam
        adds, to this round's cap, the number of BUNDLE fields the LLM
        actually proposed. Fields outside the bundle keep competing for the
        original cap, which is what stops an invoked bundle from becoming a
        free-for-all round that no later diagnosis can attribute.

        The same hook also records what the vendor's range clamp did to the
        LLM's numbers, because this is the one place where the raw proposal
        (`report.parameter_suggestions`) and the applied value are both in
        hand -- see `_record_clamps`.

        Wrapping the bound method on our own diagnostics object rather than
        editing `evolvemem.diagnosis`: same seam policy as the rest of this
        module (METHODOLOGY 2 "seam"). `invoked_recipe` is cleared only for
        the duration of the vendor call -- evolution.py records it in the
        round history afterwards, and a bundle that vanished from the record
        would make the run unreadable.
        """
        inner = self.diagnostics.suggest_config_update

        # The default was the vendor's `"locomo"`. In a real run it never
        # applies -- `evolution.py` passes `self.adapter.name` -- but with
        # that word as the fallback, an adapter that was ever None would
        # silently switch the vendor to LoCoMo semantics: `benchmark_allows`
        # would start admitting `locomo_*` proposals, and `_build_todo` would
        # append the five `locomo_cat*` TODO lines to the prompt. Defaulting
        # to our own adapter's name makes the fallback inert instead.
        def wrapper(report, current_config,
                    benchmark=LegalRetrievalAdapter.name, max_changes=None):
            unreachable = _record_clamps(report, current_config)
            name = getattr(report, "invoked_recipe", None)
            bundle = REG.bundle_by_name(name)
            cap = max_changes
            if bundle is not None:
                proposed = set(report.parameter_suggestions or {})
                free = proposed & set(bundle.fields)
                cap = None if max_changes is None else max_changes + len(free)
                print(f"  bundle {name}: cap {max_changes} -> {cap} "
                      f"(free: {', '.join(sorted(free)) or 'none proposed'})",
                      flush=True)
            try:
                if bundle is not None:
                    report.invoked_recipe = None  # no slot for a card that sets nothing
                out = inner(report, current_config, benchmark=benchmark,
                            max_changes=cap)
            finally:
                if bundle is not None:
                    report.invoked_recipe = name  # keep it in the round history
            # AFTER the vendor call, because which proposals the step cap
            # dropped depends on the vendor's own impact ordering. Predicting
            # it here would mean reimplementing `_impact_tier` and drifting
            # from it silently -- the very fault being fixed.
            _record_refusals(report, current_config, out, cap, unreachable)
            _record_category_fates(report, current_config, out, cap)
            return out

        self.diagnostics.suggest_config_update = wrapper

    def _generate_answer(self, question, retrieved, category, qa=None) -> str:
        """Return the retrieved doc ids, space-separated. No LLM call."""
        return " ".join(self.index.resolve(retrieved)[:TOP_N])

    def _verify_answer(self, question, retrieved, candidate, category, qa=None,
                       style: str = "strict") -> str:
        """No-op. The second pass rewrites a natural-language answer, which
        here is a ranked list of document ids -- rewriting it destroys the
        ranking. Left reachable so the engine may still toggle the dimension;
        it simply has no effect in a retrieval task."""
        return candidate


# Dimensions that exist in RetrievalConfig but cannot affect a retrieval task:
# answer-generation levers (nothing is generated) and LoCoMo's per-split prompt
# flags. Left in the config so the engine stays intact, but hidden from the
# diagnosis prompt -- otherwise the LLM spends every round proposing them and
# every round is rejected with delta +0.0000.
# Step-cap contention order, and the order the prompt states. ONE object for
# both: `DIAG.set_impact_tiers` makes the engine sort proposals by it when the
# cap truncates, and `diagnosis_prompts.render_priority` renders the PRIORITY
# ORDER section from it. Written out twice, the stated priority and the actual
# truncation order would drift and only the engine's would be real.
IMPACT_TIERS = {
    "fusion_mode": 1, "semantic_top_k": 1, "weight_semantic": 1,
    "structured_top_k": 2, "enable_chapter_filter": 2,
    "enable_entity_swap": 2, "entity_swap_keyword_k": 2,
    "keyword_top_k": 3, "weight_keyword": 3, "weight_structured": 3,
    "enable_query_rewrite": 3, "mmr_diversity_weight": 4,
}

INERT_DIMENSIONS = (
    "locomo_cat", "answer_style", "enable_answer_verification",
    "verification_style", "answer_model",
)


def diagnosis_report(score=None, zero=None, low=None, **kw):
    """A `DiagnosisReport` built with our metric's names on the way in.

    The vendor's field is `overall_f1`, and in this pipeline it holds
    NDCG@30. Renaming the field itself is not an addition -- 28 call sites
    in the engine write or read it, and the prompt templates use it as a
    `.format()` key that must match what the engine passes -- so the name
    stays there and stops here, like `qa_score` for the result objects.
    (The prompt text itself already reads "Score (NDCG@30)": the key is
    only a placeholder name, so nothing the LLM sees says f1.)
    """
    if score is not None:
        kw["overall_f1"] = score
    if zero is not None:
        kw["zero_f1_count"] = zero
    if low is not None:
        kw["low_f1_count"] = low
    return DIAG.DiagnosisReport(**kw)


def qa_score(r) -> float:
    """This QA result's score. It is NDCG@30, whatever the field is called.

    The vendor's `QAResult` names it `f1` and renaming that field would be a
    change to its data model, not an addition -- so the name stays there and
    stops here. Our own code reads scores through this, so `f1` does not
    appear in it and nobody has to remember that it means something else.
    """
    return r.f1


def _gold_ids(reference: str) -> set[str]:
    """Gold doc ids out of the reference string build_qa_pairs writes.

    That string is "GOLD id[digest] ; id[digest] ; ...". Parsing it couples
    this to that format, so every caller treats an empty result as "unknown"
    and drops the line rather than reporting a zero it did not measure.
    """
    ref = (reference or "").strip()
    if not ref.startswith("GOLD"):
        return set()
    out = set()
    for part in ref[4:].split(";"):
        tok = part.strip().split("[", 1)[0].strip()
        if tok:
            out.add(tok)
    return out


def _failure_summary(report, results, cat_total, cat_zeros) -> list[str]:
    """Failure summary for a ranking task.

    Replaces the engine's answer-generation summary, whose every line read
    `prediction` as prose (diagnosis.set_failure_summary_fn has the audit of
    what each one reported on a list of document ids). The lines here are
    the two things the rubric asks the LLM to tell apart -- a document that
    never entered the candidate set versus one that was found and outranked
    -- plus the window that distinction is visible within.
    """
    import diagnosis_prompts as _DP
    import statistics as _st
    names = _CAT_NAMES or {}
    lines = []
    if cat_zeros:
        lines.append(_DP.t("fail.zero_by_cat"))
        for cat in sorted(cat_total):
            lines.append(_DP.t("fail.zero_row").format(
                label=names.get(cat, f"class{cat}"),
                zero=cat_zeros.get(cat, 0), total=cat_total[cat]))
    low = sum(1 for r in results if 0 < qa_score(r) < 0.3)
    if low:
        lines.append(_DP.t("fail.low_band").format(n=low, total=len(results)))

    zeros = [r for r in results if qa_score(r) == 0]
    if zeros:
        absent = below = unknown = contradiction = 0
        for r in zeros:
            gold = _gold_ids(r.reference)
            if not gold:
                unknown += 1
                continue
            ranked = str(r.prediction or "").split()
            best = next((i for i, d in enumerate(ranked) if d in gold), None)
            if best is None:
                absent += 1
            elif best >= TOP_N:
                below += 1
            else:
                # A relevant document inside the scored window cannot give
                # NDCG@K = 0. Reaching this means `reference` and the qrels
                # disagree -- most likely because _gold_ids is parsing a
                # format build_qa_pairs no longer writes. Counting it as
                # either bucket would publish a number from a broken parse.
                contradiction += 1
        # Claim the split only when it was measurable for EVERY zero query.
        if not unknown and not contradiction:
            lines.append(_DP.t("fail.split").format(
                z=len(zeros), absent=absent, below=below, k=TOP_N))
        elif contradiction:
            print(f"  [diag] failure split suppressed: {contradiction} "
                  f"zero-score quer(ies) have a relevant document inside "
                  f"top-{TOP_N}. _gold_ids may be parsing a stale reference "
                  f"format -- check build_qa_pairs's `answer` field.",
                  flush=True)
    lens = [len(str(r.prediction or "").split()) for r in results]
    if lens:
        lines.append(_DP.t("fail.ranklen").format(
            med=int(_st.median(lens)), lo=min(lens), hi=max(lens)))
    return lines


def _category_breakdown(results, sub_breakdown) -> str:
    """{category_breakdown} for a ranking task.

    The engine keys this block on `"|".join(subcategory)`, which for our
    adapter (`subcategory_keys = ("category",)`) is the bare integer -- so it
    printed "1: mean=0.512 (n=45)" while the failure summary beside it called
    the same class by its chapter name. Both are needed: the integer is the
    key `per_category_overrides` must use, and the name is the only thing
    that says what the class IS. This prints both and says which is which.
    """
    import diagnosis_prompts as _DP
    names = _CAT_NAMES or {}
    rows = []
    for key, vals in sorted(sub_breakdown.items(), key=lambda kv: _cat_key(kv[0])):
        cat = key.split("|")[0]
        rows.append(_DP.t("cat.row").format(
            cat=cat, label=names.get(_as_int(cat), f"class{cat}"),
            metric=PRIMARY, mean=sum(vals) / len(vals), n=len(vals)))
    if not rows:
        return _DP.t("cat.none")
    return "\n".join(rows) + "\n" + _DP.t("cat.key_note")


# How many samples of each kind to show per category. The built-in block
# took 3 zero-score queries per category and nothing else, which on 7-8
# categories is ~24 samples and makes {sample_failures} the largest block in
# the prompt by far -- larger than the template and the recipe block
# together. Adding a second stratum on top of that would have doubled it, so
# the budget is REALLOCATED instead: fewer of each kind, both kinds present.
# A zero-score sample where the relevant document is simply absent looks the
# same every time; an ordering sample shows what outranked it, which is the
# thing the rubric asks the LLM to read.
SAMPLES_PER_CAT = {"zero": 1, "low": 1}
LOW_BAND = 0.3


def _rank_note(r, caps) -> str:
    """Header line: where the relevant documents actually landed.

    This is the per-query form of the recall/ordering split in the failure
    summary. Without it an ordering failure and a total miss render as the
    same thing -- a list of document ids the LLM cannot locate the gold in.
    """
    import diagnosis_prompts as _DP
    names = _CAT_NAMES or {}
    label = names.get(r.category, r.qtype or "?")
    gold = _gold_ids(r.reference)
    ranked = str(r.prediction or "").split()
    hits = [i + 1 for i, d in enumerate(ranked) if d in gold]
    if gold and hits:
        return _DP.t("sample.head_rank").format(
            cat=r.category, label=label, score=qa_score(r),
            ranks=", ".join(str(h) for h in hits[:5]), n=len(ranked))
    return _DP.t("sample.head_miss").format(
        cat=r.category, label=label, score=qa_score(r))


def _sample_failures(by_cat, caps, results) -> str:
    """{sample_failures}, sampling BOTH failure kinds.

    The engine samples `zeros` only, so the rubric's second case -- score
    above zero, relevant document retrieved and then outranked -- was asked
    about but never shown. `by_cat` is still the engine's zero grouping; the
    low band is taken from `results`, which the seam now also passes.
    """
    import diagnosis_prompts as _DP
    from collections import defaultdict
    low_by_cat = defaultdict(list)
    for r in results or []:
        if 0 < qa_score(r) < LOW_BAND:
            low_by_cat[r.category].append(r)

    lines = []
    for cat in sorted(set(by_cat) | set(low_by_cat)):
        picks = (list(by_cat.get(cat, []))[:SAMPLES_PER_CAT["zero"]]
                 + list(low_by_cat.get(cat, []))[:SAMPLES_PER_CAT["low"]])
        for r in picks:
            lines.append(_rank_note(r, caps))
            lines.append(_DP.t("sample.body").format(
                q=r.question[:caps["question"]],
                # The "GOLD " prefix is build_qa_pairs's marker and is what
                # _gold_ids keys on, but the label already says these are the
                # relevant documents, so it is noise in front of the LLM.
                ref=_strip_gold(r.reference)[:caps["field"]]))
            if r.retrieved_sources:
                shown = r.retrieved_sources[:caps["retrieved_shown"]]
                lines.append(_DP.t("sample.retrieved").format(
                    shown=" ; ".join(str(x) for x in shown)))
    if not lines:
        return _DP.t("sample.none")
    return _DP.t("sample.strata") + "\n\n" + "\n".join(lines)


def _strip_gold(reference: str) -> str:
    ref = str(reference or "").strip()
    return ref[5:].lstrip() if ref.startswith("GOLD ") else ref


def _as_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return x


def _cat_key(key: str):
    """Sort "10" after "9". The engine sorts these keys as strings."""
    v = _as_int(key.split("|")[0])
    return (0, v) if isinstance(v, int) else (1, str(v))


_CAT_NAMES: dict = {}


# "measured" (the seam above) or "engine" (the vendor's LoCoMo caps, as a
# control arm). Set from --int-ranges before the context is installed.
INT_RANGE_MODE = "measured"


def _install_diagnosis_context(qa_pairs: list[dict], dataset: str) -> None:
    """Tell the diagnosis LLM what our categories actually are.

    The engine labels categories with LoCoMo's splits (1=SingleHop,
    5=Adversarial, ...). Ours are penal-code chapters,
    so without this the LLM reads a Chinese case-law run as a conversational
    QA one and proposes accordingly.
    """
    names = {}
    for qa in qa_pairs:
        cat = int(qa.get("category", 0))
        label = (qa.get("meta") or {}).get("qtype") or ""
        if cat and cat not in names:
            names[cat] = label or f"class{cat}"
    DIAG.set_category_names(names)
    global _CAT_NAMES
    _CAT_NAMES = names
    # Our own failure summary. The engine's reads `prediction` as free text
    # an answer LLM wrote; ours is a ranked list of document ids, so its
    # abstention line printed 0 every round, its wrong-answer line restated
    # zero_f1_count, and its "paraphrase symptom" line fired on
    # `len(pred.split()) >= 4 and len(ref.split()) <= 3` -- true for most of
    # our queries, reported as a symptom of prose this system never writes.
    DIAG.set_failure_summary_fn(_failure_summary)
    # Same reason, for the other two report-built blocks. The breakdown also
    # gains the chapter names it never had, beside the integer keys that
    # per_category_overrides needs.
    DIAG.set_category_breakdown_fn(_category_breakdown)
    DIAG.set_sample_failures_fn(_sample_failures)
    # And no invented move when the diagnosis fails. Both fallback branches
    # tune max_context, which is not in our action space, and the branch that
    # would fire is gated on `wrong_answer_count > zero_f1_count * 0.6` --
    # always true once abstention_count is structurally 0.
    DIAG.set_heuristic_fallback(False)
    DIAG.set_prompt_exclude(INERT_DIMENSIONS)
    # Drop `first_found` from the values the diagnosis LLM may propose.
    #
    # `set_action_fields` below restricts WHICH fields are proposable; it says
    # nothing about which VALUES. `fusion_mode` is the one field where that
    # gap matters, because its enum is not four levels of one axis: `*_only`
    # gates which views even RUN (multi_retriever.retrieve_multiview checks
    # `fusion_mode not in ("keyword_only", ...)` before each search) and
    # `first_found` is a concatenation in a fixed view order with no sort, so
    # with semantic_top_k >= max_context the first view takes every slot.
    # Measured on LeCaRDv2 test: first_found (semantic 100 + BM25 100) 0.2797,
    # identical to semantic_only, against keyword_only 0.3948. A round that
    # proposes it spends a step-cap slot to measure a different mode's score.
    #
    # The class attribute is overridden rather than the vendor file edited:
    # same seam policy as the rest of this module (METHODOLOGY 2 "seam").
    # `*_only` stays for now -- theta_0 IS `keyword_only`, and whether it is
    # equivalent to rrf with every auxiliary depth at 0 is an open measurement
    # (METHODOLOGY 2, the -0.010 left unexplained).
    _EV = DIAG.MemoryDiagnostics.ENUM_VALUES
    DIAG.MemoryDiagnostics.ENUM_VALUES = {
        **_EV, "fusion_mode": set(_EV["fusion_mode"]) - {"first_found"},
    }
    # Every "F1" in the engine's own summary is our NDCG@30.
    #
    # `DiagnosisReport.summary()` writes "Overall F1", "Zero-F1", "Low-F1"
    # and "Category F1", and that string goes into TWO places: the prompt the
    # diagnosis LLM reads, and `diagnosis_summary` in the round record. The
    # number is right -- `overall_f1` averages what our adapter's `score()`
    # returned, which is NDCG@30 (the run log's "Round 0: F1=0.3885" and an
    # independent NDCG@30 re-score of the same config agree to four places).
    # The NAME is a LoCoMo leftover, and it is not cosmetic in either place.
    #
    # In the prompt it is a false statement to the model doing the reasoning:
    # F1 balances precision against recall over a SET, NDCG@30 scores the
    # ORDER of a ranked list, and advice that makes sense for one can be
    # wrong for the other ("raise recall, F1 will follow" is not how a
    # ranking metric moves). In the record it is a trap for whoever reads
    # `best_f1` out of the JSON a month from now.
    #
    # Relabelled by wrapping the bound method on the class -- same seam
    # policy as ENUM_VALUES and INT_RANGES, no vendor edit. The label is
    # built from PRIMARY rather than typed, so it cannot drift from the
    # metric actually being scored.
    _summary = DIAG.DiagnosisReport.summary
    _RELABEL = (("Overall F1:", f"Overall {PRIMARY}:"),
                ("Zero-F1:", f"Zero-{PRIMARY}:"),
                ("Low-F1 (", f"Low-{PRIMARY} ("),
                ("Category F1:", f"Category {PRIMARY}:"))

    def _summary_in_our_metric(self) -> str:
        out = _summary(self)
        for old, new in _RELABEL:
            out = out.replace(old, new)
        return out

    DIAG.DiagnosisReport.summary = _summary_in_our_metric
    # And the INTEGER ranges, for the same reason one layer down: the enum
    # override says which VALUES of a str field are legal, this says which
    # values of an int field are reachable at all.
    #
    # The vendor's are LoCoMo-era ceilings and every one of them sits BELOW
    # the region we measured. `semantic_top_k` was capped at 40 while the
    # measured knee is 100 (JOURNAL 47), and `keyword_top_k` at 20 while
    # theta_0 itself runs at 100 -- a cap below the baseline, so a proposal
    # could only degrade the baseline it was trying to beat.
    #
    # This was not a dormant defect. In the 2026-11-27 LeCaRDv2 run the
    # diagnosis LLM asked for `semantic_top_k` 200, 200, 150 and 80 across
    # four rounds and was handed 40 every time; `keyword_top_k` 200 and 150
    # became 20, which is why round 2 scored 0.3210 against theta_0's 0.3885.
    # Four REJECT verdicts were verdicts on values nobody proposed -- R3 in
    # its largest form, and every loop run before this one (16 of them, plus
    # the five sigma_run repeats) was inside the same box.
    #
    # The new ceiling is 200, not unbounded: k in {30, 100, 200} is what we
    # measured, so 200 is the edge of the evidence rather than an
    # extrapolation. Letting the LLM reach it matters even where the answer
    # is "no" -- `keyword_top_k` above 100 is inert under RRF's 1/(60+rank)
    # discount (JOURNAL 42), and a loop that cannot propose 150 cannot
    # discover that inertness, it can only be prevented from trying.
    # `--int-ranges engine` keeps the vendor's caps instead, which is the
    # ONLY way to measure what this seam is worth. The 11-22 runs and the
    # 11-30 runs differ in the ranges AND in four other things that reach
    # the prompt (the refused rule dropping a field, the clamp and refusal
    # blocks, the JSON repair), so the +0.0090 -> +0.0182 gap between them
    # cannot be attributed here. Reproducing the old ceiling as a CHOICE,
    # with everything else held at today's code, is what isolates it.
    #
    # The gate refuses this range (verify.py 4e: it cannot express theta_0's
    # own keyword_top_k). That is correct and is the point -- so the run
    # says so out loud and records it, or a control arm becomes
    # indistinguishable from a broken run six weeks from now.
    if INT_RANGE_MODE == "engine":
        print("!! --int-ranges engine: keeping the vendor's LoCoMo caps "
              "(semantic 40, keyword 20, structured 15, swap 20). The "
              "measured knee is 100 and theta_0 runs keyword_top_k at 100, "
              "so this range cannot express the baseline. CONTROL ARM ONLY.",
              flush=True)
    else:
        _VIEW_DEPTH = (0, 200)
        DIAG.MemoryDiagnostics.INT_RANGES = {
            **DIAG.MemoryDiagnostics.INT_RANGES,
            "semantic_top_k": _VIEW_DEPTH,
            "keyword_top_k": _VIEW_DEPTH,
            "structured_top_k": _VIEW_DEPTH,
            "entity_swap_keyword_k": _VIEW_DEPTH,
        }
    # Restrict the action space to the fields MEASURED to change the ranking
    # in this pipeline (measurement.EFFECTIVE_FIELDS: 12 of 45; see that
    # module for the probe). Before this, 37% of the field changes the loop
    # made over 16 runs landed on fields that cannot move the metric --
    # `enable_intent_planning` 28 times, `entity_swap_semantic_k` 18,
    # `intent_final_context` 12 -- each one a step-cap slot spent on a round
    # that could not teach anything. The remaining 33 fields stay in
    # RetrievalConfig at their defaults; they are simply not offered.
    import measurement as _RLF
    # Per-dataset, not global. `enable_query_rewrite` reads a precomputed
    # rewrite per query from cache/rewrite/<dataset>.json; where that file
    # does not cover this query, `legal_retriever.expand_query` returns the
    # query unchanged, so on an uncovered query the field cannot move the
    # ranking at all. Offering a dead field is what section 26 removed 33
    # other fields for: every proposal of it spends a step-cap slot on a
    # round that can only measure +0.0000, and `inert_report` can then only
    # explain the waste after the fact.
    fields = list(_RLF.EFFECTIVE_FIELDS)
    dropped = []
    # The predicate is the cache's CONTENT, not "does the file exist": an
    # existing but empty cache/rewrite/<ds>.json is exactly as inert as a
    # missing one and a file-existence proxy would pass it.
    # ...and not "is the dict non-empty" either: see
    # `legal_retriever.MIN_REWRITE_COVERAGE`. A partially generated cache
    # leaves `expand_query` returning the untouched query for every id it
    # misses, so the lever acts on a fraction of the corpus and reports the
    # diluted mean as the rule's effect.
    # The denominator is the dataset's labelled ids, NOT ids read off
    # `qa_pairs`: those pairs carry a query id in some shapes and not in
    # others, and the shape that carries none made a fully covered cache
    # read as 0/0 -- the gate reporting the opposite of the truth. One
    # selection, shared with the cache generator and with verify.py.
    _cov_n, _cov_tot, _cov = L.rewrite_coverage(dataset, labeled_qids(dataset))
    if _cov < L.MIN_REWRITE_COVERAGE:
        if "enable_query_rewrite" in fields:
            fields.remove("enable_query_rewrite")
            dropped.append(
                f"enable_query_rewrite (rewrite cache covers {_cov_n}/"
                f"{_cov_tot} = {_cov:.1%} of {dataset}, under "
                f"{L.MIN_REWRITE_COVERAGE:.0%}; {L.REWRITE_DIR})"
                if _cov_n else
                f"enable_query_rewrite (no rewrites for {dataset} "
                f"in {L.REWRITE_DIR})")
    else:
        # The cache exists, so the lever CAN act -- but a Rule that was
        # measured and refused should not be offered either. Refused means
        # `measure.py rules` ran and the three gates said no (CI over zero,
        # mean over this dataset's noise floor, endpoint over theta_0);
        # offering it anyway spends step-cap slots on a move already shown
        # not to clear the bar on this corpus.
        #
        # UNMEASURED IS NOT REFUSED. A rule nobody has measured stays in the
        # action space and says so in the log: "tried and failed" and "never
        # exercised" must not look alike (METHODOLOGY 13), and the cold-start
        # case -- a new dataset, a new rule -- is the unmeasured one.
        _ok, _refused = _RLF.admitted_rules(dataset)
        if _refused and not _ok and "enable_query_rewrite" in fields:
            fields.remove("enable_query_rewrite")
            dropped.append("enable_query_rewrite (every measured rule was "
                           "refused on this dataset: "
                           + "; ".join(f"{n} -- {why}" for n, why in _refused)
                           + ")")
    # Reranking: same two gates as the rewrite lever, in the same order.
    # A cache that does not cover a query leaves `apply_rerank` returning
    # the fused order untouched, so an uncovered fold measures the lever on
    # a fraction of the corpus (R3); and a depth the measurement refused
    # must not stay proposable.
    _rk_n, _rk_tot, _rk_cov = L.rerank_coverage(dataset, labeled_qids(dataset))
    _rk_fields = ("enable_rerank", "rerank_top_k", "rerank_alpha")
    def _drop_rerank(why: str) -> None:
        for f in _rk_fields:
            if f in fields:
                fields.remove(f)
        dropped.append(", ".join(_rk_fields) + " (" + why + ")")
    if _rk_cov < L.MIN_REWRITE_COVERAGE:
        if any(f in fields for f in _rk_fields):
            _drop_rerank(
                f"rerank cache covers {_rk_n}/{_rk_tot} = {_rk_cov:.1%} of "
                f"{dataset}, under {L.MIN_REWRITE_COVERAGE:.0%}; "
                f"{L.RERANK_DIR}" if _rk_n else
                f"no rerank cache for {dataset} in {L.RERANK_DIR}")
    else:
        _rk_ok, _rk_ref = _RLF.admitted_rerank(dataset)
        if not _rk_ok:
            # Refused and UNMEASURED both end here, and that is the fix to
            # the hole the stamped key opened: the old test was `_rk_ref and
            # not _rk_ok`, so a cache whose rows all sat under a different
            # stamp read as "nothing refused" and left the lever proposable
            # with zero measurement behind it. An unmeasured input is not a
            # licence (R3).
            _drop_rerank(
                "every measured setting was refused for this cache: "
                + "; ".join(f"top_k@alpha {d} -- {w}" for d, w in _rk_ref)
                if _rk_ref else
                "the cache covers the fold but nothing is measured for this "
                "model -- run `measure.py rerank`")
        else:
            # The loop gets the admitted INTERVAL, not the best alpha. The
            # peak moves between folds (LeCaRDv2 depth 100: 0.5 on train,
            # 0.25 on val), so pinning the argmax would hand tier (2) a
            # hand-tuned constant dressed as a measurement.
            _rng = _RLF.rerank_alpha_range(dataset)
            if _rng:
                DIAG.MemoryDiagnostics.FLOAT_RANGES = {
                    **DIAG.MemoryDiagnostics.FLOAT_RANGES,
                    "rerank_alpha": _rng,
                }
        print(_RLF.rerank_status(dataset), flush=True)

    # The expansion lever: the same two gates, in the same order, for the
    # same reasons. The difference is which one usually fires. For rewrite
    # and rerank the coverage gate is the rare case and the refusal gate the
    # common one; here the lever was admitted on exactly ONE of the three
    # datasets measured, so on two of four this drop is the measurement
    # speaking, not a missing cache.
    _ex_n, _ex_tot, _ex_cov = L.expansion_coverage(dataset,
                                                  labeled_qids(dataset))
    if _ex_cov < L.MIN_REWRITE_COVERAGE:
        if "expand_top_terms" in fields:
            fields.remove("expand_top_terms")
            dropped.append(
                f"expand_top_terms (expansion cache covers {_ex_n}/{_ex_tot}"
                f" = {_ex_cov:.1%} of {dataset}, under "
                f"{L.MIN_REWRITE_COVERAGE:.0%}; {L.EXPAND_CACHE})"
                if _ex_n else
                f"expand_top_terms (no expansion cache for {dataset} in "
                f"{L.EXPAND_CACHE})")
    else:
        _ex_ok, _ex_ref = _RLF.admitted_expansion(dataset)
        if not _ex_ok and "expand_top_terms" in fields:
            fields.remove("expand_top_terms")
            dropped.append(
                "expand_top_terms (every measured m was refused on this "
                "dataset: "
                + "; ".join(f"m{m} -- {w}" for m, w in _ex_ref) + ")"
                if _ex_ref else
                "expand_top_terms (the cache covers the fold but nothing is "
                "measured -- run `measure.py expand-g2`)")
        elif _ex_ok:
            # The admitted INTERVAL, not the peak. m5 is the argmax on
            # LeCaRDv2 train and pinning it would hand tier (2) a
            # hand-tuned constant dressed as a measurement -- the same
            # clause that keeps `rerank_alpha` a range. The lower end is 0
            # because that is theta_0: the lever off. The upper end is what
            # the measurement REFUSED (m20), not what it liked best.
            _ex_rng = _RLF.expand_term_range(dataset)
            if _ex_rng:
                DIAG.MemoryDiagnostics.INT_RANGES = {
                    **DIAG.MemoryDiagnostics.INT_RANGES,
                    "expand_top_terms": _ex_rng,
                }
    print(_RLF.expansion_status(dataset), flush=True)

    print(_RLF.rule_status(dataset), flush=True)
    DIAG.set_action_fields(fields)
    print(f"action space: {len(fields)} measured-effective "
          f"field(s) + per_category_overrides "
          f"(of {len(_RLF._FIELD_TYPE)} in RetrievalConfig)", flush=True)
    for d in dropped:
        print(f"  dropped for this dataset: {d}", flush=True)

    # Prompt in the corpus language: Chinese for LeCaRD/LeCaRDv2, Korean for
    # LEGAR_stricter, English for COLIEE. The LLM reads judgments, category
    # names and retrieval snippets in that language; until 2026-11-11 the
    # instructions around them were English on all four, so on three of the
    # four it reasoned across a language boundary between the task and the
    # data. The three variants carry the same sections, the same action
    # space and the same output schema -- `check_prompt_variants()` asserts
    # the placeholder sets match -- so language is the only variable.
    #
    # They also replace the vendored LoCoMo prompt rather than filtering it,
    # so COLIEE's prompt is NOT what ran before either: see the module
    # docstring in diagnosis_prompts.py for what that costs us in
    # comparability against the pre-2026-11-11 baseline.
    import diagnosis_prompts as _DP
    # `fields` first: the prompt must describe the action space this run
    # actually has, not EFFECTIVE_FIELDS in the abstract.
    _lang = _DP.install(dataset, DIAG, fields, IMPACT_TIERS)
    print(f"diagnosis prompt: {_lang} ({dataset})", flush=True)
    # Legal fact patterns and case digests do not fit the defaults sized for
    # conversational utterances.
    DIAG.set_sample_widths(question=320, field=200, retrieved_shown=5)
    # Drop the built-in TODO checklist. Its three generic items are LoCoMo
    # numbers ("fusion_mode -> rrf: +5-10 pp, NEAR-UNIVERSAL WIN") that are
    # wrong here -- switching fusion while every other view is off measured
    # exactly +0.0000 -- and the prompt tells the LLM to take ONE item per
    # round, which is the fragmentation RECIPES_LEGAL exists to avoid. The
    # recipes carry our own measured numbers for the same levers.
    DIAG.set_todo_items([])
    # Step-cap contention order. The engine's default ranks scalar weights
    # LAST (its tiers come from LoCoMo, where flags were worth +5-10 pp and
    # weights were tweaks). Here the ordering would defeat the foundation
    # card: that card sets fusion_mode and semantic_top_k and tells the LLM
    # to choose weight_semantic in the SAME round, because theta_0 leaves the
    # weight at 1.0 and switching the semantic view on at 1.0 is worse than
    # theta_0 (-0.0059 LeCaRDv2, -0.1067 LeCaRD on train). With one slot left
    # after the card, a tier-1 flag proposed alongside would take it and the
    # weight would be dropped without a word.
    #
    # Measured priority instead: the fields that decide whether the semantic
    # view helps or hurts come first, swap depth next (its only live field),
    # the rest keep the default.
    DIAG.set_impact_tiers(IMPACT_TIERS)
    # Rendered into the prompt once per round, then cleared so the next
    # round counts its own retrievals.
    def _block():
        body = view_report()
        inert = inert_report()
        _reset_view_stats()
        _reset_lever_stats()
        L.reset_semantic_misses()
        import diagnosis_prompts as _DP
        bud = budget_block()
        if bud:
            body += "\n\n" + bud
        if inert:
            body += "\n\n" + _DP.t("inert.heading") + "\n" + inert
        notes = state_notes()
        if notes:
            body += "\n\n" + notes
        # Last round's clamps, then cleared. This block exists so the LLM is
        # not left re-proposing a number the action space cannot express --
        # which is what happened for three rounds straight on 2026-11-27.
        clamps = clamp_report()
        if clamps:
            body += "\n\n" + _DP.t("clamp.heading") + "\n" + clamps
        refused = refusal_report()
        if refused:
            body += "\n\n" + _DP.t("refuse.heading") + "\n" + refused
        _reset_clamps()
        return body
    DIAG.set_extra_context(_block)
    # Lets the diagnosis layer name WHY a round has no proposal instead of
    # recording it as a round that proposed nothing.
    DIAG.set_llm_status_fn(lambda: LLM_STATUS[-1] if LLM_STATUS else "empty")
    # Names the config fields behind each inert lever, so a +0.0000 from a
    # lever that could not act does not strike its recipe off the pool.
    _INERT_FIELDS = {
        "query_rewrite": ["enable_query_rewrite", "query_rewrite_repeat"],
        "chapter_filter": ["enable_chapter_filter"],
        "view:semantic": ["weight_semantic", "semantic_top_k"],
        "view:metadata": ["weight_structured", "structured_top_k"],
        "view:party-strip": ["enable_entity_swap", "entity_swap_keyword_k",
                             "entity_swap_semantic_k"],
        "fusion_mode": ["fusion_mode"],
    }

    def _inert():
        out = []
        for name, (acted, on) in _LEVER_STATS.items():
            if on and acted == 0:
                out.extend(_INERT_FIELDS.get(name, []))
        return out
    DIAG.set_inert_fields_fn(_inert)


# Levers that were switched ON this round, and how often they actually acted.
# Measured in the retrieve seam rather than inferred from the config, because
# the question is not "is the flag set" but "did anything happen".
_LEVER_STATS: dict[str, list[int]] = {}      # name -> [acted, on]


# What happened to each thing the LLM proposed this round.
#
# The vendor applies a proposal, or silently does not. `suggest_config_update`
# clamps ints to `INT_RANGES` and floats to `FLOAT_RANGES` and records only
# the APPLIED value, and `can_change` refuses for four different reasons
# without recording any of them -- so a round reads as if the LLM had chosen
# the clamped number, or had proposed nothing at all.
#
# Both cost real rounds. In the 2026-11-27 LeCaRDv2 run the diagnosis asked
# for `semantic_top_k` 200, 200, 150 and 80 over four rounds and was handed
# 40 every time; the log -- and my own reading of it -- said the LLM kept
# choosing 40. Four REJECT verdicts were verdicts on values nobody proposed.
#
# The ranges are fixed now (the `INT_RANGES` seam in setup), but a
# substitution that cannot be seen is a defect independent of where the
# ceiling sits, so it is recorded rather than assumed away. Everything here
# is written for the NEXT round's prompt as much as for the log: a model that
# is never told its number was unreachable re-proposes it, which is what
# happened for three rounds straight.
_CLAMPS: list[str] = []
_REFUSALS: list[str] = []


def _range_of(key):
    """(lo, hi, cast) for a numeric field, or None where no range applies."""
    D = DIAG.MemoryDiagnostics
    if key in D.INT_RANGES:
        return (*D.INT_RANGES[key], int)
    if key in D.FLOAT_RANGES:
        return (*D.FLOAT_RANGES[key], float)
    return None


def _clamped_value(key, val):
    """`val` after the vendor's range clamp, or `val` where none applies."""
    rng = _range_of(key)
    if rng is None or val is None:
        return val
    lo, hi, cast = rng
    try:
        return max(lo, min(cast(val), hi))
    except (TypeError, ValueError):
        return val


def _RLF_FIELDS() -> frozenset[str]:
    """Every name `RetrievalConfig` actually has (45), cached.

    The authority is `measurement._FIELD_TYPE`, which is also what the
    action-space probe counts, so "exists" and "is proposable" cannot drift
    apart into two different lists.
    """
    global _FIELDS_CACHE
    if _FIELDS_CACHE is None:
        import measurement as _RL
        _FIELDS_CACHE = frozenset(_RL._FIELD_TYPE)
    return _FIELDS_CACHE


_FIELDS_CACHE: frozenset[str] | None = None


def _refusal_kind(key, val, current, cap):
    """Why this unapplied proposal did not land. Five reasons, in precedence.

    One cascade, used for top-level fields and for the fields inside a
    per-category block -- it was written twice and the two copies had to
    agree about an order that is not obvious:

    - existence BEFORE membership, because `dead` ("measured not to change
      the ranking") is a false statement about a name that is not a field at
      all: a typo would be told its field had been measured.
    - a value equal to the one in force is reported as such even when the
      cap had also run out, because that proposal could not have changed
      anything either way and "no budget" would invite a re-proposal.
    - an out-of-set enum before the cap, because the vendor drops it with
      `valid = False`, which looks exactly like a cap drop from out here.
      Reporting it as "no budget" would be wrong twice: the budget was not
      the reason, and the advice it implies sends the LLM back with the same
      illegal value. `first_found` is the live case -- we removed it from
      the set on purpose.
    """
    D = DIAG.MemoryDiagnostics
    if key not in _RLF_FIELDS():
        return "unknown", {}
    if not DIAG._in_action_space(key):
        return "dead", {}
    if _clamped_value(key, val) == current:
        return "nochange", {}
    if key in D.ENUM_VALUES and val not in D.ENUM_VALUES[key]:
        return "badvalue", {
            "allowed": ", ".join(sorted(map(str, D.ENUM_VALUES[key])))}
    return "cap", {"cap": cap}


def _note(bucket, kind, field, asked, extra, tail=""):
    """One refusal/clamp, into the prompt block and the log."""
    import diagnosis_prompts as _DP
    bucket.append(_DP.t(f"{'clamp' if bucket is _CLAMPS else 'refuse'}.{kind}")
                  .format(field=field, asked=asked, **extra))
    print(f"  {'clamp' if bucket is _CLAMPS else 'refused'} {field}={asked}: "
          f"{kind}{tail}", flush=True)


def _record_clamps(report, current_config) -> set[str]:
    """Note every proposal the range clamp altered, before it is applied.

    Returns the fields whose clamp collapsed onto the current value, so
    `_record_refusals` does not report the same field twice under a vaguer
    reason. That collapse is the case that disappears without this: the
    vendor drops it as "no change", which is not the LLM proposing nothing
    but the LLM proposing something the action space cannot express.
    """
    collapsed: set[str] = set()
    for key, val in (getattr(report, "parameter_suggestions", None) or {}).items():
        rng = _range_of(key)
        if rng is None or val is None:
            continue
        lo, hi, cast = rng
        try:
            asked = cast(val)
        except (TypeError, ValueError):
            continue
        applied = max(lo, min(asked, hi))
        if applied == asked:
            continue
        cur = (current_config or {}).get(key)
        kind = "unreachable" if applied == cur else "clamped"
        if kind == "unreachable":
            collapsed.add(key)
        _note(_CLAMPS, kind, key, asked,
              {"applied": applied, "lo": lo, "hi": hi},
              f" -> {applied} (range {lo}..{hi})"
              + (" == current, change dropped"
                 if kind == "unreachable" else ""))
    return collapsed


def _record_refusals(report, current_config, new_config, cap,
                     already_reported: set[str]) -> None:
    """Name WHY each unapplied top-level proposal was refused.

    Called AFTER the vendor call, because which proposals the step cap
    dropped depends on the vendor's own impact ordering. Predicting it here
    would mean reimplementing `_impact_tier` and drifting from it silently --
    the very fault being fixed.

    The step-cap case is the one that can corrupt an experiment rather than
    just a reading. Proposals are filled in `_impact_tier` order and the
    remainder is dropped with no record, so a 2-slot round that proposed
    three fields loses one invisibly. The planned `{bundles, none} x
    {step_cap}` 2x2 compares an arm whose cap the bundle widens against one
    pinned at 2 -- if only the pinned arm silently loses proposals, that
    loss is read as the bundle's contribution.
    """
    for key, val in (getattr(report, "parameter_suggestions", None) or {}).items():
        if key in already_reported or key in ("per_category_overrides",
                                              "per_category_proposals"):
            continue
        if (new_config or {}).get(key) != (current_config or {}).get(key):
            continue                      # it was applied; nothing to explain
        kind, extra = _refusal_kind(key, val, (current_config or {}).get(key), cap)
        _note(_REFUSALS, kind, key, val, extra,
              f" (cap {cap})" if kind == "cap" else "")


def _record_category_fates(report, current_config, new_config, cap) -> None:
    """Same accounting for `per_category_overrides`, which had none.

    METHODOLOGY 6 calls per-category settings a REQUIREMENT, not a finding --
    real case retrieval is entered by offence type and the categories differ
    per dataset. So this path will be used, and it was the one path with no
    instrumentation: `_record_refusals` skips the `per_category_*` keys.

    It also refuses in a way the top level does not: the WHOLE block is
    skipped when the step cap is already full, so every category proposal
    disappears together for one reason.
    """
    import diagnosis_prompts as _DP
    sug = getattr(report, "parameter_suggestions", None) or {}
    incoming = (sug.get("per_category_overrides")
                or sug.get("per_category_proposals") or {})
    if not isinstance(incoming, dict) or not incoming:
        return
    was = (current_config or {}).get("per_category_overrides") or {}
    now = (new_config or {}).get("per_category_overrides") or {}
    if now == was and any(DIAG._in_action_space(k)
                          for fs in incoming.values()
                          if isinstance(fs, dict) for k in fs):
        # Nothing landed although something could have: the vendor skipped
        # the block as a unit for want of a slot.
        _REFUSALS.append(_DP.t("refuse.cat_block").format(
            cats=", ".join(sorted(map(str, incoming))), cap=cap))
        print(f"  refused per_category_overrides ({len(incoming)} "
              f"category/ies): cap {cap}", flush=True)
        return
    for cat, fields in incoming.items():
        if not isinstance(fields, dict):
            continue
        applied = now.get(str(cat)) or {}
        before = was.get(str(cat)) or {}
        for k, v in fields.items():
            if k in applied and applied[k] != before.get(k):
                continue                              # it landed
            kind, extra = _refusal_kind(k, v, before.get(k), cap)
            _note(_REFUSALS, kind, f"{cat}.{k}", v, extra)


def clamp_report() -> str:
    """Prompt block: what the action space could not express last round."""
    return "\n".join(_CLAMPS)


def refusal_report() -> str:
    """Prompt block: proposals that were not applied, and why."""
    return "\n".join(_REFUSALS)


def _slug(text: str) -> str:
    """A label as a directory name: spaces to dashes, nothing surprising.

    Case is KEPT. It used to be lowercased, which is invisible for the arm
    labels (`final-5x`, `dedup-5x` -- already lowercase) but renames a label
    whose exact text is a key: the per-class runs pass an Axis-A class name
    (`A2_공공안전`) as the label, and `a2_공공안전` no longer matches the
    class in the queries file. A directory that silently differs from the
    key it stands for is the same defect as a reader that silently finds
    nothing.
    """
    keep = [c if (c.isalnum() or c in "-_.") else "-"
            for c in text.strip().replace(" ", "-")]
    return "".join(keep).strip("-") or "run"


def _run_dir(a) -> str:
    """`{out}/{dataset}/{run_id}`, created fresh unless resuming.

    The run id leads with a sortable timestamp and then names the settings
    that most often differ between runs, so `ls` answers "which run was
    which" without opening anything. `latest` is a symlink for the readers
    (`runs.py`) and for habit; the real answer is always in config.yaml.

    `--resume` has to land in an EXISTING folder or it would resume into an
    empty one and silently restart from round 0. With `--run-dir` it is the
    folder named; without, the newest one.
    """
    # The label is a directory level, not just a note. Five reps of one
    # attempt have to sit together or the comparison is not there the next
    # time someone opens the folder -- which is the only reason the index
    # exists at all.
    base = f"{a.out}/{a.dataset}" + (f"/{_slug(a.label)}" if a.label else "")
    if a.run_dir:
        path = a.run_dir if os.path.isabs(a.run_dir) or os.sep in a.run_dir \
            else os.path.join(base, a.run_dir)
        if a.resume and not os.path.isdir(path):
            print(f"!! --resume --run-dir {a.run_dir}: {path} does not exist",
                  flush=True)
            sys.exit(2)
        os.makedirs(path, exist_ok=True)
        return path
    if a.resume:
        # Pre-2026-11-30 runs wrote their rounds STRAIGHT INTO base, so
        # base/round_0 .. base/round_N are per-round folders, not run folders.
        # Taking the newest subdirectory picked base/round_4 and started a
        # fresh 7-round run inside it (LEGAR A_성범죄, 2026-12-14): the run was
        # fine, but it sat at a path no reader resolves, which is the same
        # "silent restart from round 0" this branch exists to prevent.
        # A run folder is one that holds round_*.json; a round folder does not.
        if glob.glob(f"{base}/round_*.json"):
            print(f"!! --resume: {base} is the old layout -- its rounds are "
                  f"in {base} itself, not in a run folder. Point --run-dir at "
                  f"it, or drop --resume to start a new run folder beside it.",
                  flush=True)
            sys.exit(2)
        existing = sorted(d for d in glob.glob(f"{base}/*")
                          if os.path.isdir(d) and os.path.basename(d)
                          not in ("cache", "latest")
                          and glob.glob(f"{d}/round_*.json"))
        if not existing:
            print(f"!! --resume: no run folder under {base}. Drop --resume "
                  f"to start one.", flush=True)
            sys.exit(2)
        path = existing[-1]
        print(f"resuming the newest run folder: {path}", flush=True)
        return path
    # Time only. The settings used to be in the name and it read worse the
    # longer it got; config.yaml inside the folder is the place that answers
    # "which settings", and it answers it completely rather than in the four
    # fields a name has room for.
    run_id = time.strftime("%Y%m%d_%H:%M")
    # Two runs inside one minute would otherwise share a folder, and repeat
    # runs of one setting are exactly what sigma_run needs. `_2` sorts after
    # the base name, keeping "newest last" true for `--resume` and readers.
    path = os.path.join(base, run_id)
    n = 1
    while os.path.isdir(path):
        n += 1
        path = os.path.join(base, f"{run_id}_{n}")
    os.makedirs(path)
    print(f"run folder: {path}", flush=True)
    return path


def _write_run_config(cfg, a, accept_thr, thr_why, tau_rev, tau_why) -> None:
    """Everything needed to say what this run was, beside its rounds.

    One file, not several: the earlier `thresholds.json` held the two
    thresholds alone, and the rest of the settings lived only in the shell
    history. A run folder has to answer "what produced these numbers" on its
    own -- including the parts that are NOT command-line arguments, like
    which fields were proposable, whether the rewrite lever could act, and
    what the rule verdict was, because those decide what the run could
    possibly have found.

    The API key is never written. The model and endpoint are, because they
    are part of the condition.
    """
    import diagnosis_prompts as _DP
    import measurement as RL
    import subprocess

    def _commit(path, dirty_ok=True):
        """Short HEAD of the repo holding `path`, with a -dirty marker."""
        try:
            h = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                               capture_output=True, text=True, cwd=path
                               ).stdout.strip()
            if not h:
                return None
            st = subprocess.run(["git", "status", "--porcelain"],
                                capture_output=True, text=True, cwd=path).stdout
            # A dirty tree means the commit does not describe what ran. Said
            # in the record rather than left to be assumed.
            return h + ("-dirty" if st.strip() else "")
        except OSError:
            return None

    commit = _commit(os.path.dirname(os.path.abspath(__file__)))
    # The engine is a SECOND repository and the run is the two of them
    # together. `evolve_legal` alone does not describe it: our seams live in
    # the vendor tree (1,153 lines as of 2026-12-01 -- `set_action_fields`,
    # the `INT_RANGES` class attribute the range seam swaps, `update_rule`,
    # `resume`, `config_scored`, our config fields). An engine without them
    # runs the same command to a different result, and until now that
    # difference was absent from the record.
    engine_commit = _commit(os.path.dirname(os.path.abspath(EV.__file__)))
    cov_n, cov_tot, cov = L.rewrite_coverage(a.dataset, labeled_qids(a.dataset))
    ok_rules, refused_rules = RL.admitted_rules(a.dataset)
    doc = {
        "run": {
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "folder": cfg.results_dir,
            "git_commit": commit,
            "engine_commit": engine_commit,
            "metric": PRIMARY,
            "label": a.label or None,
        },
        "data": {"dataset": a.dataset, "split": a.split,
                 "queries": len(labeled_qids(a.dataset, a.split)),
                 "use_pool": a.use_pool, "emb_tag": a.emb_tag,
                 "legal_class": a.legal_class},
        "loop": {"rounds": a.rounds, "step_cap": a.max_changes,
                 "recipes": a.recipes, "seed": a.seed,
                 "update_rule": a.update_rule},
        "decision_rule": {
            "acceptance_threshold": accept_thr, "acceptance_source": thr_why,
            "tau_rev": tau_rev, "tau_rev_source": tau_why,
            # Stated in every run folder because it is the one hole we chose
            # to measure rather than patch: the engine updates the incumbent
            # on any positive delta, so a sub-floor round can become the
            # baseline. `runs.py replay` re-decides this folder under the
            # threshold above.
            "known_gap": "ELITISM-SOFT-ACCEPT: the engine updates the "
                         "incumbent on delta > 0, without the threshold. "
                         "Use `runs.py replay` on this folder.",
        },
        # Which scoring path produced the numbers. The 12-03 runs were CPU;
        # FAST (token memoisation + GPU semantic) is the default from 12-04.
        # Metric-identical where measured, but the per-view evidence the
        # prompt shows can differ, so the trajectory is not guaranteed.
        "scoring": {"fast_rescore": L.FAST_RESCORE,
                    "semantic_device": (L.SEMANTIC_DEVICE if L.FAST_RESCORE
                                        else "numpy/cpu")},
        "llm": {"model": a.model or "(env EVOLVE_MODEL)",
                "base_url": a.base_url,
                # Part of the condition, and it was missing. The diagnosis
                # call site passes 0.0 explicitly (vendor diagnosis.py), and
                # the rewrite cache was generated at 0.0 too.
                "temperature": 0.0,
                "seed": a.seed,
                "min_completion_tokens": MIN_COMPLETION_TOKENS,
                # Said out loud because the obvious reading of temperature 0
                # is wrong here: two runs at seed 0 took different
                # trajectories on 2026-11-22 (one accepted a 4-field bundle
                # in R0, one never accepted). Continuous batching and MoE
                # routing make a greedy decode order-dependent on a hosted
                # endpoint, so temperature 0 sets the search width to zero
                # without making the run reproducible. Repeats are the only
                # way to tell a difference from noise.
                "determinism": "temperature 0 and a fixed seed do NOT "
                               "reproduce on a hosted endpoint; see "
                               "sigma_run in METHODOLOGY 5",
                # The instruction is part of the condition and nothing
                # recorded it. `git_commit` above has been `<sha>-dirty` in
                # every run, and a dirty tree does not pin the prompt text.
                "diagnosis_prompt_lang": L.LANG_OF.get(a.dataset),
                "diagnosis_prompt_sha256_12": _DP.template_digest(
                    L.LANG_OF.get(a.dataset)),
                "diagnosis_prompt_all_langs": _DP.template_digest(),
                # And the cached rewrite input, by its own stamp.
                "rewrite_stamp": L.cache_stamp(a.dataset, "rewrite")},
        "action_space": {
            "proposable": sorted(DIAG.ACTION_FIELDS or ()),
            "count": len(DIAG.ACTION_FIELDS or ()),
            "of_total_fields": len(RL._FIELD_TYPE),
            "int_range_mode": INT_RANGE_MODE,
            "int_ranges": {k: list(v) for k, v in
                           sorted(DIAG.MemoryDiagnostics.INT_RANGES.items())
                           if k in (DIAG.ACTION_FIELDS or ())},
        },
        "rule": {"admitted": list(ok_rules),
                 "refused": [{"name": n, "why": w} for n, w in refused_rules],
                 "rewrite_coverage": f"{cov_n}/{cov_tot} = {cov:.1%}"},
        # A hand-seeded tier-(2) start is not something the loop found.
        "per_category_seed": (cfg.initial_retrieval_config.per_category_overrides
                              or None),
        "theta_0": {k: v for k, v in
                    sorted(vars(cfg.initial_retrieval_config).items())
                    if k in (DIAG.ACTION_FIELDS or ())},
    }
    path = os.path.join(cfg.results_dir, "config.yaml")
    if a.resume and os.path.exists(path):
        import yaml as _y
        with open(path, encoding="utf-8") as f:
            was = _y.safe_load(f) or {}
        old, new = was.get("decision_rule") or {}, doc["decision_rule"]
        changed = [k for k in ("acceptance_threshold", "tau_rev")
                   if old.get(k) != new[k]]
        if (was.get("loop") or {}).get("update_rule") != doc["loop"]["update_rule"]:
            changed.append("update_rule")
        if changed:
            print(f"!! --resume with a different decision rule than the "
                  f"rounds already in this folder: {', '.join(changed)}",
                  flush=True)
            print(f"   The rounds in {cfg.results_dir} were judged under the "
                  f"old value and the incumbent carries it forward. Pass the "
                  f"old value explicitly, or start a new run folder.",
                  flush=True)
            sys.exit(2)
        # A resume may legitimately EXTEND the run (the decision rule may
        # not -- that is the check above). But the round budget is in the
        # prompt every round ("round r of total"), so rounds 0..n ran under
        # a different stated budget and overwriting the number would erase
        # that. Keep the history instead of the latest value alone.
        # Keep the ORIGINAL start time: `started` is when this folder's
        # round 0 ran, and overwriting it with the resume time loses the
        # only record of that.
        if (was.get("run") or {}).get("started"):
            doc["run"]["started"] = was["run"]["started"]
        _at = None
        _rs = os.path.join(cfg.results_dir, "resume_state.json")
        if os.path.exists(_rs):
            with open(_rs, encoding="utf-8") as _f:
                _at = (json.load(_f).get("round") or 0) + 1
        hist = list((was.get("run") or {}).get("resumes") or [])
        hist.append({"at": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "resumed_at_round": _at,
                     "rounds_was": (was.get("loop") or {}).get("rounds"),
                     "rounds_now": doc["loop"]["rounds"]})
        doc["run"]["resumes"] = hist
    import yaml as _y
    with open(path, "w", encoding="utf-8") as f:
        _y.safe_dump(doc, f, allow_unicode=True, sort_keys=False)
    print(f"run config -> {path}", flush=True)


# The engine names every score `f1`; in this pipeline every one of them is
# NDCG@30. `summary()` was relabelled for the prompt on 2026-11-30, but the
# ROUND FILES kept the vendor's key names, and the note written at the time
# -- "a trap for whoever reads best_f1 out of the JSON a month from now" --
# came true the same week: the first person to open evolution_final.json read
# `"f1": 0.3884` and asked why it says f1.
#
# So the run folder's own files are renamed after the run. `resume_state.json`
# is deliberately NOT renamed: the vendor reads those keys back when
# resuming, and a rename there would break `--resume` silently.
_METRIC_KEYS = {"f1": PRIMARY, "best_f1": f"best_{PRIMARY}",
                "cat_f1": f"cat_{PRIMARY}", "zero_f1_count": "zero_count",
                "low_f1_count": "low_count", "f1_before": f"{PRIMARY}_before",
                "f1_after": f"{PRIMARY}_after"}


def _rename_metric_keys(obj):
    """`f1` -> `NDCG@30`, recursively, preserving order."""
    if isinstance(obj, dict):
        return {_METRIC_KEYS.get(k, k): _rename_metric_keys(v)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_metric_keys(v) for v in obj]
    return obj


def rename_run_metrics(run_dir: str) -> int:
    """Rewrite this run's JSON so its scores are named for the metric."""
    import glob as _g
    done = 0
    for p in sorted(_g.glob(f"{run_dir}/round_*.json")) + \
            [f"{run_dir}/evolution_final.json"]:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
        new = _rename_metric_keys(doc)
        if new != doc:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(new, f, ensure_ascii=False, indent=1)
            done += 1
    return done


def metric_of(doc: dict, *, best: bool = False):
    """A score out of a run file under either naming.

    Runs before 2026-12-01 wrote `f1`/`best_f1`; after, the metric's own
    name. Readers take both rather than silently finding nothing -- the old
    folders are the only record of those runs.
    """
    keys = ((f"best_{PRIMARY}", "best_f1") if best else (PRIMARY, "f1"))
    for k in keys:
        if k in doc:
            return doc[k]
    return None


def write_index(base: str) -> str:
    """Rebuild `index.txt`: one line per run folder under `{out}/{dataset}`.

    Five folders named only by time tell you nothing about which attempt
    they belonged to, which is the whole problem this solves. The table is
    REBUILT from each folder's own config.yaml and evolution_final.json
    rather than appended to, so it cannot drift from them, it heals after a
    folder is deleted by hand, and it can be generated for runs that
    predate it (`runs.py index`).

    `replay` is this repo's verdict, not the engine's: the engine updates
    the incumbent on any positive delta, so its `best` can sit below the
    dataset's noise floor. Both columns are printed because the difference
    between them IS the measurement (METHODOLOGY, ELITISM-SOFT-ACCEPT).
    """
    import yaml as _y
    import runs as _R
    import measurement as _RL
    rows = []
    for d in sorted(glob.glob(f"{base}/*")):
        if not os.path.isdir(d) or not glob.glob(f"{d}/round_*.json"):
            continue
        cfg_p, fin_p = f"{d}/config.yaml", f"{d}/evolution_final.json"
        c = _y.safe_load(open(cfg_p, encoding="utf-8")) if os.path.exists(cfg_p) else {}
        run, loop = (c.get("run") or {}), (c.get("loop") or {})
        rule = c.get("decision_rule") or {}
        ds = (c.get("data") or {}).get("dataset") or os.path.basename(base)
        thr = rule.get("acceptance_threshold")
        if thr is None:
            thr = _RL.noise_floor(ds)[0]
        eng = rep = None
        if os.path.exists(fin_p):
            eng = metric_of(json.load(open(fin_p, encoding="utf-8")), best=True)
        try:
            rep = _R.replay(d, thr).get("replay_best_score")
        except Exception:
            pass
        rows.append({
            "folder": os.path.basename(d),
            "label": run.get("label") or "-",
            "rounds": len(glob.glob(f"{d}/round_*.json")),
            "recipes": loop.get("recipes") or "?",
            "seed": loop.get("seed"),
            "rule": loop.get("update_rule") or "?",
            "thr": thr,
            "engine": eng, "replay": rep,
        })
    if not rows:
        return ""
    head = (f"{'folder':<18} {'label':<22} {'rnds':>4} {'recipes':<9} "
            f"{'seed':>4} {'rule':<8} {'thr':>8} {'engine':>8} {'replay':>8} "
            f"{'drift':>8}")
    out = [f"# runs under {base}", "# engine: the engine's own best. replay: "
           "re-decided with the threshold applied to the incumbent too.", head,
           "-" * len(head)]
    for r in rows:
        drift = (r["engine"] - r["replay"]
                 if r["engine"] is not None and r["replay"] is not None else None)
        def _f(x, w=8):
            return f"{x:>{w}.4f}" if isinstance(x, float) else f"{'-':>{w}}"
        out.append(f"{r['folder']:<18} {r['label'][:22]:<22} {r['rounds']:>4} "
                   f"{str(r['recipes']):<9} {str(r['seed']):>4} "
                   f"{str(r['rule']):<8} {_f(r['thr'])} {_f(r['engine'])} "
                   f"{_f(r['replay'])} {_f(drift)}")
    text = "\n".join(out) + "\n"
    with open(f"{base}/index.txt", "w", encoding="utf-8") as f:
        f.write(text)
    return text


def _seed_overrides(cfg, spec: str | None):
    """Put a hand-written `per_category_overrides` into the starting config.

    Why this is allowed: per-category settings are tier (2) -- the layer the
    loop is supposed to search -- so seeding them is choosing a starting
    point, the same kind of act as theta_0 itself, not opening tier (1).
    What it must not do is look like a discovery: the sidecar records that
    the run was seeded and with what, and the line below says it out loud.

    Everything is validated against the SAME authorities the LLM's proposals
    go through -- `_RLF_FIELDS` for existence, the action space for
    proposability, our INT/FLOAT ranges for size. A typo or an out-of-range
    value here would otherwise be a setting that silently did nothing, which
    is the whole class of defect this file spent the week removing.
    """
    if not spec:
        return cfg
    raw = spec
    if os.path.exists(spec):
        with open(spec, encoding="utf-8") as f:
            raw = f.read()
    try:
        parsed = json.loads(raw)
    except ValueError as e:
        print(f"!! --per-category is not JSON: {e}", flush=True)
        sys.exit(2)
    if not isinstance(parsed, dict) or not parsed:
        print("!! --per-category must be a non-empty object "
              "{category: {field: value}}", flush=True)
        sys.exit(2)

    clean, notes = {}, []
    for cat, fields in parsed.items():
        if not isinstance(fields, dict):
            notes.append(f"{cat}: not an object, dropped")
            continue
        keep = {}
        for k, v in fields.items():
            if k not in _RLF_FIELDS():
                notes.append(f"{cat}.{k}: no such field, dropped")
            elif not DIAG._in_action_space(k):
                notes.append(f"{cat}.{k}: outside the action space "
                             f"(measured not to change the ranking), dropped")
            else:
                c = _clamped_value(k, v)
                if c != v:
                    notes.append(f"{cat}.{k}: {v} -> {c} (range)")
                keep[k] = c
        if keep:
            clean[str(cat)] = keep
        else:
            notes.append(f"{cat}: nothing survived, category dropped")
    if not clean:
        print("!! --per-category: nothing survived validation. "
              + "; ".join(notes), flush=True)
        sys.exit(2)
    print(f"per-category seed (HAND-WRITTEN, not a finding): "
          f"{len(clean)} categor{'y' if len(clean) == 1 else 'ies'} "
          f"-- {json.dumps(clean, ensure_ascii=False)}", flush=True)
    for n in notes:
        print(f"  seed: {n}", flush=True)
    return replace(cfg, per_category_overrides=clean)


def _reset_clamps() -> None:
    _CLAMPS.clear()
    _REFUSALS.clear()


def _note_lever(name: str, acted: bool) -> None:
    c = _LEVER_STATS.setdefault(name, [0, 0])
    c[1] += 1
    if acted:
        c[0] += 1


def inert_report() -> str:
    """Prompt block naming levers that were on but never acted.

    A lever that cannot act still scores, and it scores exactly +0.0000. The
    round then enters attempt_history as "tried, rejected", which the next
    diagnosis reads as a measured refutation. It is not one -- nothing was
    exercised. Saying so is what stops the LLM concluding something the run
    never supported (METHODOLOGY 13).
    """
    import diagnosis_prompts as _DP
    REASON = {k: _DP.t("inert." + k) for k in
              ("query_rewrite", "chapter_filter", "view:semantic",
               "view:metadata", "view:party-strip", "fusion_mode")}
    lines = []
    for name, (acted, on) in sorted(_LEVER_STATS.items()):
        if on and acted == 0:
            lines.append(_DP.t("inert.line").format(
                name=name, on=on,
                reason=REASON.get(name, _DP.t("inert.fallback"))))
    return "\n".join(lines)


# Library defaults for the fields whose value decides a view's contribution.
# A config sitting on one of these is not a choice anybody made: theta_0
# inherits them, and nothing in the loop sets them unless the LLM does.
_UNCHOSEN = (
    # field, default, which view it weights, the field that activates it
    ("weight_semantic",   1.0, "state.view_semantic",   "semantic_top_k"),
    # weight_structured REMOVED 2026-11-11. Two reasons, either sufficient:
    #
    # (1) It could not fire. The note needs structured_top_k > 0, theta_0
    #     sets it to 0, and the only surviving card that touches the field
    #     sets it to 0 as well. Nothing in the pool raises it.
    # (2) In the one state where it COULD fire -- a bundled round accepted
    #     for another field's sake, leaving the view on -- the note points at
    #     tuning the weight of a view that measured negative on all four
    #     datasets, shallow and under RRF included: RRF+sem+str10 is BELOW
    #     RRF+sem on every one of them (METHODOLOGY 8). The right move from
    #     that state is to switch the view off, which undo_structured_view
    #     already offers. The note would have competed with it for the round.
    #
    # The field stays in the action space. That is not a contradiction: a
    # view whose sign flips between classes of ONE dataset (section 15: the
    # semantic view, +0.0119 on A2 and -0.3421 on A3 of LeCaRDv2) cannot be
    # ruled out per-category from a global measurement, and per-category is
    # still unmeasured. What is removed is the nudge, not the option.
    #
    # entity_swap_keyword_k STAYS, and it is now MEASURED (measure.py grid --grid
    # swap-depth, train, base rrf+sem): off / 10 / 30 / 100 gives
    #   LeCaRDv2 +0.0140 / +0.0125 / +0.0118 / +0.0161
    #   LeCaRD   +0.0134 / +0.0139 / +0.0172 / +0.0191
    #   COLIEE   +0.0041 / +0.0041 / +0.0030 / +0.0036
    #   LEGAR    +0.0062 / +0.0057 / +0.0065 / +0.0064
    # Every earlier "party-strip is dead / harmful" verdict was taken at
    # depth 30, and at 100 two datasets come out above the off state. The
    # deltas are still inside their noise floors, so the honest reading is
    # that the depth-30 verdict is VOID and 100 is neutral -- not that the
    # view pays. The default here is 100 like every other view's depth.
    ("entity_swap_keyword_k", 100, "state.view_swap",   None),
)

_LAST_CFG = None

# Set once per run so the prompt can state the two constraints the LLM was
# being judged against without being told: what a round has to clear, and
# how many rounds remain. Both were decided outside the prompt and never
# shown -- the LLM was asked to propose moves while unable to tell whether a
# move it believed in was big enough to survive, or whether it had six
# rounds left to explore or one round to consolidate.
_BUDGET_INFO = {"threshold": None, "total_rounds": None, "round": 0}


def set_budget_info(threshold: float, total_rounds: int) -> None:
    _BUDGET_INFO.update(threshold=threshold, total_rounds=total_rounds,
                        round=0)


def budget_block() -> str:
    """Prompt block naming the acceptance threshold and the rounds left.

    The round number is counted here rather than read from the engine: this
    is called exactly once per diagnosis, which is once per round. If that
    ever stops being true the count drifts, so it is reported in the block
    itself where a wrong number is visible rather than silent.
    """
    import diagnosis_prompts as _DP
    thr, total = _BUDGET_INFO["threshold"], _BUDGET_INFO["total_rounds"]
    if thr is None or not total:
        return ""
    _BUDGET_INFO["round"] += 1
    r = _BUDGET_INFO["round"]
    return _DP.t("budget.line").format(
        thr=thr, thr_pp=thr * 100, round=r, total=total,
        left=max(0, total - r))


def state_notes() -> str:
    """Prompt block: fields left at a default while the view they weight is on.

    This is what is left of four recipes removed on 2026-11-11
    (undo_semantic_overweight and friends). Their proposals were pure scalar
    magnitudes on fields already in the action space, so the card carried no
    structure and `undo_semantic_overweight`'s 0.3 was LeCaRDv2's exact train
    optimum -- the answer key, handed over. But their TRIGGERS were doing real
    work: they named the round in which the symptom was present.

    So the trigger survives and the number does not. The note says what state
    the config is in and that nobody chose it. It gives no value and no
    DIRECTION, because the removed cards could only ever propose going down
    and on LEGAR_stricter the semantic weight's optimum is above the default --
    one dataset in four where the card pointed the wrong way.
    """
    import diagnosis_prompts as _DP
    cfg = _LAST_CFG
    if cfg is None:
        return ""
    lines = []
    for field, default, view_key, gate in _UNCHOSEN:
        val = getattr(cfg, field, None)
        if val is None or val != default:
            continue
        if gate is not None:
            # Which fusion modes a weight actually reaches. NOT just
            # weighted_sum: multi_retriever._accumulate multiplies every
            # contribution by the view's weight, and `rrf` goes through
            # _accumulate too -- what RRF replaces is the SCORE (1/(60+rank)
            # instead of the normalised score), not the weighting. The four
            # cards removed today all carried "UNDER WEIGHTED-SUM FUSION
            # ONLY" in their descriptions and their triggers, and that was
            # wrong: under rrf the weight still decides the ranking, so the
            # note has to fire there as well. `first_found` and the
            # `*_only` modes never call _accumulate, so weights are inert
            # there and the note would be the false symptom it exists to
            # avoid.
            if getattr(cfg, "fusion_mode", "") not in ("weighted_sum", "rrf"):
                continue
            if getattr(cfg, gate, 0) <= 0:
                continue
        else:
            if not getattr(cfg, "enable_entity_swap", False):
                continue
        lines.append(_DP.t("state.unchosen").format(
            field=field, value=val, view=_DP.t(view_key)))
    if not lines:
        return ""
    return _DP.t("state.heading") + "\n" + "\n".join(lines)


def _note_view_levers(cfg) -> None:
    """A weight on a view whose top_k is 0, or a fusion mode with one view.

    These cost a whole round and score exactly +0.0000, because nothing they
    touch can act. Observed directly: a round set fusion_mode=rrf with
    semantic_top_k=0 and scored theta_0 to four decimals, because rrf over a
    single view just reproduces that view's ranking (METHODOLOGY 14).
    """
    active = 0
    for name, k, w in (("semantic", "semantic_top_k", "weight_semantic"),
                       ("metadata", "structured_top_k", "weight_structured"),
                       ("party-strip", "entity_swap_keyword_k", None)):
        on = getattr(cfg, k, 0) > 0
        if name == "party-strip":
            on = on and getattr(cfg, "enable_entity_swap", False)
        if on:
            active += 1
        # Only report it as inert when something is asking it to contribute:
        # a weight above zero, or the swap switch flipped on.
        asked = (getattr(cfg, w, 0) > 0 if w else
                 getattr(cfg, "enable_entity_swap", False))
        if asked:
            _note_lever(f"view:{name}", on)
    if getattr(cfg, "keyword_top_k", 0) > 0:
        active += 1
    _note_lever("fusion_mode", active >= 2)


def _reset_lever_stats() -> None:
    _LEVER_STATS.clear()


def _describe(meta: dict) -> str:
    """One-line digest of a case: the fields that decide legal similarity."""
    parts = []
    for key, cap in (("charges", 2), ("articles", 3)):
        vals = meta.get(key) or []
        if vals:
            parts.append(",".join(str(v) for v in vals[:cap]))
    if meta.get("location"):
        parts.append(str(meta["location"]))
    if meta.get("timestamp"):
        parts.append(str(meta["timestamp"])[:7])
    return "|".join(parts) if parts else "-"


# ── Per-view contribution stats ───────────────────────────────────────────
# The diagnosis prompt describes failures but says nothing about which
# retrieval view produced the ranking, so the LLM has no grounds to reason
# about view weights or top-k. These counters are filled by the retrieval
# seam and rendered into the prompt once per round.
_VIEW_STATS: dict = {}


def _reset_view_stats() -> None:
    _VIEW_STATS.clear()


VIEW_ORDER = ("keyword", "semantic", "structured", "swap")


def _enabled_views(cfg) -> set:
    """Which views this config actually runs (mirrors retrieve_multiview)."""
    mode = getattr(cfg, "fusion_mode", "")
    on = set()
    if mode not in ("semantic_only", "structured_only") and getattr(cfg, "keyword_top_k", 0) > 0:
        on.add("keyword")
    if mode not in ("keyword_only", "structured_only") and getattr(cfg, "semantic_top_k", 0) > 0:
        on.add("semantic")
    if mode not in ("semantic_only", "keyword_only") and getattr(cfg, "structured_top_k", 0) > 0:
        on.add("structured")
    if getattr(cfg, "enable_entity_swap", False):
        on.add("swap")
    return on


def _note_views(hits, qrels: dict) -> None:
    """Record, for one query's top-N, what each view contributed."""
    for h in hits[:TOP_N]:
        views = [v for v in str(h.source).split(":")[0].split("+") if v]
        gold = float((qrels or {}).get(h.doc_id, 0)) > 0
        for v in views:
            st = _VIEW_STATS.setdefault(v, {"hits": 0, "gold": 0, "sole_gold": 0})
            st["hits"] += 1
            if gold:
                st["gold"] += 1
                if len(views) == 1:
                    st["sole_gold"] += 1
    _VIEW_STATS.setdefault("_n", {"hits": 0, "gold": 0, "sole_gold": 0})
    _VIEW_STATS["_n"]["hits"] += 1
    # Recall against ORDER, which the per-view table alone cannot separate.
    #
    # The table says how many gold documents are in the top-N and which view
    # put them there. It does not say how many gold documents EXIST, so a
    # low score reads as an ordering failure when on this benchmark it is
    # mostly a retrieval failure: the top 30 holds 10.8 of 27.9 gold on
    # LeCaRDv2 train (recall 39%), and a perfect ordering of that pool still
    # scores about 0.4. The judgment criteria told the model the opposite.
    #
    # Three counts separate the two, and all three are already here:
    # `hits` is the fused candidate list before truncation, and `qrels` is
    # this query's labels.
    _r = _VIEW_STATS.setdefault("_recall", {"gold": 0, "pool": 0, "top": 0})
    _pos = {d for d, g in (qrels or {}).items() if float(g) > 0}
    _r["gold"] += len(_pos)
    _ids = [h.doc_id for h in hits]
    _r["pool"] += sum(1 for d in set(_ids) if d in _pos)
    _r["top"] += sum(1 for d in {h.doc_id for h in hits[:TOP_N]} if d in _pos)


def view_report() -> str:
    """Prompt block: which view actually produced the retrieved ranking.

    Every view is listed, including the ones this config does not run. An
    earlier version printed only the views that returned something, which
    made a disabled view indistinguishable from a useless one: at theta_0
    only BM25 runs, so the block read "keyword 100%" and the diagnosis LLM
    took that as evidence that the other views were not worth enabling --
    the opposite of what the numbers meant.
    """
    n = (_VIEW_STATS.get("_n") or {}).get("hits", 0)
    if not n:
        return ""
    on = _VIEW_STATS.get("_enabled") or set()
    stats = {v: st for v, st in _VIEW_STATS.items() if not v.startswith("_")}
    total_hits = sum(st["hits"] for st in stats.values()) or 1
    import diagnosis_prompts as _DP
    lines = [_DP.t("view.header").format(n=n, k=TOP_N), ""]
    c = _DP.t("view.cols")
    lines.append("  " + _DP.pad(c[0], 10) + " " + _DP.pad(c[1], 8, True)
                 + " " + _DP.pad(c[2], 7, True) + " " + _DP.pad(c[3], 9, True)
                 + " " + _DP.pad(c[4], 6, True))
    for v in VIEW_ORDER:
        if v not in on:
            lines.append(f"  {v:10s} {'OFF':>8s} {'-':>7s} {'-':>9s} {'-':>6s}")
            continue
        st = stats.get(v) or {"hits": 0, "gold": 0, "sole_gold": 0}
        lines.append(f"  {v:10s} {'on':>8s} {100*st['hits']/total_hits:6.1f}% "
                     f"{st['gold']:9d} {st['sole_gold']:6d}")
    lines.append("")
    lines.append(_DP.t("view.off_note"))
    lines.append(_DP.t("view.sole_note"))
    _r = _VIEW_STATS.get("_recall") or {}
    if _r.get("gold"):
        lines.append(_DP.t("view.recall").format(
            gold=_r["gold"], pool=_r["pool"], top=_r["top"], k=TOP_N,
            pool_pct=100.0 * _r["pool"] / _r["gold"],
            top_pct=100.0 * _r["top"] / _r["gold"]))
    # A semantic view that is ON and empty because the query text changed. No
    # other block can say this: `inert_report` watches levers (the rewrite
    # lever DID act) and the table above would just show a 0% share.
    sm = L.semantic_misses()
    if sm["miss"]:
        lines.append(_DP.t("view.sem_miss").format(
            miss=sm["miss"], total=sm["miss"] + sm["hit"],
            sample=sm["sample"] or "?"))
    return "\n".join(lines)


def _install_seams(index: L.LegalIndex, qa_pairs: list[dict]) -> None:
    """Point the engine at our index, and set the pool/metadata per question.

    The engine calls retrieve_multiview directly, so the per-query state it
    cannot pass -- the candidate pool and the precomputed query metadata --
    is attached to the index before each retrieval.
    """
    EV.MultiViewIndex = lambda cases, embedder=None: index

    by_text = {qa["question"]: qa["meta"]["extras"] for qa in qa_pairs}
    original = L.MR.retrieve_multiview

    def retrieve(idx, question, config=None, category=None, **kw):
        extras = by_text.get(question) or {}
        idx.set_pool(extras.get("pool"))
        # Resolve the per-class override here: expand_query below needs the
        # resolved config. resolve_config clears the map so the engine does
        # not apply it twice.
        cfg = L.resolve_config(config, category) if config is not None else config
        row = extras.get("row") or {}
        text = L.expand_query(question, row, cfg, idx.dataset) if cfg else question
        if cfg is not None and getattr(cfg, "enable_query_rewrite", False):
            _note_lever("query_rewrite", text != question)
        with L.query_context(row):
            hits = original(idx, text, config=cfg, category=category, **kw)
        if cfg is not None and getattr(cfg, "enable_chapter_filter", False):
            # set_chapter ran inside retrieve_multiview; a mask equal to the
            # pool means it fell back and restricted nothing.
            _note_lever("chapter_filter", idx._mask != idx._pool_mask)
        if cfg is not None:
            _note_view_levers(cfg)
            global _LAST_CFG
            _LAST_CFG = cfg
        # Attach each hit's identity and legal metadata to the field the
        # engine already forwards into the failure log, so the diagnosis LLM
        # sees what was retrieved rather than a bare document id.
        _VIEW_STATS.setdefault("_enabled", set()).update(_enabled_views(cfg))
        _note_views(hits, extras.get("qrels") or {})
        for h in hits:
            i = idx.docid2idx.get(h.doc_id)
            m = idx.memories[i] if i is not None else {}
            h.source = f"{h.source}:{h.doc_id}[{_describe(m)}]"
        return hits

    L.MR.retrieve_multiview = retrieve
    EV.retrieve_multiview = retrieve


# ── LLM ───────────────────────────────────────────────────────────────────
# A reasoning model spends its budget on the <think> block before writing the
# answer, and the engine asks for 2048 tokens -- enough for a plain model's JSON
# but not for one that reasons first. The floor keeps the answer from being cut
# off mid-object; vLLM's reasoning parser keeps the thinking out of `content`.
MIN_COMPLETION_TOKENS = 8192


def _qid_of(pair: dict):
    """Query id out of a QA pair, whichever shape build_qa_pairs produced."""
    meta = pair.get("meta") or {}
    return meta.get("qid") or pair.get("query_id") or pair.get("id")


# The endpoint and model every run has actually used since 2026-11-23. The
# old default was a local vLLM on :8000, which has not been running for
# weeks: a command without flags would silently fail to connect, or worse,
# reach whatever happened to be listening on that port. Defaults should name
# the thing in use. The key still comes from the environment -- never a
# literal, and never argv, which is world-readable in `ps`.
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"


def make_llm_call(base_url: str, model: str, api_key: str = "EMPTY",
                  seed: int | None = 0, repair_json: bool = True):
    """OpenAI-compatible call in the (messages, max_tokens, temperature) shape.

    `repair_json` is for callers that expect a JSON object back (diagnosis,
    recipe learning). Rewrite generation must pass False: its answer is
    plain text, and repairing it means asking the model for JSON instead.

    `seed` is passed through because temperature=0 alone did not reproduce:
    two runs whose round-1 state was identical to six decimals produced
    different round-2 proposals. Continuous batching and MoE routing make a
    greedy decode order-dependent, so a seed narrows but does not close the
    gap -- replicate runs are still needed before calling a difference an
    effect.
    """
    from openai import OpenAI
    client = OpenAI(base_url=base_url, api_key=api_key)

    # What the SERVER said it used, not what we asked for.
    #
    # Every stamp in this project records the requested model name. That
    # proves we asked for `openai/gpt-oss-120b`; it does not prove the
    # router served it. A hosted endpoint can route, fall back, or serve a
    # quantised build under the same name, and our provenance could not tell
    # the difference -- a gap of exactly the kind the cache sidecars exist to
    # close. The response carries `model` (and OpenRouter also returns the
    # upstream provider), so the first answer is recorded here and callers
    # can put it beside the request in the sidecar.
    served: dict[str, str] = {}

    def llm_call(messages: list[dict], max_tokens: int = 1024,
                 temperature: float = 0.0) -> str:
        # The floor exists so a diagnosis JSON is not cut off mid-object. It
        # must not apply to the per-query calls intent planning makes, which
        # ask for 512 and are issued once per query -- inflating those to 8192
        # buys nothing and slows a round that already runs thousands of them.
        if max_tokens >= 1024:
            max_tokens = max(max_tokens, MIN_COMPLETION_TOKENS)
        def _ask(msgs):
            r = client.chat.completions.create(
                model=model, messages=msgs,
                max_tokens=max_tokens, temperature=temperature,
                **({"seed": seed} if seed is not None else {}))
            if not served:
                served["model"] = str(getattr(r, "model", "") or "")
                prov = getattr(r, "provider", None)
                if prov:
                    served["provider"] = str(prov)
                if served["model"] and served["model"] != model:
                    print(f"!! requested {model}, served {served['model']}",
                          flush=True)
            return r.choices[0].message.content or ""

        try:
            text = _ask(messages)
            # A diagnosis whose JSON does not parse costs the WHOLE round:
            # the engine records `error:JSONDecodeError` and that round tests
            # nothing. It happened on 1 of 8 calls in the 2026-11-27 run --
            # 14% of a seven-round budget, thrown away because of punctuation.
            #
            # The engine finds the object with `re.search(r'\{.*\}', DOTALL)`,
            # which spans from the FIRST brace to the LAST one in the whole
            # response. A reasoning model that writes prose around the JSON,
            # or emits two objects, makes that span unparseable even when a
            # perfectly good object is sitting inside it. So the repair is to
            # hand back exactly one balanced object: then the engine's greedy
            # regex can only match that.
            # `repair_json`, not a max_tokens threshold. The first version
            # of this used `max_tokens >= 1024` to mean "this is a diagnosis
            # call", and the rewrite generator asks for 2000 -- so a plain
            # Chinese rewrite was treated as malformed JSON and the model was
            # asked to "reply again with the JSON object only". It corrupts
            # the thing it was meant to protect. The caller knows what shape
            # it expects; the budget does not.
            if repair_json and text:
                fixed = _extract_json(text)
                if fixed is None:
                    print("  [llm] response carried no parseable JSON object; "
                          "retrying once with a format-only instruction",
                          flush=True)
                    text = _ask(list(messages) + [{
                        "role": "user",
                        "content": "Your previous reply could not be parsed. "
                                   "Reply again with the JSON object only: "
                                   "no prose before or after it, no code "
                                   "fence, no comments, no trailing commas.",
                    }])
                    fixed = _extract_json(text) if text else None
                    LLM_STATUS.append("ok_after_retry" if fixed else "unparseable")
                    if fixed:
                        print("  [llm] retry parsed", flush=True)
                        return fixed
                    print("  [llm] retry also unparseable; the round will "
                          "record that it tested nothing", flush=True)
                    return text
                if fixed != text.strip():
                    print("  [llm] repaired the response to one JSON object "
                          f"({len(text)} -> {len(fixed)} chars)", flush=True)
                LLM_STATUS.append("ok")
                return fixed
            LLM_STATUS.append("ok" if text else "empty_content")
            return text
        except Exception as e:
            LLM_STATUS.append(_classify_llm_error(e))
            print(f"  [llm] {LLM_STATUS[-1]}: {str(e)[:600]}", flush=True)
            return ""                   # engine reads the status, not the ""

    # Hung on the function so a caller can record it without changing the
    # call signature every consumer already depends on.
    llm_call.served = served          # type: ignore[attr-defined]
    return llm_call


def _extract_json(text: str) -> str | None:
    """The one JSON object the engine should see, or None if there is none.

    Scans for balanced top-level `{...}` spans, ignoring braces inside
    strings, and returns the LAST one that parses -- last because a
    reasoning model that shows its work tends to put the answer at the end,
    and a worked example earlier in the reply is not the answer.

    Only two repairs are attempted, both for things LLMs do and neither of
    which can change what the object MEANS: a ```json fence around it, and
    trailing commas before a closing brace or bracket. Anything that would
    guess at intent (quoting bare keys, closing an unclosed object) is left
    alone -- a round that records "unparseable" is honest, and a round built
    from a guess about what the model meant is not.
    """
    import re as _re
    candidates: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth:
                depth -= 1
                if depth == 0 and start >= 0:
                    candidates.append(text[start:i + 1])
    for cand in reversed(candidates):
        for attempt in (cand, _re.sub(r",(\s*[}\]])", r"\1", cand)):
            try:
                json.loads(attempt)
                return attempt
            except ValueError:
                continue
    return None


# Every LLM outcome, newest last. The engine is handed "" on failure because
# that is the interface it has, but "" alone made a dead round look like a
# round that proposed nothing -- and that reading then entered attempt_history
# as evidence (METHODOLOGY 13). The status is what tells the two apart.
LLM_STATUS: list[str] = []


def _classify_llm_error(e: Exception) -> str:
    """Name the failure so the round record says WHY it has no diagnosis."""
    msg = str(e).lower()
    if "maximum context length" in msg or "context_length" in msg:
        return "context_overflow"
    if "rate limit" in msg or "429" in msg:
        return "rate_limited"
    if "api key" in msg or "401" in msg or "403" in msg:
        return "auth"
    if "timeout" in msg or "timed out" in msg:
        return "timeout"
    return f"error:{type(e).__name__}"


def llm_integrity_report(rounds: int) -> str:
    """One line stating whether the run's rounds are data points at all.

    Printed with the trajectory because the absence of this line is what let a
    run with two dead rounds read as a complete, honest exploration.
    """
    diag = list(DIAG.DIAGNOSIS_OUTCOMES)
    bad = [s for s in diag if s != "ok"]
    other = len(LLM_STATUS) - len(diag)     # per-query calls (intent planning)
    tail = (f"  ({other} further per-query LLM calls were made, e.g. intent "
            f"planning; those are not diagnosis calls)" if other > 0 else "")
    if not bad:
        return f"Evolution integrity: all {len(diag)} diagnosis calls OK{tail}"
    from collections import Counter
    detail = ", ".join(f"{k}x{v}" for k, v in Counter(bad).most_common())
    return (f"Evolution integrity: {len(bad)}/{len(diag)} diagnosis "
            f"calls FAILED ({detail}) -- the rounds that follow each failure "
            f"tested nothing. Treat this run as {rounds - len(bad)} "
            f"rounds.{tail}")


# ── Entry point ───────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="train",
                    choices=["train", "val", "test", "all"],
                    help="evolve on train; check on val; score test once")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--base-url", default=os.environ.get(
        "OPENAI_API_BASE", DEFAULT_BASE_URL))
    ap.add_argument("--model", default=os.environ.get(
        "EVOLVE_MODEL", DEFAULT_MODEL))
    def _key_from_config() -> str:
        """`config.py`'s key, so a DETACHED run is not silently keyless.

        A run launched with `setsid` inherits no exported variables, and an
        empty key reaches the OpenAI client as "no credentials" -- which is
        how four rewrite caches were emptied before anything was written on
        2026-12-02. `query_rewrite` reads config the same way.
        """
        import credential as _CR
        return _CR.api_key()

    ap.add_argument("--api-key",
                    default=(os.environ.get("OPENAI_API_KEY")
                             or os.environ.get("OPENROUTER_API_KEY")
                             or _key_from_config()
                             or "EMPTY"),
                    help="prefer the environment; a key on the command line "
                         "is world-readable in ps. EMPTY only for a local "
                         "endpoint")
    ap.add_argument("--emb-tag", default="m3")
    ap.add_argument("--use-pool", action="store_true",
                    help="restrict retrieval to each query's candidate pool "
                         "(LeCaRD's official protocol); off by default")
    ap.add_argument("--max-queries", type=int, default=None,
                    help="cap queries per round (a round scores every query)")
    ap.add_argument("--acceptance-threshold", default="auto",
                    help="delta a round must beat the incumbent best by. "
                         "'auto' (default) uses the measured noise floor for "
                         "this dataset (measurement.noise_floor); a float "
                         "pins it; 'engine' keeps the engine's 0.003, which "
                         "is a LoCoMo-era default BELOW our noise floor on "
                         "three of four datasets -- use it only to reproduce "
                         "a pre-2026-11-11 run")
    ap.add_argument("--update-rule", default="elitist",
                    choices=["elitist", "paper"],
                    help="elitist (default, this repo's): keep a round only "
                         "if it beats the incumbent BEST by more than the "
                         "acceptance threshold. paper (EvolveMem Eq. 4): "
                         "revert only when the score DROPS from the PREVIOUS "
                         "round by more than --tau-rev; a flat or slightly "
                         "worse round is kept and the search continues from "
                         "it. Eq. 4's random-perturbation branch is not "
                         "implemented -- the anti-plateau recipe rule stands "
                         "in for it")
    ap.add_argument("--tau-rev", default="auto",
                    help="regression tolerance for --update-rule paper: how "
                         "big a DROP is still kept rather than reverted. "
                         "'auto' (default) uses this dataset's measured noise "
                         "floor, on the same argument that sets the "
                         "acceptance threshold -- a drop that cannot be "
                         "distinguished from noise is not a regression. "
                         "'paper' pins 0.01, the value the paper's case study "
                         "reports, which on LeCaRDv2 is 4.3x the measured "
                         "floor and 1.4x sigma_run: use it only to reproduce "
                         "the paper's setting. A float pins it.")
    ap.add_argument("--max-changes", type=int, default=2,
                    help="step cap: how many RetrievalConfig fields one round "
                         "may move. A recipe counts as 1 slot however many "
                         "fields it carries, so this interacts with --recipes")
    # One flag for the four arms, because the two booleans it replaces could
    # not express the one this project now needs: `--learned-recipes` was
    # guarded by `and not a.no_recipes`, so "learned cards only" was
    # unreachable -- the hand-written pool always came along.
    ap.add_argument("--recipes", default="hand",
                    # "bundles" is the third type's arm: cards that carry no
                    # values and only widen the cap (METHODOLOGY 3).
                    choices=["hand", "learned", "both", "none", "bundles"],
                    help="which recipe pool the loop may use. hand: the "
                         "written RECIPES_LEGAL cards. learned: only the "
                         "LLM-proposed, train-dev-admitted cards for THIS "
                         "dataset (learn_recipes.py). both: hand + learned. "
                         "bundles: recipes.BUNDLES, cards that set NOTHING "
                         "and only widen this round's step cap over fields "
                         "that are not independent. none: empty pool, so the "
                         "LLM must assemble the same configuration out of raw "
                         "fields and pay one step-cap slot per field")
    ap.add_argument("--exclude-recipe-dev", action="store_true",
                    help="drop the train-dev 20%% from the fitness set. Use it "
                         "with --recipes learned/both: otherwise the fold that "
                         "admitted a recipe is also the fold it is scored on")

    ap.add_argument("--out", default="evolution_results")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed forwarded to the diagnosis LLM; -1 disables")
    ap.add_argument("--int-ranges", choices=("measured", "engine"),
                    default="measured",
                    help="'measured' (default) lets a proposal reach the "
                         "measured knee (depths 0..200). 'engine' keeps the "
                         "vendor's LoCoMo caps (40/20/15/20), which cannot "
                         "express theta_0's own keyword_top_k=100 -- a "
                         "CONTROL ARM for measuring what the range seam is "
                         "worth, not a way to run.")
    ap.add_argument("--label", default="", metavar="TEXT",
                    help="what this run is an attempt AT, e.g. 'sigma 5x' "
                         "or '2x2 arm bundles'. It becomes a FOLDER: every "
                         "run sharing a label lands under it, with one "
                         "index.txt comparing them. Without it a run goes "
                         "straight under the dataset.")
    ap.add_argument("--run-dir", default=None, metavar="NAME",
                    help="write into this run folder under "
                         "{--out}/{dataset} instead of a new timestamped "
                         "one; with --resume, the folder to continue")
    ap.add_argument("--per-category", default=None, metavar="JSON_OR_PATH",
                    help="seed `per_category_overrides` by hand: a JSON "
                         "object {category: {field: value}}, or a path to "
                         "one. The loop starts from it and may change it. "
                         "Fields are checked against the action space and "
                         "the measured ranges, and what was dropped or "
                         "clamped is printed -- a typo here must not look "
                         "like a setting that took effect.")
    ap.add_argument("--legal-class", default=None,
                    help="evolve on one Axis A legal class only (e.g. "
                         "A5_재산). Default: all classes, one global config")
    ap.add_argument("--allow-tokenizer-fallback", action="store_true",
                    help="accept the regex tokenizer when mecab/spaCy fail to "
                         "import; off by default so a broken dependency stops "
                         "the run instead of silently changing every score")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run from the last completed "
                         "round (reads <out>/<dataset>/resume_state.json)")
    a = ap.parse_args()

    # Without a handler the engine's per-round logger.info and the
    # logger.error that names a dead diagnosis (METHODOLOGY 13) reach nothing,
    # so a failed round was invisible in the log as well as in the record.
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(levelname)s %(message)s")
    # One line per HTTP call buried the per-round progress once intent
    # planning started issuing thousands of them. Naming the loggers does not
    # work: the client here logs under "httpx2", not "httpx", and the logger
    # does not exist yet when main() runs, so setLevel on a guessed name is
    # both wrong and too early. Filter on the handler by name prefix instead.
    _NOISY = ("httpx", "httpcore", "openai", "urllib3")

    class _DropHTTPChatter(logging.Filter):
        def filter(self, record):
            return not (record.name.startswith(_NOISY)
                        and record.levelno < logging.WARNING)

    for h in logging.getLogger().handlers:
        h.addFilter(_DropHTTPChatter())
    L.ALLOW_TOKENIZER_FALLBACK = a.allow_tokenizer_fallback
    cases = json.load(open(f"{CASE_DIR}/{a.dataset}_cases.json", encoding="utf-8"))
    qs = json.load(open(f"{CASE_DIR}/{a.dataset}_queries.json", encoding="utf-8"))
    t0 = time.time()
    index = L.build_index(a.dataset, cases, qs, emb_tag=a.emb_tag)
    print(f"index: {len(cases)} docs, {time.time() - t0:.1f}s", flush=True)

    qa_pairs = build_qa_pairs(a.dataset, a.split, use_pool=a.use_pool,
                              legal_class=a.legal_class)
    if a.legal_class is not None and not qa_pairs:
        raise SystemExit(f"{a.dataset}: no {a.split} query in class "
                         f"{a.legal_class!r}")
    if a.max_queries:
        qa_pairs = qa_pairs[:a.max_queries]
    if a.exclude_recipe_dev:
        import measurement
        before = len(qa_pairs)
        qa_pairs = [p for p in qa_pairs
                    if not measurement.dev_bucket(_qid_of(p))]
        print(f"fitness set: {before} -> {len(qa_pairs)} "
              f"(train-dev held out for recipe admission)", flush=True)
    print(f"{len(qa_pairs)} queries, split={a.split}", flush=True)

    # Acceptance threshold. The engine's default 0.003 is an absolute delta
    # from LoCoMo's F1 scale; on our folds it sits BELOW the noise floor on
    # LeCaRD (7.7x), LeCaRDv2 and COLIEE (1.7x each), so the loop was
    # accepting rounds it could not distinguish from doing nothing and
    # elitism then carried them forward as the incumbent best.
    import measurement as _RLT
    if a.acceptance_threshold == "auto":
        accept_thr, thr_why = _RLT.noise_floor(a.dataset)
        if accept_thr <= 0:
            print(f"!! acceptance threshold: {thr_why}. Cannot derive a "
                  f"noise floor, so the run would fall back to the engine's "
                  f"0.003 -- a number measured on a different benchmark. "
                  f"Run measure.py floor --datasets {a.dataset} first, or "
                  f"pass --acceptance-threshold explicitly.", flush=True)
            sys.exit(2)
    elif a.acceptance_threshold == "engine":
        accept_thr, thr_why = 0.003, "engine default (LoCoMo-era, unverified here)"
    else:
        accept_thr, thr_why = float(a.acceptance_threshold), "set on the command line"
    print(f"acceptance threshold: {accept_thr:.5f} -- {thr_why}", flush=True)
    # Same treatment for the OTHER threshold in this loop. `acceptance_
    # threshold` got the measured floor on 2026-11-11 and `tau_rev` did not,
    # though it is the same kind of number in the same file: a tolerance in
    # metric units, carried over from a different benchmark. 0.01 on
    # LeCaRDv2 keeps every drop up to 4.3x the measured floor (and 1.4x
    # sigma_run) as the new baseline, so the `paper` rule would walk downhill
    # through noise while reporting no regression.
    #
    # Deriving it as the floor makes the two thresholds symmetric: a gain
    # smaller than the noise is not an improvement, and a loss smaller than
    # the noise is not a regression.
    if a.tau_rev == "auto":
        tau_rev, tau_why = _RLT.noise_floor(a.dataset)
        if tau_rev <= 0:
            print(f"!! tau_rev: {tau_why}. Cannot derive a noise floor. Run "
                  f"measure.py floor --datasets {a.dataset} first, or pass "
                  f"--tau-rev explicitly.", flush=True)
            sys.exit(2)
    elif a.tau_rev == "paper":
        tau_rev, tau_why = 0.01, "the paper's case-study value (another corpus, another metric)"
    else:
        tau_rev, tau_why = float(a.tau_rev), "set on the command line"
    if a.update_rule == "paper":
        print(f"tau_rev: {tau_rev:.5f} -- {tau_why}", flush=True)
        print(f"  a round is reverted only when it drops more than "
              f"{tau_rev * 100:.2f} pp from the PREVIOUS round", flush=True)
    if a.split == "train":
        # Said out loud because it decides what the run can possibly show.
        print(f"  a round must beat the incumbent best by more than "
              f"{accept_thr * 100:.2f} pp to be accepted", flush=True)
    _install_seams(index, qa_pairs)
    global INT_RANGE_MODE
    INT_RANGE_MODE = a.int_ranges
    _install_diagnosis_context(qa_pairs, a.dataset)

    register_adapter("legal_retrieval", LegalRetrievalAdapter)
    # One folder per run, never overwritten. Before this, `--out` + dataset
    # was the whole path, so a second run silently replaced the first one's
    # rounds and there was no way to tell from the files what settings had
    # produced them -- two runs that differed in `--recipes` or in the
    # threshold left identical-looking directories.
    run_dir = _run_dir(a)
    cfg = EvolutionConfig(
        max_rounds=a.rounds,
        initial_retrieval_config=_seed_overrides(weak_config(), a.per_category),
        # Inside the run folder, like everything else the run produces.
        # The engine writes here only when it EXTRACTS memories from
        # sessions with an LLM; we hand it the cases directly
        # (`initial_memories=cases` below), so this has been an empty
        # directory in every run since October. Keeping it per-run costs
        # nothing and means that if it ever does hold something, one run's
        # state cannot leak into the next -- state shared between runs is
        # the same family as the defects this file spent the week removing.
        cache_dir=os.path.join(run_dir, "cache"),
        results_dir=run_dir,
        resume=a.resume,
        max_changes_per_round=a.max_changes,
        acceptance_threshold=accept_thr,
        update_rule=a.update_rule,
        tau_rev=tau_rev,
    )
    # `maturation_round` is a trapdoor, not a dimension: at that round the
    # engine REPLACES ret_config wholesale with `evolution.evolved_config()`,
    # a LoCoMo bundle (depths 15/12/7 against our knee of 100,
    # `enable_intent_planning=True`, which breaks the zero-LLM-calls-per-query
    # structure, and five `locomo_*` flags). Everything the loop had found is
    # gone and the only trace is one log line. We never set it, so this
    # asserts the default rather than fixing anything -- a vendor bump that
    # gave it a value would otherwise rewrite a run's config mid-flight.
    if cfg.maturation_round is not None:
        print(f"!! maturation_round={cfg.maturation_round}: at that round the "
              f"engine would overwrite the whole config with its LoCoMo "
              f"bundle. Refusing to start.", flush=True)
        sys.exit(2)

    # The two thresholds are NOT in `resume_state.json` (it saves nine
    # things; neither threshold is among them), and ours default to `auto`,
    # which reads `noise_floor.json`. That file changes when the floor is
    # re-measured -- it changed for all four datasets on 2026-11-22. So a run
    # stopped at round 4, re-floored, and `--resume`d would judge its first
    # rounds against one threshold and the rest against another, inherit a
    # `best_f1` set under the old one, and say so nowhere.
    #
    # The engine's state file is the engine's; this is a sidecar beside it.
    _write_run_config(cfg, a, accept_thr, thr_why, tau_rev, tau_why)
    # No lift figures are written into the pool any more. `apply_measured_lifts`
    # existed to overwrite hand-typed lifts (which came from TEST) with train
    # measurements, and it matched cards by name -- but after the type split
    # the only measurable thing is a Rule, whose names do not intersect the
    # hand pool's at all, so the function could never match. The renderer's
    # `set_show_unmeasured_lift(False)` already does what it was protecting:
    # a card nobody measured on this dataset prints no number.

    # Order matters: empty first, then add, or "learned" would keep the hand
    # pool underneath it.
    from evolvemem import evolution_cookbook as CB
    if a.recipes == "bundles":
        # Bundles replace the hand pool rather than joining it: the two are
        # different types answering the same prompt slot, and mixing them
        # makes "did the bundle help" unanswerable (METHODOLOGY 3, the 2x2).
        # A DECLINED bundle does not go up. `measure.py bundles` wrote the
        # 2x2 and nothing read it, so a bundle whose interaction CI includes
        # zero was installed anyway -- on LeCaRD it was, and the shim then
        # widened the step cap on the strength of a claim the measurement
        # had refused. Same shape as offering a refused rule.
        #
        # UNMEASURED IS NOT DECLINED. A bundle nobody measured stays in the
        # pool and says so in the log: "tried and failed" and "never
        # exercised" must not look alike (METHODOLOGY 13), and a new dataset
        # is always the unmeasured case.
        import measurement as _RLB
        _ok_b, _declined_b = _RLB.admitted_bundles(a.dataset)
        _bad_b = dict(_declined_b)
        _live_b = tuple(b for b in REG.BUNDLES if b.name not in _bad_b)
        print(_RLB.bundle_status(a.dataset), flush=True)
        CB.RECIPE_POOLS["legal_retrieval"] = REG.as_vendor_shims(_live_b)
        print(f"recipes: {len(CB.RECIPE_POOLS['legal_retrieval'])} bundle "
              f"shim(s) -- they set nothing and widen the step cap"
              + (f"; {len(_bad_b)} declined and not installed" if _bad_b else ""),
              flush=True)
    if a.recipes in ("learned", "none"):
        # Emptying the pool disables both paths the LLM can reach a recipe
        # by: the trigger match and `use_recipe` by name.
        CB.RECIPE_POOLS["legal_retrieval"] = []
        print(f"recipes: hand-written pool emptied (--recipes {a.recipes})",
              flush=True)
    if a.recipes in ("learned", "both"):
        import measurement
        n = measurement.install(dataset=a.dataset)
        print(f"recipes: +{n} learned (LLM-proposed, train-dev admitted "
              f"on {a.dataset})", flush=True)
        if not n:
            print(f"  none admitted for {a.dataset} yet -- run "
                  f"`learn_recipes.py --dataset {a.dataset}` first",
                  flush=True)
    # Card descriptions in the corpus language, AFTER every pool mutation
    # above, because this replaces the pool list. The recipe block is the
    # largest static text in the prompt -- larger than the template itself --
    # so without this a "Chinese prompt" was 57% English by character, and
    # the English part was the half that says what each move does.
    if a.recipes != "none":
        import diagnosis_prompts as _DP2
        from evolvemem import evolution_cookbook as _CB
        _gone = _DP2.drop_dead_cards(_CB, a.dataset)
        if _gone:
            print(f"recipes: dropped {len(_gone)} card(s) that cannot act on "
                  f"{a.dataset}: {', '.join(_gone)}", flush=True)
        print(_DP2.install_recipe_text(LANG_OF[a.dataset], _CB), flush=True)
    set_budget_info(accept_thr, a.rounds)
    print(f"step cap: {a.max_changes} field(s)/round  |  update rule: "
          f"{a.update_rule}" + (f" (tau_rev={tau_rev:.5f})"
                                if a.update_rule == "paper" else ""), flush=True)
    engine = LegalEvolutionEngine(
        make_llm_call(a.base_url, a.model, api_key=a.api_key,
                      seed=None if a.seed < 0 else a.seed), embedder=None,
        config=cfg, adapter=LegalRetrievalAdapter(), index=index,
    )
    # Silence the meta-analyzer's LLM call. Phase 7b runs
    # MetaEvolutionAnalyzer.analyze() EVERY round, and analyze() issues a
    # second LLM call (meta_analysis.META_PROMPT, temperature 0.2) whose
    # output elitist mode then discards entirely: evolution.py gates the
    # revert on `not self.config.elitist`, and both proposal merges on
    # `not self.config.elitist` as well. Ours is elitist (the engine default
    # and the only mode our acceptance rule is defined for), so the call was
    # pure cost -- it doubled the per-round LLM count that METHODOLOGY
    # reports as 1, and it was the one call in the loop still reading
    # LoCoMo's "self-evolving memory system" framing at a non-zero
    # temperature.
    #
    # Setting llm_call to None is the documented off switch: analyze() guards
    # the call with `if self.llm_call is not None`, so its deterministic
    # stagnation/worst-subcategory logic still runs and still produces a
    # MetaPlan -- which elitist ignores exactly as before. Nothing about the
    # trajectory changes; one call per round stops being made.
    engine.meta_analyzer.llm_call = None
    print("meta-analyzer: LLM call disabled (elitist discards its plan); "
          "1 diagnosis call per round", flush=True)
    result = engine.evolve(sessions=[], qa_pairs=qa_pairs, initial_memories=cases)

    sm = L.semantic_misses()
    if sm["miss"]:
        print(f"!! semantic view integrity: {sm['miss']} of "
              f"{sm['miss'] + sm['hit']} semantic searches in the LAST round "
              f"used a MODIFIED query text and returned nothing (no "
              f"precomputed vector). enable_query_rewrite and the "
              f"party-strip view both modify it. Any semantic-view number in "
              f"this run was measured with that view partly dark "
              f"(JOURNAL 43).", flush=True)
    print("\n" + result.trajectory())
    print(llm_integrity_report(a.rounds))
    # Inside the run folder, beside the rounds and the config.yaml that says
    # what produced it. At dataset level it was the one file a second run
    # overwrote even after the rounds stopped being overwritten -- and it is
    # the file people actually read.
    path = os.path.join(cfg.results_dir, "best_config.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(result.final_config, open(path, "w"), indent=2, ensure_ascii=False)
    print(f"best config -> {path}")
    # The table that makes a folder of timestamps readable. Written last,
    # because it carries this run's result as well as its settings.
    n_renamed = rename_run_metrics(cfg.results_dir)
    if n_renamed:
        print(f"run files: renamed the engine's `f1` keys to {PRIMARY} "
              f"in {n_renamed} file(s)", flush=True)
    idx = write_index(os.path.dirname(cfg.results_dir))
    if idx:
        print(f"\n{idx}")


if __name__ == "__main__":
    main()
