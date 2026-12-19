"""Read what an evolution run produced.

    python3 runs.py trace  --dataset LeCaRDv2 --qid 1       # one query through four views
    python3 runs.py select --dataset LeCaRDv2 --dir evolution_official --write
    python3 runs.py percat --dataset LeCaRDv2               # assemble per-class configs
    python3 runs.py replay --dataset LeCaRDv2 --dir evolution_postgate  # floor-respecting verdict
    python3 runs.py index  --dataset LeCaRDv2 --dir evolution_sigma     # rebuild index.txt

Three scripts became one because all three read `evolution_*/<ds>/round_N.json`
and nothing else writes them. They also carried two implementations of the
same four lines -- dict to RetrievalConfig, unknown keys dropped -- which is
now one function.

trace   why a query scored what it did: which view surfaced which gold
        document, at which rank, under the round's config.
select  the loop maximises TRAIN; this re-scores every round's saved config
        on VAL and picks by the rule in METHODOLOGY 5 (beat theta_0 on both,
        then highest val). No re-search: the configs are on disk.
percat  per-class configs assembled into one `per_category_overrides` map.
index   rebuild `index.txt` beside the run folders: one line per run with its
        label, settings and both verdicts. Runs write it themselves; this
        regenerates it, including for folders that predate it.
replay  re-decide every round under a threshold the engine does not apply to
        the incumbent (ELITISM-SOFT-ACCEPT), and report how far the run's own
        verdict drifted from it. Reads the saved rounds; no re-search.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse, json, os, sys
import legal_retriever as L
from legal_meta import LANG_OF
from evolvemem.multi_retriever import RetrievalConfig
from evaluate import CASE_DIR, EVAL_K, QRELS, evaluate, in_split, load_fold, load_index, weak_config
import argparse, glob, json, os, sys
import datetime as _dt
import argparse, json, os
from dataclasses import asdict


# ======================================================================
# runs.py trace — Trace one query through the four views, and one evolution round through
# ======================================================================

PRIMARY = "NDCG@30"


def show_query(ds: str, split: str, nth: int, top: int):
    cases = json.load(open(f"{CASE_DIR}/{ds}_cases.json", encoding="utf-8"))
    qs = json.load(open(f"{CASE_DIR}/{ds}_queries.json", encoding="utf-8"))
    labels = L.MBR.load_qrels(QRELS.format(ds=ds))
    rows = [q for q in qs if q["query_id"] in labels and in_split(q, split)]
    q = rows[nth]
    gold = set(labels[q["query_id"]])
    index = L.build_index(ds, cases, qs)
    title = {d["doc_id"]: (d.get("topic") or "")[:28] for d in cases}

    print(f"\n{'='*74}\nQUERY  {ds} / {split} #{nth}  id={q['query_id']}")
    print(f"{'='*74}")
    print(f"  class     {q.get('legal_class')}  (category={q.get('category')})")
    print(f"  text      {q['text'][:150]}...")
    print(f"  relevant  {len(gold)} docs")

    print(f"\n-- step 1: metadata already extracted for this query "
          f"(no LLM, done at build time)")
    print(f"  parties     {q.get('persons')}")
    print(f"  legal_refs  {(q.get('entities') or [])[:4]}")
    print(f"  location    {q.get('location')!r}")

    print(f"\n-- step 2: each view, scored independently")
    with L.query_context(q, ds):
        a = L.MR.analyze_query(q["text"])
        views = {
            "BM25 (keyword)": index.keyword_search(a["keywords"], top_k=top),
            "semantic (bge-m3)": index.semantic_search(q["text"], top_k=top),
            "metadata (legal_refs)": index.structured_search(
                persons=a["persons"] or None, entities=a["entities"] or None,
                top_k=top),
        }
        strip = list(a.get("incidentals") or a["persons"])
        stripped = q["text"]
        for sp in strip:
            stripped = stripped.replace(sp, "")
        views["party-strip (BM25)"] = index.keyword_search([stripped], top_k=top)

    for name, hits in views.items():
        ids = [index.doc_ids[i] for i, _ in hits]
        n_gold = len(gold & set(ids))
        mark = "".join("O" if d in gold else "." for d in ids[:top])
        print(f"  {name:24s} top{top}: {mark}  ({n_gold} relevant)")
    print(f"  {'party-strip deleted':24s} {strip[:6]}")

    print(f"\n-- step 3: fusion, then score. 0 LLM calls in this whole step.")
    for label, cfg in (("theta_0 (BM25 only)", weak_config()),
                       ("evolved (rrf + swap30)", RetrievalConfig(
                           fusion_mode="rrf", keyword_top_k=100,
                           semantic_top_k=100, structured_top_k=0,
                           max_context=100, weight_keyword=1.0,
                           weight_semantic=0.3, enable_entity_swap=True,
                           entity_swap_keyword_k=100,
                           entity_swap_semantic_k=0))):
        ranked = L.search(index, q, cfg, top_n=30)
        m = L.MBR.compute_query_metrics(ranked, labels[q["query_id"]], EVAL_K)
        hit = [i + 1 for i, d in enumerate(ranked) if d in gold][:5]
        print(f"  {label:24s} {PRIMARY}={m[PRIMARY]:.4f}  "
              f"relevant at ranks {hit or '-'}")


def show_evolution(run_dir: str, ds: str):
    """One run's rounds, as the loop actually recorded them."""
    import glob
    run_dir = resolve_run_dir(run_dir, ds)
    files = sorted(glob.glob(f"{run_dir}/round_*.json"),
                   key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
    if not files:
        print(f"no rounds under {run_dir}")
        return
    print(f"\n{'='*74}\nEVOLUTION  {run_dir}\n{'='*74}")
    print(f"  {'r':>2} {'score':>7} {'delta':>8}  {'verdict':8s} "
          f"{'recipe':34s} moved")
    # Elitism compares against the INCUMBENT BEST, not the previous round.
    # Reading the delta against the previous round turns a recovery from a
    # reverted round into an apparent accept: A3 round 2 is +0.2701 on round
    # 1 and still below the incumbent, so the loop rejected it.
    best, prev_cfg = None, None
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        cfg = d.get("config_scored") or {}
        moved = ([k for k in set(cfg) | set(prev_cfg) if cfg.get(k) != prev_cfg.get(k)]
                 if prev_cfg is not None else [])
        delta, verdict = "", "baseline"
        if best is not None:
            dv = d["f1"] - best
            delta = f"{dv:+.4f}"
            verdict = "ACCEPT" if dv > 0.003 else "revert"
        print(f"  {d['round']:>2} {metric_of(d):7.4f} {delta:>8}  {verdict:8s} "
              f"{str(d.get('invoked_recipe') or '-'):34s} {sorted(moved)}")
        best = d["f1"] if best is None else max(best, d["f1"])
        prev_cfg = cfg
    print("\n  delta is against the incumbent best, which is what elitism "
          "compares. one LLM call per round (diagnosis);")
    print("  the retrieval inside each round makes none.")


def _cli_trace():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LeCaRDv2", choices=sorted(LANG_OF))
    ap.add_argument("--split", default="val")
    ap.add_argument("--nth", type=int, default=0, help="which query of the split")
    ap.add_argument("--top", type=int, default=10, help="hits shown per view")
    ap.add_argument("--run-dir", default=None,
                    help="also trace this evolution run's rounds")
    ap.add_argument("--only-evolution", action="store_true")
    a = ap.parse_args()
    if not a.only_evolution:
        show_query(a.dataset, a.split, a.nth, a.top)
    if a.run_dir:
        show_evolution(a.run_dir, a.dataset)


# ======================================================================
# runs.py select — Re-score every evolution round's config on the validation fold.
# ======================================================================

from evaluate import FIELDS, as_config            # noqa: E402  (see as_config)


def resolve_run_dir(base: str, dataset: str) -> str:
    """The folder that holds `round_*.json`, under either layout.

    Runs used to write straight into `{out}/{dataset}`, so a second run
    overwrote the first. They now go to `{out}/{dataset}/{run_id}` with a
    `latest` symlink. Readers must handle both: the old folders on disk are
    the only record of runs from October and November, and silently finding
    nothing in them would read as "that run never happened".

    `base` may also BE a run folder (`--dir .../20261130-142837_...`), which
    is how you read a run that is no longer the latest.
    """
    if glob.glob(f"{base}/round_*.json"):
        return base                        # --dir pointed at a run folder
    inner = f"{base}/{dataset}"
    if glob.glob(f"{inner}/round_*.json"):
        return inner                       # pre-2026-11-30 layout
    # `--label` adds a level: `{out}/{dataset}/{label}/{run_id}`. So look one
    # deeper as well, newest last by name at whichever depth holds the rounds.
    found = sorted(d for d in glob.glob(f"{inner}/*")
                   if glob.glob(f"{d}/round_*.json"))
    found += sorted(d for d in glob.glob(f"{inner}/*/*")
                    if glob.glob(f"{d}/round_*.json"))
    return found[-1] if found else inner   # inner: lets the caller report it


def round_configs(run_dir: str) -> list[tuple[int, dict]]:
    """(round, config) pairs. round_N.json holds the config proposed FOR the
    next round, so round N was evaluated with round N-1's file; round 0 ran
    theta_0."""
    out = []
    for p in sorted(glob.glob(f"{run_dir}/round_*.json"),
                    key=lambda x: int(x.split("_")[-1].split(".")[0])):
        n = int(p.split("_")[-1].split(".")[0])
        out.append((n, json.load(open(p, encoding="utf-8"))["config"]))
    return out


def replay(run_dir: str, threshold: float) -> dict:
    """Re-decide the run under a floor the INCUMBENT also has to clear.

    The engine applies `acceptance_threshold` to the ACCEPT/REJECT label and
    to the no-accept counter, but updates the incumbent on
    `overall_f1 > best_f1` -- no threshold (evolution.py, ELITISM-SOFT-ACCEPT).
    So a round whose gain is smaller than this dataset's measured noise floor
    becomes the baseline every later round is judged against, and the
    counter that would have stopped a wandering run is reset by it.

    Why this is a replay and not a fix: the decision is inline in a single
    ~430-line `evolve()`, so there is no class attribute to swap and no
    method to wrap. Forking the file is possible but it is the one file whose
    edits most directly produce the result, and the claim "the engine is a
    premise, not something we modified" is worth more than the fix. So the
    loop keeps its trajectory and we recompute the verdict the floor implies,
    which also MEASURES the hole instead of asserting it.

    What this does NOT do: re-run the search. It re-decides the SAME
    trajectory. Under a real floor-respecting run, a rejected round is also
    REVERTED, so the next round would have proposed from a different config
    and the trajectory would diverge. So `drift` answers "does the reported
    best owe anything to sub-floor steps", not "where would the run have
    ended up". The second question needs a re-run.

    The scores are NDCG@30 (see legal_evolve.PRIMARY). Runs from 2026-12-01
    on name the key for the metric; earlier folders kept the engine's `f1`,
    and `metric_of` takes either -- the old folders are the only record of
    those runs.

    Round N was scored with the config in round_{N-1}.json (`round_configs`
    says so), and each round file also carries the config it was scored with,
    so the pairing needs no guessing.
    """
    rounds = []
    for p in sorted(glob.glob(f"{run_dir}/round_*.json"),
                    key=lambda x: int(x.split("_")[-1].split(".")[0])):
        d = json.load(open(p, encoding="utf-8"))
        from legal_evolve import metric_of
        rounds.append((d["round"], metric_of(d),
                       d.get("config_scored") or d["config"]))
    if not rounds:
        return {}

    best, best_round, best_cfg = rounds[0][1], rounds[0][0], rounds[0][2]
    soft, verdicts = [], []
    for rid, score, cfg in rounds[1:]:
        delta = score - best
        if delta > threshold:
            verdicts.append((rid, score, delta, "ACCEPT"))
            best, best_round, best_cfg = score, rid, cfg
        else:
            # The engine would have taken this one as the new baseline
            # whenever delta > 0. Here it does not.
            verdicts.append((rid, score, delta,
                             "SOFT (engine kept it)" if delta > 0 else "REJECT"))
            if delta > 0:
                soft.append((rid, delta))
    return {"threshold": threshold, "rounds": verdicts,
            "replay_best_round": best_round, "replay_best_score": best,
            "replay_best_config": best_cfg, "soft_accepts": soft}


def _cli_index():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dir", default="evolution_sigma")
    ap.add_argument("--label", default="", help="the label folder to index, "
                                               "if the runs were labelled")
    a = ap.parse_args()
    from legal_evolve import write_index, _slug
    base = f"{a.dir}/{a.dataset}" + (f"/{_slug(a.label)}" if a.label else "")
    out = write_index(base)
    print(out or f"no run folders under {base}")


def _cli_replay():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dir", default="evolution_postgate")
    ap.add_argument("--label", default="", help="the label folder, if the "
                                               "runs were labelled")
    ap.add_argument("--threshold", default="auto",
                    help="'auto' (default) uses this dataset's measured "
                         "noise floor; a float pins it")
    a = ap.parse_args()
    import measurement as RL
    from legal_evolve import PRIMARY
    if a.threshold == "auto":
        thr, why = RL.noise_floor(a.dataset)
    else:
        thr, why = float(a.threshold), "set on the command line"
    from legal_evolve import _slug
    base = a.dir + (f"/{a.dataset}/{_slug(a.label)}" if a.label else "")
    # A label folder holds several runs, a run folder holds the rounds. Take
    # either: replaying one run of five and calling it "the" verdict is how
    # a single run's drift gets read as the arm's.
    if a.label:
        targets = sorted(d for d in glob.glob(f"{base}/*")
                         if glob.glob(f"{d}/round_*.json"))
        if not targets:
            print(f"no run folders under {base}")
            return
    else:
        targets = [resolve_run_dir(a.dir, a.dataset)]
    for i, run_dir in enumerate(targets):
        if len(targets) > 1:
            print(f"\n########## {os.path.basename(run_dir)}")
        _replay_one(run_dir, a.dataset, thr, why)
    return


def _replay_one(run_dir, dataset, thr, why):
    from legal_evolve import PRIMARY, metric_of
    out = replay(run_dir, thr)
    if not out:
        print(f"no round files in {run_dir}")
        return
    print(f"{dataset}  threshold {thr:.5f} -- {why}")
    for rid, score, delta, verdict in out["rounds"]:
        print(f"  r{rid}  {PRIMARY}={score:.4f}  delta={delta:+.4f}  {verdict}")
    engine = json.load(open(f"{run_dir}/evolution_final.json", encoding="utf-8"))
    from legal_evolve import metric_of
    e_round, e_score = engine["best_round"], metric_of(engine, best=True)
    r_round, r_score = out["replay_best_round"], out["replay_best_score"]
    print(f"\nengine verdict: best = r{e_round}  {PRIMARY}={e_score:.4f}")
    print(f"replay verdict: best = r{r_round}  {PRIMARY}={r_score:.4f}")
    print(f"drift: {e_score - r_score:+.4f}  -- how much the engine's "
          f"reported best owes to steps below the floor")
    if out["soft_accepts"]:
        print("sub-floor steps the engine carried forward as the incumbent:")
        for rid, d in out["soft_accepts"]:
            print(f"  r{rid}  delta={d:+.4f}  (floor {thr:.5f})")
        print("the trajectory rode on these; the reported best may or may "
              "not -- read `drift` for that, and re-run to answer where a "
              "floor-respecting search would have gone")
    else:
        print("no sub-floor step was carried forward: the two verdicts agree "
              "for this run, and the hole did not bite here")


def _cli_select_on_val():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dir", default="evolution_global")
    ap.add_argument("--legal-class", default=None,
                    help="score only this Axis A class (per-class runs)")
    ap.add_argument("--write", action="store_true",
                    help="write the winner to best_config_val.json")
    a = ap.parse_args()

    run_dir = resolve_run_dir(a.dir, a.dataset)
    # No split: this re-scores saved run files per fold, so it needs the
    # index and the qrels, never a filtered row list.
    index, labels = load_index(a.dataset)

    def scores_from_run(run: dict) -> dict:
        """Per-query NDCG@30 from a run file -- no re-searching.

        Not `evaluate.per_query`, which re-searches: this reads the ranking
        `evaluate` already returned. Same metric, different input, so it
        keeps its own name.

        `evaluate` already returns the ranked list per query, and the metric
        is a pure function of (ranking, qrels), so the per-query vector the
        paired bootstrap needs costs nothing beyond the pass already made.
        """
        return {qid: L.MBR.compute_query_metrics(r, labels[qid], EVAL_K)["NDCG@30"]
                for qid, r in run.items() if qid in labels}

    def score(cfg):
        out = []
        for sp in ("train", "val"):
            m, run, _ = evaluate(a.dataset, cfg, sp, 30, index=index, quiet=True,
                                 legal_class=a.legal_class)
            out.append((m["NDCG@30"], scores_from_run(run)))
        return out[0][0], out[1][0], out[0][1], out[1][1]

    rows = [(-1, "theta_0", *score(weak_config()))]
    seen = set()
    for n, cfg in round_configs(run_dir):
        key = json.dumps(cfg, sort_keys=True, default=str)
        if key in seen:                      # a rejected round reverts; skip duplicates
            continue
        seen.add(key)
        rows.append((n, f"round_{n}", *score(as_config(cfg)), cfg))

    import measurement as RL
    t0, v0, t0q, v0q = rows[0][2], rows[0][3], rows[0][4], rows[0][5]

    def val_ci(vq: dict) -> tuple[float, float, float]:
        """Paired CI of the val difference against theta_0, and its mean."""
        qids = [q for q in v0q if q in vq]
        d = [vq[q] - v0q[q] for q in qids]
        lo, hi = RL.bootstrap_ci(d)
        return lo, hi, (sum(d) / len(d) if d else 0.0)

    print(f"[{a.dataset}]  theta_0  train={t0:.4f}  val={v0:.4f}  "
          f"(train n={len(t0q)}, val n={len(v0q)})")
    print(f"  {'round':>8s} {'train':>8s} {'val':>8s}  {'Δtrain':>8s} "
          f"{'Δval':>8s}  {'Δval CI95':>20s}  sep")
    for r in rows[1:]:
        n, name, tr, va = r[0], r[1], r[2], r[3]
        lo, hi, _ = val_ci(r[5])
        sep = "yes" if lo > 0 else ("no" if hi >= 0 else "worse")
        print(f"  {name:>8s} {tr:8.4f} {va:8.4f}  {tr-t0:+8.4f} {va-v0:+8.4f}"
              f"  [{lo:+7.4f},{hi:+7.4f}]  {sep}")

    ok = [r for r in rows[1:] if r[2] > t0 and r[3] > v0]
    if not ok:
        print("  → no round beats theta_0 on both folds; keeping theta_0")
        return
    win = max(ok, key=lambda r: r[3])
    wlo, whi, _ = val_ci(win[5])
    print(f"  → selected {win[1]}: train={win[2]:.4f} val={win[3]:.4f}")
    # Say which kind of selection this is. `sep=no` does not invalidate the
    # choice -- something has to be chosen -- but a number reported from it
    # must not be presented as a measured improvement.
    if wlo > 0:
        print(f"    val difference is separated from theta_0: "
              f"CI95 [{wlo:+.4f}, {whi:+.4f}]")
    else:
        print(f"    !! NOT separated from theta_0 on val: "
              f"CI95 [{wlo:+.4f}, {whi:+.4f}] includes 0 (val n={len(v0q)}). "
              f"This is a ranking, not a measured gain -- report it as such.")
    if a.write:
        path = f"{run_dir}/best_config_val.json"
        json.dump(win[6], open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"  → {path}")


# ======================================================================
# runs.py percat — #!/usr/bin/env python3
# ======================================================================

PERCAT = "evolution_percat"


def percat_dirs(root: str, dataset: str) -> list[tuple[str, str]]:
    """[(class name, the folder holding round_*.json)] for one dataset.

    The tree is DATASET first, class second: `{root}/{dataset}/{class}/
    {run_id}`. It used to be class first (`{root}/{class}/{dataset}/...`),
    which put two datasets' runs inside one class folder whenever they share
    a class name -- LeCaRD and LeCaRDv2 share seven of them, so `A5_재산`
    held both and no `ls` of the tree answered "what did LeCaRD do".

    Old-layout folders are not read silently. A reader that finds the old
    shape says so and stops: a quiet fallback to "no runs" is exactly how
    LEGAR's missing per-class run got reported as a measured zero (JOURNAL
    61). Migration is a `mv` -- `{root}/{class}/{dataset}` becomes
    `{root}/{dataset}/{class}`.
    """
    root = root.rstrip("/")
    new = f"{root}/{dataset}"
    if not os.path.isdir(new):
        if glob.glob(f"{root}/*/{dataset}"):
            raise SystemExit(
                f"!! {root} is the CLASS-FIRST layout ({root}/<class>/"
                f"{dataset}/...). This reader wants DATASET-FIRST "
                f"({root}/{dataset}/<class>/...). Move it: for d in "
                f"{root}/*/{dataset}; do cl=$(basename $(dirname $d)); "
                f"mkdir -p {root}/{dataset}; mv $d {root}/{dataset}/$cl; done")
        return []
    out = []
    for cl in sorted(os.listdir(new)):
        d = f"{new}/{cl}"
        if not os.path.isdir(d) or cl in ("cache", "latest"):
            continue
        if glob.glob(f"{d}/round_*.json"):
            out.append((cl, d))             # rounds straight in the class dir
            continue
        runs = sorted(r for r in glob.glob(f"{d}/*")
                      if glob.glob(f"{r}/round_*.json"))
        out.append((cl, runs[-1] if runs else d))   # d: caller reports it
    return out


# `as_config` is defined once, above: select_on_val filtered by the dataclass
# field list and assemble_percat by hasattr, which is the same filter written
# twice.


def class_to_category(dataset: str) -> dict[str, int]:
    """Map Axis A class name -> the integer the overrides are keyed on."""
    qs = json.load(open(f"{CASE_DIR}/{dataset}_queries.json", encoding="utf-8"))
    out: dict[str, int] = {}
    for q in qs:
        cl, cat = q.get("legal_class"), q.get("category")
        if cl is not None and cat is not None:
            out.setdefault(cl, int(cat))
    return out


def pick(run_dir: str) -> tuple[dict, str] | tuple[None, None]:
    """(config, which file) -- the NAME is half the answer, not decoration.

    The two files are selected on DIFFERENT FOLDS: `best_config_val.json` is
    the val-selected winner and carries the winner's curse, while
    `best_config.json` is train-selected and is an oracle on its own fold.
    This function used to return the config alone, so `percat` assembled one
    `per_category_overrides` map out of whichever file each class happened to
    have and said nothing about it. On LeCaRDv2 that meant three classes
    val-selected (A2, A4, A8) and three train-selected by fallback (A3, A5,
    A6) in a single configuration -- after which no fold can be named as the
    one the assembly transfers FROM, which is the whole point of keeping
    train, val and test apart (report_final's docstring).

    Returning the name lets the caller record it and warn when the map is
    mixed. The fallback itself is kept: a class that never produced a
    val-selected config is a real case, and refusing to assemble would be
    worse than assembling and saying so.
    """
    for name in ("best_config_val.json", "best_config.json"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8")), name
    return None, None


SELECTED_ON = {"best_config_val.json": "val", "best_config.json": "train"}


def era_base(run_dir: str) -> tuple[dict | None, str]:
    """The theta_0 THIS run started from, from its own round_0.

    `percat` diffed each class's winner against the CURRENT theta_0, so a
    field the run never touched showed up as a deliberate per-class
    override whenever weak_config had moved since. It had: every LeCaRDv2
    class run carries `entity_swap_keyword_k: 10`, the engine default of its
    day, and weak_config now pins 100 -- so all six classes were credited
    with a depth "decision" nobody made, and three of them received that as
    their ONLY override. Those three measure a delta of exactly 0.0, because
    their fusion_mode is keyword_only and the swap view cannot act at any
    depth. "Never exercised" was being recorded as a setting (METHODOLOGY 13).

    `round_0.json`'s `config_scored` is what round 0 actually scored, which
    is that run's theta_0 -- not `config`, which is already the proposal FOR
    round 1 (see round_configs).
    """
    p = os.path.join(run_dir, "round_0.json")
    if not os.path.exists(p):
        return None, "no round_0.json -- falling back to the current theta_0"
    try:
        r = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, f"round_0.json unreadable ({e}) -- current theta_0"
    cfg = r.get("config_scored")
    if not isinstance(cfg, dict):
        return None, "round_0.json has no config_scored -- current theta_0"
    return cfg, "round_0.config_scored"


def _cli_assemble_percat():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--base", default=None,
                    help="directory holding the global best config to use as "
                         "the base; default is theta_0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--evaluate", default=None, choices=["train", "val", "test"],
                    help="also score base vs assembled on this split")
    a = ap.parse_args()

    base_cfg = weak_config()
    base_name = "theta_0"
    if a.base:
        d, which = pick(f"{a.base}/{a.dataset}")
        if d is None:
            raise SystemExit(f"base config not found under {a.base}/{a.dataset}")
        base_cfg, base_name = as_config(d), f"{a.base} ({which})"
    base = asdict(base_cfg)

    cat_of = class_to_category(a.dataset)
    overrides: dict[str, dict] = {}
    prov: dict[str, dict] = {}
    skipped: list[str] = []
    for cl, run_dir in percat_dirs(PERCAT, a.dataset):
        if not os.path.isdir(run_dir):
            continue
        cfg, which = pick(run_dir)
        if cfg is None:
            skipped.append(f"{cl} (no selected config -- kept theta_0)")
            continue
        if cl not in cat_of:
            skipped.append(f"{cl} (no category id)")
            continue
        # The diff is against BASE, because that is what the map has to do:
        # make this class's effective config equal the config its run
        # selected. Diffing against the run's own theta_0 instead -- tried
        # first -- answers a different question ("what did the run decide")
        # and silently breaks reproduction: A8_탐오뇌물 selected the swap view
        # at depth 10, that depth equalled its era's theta_0, so it dropped
        # out of the override and the class ran at base's 100 -- a setting
        # its run never scored.
        #
        # The era's theta_0 is still read, but to LABEL each field rather
        # than to filter it: `decision` if the run moved the field off its
        # own starting value, `carried_over` if the run never touched it and
        # it only differs because weak_config has moved since. A reader can
        # count the decisions without the map losing the ability to
        # reproduce the configuration.
        own, how = era_base(run_dir)
        diff = {k: v for k, v in cfg.items()
                if k in base and base[k] != v
                and k != "per_category_overrides"
                and not isinstance(v, (dict, list))}
        if not diff:
            skipped.append(f"{cl} (selected config equals the base)")
            continue
        kind = {k: ("decision" if own is None or own.get(k, base[k]) != v
                    else "carried_over")
                for k, v in diff.items()}
        n_dec = sum(1 for v in kind.values() if v == "decision")
        overrides[str(cat_of[cl])] = diff
        prov[str(cat_of[cl])] = {
            "class": cl, "config_file": which,
            "selected_on": SELECTED_ON.get(which, "?"),
            "era_theta0": how, "fields": kind,
            "n_decisions": n_dec, "n_carried_over": len(kind) - n_dec}
        carried = [k for k, v in kind.items() if v == "carried_over"]
        print(f"  {cl:20s} -> category {cat_of[cl]}  [{which}, "
              f"selected on {SELECTED_ON.get(which, '?')}; "
              f"{n_dec} decision(s)"
              + (f", carried over from its era theta_0: {carried}"
                 if carried else "") + f"]: {diff}")
    for s in skipped:
        print(f"  {s}")
    folds = {v["selected_on"] for v in prov.values()}
    if len(folds) > 1:
        print(f"  WARNING: this map MIXES selection folds {sorted(folds)}. "
              f"No single fold is the one it transfers from; a test number "
              f"scored on it is not a clean transfer measurement.")

    assembled = RetrievalConfig(**{k: v for k, v in base.items()
                                   if k != "per_category_overrides"})
    assembled.per_category_overrides = overrides
    out = a.out or f"{PERCAT}/{a.dataset}_assembled.json"
    # Provenance goes IN the file, not only on the screen.
    #
    # Without it the file cannot say what produced it, and that is not a
    # hypothetical: the version this replaced had to be judged stale from an
    # indirect clue -- it carried `entity_swap_keyword_k: 10`, a theta_0
    # default of its day -- because nothing recorded its date or its inputs.
    # The caches solved this already (`cache_stamp()` writes
    # `rules|lang|prompt-hash|model` beside them, and every rule_lifts row
    # carries its stamp and coverage); an assembled configuration is just as
    # much a derived artifact and needs the same.
    #
    # `_`-prefixed, so a reader is unaffected: `as_config()` keeps only
    # RetrievalConfig's own fields and drops everything else.
    doc = asdict(assembled)
    folds = sorted({v["selected_on"] for v in prov.values()})
    doc["_provenance"] = {
        "written": _dt.date.today().isoformat(),
        "written_by": f"runs.py percat --dataset {a.dataset}",
        "dataset": a.dataset,
        "base": base_name,
        "n_overrides": len(overrides),
        "per_class": prov,
        "selection_folds": folds,
        "mixed_selection_folds": len(folds) > 1,
        "skipped": skipped,
        "n_decisions": sum(v["n_decisions"] for v in prov.values()),
        "n_carried_over": sum(v["n_carried_over"] for v in prov.values()),
        "note": ("Every override is diffed against `base`, so applying the "
                 "map reproduces each class's selected config exactly. "
                 "`per_class[cat].fields` then labels each field against that "
                 "run's OWN theta_0 (`era_theta0`): `decision` means the run "
                 "moved it, `carried_over` means the run never touched it and "
                 "it differs only because weak_config has moved since. Count "
                 "decisions, not overrides, when asking how much per-class "
                 "tuning actually happened."),
    }
    json.dump(doc, open(out, "w", encoding="utf-8"), indent=2,
              ensure_ascii=False)
    print(f"\nbase = {base_name};  {len(overrides)} class override(s)"
          f"  [selected on {', '.join(folds) or 'n/a'}]  ->  {out}")

    if a.evaluate:
        cases = json.load(open(f"{CASE_DIR}/{a.dataset}_cases.json", encoding="utf-8"))
        qs = json.load(open(f"{CASE_DIR}/{a.dataset}_queries.json", encoding="utf-8"))
        index = L.build_index(a.dataset, cases, qs)
        b = evaluate(a.dataset, base_cfg, a.evaluate, 30, index=index, quiet=True)[0]
        m = evaluate(a.dataset, assembled, a.evaluate, 30, index=index, quiet=True)[0]
        print(f"\n{a.dataset} on {a.evaluate} ({b['_n_queries']} queries)")
        print(f"  base ({base_name:18s}) NDCG@30 = {b['NDCG@30']:.4f}")
        print(f"  assembled per-class     NDCG@30 = {m['NDCG@30']:.4f}"
              f"   ({m['NDCG@30'] - b['NDCG@30']:+.4f})")



# ── one entry point ───────────────────────────────────────────────────────
STAGES = {"trace": _cli_trace, "select": _cli_select_on_val,
          "percat": _cli_assemble_percat, "replay": _cli_replay,
          "index": _cli_index}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        print(__doc__)
        return 2
    stage, rest = sys.argv[1], sys.argv[2:]
    sys.argv = [f"runs.py {stage}"] + rest
    STAGES[stage]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
