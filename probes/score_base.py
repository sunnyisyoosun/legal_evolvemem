"""Score one config under one measurement condition. The six COLIEE probes
of 2026-12-14, merged.

coliee_base / coliee_tok / coliee_semq / coliee_fastrescore /
coliee_bm25_only / path_equivalence were six copies of the same seven lines
-- set an env flag or monkeypatch, `load_fold`, `replace(weak_config(), ...)`,
`per_query`, `fmean`, print -- differing only in WHICH condition they varied.
Six copies of a scoring loop is six chances for one of them to use a
different base, a different split, or a different metric, and for the
numbers to be compared anyway (the same reason `evaluate.per_query` exists).

Every condition is a flag, and the flags that must be set BEFORE
`legal_retriever` is imported are handled before the import below.

  # the canonical COLIEE base (measurements/path_equivalence.json)
  python3 probes/score_base.py --dataset COLIEE

  # the same on the off-canonical path
  python3 probes/score_base.py --dataset COLIEE --path slow

  # BM25 alone: theta_0, which is keyword_only
  python3 probes/score_base.py --dataset COLIEE --theta0

  # the regex fallback, with document tokens rebuilt rather than adopted
  python3 probes/score_base.py --dataset COLIEE --tokenizer regex --no-token-cache

  # every dataset, per-query scores written out
  python3 probes/score_base.py --dataset all --out results/base_fast.json
"""
from __future__ import annotations
import argparse, importlib.abc, json, os, statistics as st, sys

DATASETS = ("LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter")
# measurements/path_equivalence.json `_base`
BASE = {"fusion_mode": "rrf", "semantic_top_k": 100}

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="COLIEE")
ap.add_argument("--split", default="train")
ap.add_argument("--path", choices=("fast", "slow"), default="fast",
                help="FAST_RESCORE. 'fast' is the canonical path")
ap.add_argument("--tokenizer", choices=("spacy", "regex"), default="spacy",
                help="regex blocks the spaCy import to force the fallback")
ap.add_argument("--semantic-query", choices=("rowtext", "handed"),
                default="rowtext", help="SEMANTIC_USES_ROW_TEXT")
ap.add_argument("--corpus-suffix", default="",
                help="'_Fact' reads corpus/<ds>_cases_Fact.json")
ap.add_argument("--theta0", action="store_true",
                help="score weak_config() untouched instead of the base")
ap.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                help="override a config field; repeatable")
ap.add_argument("--no-token-cache", action="store_true",
                help="re-tokenise instead of adopting cache/*.pkl")
ap.add_argument("--out", default="", help="write per-query scores here")
a = ap.parse_args()

# -- conditions that must exist before legal_retriever is imported ----------
os.environ["FAST_RESCORE"] = "1" if a.path == "fast" else "0"
if a.tokenizer == "regex":
    class _BlockSpacy(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "spacy" or name.startswith("spacy."):
                raise ImportError("blocked by probes/score_base.py "
                                  "--tokenizer regex")
            return None
    sys.meta_path.insert(0, _BlockSpacy())

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/yoosun/legal/SimpleMem/EvolveMem")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluate as E                                       # noqa: E402
import legal_retriever as L                                 # noqa: E402
from dataclasses import replace                             # noqa: E402

if a.tokenizer == "regex":
    L.ALLOW_TOKENIZER_FALLBACK = True
L.SEMANTIC_USES_ROW_TEXT = (a.semantic_query == "rowtext")


def _coerce(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(v.lower(), v)


fields = {} if a.theta0 else dict(BASE)
for kv in a.set:
    k, _, v = kv.partition("=")
    fields[k] = _coerce(v)

print(f"path={a.path} (FAST_RESCORE={L.FAST_RESCORE})  tokenizer={a.tokenizer}"
      f"  semantic_query={a.semantic_query}  suffix={a.corpus_suffix or '(none)'}"
      f"  fields={fields or 'theta_0'}", flush=True)

out = {"_path": L.rescore_path(), "_canonical": L.CANONICAL_RESCORE_PATH,
       "_tokenizer": a.tokenizer, "_semantic_query": a.semantic_query,
       "_corpus_suffix": a.corpus_suffix, "_fields": fields,
       "_split": a.split}
for ds in (DATASETS if a.dataset == "all" else (a.dataset,)):
    if a.no_token_cache:
        cases = json.load(open(f"corpus/{ds}_cases{a.corpus_suffix}.json",
                               encoding="utf-8"))
        qs = json.load(open(f"corpus/{ds}_queries{a.corpus_suffix}.json",
                            encoding="utf-8"))
        labels = L.MBR.load_qrels(E.QRELS.format(ds=ds))
        index = L.build_index(ds, cases, qs, use_cache=False)
        rows = [q for q in qs
                if q["query_id"] in labels and E.in_split(q, a.split)]
    else:
        index, rows, labels = E.load_fold(ds, a.split, suffix=a.corpus_suffix)
    cfg = replace(E.weak_config(), **fields)
    L.reset_semantic_misses()
    v = E.per_query(index, rows, labels, cfg)
    out[ds] = {"n": len(rows), "mean": round(st.fmean(v), 6),
               "semantic_misses": L.semantic_misses(),
               "per_query": [round(x, 6) for x in v]}
    print(f"  {ds:16s} n={len(rows):5d}  mean={st.fmean(v):.6f}", flush=True)
    del index, rows, labels, v
if a.out:
    json.dump(out, open(a.out, "w", encoding="utf-8"))
    print(f"-> {a.out}", flush=True)
