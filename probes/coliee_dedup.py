"""Re-base COLIEE on a DEDUPLICATED corpus.

§9.6 established that 505/5452 COLIEE documents are exact text duplicates of
another document, that this is what makes the semantic scores exactly tied,
and that the fast path's tie rule promotes the copy qrels happens to label.
The paper records the consequence as a limitation: COLIEE's absolute NDCG@30
is about 0.002 optimistic, and "whether deduplication preserves the admitted
rules is not measured".

This measures the first half of that: the same configs, scored against a
corpus with one copy per distinct text.

Nothing is written to corpus/ or embeddings/. The dedup corpus is a SUBSET of
the original, so its document vectors are the original rows sliced -- no
re-encoding, and no chance of a second embedding file drifting from the
first. qrels is remapped rather than filtered: the copies are byte-identical,
so relevance transfers to the surviving copy. A query whose gold was only the
removed copy therefore keeps its gold, which is the honest comparison; simply
dropping it would change the query set as well as the corpus.

  python3 probes/coliee_dedup.py --split train
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, statistics as st, sys

os.environ.setdefault("FAST_RESCORE", "1")       # the canonical path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/yoosun/legal/SimpleMem/EvolveMem")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np                                      # noqa: E402
import evaluate as E                                    # noqa: E402
import legal_retriever as L                              # noqa: E402
import measurement as M                                  # noqa: E402
from dataclasses import replace                          # noqa: E402

BASE = {"fusion_mode": "rrf", "semantic_top_k": 100}


def load_dedup(ds: str = "COLIEE", split: str = "train"):
    """(original index, dedup index, rows, original labels, remapped labels,
    stats). Shared with probes/coliee_dedup_rules.py so the two probes cannot
    deduplicate differently -- which copy survives and how qrels is remapped
    IS the experimental condition, and two copies of it is two conditions."""
    print(f"path={L.rescore_path()}  dataset={ds}  split={split}", flush=True)
    cases = json.load(open(f"corpus/{ds}_cases.json", encoding="utf-8"))
    qs = json.load(open(f"corpus/{ds}_queries.json", encoding="utf-8"))
    labels = L.MBR.load_qrels(E.QRELS.format(ds=ds))
    index = L.build_index(ds, cases, qs)
    rows = [q for q in qs if q["query_id"] in labels
            and E.in_split(q, split)]
    emb = np.asarray(index.embeddings, dtype=np.float32)
    assert len(index.contents) == len(cases)

    # -- duplicate groups, keeping the LOWEST index (the copy qrels usually labels)
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(index.contents):
        groups[hashlib.sha1(c.encode()).hexdigest()].append(i)
    keep = sorted(min(v) for v in groups.values())
    _keep = set(keep)
    drop = {i for i in range(len(index.contents)) if i not in _keep}
    survivor = {i: min(v) for v in groups.values() for i in v}
    id_of = index.doc_ids
    remap = {id_of[i]: id_of[survivor[i]] for i in range(len(id_of))
             if survivor[i] != i}
    print(f"  docs {len(cases)} -> {len(keep)}   dropped {len(drop)}   "
          f"doc_ids remapped {len(remap)}", flush=True)

    # -- remap qrels, and count what the remap does to each query's gold set ----
    new_labels, collapsed, touched = {}, 0, 0
    for qid, lab in labels.items():
        out: dict[str, float] = {}
        hit = False
        for d, r in lab.items():
            nd = remap.get(d, d)
            if nd != d:
                hit = True
            if nd in out:
                collapsed += 1               # two golds were the same document
                out[nd] = max(out[nd], r)
            else:
                out[nd] = r
        touched += int(hit)
        new_labels[qid] = out
    print(f"  queries whose gold ids were remapped: {touched}   "
          f"gold pairs collapsed into one: {collapsed}", flush=True)

    ded = L.LegalIndex([cases[i] for i in keep], ds, embeddings=emb[keep],
                       query_embeddings=index._qvec)

    stats = {"_docs_before": len(cases), "_docs_after": len(keep),
             "_doc_ids_remapped": len(remap),
             "_queries_with_remapped_gold": touched,
             "_gold_pairs_collapsed": collapsed,
             "_n_queries": len(rows)}
    return index, ded, rows, labels, new_labels, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--dataset", default="COLIEE")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    index, ded, rows, labels, new_labels, stats = load_dedup(a.dataset, a.split)

    out = {"_produced_by": "probes/coliee_dedup.py",
           "_question": "PAPER 9.6 / 11.8: does deduplicating COLIEE change the "
                        "numbers, and by how much?",
           "_rescore_path": L.rescore_path(), "_split": a.split,
           **stats, "rows": {}}

    for name, fields in (("theta0", {}), ("base", BASE)):
        cfg = replace(E.weak_config(), **fields)
        L.reset_semantic_misses()
        v_old = E.per_query(index, rows, labels, cfg)
        L.reset_semantic_misses()
        v_new = E.per_query(ded, rows, new_labels, cfg)
        d = [b - x for x, b in zip(v_old, v_new)]
        lo, hi = M.bootstrap_ci(d)
        out["rows"][name] = {
            "fields": fields or "theta_0",
            "original": round(st.fmean(v_old), 6),
            "deduplicated": round(st.fmean(v_new), 6),
            "delta": round(st.fmean(d), 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "queries_differing": sum(1 for x in d if abs(x) > 1e-12),
            "dedup_higher_on": sum(1 for x in d if x > 1e-12),
            "dedup_lower_on": sum(1 for x in d if x < -1e-12),
        }
        print(f"  {name:7s} original {st.fmean(v_old):.6f}  dedup "
              f"{st.fmean(v_new):.6f}  delta {st.fmean(d):+.6f} "
              f"CI[{lo:+.6f},{hi:+.6f}]", flush=True)

    path = a.out or f"results/coliee_dedup_{a.split}.json"
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
