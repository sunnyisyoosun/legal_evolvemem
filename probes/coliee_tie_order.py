"""The direction of the skew: who wins a tie, and is the winner relevant?

COLIEE has 505 documents that are exact text duplicates of another document
(probes/coliee_dupes.py), so every query produces exactly-tied semantic
scores. The two re-scoring paths order a tied group differently. This asks
whether that ordering is systematically kind to the FAST path, which is
path_equivalence.json._open (2).

Two separate facts are needed:
  1. which member of a tied group each path puts first (argsort vs topk);
  2. whether the member a path prefers is the one qrels calls relevant.
"""
from __future__ import annotations
import collections, hashlib, json, os, sys
os.environ["FAST_RESCORE"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/yoosun/legal/SimpleMem/EvolveMem")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np                                      # noqa: E402
import evaluate as E                                    # noqa: E402
import semantic_gpu as SG                               # noqa: E402

DEV = os.environ.get("PROBE_DEVICE", "cuda:2")
index, rows, labels = E.load_fold("COLIEE", "train")
emb = np.asarray(index.embeddings, dtype=np.float32)

groups = collections.defaultdict(list)
for i, c in enumerate(index.contents):
    groups[hashlib.sha1(c.encode()).hexdigest()].append(i)
dup = {k: v for k, v in groups.items() if len(v) > 1}
dup_members = {i for v in dup.values() for i in v}

# --- fact 2: inside a duplicate group, is relevance given to one member? ---
rel_by_q = {}
for q in rows:
    lab = labels.get(q["query_id"], {})
    rel_by_q[q["query_id"]] = {index.docid2idx[d] for d in lab
                               if lab.get(d, 0) > 0 and d in index.docid2idx}
split_groups = partial_groups = 0
rel_is_min = rel_is_max = rel_is_mid = 0
for qid, rel in rel_by_q.items():
    for v in dup.values():
        hit = [i for i in v if i in rel]
        if not hit:
            continue
        if len(hit) == len(v):
            split_groups += 1            # the whole group is relevant
        else:
            partial_groups += 1          # only some members are relevant
            if len(hit) == 1:
                if hit[0] == min(v):
                    rel_is_min += 1
                elif hit[0] == max(v):
                    rel_is_max += 1
                else:
                    rel_is_mid += 1

# --- fact 1: empirical tie order of each path ------------------------------
np_first_is_min = gpu_first_is_min = compared = 0
for q in rows[:200]:
    text = index.semantic_query(q["text"])
    try:
        qe = np.asarray(index.encode_query(text), dtype=np.float32)
    except Exception:
        continue
    s = emb @ qe
    o = np.argsort(-s)[:100]
    gi, _ = SG.topk_torch_batch_raw(emb, qe[None, :], 100, device=DEV)
    gi = gi[0]
    # find a tied pair present in both top-100 lists
    seen = {}
    for pos, i in enumerate(o):
        seen.setdefault(float(s[i]), []).append(i)
    for val, mem in seen.items():
        if len(mem) < 2:
            continue
        gpos = {int(i): p for p, i in enumerate(gi) if int(i) in set(mem)}
        if len(gpos) < 2:
            continue
        compared += 1
        np_first_is_min += int(mem[0] == min(mem))
        gfirst = min(gpos, key=lambda i: gpos[i])
        gpu_first_is_min += int(gfirst == min(gpos))
        break

out = {"_produced_by": "probes/coliee_tie_order.py",
       "_question": "path_equivalence.json._open (2): why is the fast path "
                    "systematically higher on COLIEE (56:17)?",
       "duplicate_text_groups": len(dup),
       "documents_in_a_duplicate_group": len(dup_members),
       "query_group_pairs_all_members_relevant": split_groups,
       "query_group_pairs_only_some_members_relevant": partial_groups,
       "of_those_single_relevant_is_lowest_index": rel_is_min,
       "of_those_single_relevant_is_highest_index": rel_is_max,
       "of_those_single_relevant_is_middle_index": rel_is_mid,
       "tied_pairs_compared": compared,
       "numpy_argsort_puts_lowest_index_first": np_first_is_min,
       "torch_topk_puts_lowest_index_first": gpu_first_is_min}
print(json.dumps(out, indent=1), flush=True)
json.dump(out, open("results/coliee_tie_order.json", "w"), indent=1)
