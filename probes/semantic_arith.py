"""Why do the two re-scoring paths disagree, and why only on COLIEE?

measurements/path_equivalence.json leaves two questions open:
  (2) on COLIEE's 73 differing queries the FAST path is higher on 56 and
      lower on 17 (one-sided sign test p < 0.0001) -- a systematic skew,
      not symmetric tie-break noise;
  (3) why COLIEE (73/1148) and essentially no other dataset
      (LeCaRD 1/79, LeCaRDv2 1/576, LEGAR 0/4228).

This probe does NOT score NDCG. It looks one level down, at the semantic
view's own output, and separates the two things the paths change at once:

  np32   scores = embeddings @ qe            numpy, float32  (= slow path)
  np64   the same in float64                 the accuracy REFERENCE
  gpu32  torch.topk(q @ mat.T)               cuBLAS, float32 (= fast path)

If gpu32's top-k agrees with np64 more often than np32 does, the fast path
is not "different", it is nearer the exact ranking -- which would explain a
skew in its favour. If instead both agree with np64 equally and differ only
where scores are EXACTLY equal, the cause is tie ORDER (argsort vs topk),
and the skew has to come from how relevant documents sit in the corpus
index. The probe measures both, plus the tie and near-tie density at the
depth boundary, which is the candidate answer to (3).

  python3 probes/semantic_arith.py --dataset all --queries 200 --device cuda:2
"""
from __future__ import annotations
import argparse, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="all")
ap.add_argument("--split", default="train")
ap.add_argument("--queries", type=int, default=200,
                help="how many split queries to probe (first N)")
ap.add_argument("--depth", type=int, default=100,
                help="semantic_top_k of the base config")
ap.add_argument("--device", default="cuda:2")
ap.add_argument("--out", default="results/semantic_arith.json")
a = ap.parse_args()

os.environ["FAST_RESCORE"] = "0"          # we call the primitives ourselves
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/yoosun/legal/SimpleMem/EvolveMem")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np                                          # noqa: E402
import evaluate as E                                        # noqa: E402
import legal_retriever as L                                 # noqa: E402
import semantic_gpu as SG                                   # noqa: E402

DATASETS = ("LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter")
FLOOR = 0.05


def topk_np(emb, qe, depth):
    s = emb @ qe
    order = np.argsort(-s)[:depth]
    return order, s[order], s


out = {"_question": "path_equivalence.json._open (2) direction skew, "
                    "(3) why COLIEE",
       "_conditions": {"np32": "numpy float32 == slow path",
                       "np64": "numpy float64 == accuracy reference",
                       "gpu32": f"torch float32 on {a.device} == fast path",
                       "gpu64": "torch float64 -- separates DEVICE from "
                                "PRECISION: if gpu64 agrees with np64 the "
                                "disagreement is float32 accumulation, if it "
                                "does not it is tie/top-k ORDER"},
       "_depth": a.depth, "_split": a.split, "_queries_per_dataset": a.queries,
       "_produced_by": "probes/semantic_arith.py", "rows": {}}

for ds in (DATASETS if a.dataset == "all" else (a.dataset,)):
    index, rows, labels = E.load_fold(ds, a.split)
    emb32 = np.asarray(index.embeddings, dtype=np.float32)
    emb64 = emb32.astype(np.float64)
    qs = rows[:a.queries]
    agree64_np = agree64_gpu = agree64_gpu64 = 0
    setdiff_np_gpu = 0
    tied_at_boundary = 0
    near_tie_at_boundary = 0
    exact_tie_pairs_total = 0
    gap_at_depth = []
    n_used = 0
    for q in qs:
        text = index.semantic_query(q["text"])
        try:
            qe = index.encode_query(text)
        except Exception:
            continue
        qe32 = np.asarray(qe, dtype=np.float32)
        o32, v32, s32 = topk_np(emb32, qe32, a.depth)
        o64, v64, s64 = topk_np(emb64, qe32.astype(np.float64), a.depth)
        gi, gv = SG.topk_torch_batch_raw(emb32, qe32[None, :], a.depth,
                                         device=a.device)
        gi = gi[0]
        gi64, gv64 = SG.topk_torch_batch_raw(emb64,
                                             qe32.astype(np.float64)[None, :],
                                             a.depth, device=a.device,
                                             dtype="float64")
        gi64 = gi64[0]
        n_used += 1
        # keep only entries over the floor, the way the retriever does
        k32 = o32[v32 > FLOOR]
        k64 = o64[v64 > FLOOR]
        kg = gi[gv[0] > FLOOR]
        agree64_np += int(list(k32) == list(k64))
        agree64_gpu += int(list(kg) == list(k64))
        agree64_gpu64 += int(list(gi64[gv64[0] > FLOOR]) == list(k64))
        setdiff_np_gpu += int(set(k32) != set(kg))
        # tie structure at the depth boundary of the float32 scores
        if len(v32) >= 2:
            gap = float(v32[-2] - v32[-1]) if len(v32) >= 2 else 0.0
            gap_at_depth.append(abs(gap))
            if gap == 0.0:
                tied_at_boundary += 1
            elif abs(gap) < 2.45e-4:      # the accumulation limit on record
                near_tie_at_boundary += 1
        exact_tie_pairs_total += int(len(np.unique(v32)) != len(v32))
    out["rows"][ds] = {
        "n_docs": int(emb32.shape[0]),
        "queries_probed": n_used,
        "topk_identical_np32_vs_np64": agree64_np,
        "topk_identical_gpu32_vs_np64": agree64_gpu,
        "topk_identical_gpu64_vs_np64": agree64_gpu64,
        "topk_set_differs_np32_vs_gpu32": setdiff_np_gpu,
        "queries_with_exact_tie_inside_topk": exact_tie_pairs_total,
        "exact_tie_at_depth_boundary": tied_at_boundary,
        "near_tie_at_depth_boundary_under_2.45e-4": near_tie_at_boundary,
        "median_gap_at_depth_boundary": (
            round(float(np.median(gap_at_depth)), 9) if gap_at_depth else None),
    }
    print(ds, json.dumps(out["rows"][ds], ensure_ascii=False), flush=True)
    SG._CACHE.clear()        # or four datasets' matrices pile up on the GPU
    del index, rows, labels, emb32, emb64
json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("->", a.out, flush=True)
