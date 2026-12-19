"""Are COLIEE's exactly-tied semantic scores duplicate documents?

probes/semantic_arith.py found exact ties inside the semantic top-100 on
60/60 COLIEE queries and on 2-4/60 everywhere else. Equal dot products
against 1024 dimensions are not a coincidence: the candidate is identical
document VECTORS, i.e. duplicated corpus text.
"""
from __future__ import annotations
import collections, hashlib, json, os, sys
os.environ["FAST_RESCORE"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/yoosun/legal/SimpleMem/EvolveMem")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np                                      # noqa: E402
import evaluate as E                                    # noqa: E402

out = {"_produced_by": "probes/coliee_dupes.py", "rows": {}}
for ds in ("LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter"):
    index, rows, labels = E.load_fold(ds, "train")
    emb = np.asarray(index.embeddings, dtype=np.float32)
    vec = collections.Counter(hashlib.sha1(r.tobytes()).hexdigest()
                              for r in emb)
    txt = collections.Counter(hashlib.sha1(c.encode()).hexdigest()
                              for c in index.contents)
    zero = int(np.sum(np.abs(emb).sum(axis=1) == 0))
    out["rows"][ds] = {
        "n_docs": int(emb.shape[0]),
        "distinct_vectors": len(vec),
        "docs_in_a_duplicate_vector_group": int(emb.shape[0] - len(vec)),
        "largest_vector_group": max(vec.values()),
        "distinct_texts": len(txt),
        "docs_in_a_duplicate_text_group": int(emb.shape[0] - len(txt)),
        "largest_text_group": max(txt.values()),
        "all_zero_vectors": zero,
    }
    print(ds, json.dumps(out["rows"][ds]), flush=True)
    del index, rows, labels, emb
json.dump(out, open("results/corpus_duplicates.json", "w"), indent=1)
print("-> results/corpus_duplicates.json", flush=True)
