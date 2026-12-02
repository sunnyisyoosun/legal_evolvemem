"""Extract a cross-encoder rerank score cache for one dataset.

One script for every bge-shaped reranker: the public checkpoint, the
Korean-finetuned one, and our own fine-tune. They differ in the weights, not
in the interface, so the differences that matter stay visible as arguments --
which fields the document contributes, how much text, how deep, and which
checkpoint -- and all of them go into the cache's stamp.

Candidates come from OUR pipeline (4-view RRF, FUSED) at `--depth`, computed
here rather than read from a file, so a dataset nobody has generated
candidates for still works.
"""
from __future__ import annotations
import argparse, json, os, random, statistics as st, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/yoosun/legal")

import torch
from dataclasses import replace

FIELD_OF = {"fact": "Fact", "reason": "Reason", "result": "Result"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tag", required=True, help="cache suffix: <ds>__<tag>.json")
    ap.add_argument("--model", default="/home/yoosun/models/bge-reranker-v2-m3",
                    help="HF directory the architecture comes from")
    ap.add_argument("--ckpt", default="", help="state_dict to load over it")
    ap.add_argument("--stamp-model", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--fields", default="fact,reason,result")
    ap.add_argument("--doc-chars", type=int, default=4000)
    ap.add_argument("--maxlen", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=200)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--sample", type=int, default=0,
                    help="measure a train subsample this large (0 = all). A "
                         "sampled cache cannot be a live lever: the coverage "
                         "gate drops it. It is recorded in the stamp.")
    ap.add_argument("--splits", default="train,val")
    a = ap.parse_args()

    import evaluate as E, legal_retriever as L
    from measure import FUSED
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    L._check_embedding_text = lambda *a, **k: None

    fields = [f.strip() for f in a.fields.split(",") if f.strip()]
    assert all(f in FIELD_OF for f in fields), fields
    docs = {str(d["doc_id"]): d for d in json.load(
        open(f"/home/yoosun/legal/output/{a.dataset}_document.json",
             encoding="utf-8"))}
    cfg = replace(E.weak_config(), **{**FUSED, "semantic_top_k": a.depth,
                                      "keyword_top_k": a.depth,
                                      "structured_top_k": a.depth,
                                      "entity_swap_keyword_k": a.depth,
                                      "max_context": a.depth})

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, dtype=torch.bfloat16).to(a.device).eval()
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location=a.device)
        sd = {k[len("module."):] if k.startswith("module.") else k: v
              for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"ckpt {a.ckpt}  missing {len(missing)} unexpected "
              f"{len(unexpected)}", flush=True)
    print(f"[{a.dataset}] {a.tag}  fields={'+'.join(fields)} "
          f"chars={a.doc_chars} maxlen={a.maxlen} depth={a.depth}", flush=True)

    def doc_text(d):
        return " ".join(str(d.get(FIELD_OF[f]) or "")
                        for f in fields)[:a.doc_chars]

    out, t0, n = {}, time.time(), 0
    with torch.no_grad():
        for split in a.splits.split(","):
            idx, rows, _ = E.load_fold(a.dataset, split)
            if a.sample and split == "train" and len(rows) > a.sample:
                rows = random.Random(0).sample(list(rows), a.sample)
                print(f"  sample {len(rows)} (seed 0) -- diagnostic, cannot "
                      f"be a live lever", flush=True)
            print(f"  [{split}] n={len(rows)}", flush=True)
            for r in rows:
                cand = [str(d) for d in L.search(idx, r, cfg, top_n=a.depth)
                        if str(d) in docs]
                q = str(r["text"])
                sc = {}
                for i in range(0, len(cand), a.bs):
                    ch = cand[i:i + a.bs]
                    b = tok([q] * len(ch), [doc_text(docs[c]) for c in ch],
                            truncation=True, max_length=a.maxlen, padding=True,
                            return_tensors="pt").to(a.device)
                    for c, v in zip(ch, model(**b).logits.float()
                                    .view(-1).tolist()):
                        sc[c] = round(v, 5)
                out[str(r["query_id"])] = sc
                n += 1
                if n % 100 == 0:
                    print(f"    {n}  {time.time()-t0:.0f}s", flush=True)

    p = f"{L.RERANK_DIR}/{a.dataset}__{a.tag}.json"
    json.dump(out, open(p, "w", encoding="utf-8"))
    pairs = [v for d in out.values() for v in d.values()]
    stamp = (f"{a.tag}|{a.stamp_model}|{'+'.join(fields)}|"
             f"chars{a.doc_chars}|ctx{a.maxlen}|d{a.depth}"
             + (f"|train-sample{a.sample}-seed0" if a.sample else ""))
    L.write_cache_meta(
        p, "rerank", stamp=stamp,
        produced_by={"script": "ce_cache.py", "plm": a.stamp_model,
                     "checkpoint": (L.file_fingerprint(a.ckpt) if a.ckpt
                                    else "none -- public weights as published"),
                     "device": a.device, "dtype": "bfloat16"},
        trained_on={"dataset": (None if not a.ckpt else "LeCaRDv2"),
                    "labels_seen": ("없음 -- 우리 qrels 를 본 적이 없다"
                                    if not a.ckpt else
                                    "LeCaRDv2 train qrels (R8: 그 fold 에서 "
                                    "판정할 수 없다)"),
                    "depth": a.depth,
                    "pool": "우리 파이프라인(rrf 4-view, FUSED) 상위 N",
                    "splits": a.splits + (f", train sampled {a.sample}"
                                          if a.sample else "")},
        scoring={"method": "단일 로짓", "fields": fields,
                 "max_length": a.maxlen, "doc_char_cap": a.doc_chars},
        content={"queries": len(out), "pairs": len(pairs),
                 "score_min": round(min(pairs), 4) if pairs else None,
                 "score_median": round(st.median(pairs), 4) if pairs else None,
                 "score_max": round(max(pairs), 4) if pairs else None},
        how_used="measure.py rerank --variant <tag> 로 기록한다")
    print(f"저장 {p}  질의 {len(out)}  쌍 {len(pairs)}  "
          f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
