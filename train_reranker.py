"""Fine-tune a multilingual cross-encoder reranker on our own candidates.

Why this file exists at all, and why it is not `train_bert_aux.py`:

  * that file trains the BASELINE (BERT-aux, per-language, pointwise 4-class
    classification over the source's own BM25 top-30 pool). It is used to run
    other experiments and is not ours to reshape.
  * its base models are per-language (`chinese-roberta-wwm-ext-large` for zh),
    so a reranker trained on LeCaRDv2 can only ever be measured on LeCaRD.
    That leaves COLIEE and LEGAR with no clean fold at all, because the only
    reranker that speaks their language is the one trained on their own
    labels -- and contamination is exactly "the model saw the labels of the
    queries we then score".

A multilingual base dissolves that. One reranker trained on LeCaRDv2 can be
measured on LeCaRD, COLIEE and LEGAR, and all three are holdouts. That is
also the question four datasets were collected to answer: does relevance
learned in one legal system transfer to another.

Two choices here are measurements, not taste:

  **Base = `bge-reranker-v2-m3`, not a raw LM.** It is already a reranker,
  and its UNTRAINED behaviour is measured on all four datasets (36 cells:
  every one at or below zero, pair agreement 0.5534 against random 0.5).
  So "what fine-tuning adds" is isolated by one variable. A raw XLM-R would
  conflate "learned to rerank" with "learned this domain".

  **Loss = listwise, not pointwise regression.** The pointwise model's
  failure is specific: it orders LABELLED documents better than fusion
  (+0.0143, pair agreement 0.6345) yet replacing the fused order with its
  scores costs -0.0475 at depth 100, because 22 of its top 30 are unlabelled
  documents it scores highly. That is a calibration failure, not an ordering
  failure -- the score's absolute scale is meaningless across queries. A
  listwise softmax never learns a scale: it learns which candidate of a group
  outranks the others, which is the only thing `apply_rerank` uses.

Inference config is deliberately identical to the measured untrained
baseline (1024 tokens, 4000-char document cap) so the fine-tuning arm and
the zero-shot arm differ in one thing only. The long-context arm is a
separate cache (`__bge8k`), not a second change here.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics as st
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = "/home/yoosun/models/bge-reranker-v2-m3"
STAMP_BASE = "BAAI/bge-reranker-v2-m3"
MAXLEN = 1024
DOC_CHARS = 4000
# Which document fields the reranker reads. `Result` is in by default for
# three measured reasons: the baseline BERT-aux uses it as its third head
# (h3, 128 tokens); our own retriever indexes it (`DOC_FIELD_OF` is "all"),
# so leaving it out makes the reranker see LESS than the first stage; and
# LeCaRDv2 relevance is defined over charge, statutes AND sentencing
# factors, which is what `Result` holds. It is a flag rather than a constant
# because the right field set is per-dataset: indexing Fact alone moved
# LeCaRDv2 by +0.0171 and LEGAR by -0.0209, opposite signs.
FIELD_KEY = {"fact": "c1", "reason": "c2", "result": "c3"}
DEFAULT_FIELDS = "fact,reason,result"
GROUP = 16          # candidates per listwise group: 4 positive + 12 negative
POS_PER_GROUP = 4
HARD_FRAC = 0.67    # of the negatives in a group, this share comes from the
                    # hard pool -- the rest random, so easy negatives are not
                    # forgotten (same split as the pointwise hard-negative run)
GROUPS_PER_BATCH = 4
EPOCHS = 6
LR = 1e-5
SEED = 0


def gain(grade: int) -> float:
    """DCG gain. The listwise target is this, normalised over the group.

    Graded relevance has to survive into the loss: LeCaRDv2 has grades 1-3
    and 16358 of its 22417 labels are grade 2, so collapsing them to binary
    would throw away the only signal that separates "related" from
    "controlling".
    """
    return float(2 ** max(0, grade) - 1)


def doc_text(ent: dict, fields: list[str]) -> str:
    """One flat passage. bge takes a pair, not three heads."""
    return " ".join(str(ent.get(FIELD_KEY[f]) or "") for f in fields)[:DOC_CHARS]


class Groups(Dataset):
    """One item = one query's candidate group, built fresh each epoch.

    Resampling matters: there are ~20 positives and 60 negatives per query
    but a group holds 4 and 12, so a fixed group would show the model a sixth
    of its own negatives. The seed moves with the epoch.
    """

    def __init__(self, struct, qs, qfield, qids, epoch_seed, fields):
        self.struct, self.qs, self.qfield, self.fields = struct, qs, qfield, fields
        self.qids = qids
        self.rnd = random.Random(SEED + epoch_seed)
        self.items = [self._group(q) for q in qids]
        self.items = [x for x in self.items if x]

    def _group(self, q):
        ent = self.struct[q]
        pos = [d for d, v in ent.items() if int(v.get("sim", 0)) > 0]
        neg = [d for d, v in ent.items() if int(v.get("sim", 0)) == 0]
        if not pos or len(neg) < 4:
            return None
        n_pos = min(POS_PER_GROUP, len(pos))
        n_neg = GROUP - n_pos
        n_hard = min(int(round(n_neg * HARD_FRAC)), len(neg))
        # The hard pool is the FRONT of `neg`: build_hardneg wrote hard
        # negatives first, so order carries that information.
        hard = self.rnd.sample(neg[:n_hard * 2] or neg, n_hard)
        rest = [d for d in neg if d not in set(hard)]
        rand = self.rnd.sample(rest, min(n_neg - n_hard, len(rest)))
        docs = self.rnd.sample(pos, n_pos) + hard + rand
        grades = [int(ent[d].get("sim", 0)) for d in docs]
        return (q, docs, grades)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        q, docs, grades = self.items[i]
        qt = str(self.qs[q][self.qfield])
        txt = [doc_text(self.struct[q][d], self.fields) for d in docs]
        return qt, txt, grades


def collate(batch):
    qs, txts, grades = [], [], []
    for qt, txt, g in batch:
        qs.extend([qt] * len(txt))
        txts.extend(txt)
        grades.append(g)
    return qs, txts, grades


def listwise_loss(logits, grades):
    """Softmax cross-entropy against gain-normalised targets (ListNet).

    Not a margin and not an MSE. A margin loss would still pin absolute
    values; an MSE would reproduce the calibration failure this file exists
    to avoid. Here only the within-group ORDER enters the gradient, which is
    the only thing the ranking consumes.
    """
    loss = 0.0
    off = 0
    for g in grades:
        n = len(g)
        z = logits[off:off + n]
        off += n
        t = torch.tensor([gain(x) for x in g], device=z.device, dtype=z.dtype)
        if t.sum() <= 0:
            continue
        t = t / t.sum()
        loss = loss + F.kl_div(F.log_softmax(z, dim=0), t, reduction="sum")
    return loss / max(len(grades), 1)


def ndcg_at(order, grades, at=30):
    dcg = sum(gain(grades.get(d, 0)) / math.log2(i + 2)
              for i, d in enumerate(order[:at]))
    ideal = sorted(grades.values(), reverse=True)[:at]
    idcg = sum(gain(g) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


@torch.no_grad()
def val_ndcg(model, tok, struct, qs, qfield, qids, dev, fields, bs=32):
    """NDCG@30 over each query's FULL candidate group in the training file.

    Selection metric, and the caveat travels with it: the group here is the
    training pool (~80 candidates), not the pipeline's top-200. It is usable
    to compare epochs of THIS run and nothing else -- two runs with different
    pool sizes are not comparable on it, which is why the pointwise run's
    0.4960 and the hard-negative run's 0.4703 were never the same number.
    """
    model.eval()
    out = []
    for q in qids:
        ent = struct[q]
        docs = list(ent)
        grades = {d: int(ent[d].get("sim", 0)) for d in docs}
        if not any(v > 0 for v in grades.values()):
            continue
        qt = str(qs[q][qfield])
        sc = {}
        for i in range(0, len(docs), bs):
            ch = docs[i:i + bs]
            txt = [doc_text(ent[d], fields) for d in ch]
            b = tok([qt] * len(ch), txt, truncation=True, max_length=MAXLEN,
                    padding=True, return_tensors="pt").to(dev)
            for d, v in zip(ch, model(**b).logits.float().view(-1).tolist()):
                sc[d] = v
        out.append(ndcg_at(sorted(docs, key=lambda d: -sc[d]), grades))
    model.train()
    return st.fmean(out) if out else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LeCaRDv2")
    ap.add_argument("--struct", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "training", "LeCaRDv2", "our_structured_hardneg.json"))
    ap.add_argument("--queries", default="/home/yoosun/legal/result/LeCaRDv2/"
                                         "query_structured.json")
    ap.add_argument("--query-field", default="desc")
    # 우리가 WRITE 하는 것은 전부 evolve_legal 안이다. 밖에서 읽는 것은
    # 원천 데이터뿐이다(output/*_document.json, result/*/query_structured.json).
    ap.add_argument("--save", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "training", "LeCaRDv2", "bge_rerank_ft.pt"))
    ap.add_argument("--cuda", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--doc-fields", default=DEFAULT_FIELDS,
                    help="comma list of fact,reason,result")
    ap.add_argument("--smoke", action="store_true",
                    help="one batch and one val query, then exit")
    a = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = f"cuda:{a.cuda}" if torch.cuda.is_available() else "cpu"
    random.seed(SEED)
    torch.manual_seed(SEED)

    fields = [f.strip() for f in a.doc_fields.split(",") if f.strip()]
    assert all(f in FIELD_KEY for f in fields), fields
    struct = json.load(open(a.struct, encoding="utf-8"))
    qs = json.load(open(a.queries, encoding="utf-8"))
    # The split comes from the query file, the same field `evaluate.load_fold`
    # reads, so the folds here are the folds everything else uses.
    tr = [q for q in struct if qs.get(q, {}).get("split") == "train"]
    va = [q for q in struct if qs.get(q, {}).get("split") == "val"]
    print(f"[{a.dataset}] groups: train {len(tr)}  val {len(va)}  "
          f"(group={GROUP}: {POS_PER_GROUP} pos + {GROUP-POS_PER_GROUP} neg, "
          f"{HARD_FRAC:.0%} of negatives hard)  fields={'+'.join(fields)}",
          flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, dtype=torch.bfloat16).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    if a.smoke:
        dl = DataLoader(Groups(struct, qs, a.query_field, tr[:GROUPS_PER_BATCH],
                               0, fields), batch_size=GROUPS_PER_BATCH,
                        collate_fn=collate)
        qt, txt, g = next(iter(dl))
        b = tok(qt, txt, truncation=True, max_length=MAXLEN, padding=True,
                return_tensors="pt").to(dev)
        lo = listwise_loss(model(**b).logits.float().view(-1), g)
        lo.backward()
        print(f"smoke: pairs {len(txt)}  tokens {tuple(b['input_ids'].shape)}  "
              f"loss {lo.item():.4f}  grad ok", flush=True)
        print(f"smoke: val NDCG@30 (1 query) "
              f"{val_ndcg(model, tok, struct, qs, a.query_field, va[:1], dev, fields):.4f}",
              flush=True)
        return

    best, bad, t0 = -1.0, 0, time.time()
    steps = math.ceil(len(tr) / GROUPS_PER_BATCH) * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR,
                                                total_steps=max(steps, 1),
                                                pct_start=0.1)
    for ep in range(1, a.epochs + 1):
        ds = Groups(struct, qs, a.query_field, tr, ep, fields)
        dl = DataLoader(ds, batch_size=GROUPS_PER_BATCH, shuffle=True,
                        collate_fn=collate)
        tot, n, te = 0.0, 0, time.time()
        for qt, txt, g in dl:
            b = tok(qt, txt, truncation=True, max_length=MAXLEN, padding=True,
                    return_tensors="pt").to(dev)
            loss = listwise_loss(model(**b).logits.float().view(-1), g)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tot += loss.item()
            n += 1
        v = val_ndcg(model, tok, struct, qs, a.query_field, va, dev, fields)
        print(f"[{ep:02d}] listwise loss {tot/max(n,1):.4f} | "
              f"val NDCG@30(pool) {v:.4f}  ({time.time()-te:.0f}s)", flush=True)
        if v > best:
            best, bad = v, 0
            torch.save(model.state_dict(), a.save)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop (best {best:.4f})", flush=True)
                break
    meta = {
        "base": STAMP_BASE, "loss": "listwise softmax CE (ListNet, gain targets)",
        "group": GROUP, "pos_per_group": POS_PER_GROUP, "hard_frac": HARD_FRAC,
        "max_length": MAXLEN, "doc_chars": DOC_CHARS, "lr": LR,
        "doc_fields": fields,
        "epochs_run": ep, "best_val_ndcg30_pool": round(best, 4),
        "trained_on": a.dataset,
        "clean_folds": "이 데이터셋이 아닌 세 데이터셋 전부 (오염은 채점할 "
                       "질의의 라벨을 봤는지다)",
        "inference_note": "추론 설정이 무학습 bge 대조군과 같아야 한다 -- "
                          "1024 토큰, 문서 4000자, 같은 필드 집합. 대조군은 "
                          "Fact+Reason 으로 뽑혀 있으므로 Result 를 포함해 "
                          "학습하면 대조군도 같은 필드로 다시 뽑아야 한다",
        "minutes": round((time.time() - t0) / 60, 1),
    }
    json.dump(meta, open(a.save.replace(".pt", "_meta.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"저장 {a.save}  best val NDCG@30(pool) {best:.4f}  "
          f"{meta['minutes']}분", flush=True)


if __name__ == "__main__":
    main()
