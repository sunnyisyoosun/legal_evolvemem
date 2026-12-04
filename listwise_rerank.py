"""Prompt-based listwise reranking (RankGPT-style), scored by an LLM.

Why this arm exists. Five score-based rerankers have now been measured and
`alpha=1` -- the cross-encoder deciding the order outright -- is negative in
every one of them, while the oracle says reordering the top 30 is worth
+0.0921. If the strongest reader available also fails there, the gap is not
"we picked weak models" and the claim closes. If it succeeds, we learn how
much of the ceiling is reachable by reading alone.

It runs on OpenRouter, unlike every other reranker here, because it needs no
logits: the model writes the permutation as text. That also means it does
not compete for the GPUs, which are at 100% with the Qwen arms.

What it CANNOT be: a lever. A listwise score is a function of the whole
candidate set, so changing `semantic_top_k` or `fusion_mode` changes the set
and invalidates every cached order. The pairwise rerankers cache cleanly
because their score depends on (query, document) alone -- that is what buys
"zero GPU calls per round". This one is a ceiling measurement, and the meta
says so.

Only `rerank_top_k=30` is interpretable from this cache: it holds 30 scores
per query, so at depth 100 the other 70 documents are unscored and merely
keep their place below the scored ones.
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, re, statistics as st, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/yoosun/legal")
# `config.py` holds the API key. It lives in /home/yoosun/evolve and is
# SYMLINKED into this directory, so `import config` works without a path
# hack and there is still exactly one key file -- a copy would be a second
# source of truth that drifts. `.gitignore` names `config.py`, so neither
# the link nor its target can be committed. The path below stays as a
# fallback for a checkout without the link.
sys.path.insert(0, "/home/yoosun/evolve")

PROMPT = {
    "zh": ("你是法律检索助手。下面是一个查询和 {n} 份候选判例。\n"
           "请按与查询的法律相似度从高到低重新排序：同一罪名或案由、相同"
           "法条、可比的事实与情节/量刑要素。\n\n"
           "查询：{q}\n\n{docs}\n\n"
           "只输出排序，格式为 [3] > [1] > [7] > ...，包含全部 {n} 个编号，"
           "不要解释。"),
    "en": ("You are a legal retrieval assistant. Below are a query and {n} "
           "candidate judgments.\nRe-rank them by legal similarity to the "
           "query, most similar first: the same cause of action or charge, "
           "the same statutes, and comparable facts and outcome factors.\n\n"
           "Query: {q}\n\n{docs}\n\n"
           "Output only the ranking as [3] > [1] > [7] > ..., containing all "
           "{n} numbers, with no explanation."),
    "ko": ("다음은 질의와 후보 판례 {n}건입니다.\n"
           "질의와의 법적 유사도가 높은 순으로 재정렬하세요: 같은 죄명 또는 "
           "청구원인, 같은 법조, 비슷한 사실관계와 정상/양형 요소.\n\n"
           "질의: {q}\n\n{docs}\n\n"
           "순서만 [3] > [1] > [7] > ... 형식으로, {n}개 번호를 모두 포함해 "
           "출력하세요. 설명하지 마세요."),
}


def parse_order(text: str, n: int) -> list[int]:
    """Identifiers in the order the model wrote them, deduplicated.

    Anything the model omitted is appended in its original position. A
    permutation that silently drops candidates would quietly change the
    candidate SET, not just its order, and the whole point of reranking is
    that the set is fixed.
    """
    seen, out = set(), []
    for m in re.finditer(r"\[?(\d{1,2})\]?", text or ""):
        i = int(m.group(1))
        if 1 <= i <= n and i not in seen:
            seen.add(i)
            out.append(i)
    out += [i for i in range(1, n + 1) if i not in seen]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LeCaRDv2")
    ap.add_argument("--depth", type=int, default=30)
    ap.add_argument("--doc-chars", type=int, default=900)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import config as C
    import evaluate as E, legal_retriever as L
    from legal_evolve import make_llm_call
    from legal_meta import LANG_OF
    from measure import FUSED
    from dataclasses import replace
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    L._check_embedding_text = lambda *a, **k: None
    lang = LANG_OF[a.dataset]
    tmpl = PROMPT[lang]
    digest = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()[:12]
    tag = a.tag or f"listwise{a.depth}"
    import credential as CRED
    llm = make_llm_call(C.CORE_LLM_BASE_URL, C.CORE_LLM_MODEL,
                        api_key=CRED.require("listwise_rerank",
                                             C.CORE_LLM_BASE_URL),
                        repair_json=False)

    docs = {str(d["doc_id"]): d for d in json.load(
        open(f"/home/yoosun/legal/output/{a.dataset}_document.json",
             encoding="utf-8"))}
    cfg = replace(E.weak_config(), **{**FUSED, "semantic_top_k": 200,
                                      "keyword_top_k": 200,
                                      "structured_top_k": 200,
                                      "entity_swap_keyword_k": 200,
                                      "max_context": 200})
    rows_all = []
    for split in a.splits.split(","):
        idx, rows, _ = E.load_fold(a.dataset, split)
        rows_all.append((idx, rows))
    print(f"[{a.dataset}] {tag}  depth={a.depth} chars={a.doc_chars} "
          f"prompt={digest} model={C.CORE_LLM_MODEL}", flush=True)

    out, lock, done, bad = {}, threading.Lock(), [0], []

    def one(idx, r):
        cand = [str(d) for d in L.search(idx, r, cfg, top_n=a.depth)
                if str(d) in docs]
        if not cand:
            return str(r["query_id"]), {}, "no candidates"
        body = "\n\n".join(
            f"[{i}] " + (str(docs[c].get("Fact") or "") + " "
                         + str(docs[c].get("Reason") or ""))[:a.doc_chars]
            for i, c in enumerate(cand, 1))
        msg = [{"role": "user", "content": tmpl.format(
            n=len(cand), q=str(r["text"])[:2000], docs=body)}]
        err = ""
        for attempt in range(3):
            try:
                # 4096, not 512. gpt-oss-120b is a reasoning model: it
                # spends completion tokens thinking before it answers, and a
                # small budget comes back with EMPTY content -- all eight
                # smoke queries failed that way, and the 16-token probe
                # yesterday returned empty for the same reason while its
                # `model` field looked fine. A permutation of 30 numbers is
                # ~150 tokens; the rest is headroom for the reasoning.
                txt = llm(msg, 4096, 0.0) or ""
            except Exception as e:                       # noqa: BLE001
                txt, err = "", repr(e)[:100]
            else:
                err = ""
            if txt.strip():
                order = parse_order(txt, len(cand))
                # Rank -> pseudo-score. `apply_rerank` sorts by score and the
                # blend uses the rank, so only the order matters; a descending
                # integer is the honest encoding of "this is a permutation,
                # not a calibrated score".
                return (str(r["query_id"]),
                        {cand[i - 1]: float(len(cand) - pos)
                         for pos, i in enumerate(order)}, "")
            time.sleep(2 ** attempt)
        return str(r["query_id"]), {}, err or "empty"

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = []
        for idx, rows in rows_all:
            use = rows[:a.limit] if a.limit else rows
            futs += [pool.submit(one, idx, r) for r in use]
        for f in as_completed(futs):
            qid, sc, err = f.result()
            with lock:
                out[qid] = sc
                done[0] += 1
                if err:
                    bad.append((qid, err))
                if done[0] % 50 == 0:
                    print(f"  {done[0]}/{len(futs)}  {time.time()-t0:.0f}s"
                          + (f"  실패 {len(bad)}" if bad else ""), flush=True)

    p = f"{L.RERANK_DIR}/{a.dataset}__{tag}.json"
    json.dump(out, open(p, "w", encoding="utf-8"))
    pairs = [v for d in out.values() for v in d.values()]
    L.write_cache_meta(
        p, "rerank",
        stamp=f"listwise|{C.CORE_LLM_MODEL}|prompt-{digest}|"
              f"chars{a.doc_chars}|d{a.depth}",
        produced_by={"script": "listwise_rerank.py",
                     "model": C.CORE_LLM_MODEL,
                     "served_model": (getattr(llm, "served", {}) or {}
                                      ).get("model") or "(unrecorded)",
                     "served_provider": (getattr(llm, "served", {}) or {}
                                         ).get("provider") or "",
                     "temperature": 0.0, "workers": a.workers,
                     "failed": len(bad)},
        trained_on={"dataset": None,
                    "labels_seen": "없음 -- 프롬프트만 쓴다. 우리 qrels 를 "
                                   "본 적이 없으므로 네 데이터셋 전부가 "
                                   "홀드아웃이다",
                    "depth": a.depth,
                    "pool": "우리 파이프라인(rrf 4-view, FUSED) 상위 N",
                    "splits": a.splits},
        scoring={"method": "LLM 이 쓴 순열. 점수는 순위의 역순 정수이며 "
                           "보정된 점수가 아니다",
                 "prompt": tmpl, "prompt_sha256_12": digest,
                 "doc_char_cap": a.doc_chars,
                 "cannot_be_a_lever": "리스트와이즈 점수는 후보 집합 전체의 "
                                      "함수다. semantic_top_k 나 fusion_mode "
                                      "가 바뀌면 집합이 바뀌고 캐시가 무효가 "
                                      "된다 -- 쌍 단위 재랭커가 사는 '라운드당 "
                                      "GPU 0회'를 이 팔은 갖지 못한다. 상한 "
                                      "측정용이다",
                 "interpretable_depth": f"rerank_top_k={a.depth} 만. 더 깊은 "
                                        f"설정에서는 나머지 문서가 점수 없이 "
                                        f"아래에 남을 뿐이다"},
        content={"queries": len(out), "pairs": len(pairs),
                 "empty_queries": sum(1 for v in out.values() if not v)},
        how_used="measure.py rerank --variant <tag>, 깊이 30 행만 읽는다")
    print(f"\n저장 {p}  질의 {len(out)}  쌍 {len(pairs)}  "
          f"실패 {len(bad)}  {time.time()-t0:.0f}s", flush=True)
    if bad:
        print(f"  첫 실패: {bad[0]}", flush=True)


if __name__ == "__main__":
    main()
