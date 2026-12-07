"""§3 "이득의 출처" 를 기계가 만든다 — LOO 분해 · 카드 몫 · 9 점 스윕 · 2x2.

왜 스크립트인가. 2026-12-07 감사에서 §3 의 숫자가 **어느 생성기도 만들지
않는다**는 것이 드러났다. LOO 표, 카드 +0.0171 = 92%, 9 점 스윕이 모두
RESULTS.md 산문에만 있었고 원고가 그것을 손으로 옮겨 적었다. 게이트 4c21 은
§4.2 와 §5.3 을 생성기와 맞대지만 **논문의 머리 주장인 §3 은 볼 수 없었다**.
같은 주에 그 공백에서 네 번 틀렸다(§9.1 의 "12 개 구성" 과 "전부 음성",
§9.2 의 깊이 0.375 와 무기명 recall). 숫자를 사람이 옮기는 자리에서 틀린다.

재는 것
-------
  loop        5 반복의 채택 설정 각각의 train Δ (θ₀ 대비, paired CI95)
  solo        반복마다 바뀐 필드를 θ₀ 에 **하나만** 걸었을 때
  loo         채택 설정에서 그 필드만 θ₀ 값으로 **되돌렸을** 때의 손실
  card        θ₀ + `semantic_needs_score_fusion` 의 세 필드만
  subsets     그 세 필드 중 둘만 (환원 불가능성)
  sweep       경로(rrf + semantic_top_k)를 고정하고 weight_semantic 9 점
  grid        ② 공간 여덟 필드의 단독 8 + 쌍 28

병렬. 설정 하나가 6 초이고 134 개를 재므로 직렬은 13 분이다.

**fork 가 아니라 spawn 이다.** fork 로 먼저 돌렸고 자식마다 이것이 떴다:
`Cannot re-initialize CUDA in forked subprocess` -- 부모가 색인을 올릴 때
CUDA 를 이미 켰으므로 자식은 semantic 재채점을 **numpy 경로로** 떨어뜨린다.
그래도 숫자는 나오지만 그 숫자가 GPU 경로의 숫자와 같다는 보장이 없고,
여기서 재는 것은 논문의 머리 주장이다. 같은지 **확인하기 전에는** 쓸 수
없고, 확인하려면 어차피 직렬 GPU 로 한 번 더 재야 한다 -- 그러면 병렬로
아낀 것이 없다. 그래서 자식이 제 색인을 제 프로세스에서 올린다(spawn +
initializer): 로드가 자식마다 17 초지만 **모든 칸이 단발 GPU 측정과 같은
경로**를 지난다. `verify.py` 의 `check_vectors` 가 fork 로 괜찮은 이유는
그쪽이 BM25 질의만 세고 semantic 재채점을 하지 않기 때문이다.

산출물: measurements/source_decomp.json  (게이트 4c21 이 읽는다)
"""
from __future__ import annotations
import json
import multiprocessing
import os
import statistics as st
import time
from dataclasses import asdict, replace
from itertools import combinations

import evaluate as E
import measurement as M
import registry as REG

DS = "LeCaRDv2"
SPLIT = "train"
CARD_NAME = "semantic_needs_score_fusion"

# 스윕이 고정하는 경로. 카드가 **비워 두는** 칸이 `weight_semantic` 이므로
# 나머지 두 필드를 카드가 여는 자리에 두고 그 칸만 쓴다.
SWEEP_PATH = {"fusion_mode": "rrf", "semantic_top_k": 200}
SWEEP = (1.00, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10)

# ② 공간의 여덟 필드. 활성 view 레버 넷의 필드 여덟 중 `weight_keyword` 를
# 빼고 `fusion_mode` 를 넣었다 -- θ₀ 가 `weight_keyword` 를 이미 최대 1.0 에
# 두므로 "올리는" 움직임이 없고, `fusion_mode` 없이는 다른 view 의 점수가
# 합쳐지는 자리가 아예 없다. rewrite·rerank 는 질의/후보를 바꾸는 다른 레버라
# §4·§9.1 에서 따로 잰다.
GRID_FIELDS = ("fusion_mode", "semantic_top_k", "weight_semantic",
               "structured_top_k", "weight_structured",
               "keyword_top_k", "enable_entity_swap", "entity_swap_keyword_k")
# 각 필드의 "켠다" 값 하나. measure.py BUNDLE_MOVES 와 같은 뜻이고 깊이는
# θ₀ 가 모든 view 에 주는 100 이다.
GRID_MOVE = {"fusion_mode": "rrf", "semantic_top_k": 100,
             "weight_semantic": 0.3, "structured_top_k": 100,
             "weight_structured": 0.1, "keyword_top_k": 50,
             "enable_entity_swap": True, "entity_swap_keyword_k": 200}

_W: dict = {}


def _init():
    """자식이 제 색인을 올린다. spawn 이므로 물려받는 것이 없다."""
    _W["index"], _W["rows"], _W["labels"] = E.load_fold(DS, SPLIT)
    _W["t0"] = E.weak_config()


def _ev(job):
    label, over = job
    cfg = replace(_W["t0"], **over)
    return label, E.per_query(_W["index"], _W["rows"], _W["labels"], cfg)


def _reps() -> list[dict]:
    p = f"evolution_final/{DS}/final-5x/select_cv.json"
    rows = (json.load(open(p, encoding="utf-8")).get(DS) or {}
            ).get("replicates") or []
    return [r for r in rows if r.get("config")]


def main() -> int:
    t_all = time.time()
    index, rows, labels = E.load_fold(DS, SPLIT)
    t0 = E.weak_config()
    t0d = asdict(t0)
    _W.update(index=index, rows=rows, labels=labels, t0=t0)
    floor, floor_src = M.noise_floor(DS, n=len(rows))
    card = next(b for b in REG.BUNDLES if b.name == CARD_NAME)
    cfields = sorted(card.fields)

    reps = _reps()
    jobs: dict[str, dict] = {"theta0": {}}
    for i, r in enumerate(reps):
        full = {k: v for k, v in r["config"].items() if t0d.get(k) != v}
        jobs[f"full/{i}"] = full
        for f in full:
            jobs[f"solo/{i}/{f}"] = {f: full[f]}
            jobs[f"loo/{i}/{f}"] = {k: v for k, v in full.items() if k != f}
        have = [f for f in cfields if f in full]
        jobs[f"card/{i}"] = {f: full[f] for f in have}
        for f in have:
            jobs[f"cardminus/{i}/{f}"] = {k: full[k] for k in have if k != f}
    for w in SWEEP:
        jobs[f"sweep/{w:.2f}"] = dict(SWEEP_PATH, weight_semantic=w)
    for f in GRID_FIELDS:
        jobs[f"grid/{f}"] = {f: GRID_MOVE[f]}
    for a, b in combinations(GRID_FIELDS, 2):
        jobs[f"grid/{a}+{b}"] = {a: GRID_MOVE[a], b: GRID_MOVE[b]}

    n_w = min(6, max(1, len(jobs) // 4))
    print(f"[{DS}] {SPLIT} n={len(rows)}  설정 {len(jobs)} 개, "
          f"{n_w} 프로세스 (spawn, 자식마다 색인)  floor {floor:.5f}",
          flush=True)
    ctx = multiprocessing.get_context("spawn")
    done = 0
    S = {}
    with ctx.Pool(n_w, initializer=_init) as pool:
        # imap_unordered, 그래야 13 분을 말없이 기다리지 않는다. 앞선 fork
        # 실행은 `pool.map` 이라 끝까지 한 줄도 찍지 않았고 그동안 돌고 있는지
        # 멈췄는지 알 길이 없었다.
        for label, per in pool.imap_unordered(_ev, list(jobs.items()),
                                              chunksize=1):
            S[label] = per
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)}  ({time.time() - t_all:.0f}s)",
                      flush=True)
    base = S["theta0"]
    mb = st.fmean(base)

    def d(label):
        """label 의 θ₀ 대비 Δ 와 paired CI95, 유의 여부."""
        per = [x - y for x, y in zip(S[label], base)]
        lo, hi = M.bootstrap_ci(per)
        m = st.fmean(per)
        return {"delta": round(m, 5), "ci95": [round(lo, 5), round(hi, 5)],
                "sig": bool(lo > 0 and m > floor)}

    out = {"_generator": "source_decomp.py", "ds": DS, "split": SPLIT,
           "n": len(rows), "theta0_ndcg": round(mb, 5),
           "floor": round(floor, 5), "floor_src": floor_src,
           "n_configs": len(jobs),
           "card_name": CARD_NAME, "card_fields": cfields,
           "sweep_path": SWEEP_PATH, "grid_fields": list(GRID_FIELDS),
           "grid_move": GRID_MOVE, "replicates": []}

    for i, r in enumerate(reps):
        full = {k: v for k, v in r["config"].items() if t0d.get(k) != v}
        fd = d(f"full/{i}")
        cd = d(f"card/{i}")
        have = [f for f in cfields if f in full]
        rep = {"run": r.get("run"), "selected": r.get("selected"),
               "changed_fields": sorted(full), "loop": fd, "card": cd,
               "card_fields_present": have,
               "outside_card": round(fd["delta"] - cd["delta"], 5),
               "card_share": (round(cd["delta"] / fd["delta"], 4)
                              if fd["delta"] else None),
               "fields": {}, "card_minus": {}}
        for f in sorted(full):
            solo = d(f"solo/{i}/{f}")
            loo = d(f"loo/{i}/{f}")
            rep["fields"][f] = {
                "solo": solo["delta"], "solo_ci95": solo["ci95"],
                "loo_kept": loo["delta"],
                "loo_loss": round(fd["delta"] - loo["delta"], 5)}
        for f in have:
            rep["card_minus"][f] = d(f"cardminus/{i}/{f}")["delta"]
        out["replicates"].append(rep)

    out["loop_mean_delta"] = round(
        st.fmean(x["loop"]["delta"] for x in out["replicates"]), 5)
    out["card_mean_delta"] = round(
        st.fmean(x["card"]["delta"] for x in out["replicates"]), 5)

    sw = []
    for w in SWEEP:
        row = d(f"sweep/{w:.2f}")
        row["weight_semantic"] = w
        sw.append(row)
    peak = max(sw, key=lambda r: r["delta"])
    out["sweep"] = sw
    out["sweep_peak"] = {"weight_semantic": peak["weight_semantic"],
                         "delta": peak["delta"]}
    # ② 의 몫. 카드가 비워 둔 칸을 **아무도 고르지 않은 라이브러리 기본값**
    # 1.0 에 둔 상태와 정점의 차다. §3 이 +0.0158 로 적는 수치이고 감사
    # 전에는 어느 기록에도 없었다 -- 92% 와 나란히 놓인 숫자인데 92% 는
    # 생성기가 만들고 이것은 손으로 쓴 상태였다.
    at_default = next(r for r in sw if r["weight_semantic"] == 1.00)
    out["tier2_share"] = {
        "peak": peak["delta"], "at_library_default": at_default["delta"],
        "delta": round(peak["delta"] - at_default["delta"], 5),
        "library_default": 1.00}
    # 모델이 고른 값. 채택 설정이 `weight_semantic` 을 적은 반복들에서 본다.
    chosen = sorted({r["config"]["weight_semantic"] for r in reps
                     if r["config"].get("weight_semantic") is not None
                     and r["config"]["weight_semantic"] != t0d.get(
                         "weight_semantic")})
    out["model_chose_weight_semantic"] = chosen

    solo = {f: d(f"grid/{f}")["delta"] for f in GRID_FIELDS}
    pair = {f"{a}+{b}": d(f"grid/{a}+{b}")["delta"]
            for a, b in combinations(GRID_FIELDS, 2)}
    out["grid"] = {
        "solo": solo, "pairs": pair,
        "n_solo": len(solo), "n_pairs": len(pair),
        "n_solo_zero": sum(1 for v in solo.values() if v == 0.0),
        "n_pairs_zero": sum(1 for v in pair.values() if v == 0.0),
        "moving_pairs": {k: v for k, v in pair.items() if v != 0.0},
        "best_pair": max(pair, key=lambda k: pair[k]),
        "best_pair_delta": max(pair.values()),
        # 깊이는 주장에 걸린다. 이 격자는 모든 view 에 θ₀ 가 주는 100 을
        # 주지만, RESULTS.md 가 "최고 쌍 +0.0013" 으로 적은 것은 같은 쌍을
        # **깊이 200** 에서 잰 값이다 -- 스윕 경로가 그 쌍이고 weight 1.0 이
        # θ₀ 의 값이므로 `sweep/1.00` 이 바로 그 측정이다. 둘 다 적는다:
        # 깊이 100 에서 그 쌍은 음수이고 200 에서 양수이며, floor 미달인
        # 것은 양쪽 다 같다. 수치 하나만 적으면 깊이를 고른 것이 숨는다.
        "pair_fusion_semantic_at_100": pair["fusion_mode+semantic_top_k"],
        "pair_fusion_semantic_at_sweep_depth": round(
            st.fmean(x - y for x, y in zip(S["sweep/1.00"], base)), 5),
        "sweep_depth": SWEEP_PATH["semantic_top_k"]}

    os.makedirs("measurements", exist_ok=True)
    p = "measurements/source_decomp.json"
    json.dump(out, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print(f"\nθ₀ {mb:.4f}   floor {floor:.5f}   "
          f"({time.time() - t_all:.0f}s)")
    for rep in out["replicates"]:
        sh = rep["card_share"]
        sh = "n/a" if sh is None else f"{sh:.0%}"
        print(f"{rep['run']} {rep['selected']}  루프 "
              f"{rep['loop']['delta']:+.4f}  카드 "
              f"{rep['card']['delta']:+.4f}  카드 몫 {sh}  "
              f"카드 밖 {rep['outside_card']:+.4f}")
    print(f"\n평균  루프 {out['loop_mean_delta']:+.4f}  "
          f"카드 {out['card_mean_delta']:+.4f}")
    print(f"스윕 정점 weight_semantic={out['sweep_peak']['weight_semantic']} "
          f"{out['sweep_peak']['delta']:+.4f}   "
          f"모델이 고른 값 {out['model_chose_weight_semantic']}")
    g = out["grid"]
    print(f"2x2  단독 {g['n_solo_zero']}/{g['n_solo']} 가 +0.0000, "
          f"쌍 {g['n_pairs_zero']}/{g['n_pairs']} 가 +0.0000, "
          f"최고 쌍 {g['best_pair']} {g['best_pair_delta']:+.4f}")
    print(f"\n저장 {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
