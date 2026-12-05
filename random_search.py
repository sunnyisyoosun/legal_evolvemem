"""무작위 탐색 대조군 — 같은 범위, 같은 예산, 같은 선택지, LLM 없이.

왜 이것이 필요한가. 2026-12-04 분해로 루프 이득 +0.0185 중 +0.0171(92%)이
사람이 쓴 카드 한 장이고, ② 의 몫은 카드가 일부러 비워둔 `weight_semantic`
한 칸(+0.0158)으로 좁혀졌다. 그 칸을 **무작위가 채울 수 있는가**는 측정되지
않았다. 채울 수 있으면 주장은 "범위가 중요했다" 로 축소되고, 못 채우면
제안자가 기여한다는 **첫 증거**가 된다. 어느 쪽이든 결정적이다.

공정성이 이 실험의 전부다. 넷을 맞춘다:

1. **같은 범위** -- `measurement.RANGES`/`ENUMS`, 즉 프롬프트가 모델에게
   찍어 보여주는 그 한계에서 균등 추출한다. 모델의 이점은 범위가 아니라
   어디를 볼지 아는 것이고, 그것이 측정 대상이다.
2. **같은 선택지 집합** -- 모델은 라운드마다 "카드 한 장(여러 필드를 한
   칸으로)" 또는 "필드 최대 2 개" 를 고를 수 있다. 무작위도 같게 한다.
   카드를 못 쓰게 하면 비교가 아니라 동어반복이다: 카드는 3 필드이고
   step cap 은 2 이므로 카드 없이는 고원에 **구조적으로** 닿을 수 없다.
3. **같은 예산** -- 7 라운드, 5 반복(시드만 다르다).
4. **같은 수락 규칙** -- 엔진의 elitist soft-accept(Δ > 0 이면 incumbent
   교체). 판정은 나중에 `report_final --select-rule cv` 가 하므로, 여기서
   하는 일은 루프와 **같은 모양의 라운드 기록을 만드는 것**뿐이다.

남는 비대칭 하나는 적어 둔다: `per_category_overrides` 는 추출하지 않는다.
구조가 중첩 딕셔너리라 "균등 추출" 이 정의되지 않고, 분해에서 그 필드의
LOO 가 −0.0002 였다.
"""
from __future__ import annotations
import argparse, json, os, random, statistics as st, sys, time
from dataclasses import asdict, replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E
import measurement as RL
import legal_evolve as LE
import evolvemem.diagnosis as DIAG
from legal_meta import LANG_OF

CARD = ("fusion_mode", "semantic_top_k", "weight_semantic")


# 루프가 실제로 제안할 수 있는 깊이 범위.
#
# 2026-12-05: 이것이 없었고, 그래서 대조군이 `RL.RANGES` 의 (0, 2000) 에서
# 깊이를 뽑는 동안 루프는 `legal_evolve` 의 이음이 설치한 (0, 200) 에 갇혀
# 있었다 -- **대조군이 10 배 넓은 공간을 뒤졌다.** "같은 범위" 라고 적어
# 놓고 아니었다. 방향은 대조군에 유리하므로 루프의 우위는 흔들리지 않지만,
# LeCaRD 에서 floor 를 넘은 단 하나의 설정이 `semantic_top_k=1242` 였다 --
# 루프는 제안할 수조차 없는 값이다. 그 칸은 비대칭이 만들어낸 것이다.
LOOP_DEPTH = (0, 200)
DEPTH_FIELDS = ("semantic_top_k", "keyword_top_k", "structured_top_k",
                "entity_swap_keyword_k")


def sample_value(field: str, rng: random.Random, align: bool = True):
    """선언된 범위에서 하나. 없으면 None(그 필드는 건너뛴다).

    `align` 이면 깊이 필드를 루프와 같은 (0, 200) 으로 좁힌다.
    """
    if field in RL.ENUMS:
        return rng.choice(list(RL.ENUMS[field]))
    if align and field in DEPTH_FIELDS:
        return rng.randint(*LOOP_DEPTH)
    if field in RL.RANGES:
        lo, hi = RL.RANGES[field]
        if isinstance(lo, int) and isinstance(hi, int):
            return rng.randint(lo, hi)
        return round(rng.uniform(lo, hi), 3)
    if RL._FIELD_TYPE.get(field) is bool:
        return rng.random() < 0.5
    return None


def propose(fields: list[str], rng: random.Random, card_prob: float,
            align: bool = True) -> dict:
    """카드 한 장, 또는 필드 1~2 개. 모델이 가진 선택지와 같다."""
    if rng.random() < card_prob and all(f in fields for f in CARD):
        out = {}
        for f in CARD:
            v = sample_value(f, rng, align)
            if v is not None:
                out[f] = v
        # 카드는 융합을 비단일 모드로 옮기는 것이 존재 이유다. 모델에게도
        # 그렇게 설명돼 있으므로 여기서도 단일 뷰 모드는 뽑지 않는다.
        out["fusion_mode"] = rng.choice(["rrf", "weighted_sum"])
        return out
    k = rng.choice([1, 2])
    picked, out = rng.sample(fields, min(k, len(fields))), {}
    for f in picked:
        v = sample_value(f, rng, align)
        if v is not None:
            out[f] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LeCaRDv2", choices=sorted(LANG_OF))
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--label", default="random-5x")
    ap.add_argument("--out", default="evolution_final")
    ap.add_argument("--wide-depth", action="store_true",
                    help="깊이 필드를 RL.RANGES 의 (0,2000) 에서 뽑는다. "
                         "기본은 루프와 같은 (0,200) 이다 -- 12-05 이전의 "
                         "대조군은 이 플래그와 같은 상태였고 그만큼 "
                         "루프보다 넓은 공간을 뒤졌다")
    ap.add_argument("--card-prob", type=float, default=1 / 3,
                    help="라운드마다 카드를 고를 확률. 모델의 실측 호출률은 "
                         "225 라운드 중 30 회(13%%)였고, 1/3 은 무작위에게 "
                         "유리한 쪽으로 넉넉히 준 값이다")
    a = ap.parse_args()

    folds = E.load_fold(a.dataset, "train")
    t0 = E.weak_config()
    base = E.per_query(*folds, t0)
    floor, _src = RL.noise_floor(a.dataset, n=len(folds[1]))

    # 액션 스페이스는 루프 자신의 installer 에서 읽는다(복사하지 않는다).
    LE._install_diagnosis_context(
        [{"category": c, "meta": {"qtype": f"class{c}"}} for c in (1, 2)],
        a.dataset)
    fields = [f for f in (DIAG.ACTION_FIELDS or RL.ALLOWED_FIELDS)
              if f != "per_category_overrides"]

    # 시드를 디렉터리 이름에 넣는다. 타임스탬프만 쓰면 **어느 시드가
    # 끝났는지 알 수 없고**, 그래서 세션이 죽으면 재시작이 중복이 되거나
    # 부분 작업을 버려야 한다(2026-12-05 에 COLIEE 3/5 와 LEGAR 1/5 를
    # 그렇게 버렸다). 이름에 시드가 있으면 러너가 끝난 시드를 건너뛴다.
    run_dir = os.path.join(a.out, a.dataset, a.label,
                           f"{time.strftime('%Y%m%d_%H:%M:%S')}_s{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    # 완료 표시. 마지막 라운드까지 쓰고 나서 만든다 -- 중간에 죽으면
    # 표시가 없고, 러너가 그 시드를 다시 돌린다.
    done_marker = os.path.join(run_dir, "SEED_DONE")
    rng = random.Random(a.seed)
    print(f"{a.dataset} train n={len(folds[1])}  theta_0 {st.fmean(base):.4f}  "
          f"floor {floor:.5f}  필드 {len(fields)}개  seed {a.seed}", flush=True)

    incumbent, inc_score = t0, st.fmean(base)
    for r in range(a.rounds):
        prop = propose(fields, rng, a.card_prob,
                       align=not a.wide_depth)
        cand = replace(incumbent, **prop)
        q = E.per_query(*folds, cand)
        sc = st.fmean(q)
        delta_vs_t0 = sc - st.fmean(base)
        accept = sc > inc_score            # 엔진의 elitist soft-accept
        json.dump({"round": r, "config_scored": asdict(cand),
                   "NDCG@30": round(sc, 6),
                   "proposal": prop, "accepted": bool(accept),
                   "delta_vs_theta0": round(delta_vs_t0, 6),
                   "proposer": "random-uniform",
                   "seed": a.seed},
                  open(os.path.join(run_dir, f"round_{r}.json"), "w"),
                  ensure_ascii=False, indent=1)
        print(f"  round_{r}  {sc:.4f}  vs theta_0 {delta_vs_t0:+.4f}  "
              f"{'수락' if accept else '거절'}  {json.dumps(prop, ensure_ascii=False)}",
              flush=True)
        if accept:
            incumbent, inc_score = cand, sc
    open(done_marker, "w", encoding="utf-8").write(
        f"seed={a.seed} rounds={a.rounds}\n")
    print(f"저장 {run_dir}", flush=True)


if __name__ == "__main__":
    main()
