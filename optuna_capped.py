"""TPE 대조군, step cap 있음 — 샘플러만 가린다.

첫 TPE 팔(`optuna_search.py`)은 11 개 필드를 **한 번에** 뽑았고 LeCaRDv2
에서 35 시도 전부 음수였다(최고 −0.0007, 채택 0/5). 설계가 틀렸다:
선언된 범위에서 11 차원을 한 번에 뽑으면 거의 항상 망가진 설정이 나오고
(`structured_only` + 가중치 7.3 + 깊이 1800), 7 시도로 그 공간을 탐색할
수 없다. **step cap 2 는 핸디캡이 아니라 사전확률**이다 -- 작동하는 설정의
근방에 탐색을 묶는다.

그래서 이 팔은 **무작위 대조군과 선택지 집합을 똑같이** 맞춘다:
  - incumbent 에서 섭동한다(theta_0 에서 시작)
  - 라운드마다 **카드 한 장 또는 필드 1~2 개** (무작위와 동일)
  - elitist soft-accept (Δ > 0 이면 incumbent 교체) -- 엔진과 동일
  - 7 시도 × 5 시드, `report_final --select-rule cv` 로 판정

다른 것은 **다음 값을 고르는 주체**뿐이다: 무작위는 균등, 이것은 TPE,
루프는 LLM. 그래서 차이가 샘플러의 몫이다.
"""
from __future__ import annotations
import argparse, json, os, statistics as st, sys, time
from dataclasses import asdict, replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E
import measurement as RL
import legal_evolve as LE
import evolvemem.diagnosis as DIAG
from legal_meta import LANG_OF

# `--wide-depth` 가 이것을 False 로 만든다.
ALIGN_DEPTH = [True]

CARD = ("fusion_mode", "semantic_top_k", "weight_semantic")


def suggest(trial, field: str, tag: str = ""):
    name = f"{tag}{field}"
    if field in RL.ENUMS:
        return trial.suggest_categorical(name, list(RL.ENUMS[field]))
    # 깊이 네 필드는 루프와 같은 `measurement.LOOP_DEPTH` 로 좁힌다.
    # 12-05 까지 `RANGES` 의 (0, 2000) 에서 그대로 뽑았고, 그래서 루프가
    # 제안할 수조차 없는 설정이 선택됐다. `--wide-depth` 가 옛 동작이다.
    if ALIGN_DEPTH[0] and field in RL.DEPTH_FIELDS:
        return trial.suggest_int(name, *RL.LOOP_DEPTH)
    if field in RL.RANGES:
        lo, hi = RL.RANGES[field]
        if isinstance(lo, int) and isinstance(hi, int):
            return trial.suggest_int(name, lo, hi)
        return trial.suggest_float(name, lo, hi)
    if RL._FIELD_TYPE.get(field) is bool:
        return trial.suggest_categorical(name, [False, True])
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LeCaRDv2", choices=sorted(LANG_OF))
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--wide-depth", action="store_true",
                    help="깊이 필드를 RL.RANGES 의 (0,2000) 에서 뽑는다. "
                         "기본은 루프와 같은 (0,200) 이다")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--label", default="tpecap-5x")
    ap.add_argument("--out", default="evolution_final")
    a = ap.parse_args()
    ALIGN_DEPTH[0] = not a.wide_depth

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    folds = E.load_fold(a.dataset, "train")
    t0 = E.weak_config()
    b0 = st.fmean(E.per_query(*folds, t0))
    floor, _ = RL.noise_floor(a.dataset, n=len(folds[1]))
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
    print(f"{a.dataset} train n={len(folds[1])}  theta_0 {b0:.4f}  "
          f"floor {floor:.5f}  필드 {len(fields)}개  seed {a.seed}", flush=True)

    state = {"cfg": t0, "score": b0, "i": 0}

    def objective(trial):
        # 선택지 집합은 무작위 대조군과 같다: 카드 한 장 또는 필드 1~2 개.
        can_card = all(f in fields for f in CARD)
        action = trial.suggest_categorical(
            "action", ["card", "fields"] if can_card else ["fields"])
        prop = {}
        if action == "card":
            for f in CARD:
                v = suggest(trial, f, "card_")
                if v is not None:
                    prop[f] = v
            # 카드의 존재 이유가 융합을 비단일 모드로 옮기는 것이다.
            prop["fusion_mode"] = trial.suggest_categorical(
                "card_fusion2", ["rrf", "weighted_sum"])
        else:
            k = trial.suggest_int("n_changes", 1, 2)
            for j in range(k):
                f = trial.suggest_categorical(f"field_{j}", fields)
                v = suggest(trial, f, f"v{j}_")
                if v is not None:
                    prop[f] = v
        cand = replace(state["cfg"], **prop)
        sc = st.fmean(E.per_query(*folds, cand))
        i = state["i"]; state["i"] += 1
        accept = sc > state["score"]          # 엔진의 elitist soft-accept
        json.dump({"round": i, "config_scored": asdict(cand),
                   "NDCG@30": round(sc, 6), "proposal": prop,
                   "action": action, "accepted": bool(accept),
                   "delta_vs_theta0": round(sc - b0, 6),
                   "proposer": "optuna-tpe-stepcap",
                   "seed": a.seed},
                  open(os.path.join(run_dir, f"round_{i}.json"), "w"),
                  ensure_ascii=False, indent=1)
        print(f"  trial {i}  {sc:.4f}  vs theta_0 {sc-b0:+.4f}  "
              f"{'수락' if accept else '거절'}  {action} "
              f"{json.dumps(prop, ensure_ascii=False)}", flush=True)
        if accept:
            state["cfg"], state["score"] = cand, sc
        return sc

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=a.seed, n_startup_trials=3))
    study.optimize(objective, n_trials=a.trials)
    open(done_marker, "w", encoding="utf-8").write(
        f"seed={a.seed} trials={a.trials}\n")
    print(f"최고 {study.best_value:.4f} vs theta_0 "
          f"{study.best_value-b0:+.4f}\n저장 {run_dir}", flush=True)


if __name__ == "__main__":
    main()
