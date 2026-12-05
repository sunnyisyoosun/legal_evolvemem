"""TPE(Optuna) 대조군 — 같은 범위, 같은 채점 예산, LLM 없이.

무작위 대조군은 "탐색이 아예 없으면" 을 쟀다(test +0.0090 대 루프 +0.0198,
5 시드 중 2 성공). 그것만으로는 **제안자의 +0.0108 이 "LLM 이라서" 인지
"탐색이라서" 인지** 가리지 못한다. TPE 는 그 사이에 선다: 과거 시도의
점수에서 다음 값을 고르지만 언어 모델이 아니다.

공정성에서 **TPE 가 루프보다 유리하다.** 루프는 라운드마다 필드 2 개
(step cap)만 바꿀 수 있고, TPE 는 7 시도 내내 모든 필드를 동시에
최적화한다. 유리한 쪽으로 기울여 두는 것이 대조군의 조건이다 -- 그래서
TPE 가 지면 "탐색이 부족해서" 가 아니다.

맞춘 것:
  범위    `measurement.RANGES`/`ENUMS` -- 프롬프트가 모델에게 보여주는 그 한계
  예산    7 시도 × 5 시드 (루프의 7 라운드 × 5 반복과 같은 채점 횟수)
  판정    `report_final --select-rule cv`, 루프와 같은 규칙
  목표    train NDCG@30 (루프가 보는 것과 같다)

`per_category_overrides` 는 넣지 않는다 -- 중첩 딕셔너리라 탐색 공간이
정의되지 않고, 분해에서 그 필드의 LOO 가 −0.0002 였다.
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


def suggest(trial, field: str):
    if field in RL.ENUMS:
        return trial.suggest_categorical(field, list(RL.ENUMS[field]))
    if field in RL.RANGES:
        lo, hi = RL.RANGES[field]
        if isinstance(lo, int) and isinstance(hi, int):
            return trial.suggest_int(field, lo, hi)
        return trial.suggest_float(field, lo, hi)
    if RL._FIELD_TYPE.get(field) is bool:
        return trial.suggest_categorical(field, [False, True])
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LeCaRDv2", choices=sorted(LANG_OF))
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--label", default="tpe-5x")
    ap.add_argument("--out", default="evolution_final")
    a = ap.parse_args()

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    folds = E.load_fold(a.dataset, "train")
    t0 = E.weak_config()
    base = E.per_query(*folds, t0)
    b0 = st.fmean(base)
    floor, _ = RL.noise_floor(a.dataset, n=len(folds[1]))

    LE._install_diagnosis_context(
        [{"category": c, "meta": {"qtype": f"class{c}"}} for c in (1, 2)],
        a.dataset)
    fields = [f for f in (DIAG.ACTION_FIELDS or RL.ALLOWED_FIELDS)
              if f != "per_category_overrides"]

    run_dir = os.path.join(a.out, a.dataset, a.label,
                           time.strftime("%Y%m%d_%H:%M:%S"))
    os.makedirs(run_dir, exist_ok=True)
    print(f"{a.dataset} train n={len(folds[1])}  theta_0 {b0:.4f}  "
          f"floor {floor:.5f}  필드 {len(fields)}개  seed {a.seed}  "
          f"시도 {a.trials}", flush=True)

    n = {"i": 0}

    def objective(trial):
        prop = {}
        for f in fields:
            v = suggest(trial, f)
            if v is not None:
                prop[f] = v
        cfg = replace(t0, **prop)
        q = E.per_query(*folds, cfg)
        sc = st.fmean(q)
        i = n["i"]; n["i"] += 1
        json.dump({"round": i, "config_scored": asdict(cfg),
                   "NDCG@30": round(sc, 6), "proposal": prop,
                   "delta_vs_theta0": round(sc - b0, 6),
                   "proposer": "optuna-tpe"},
                  open(os.path.join(run_dir, f"round_{i}.json"), "w"),
                  ensure_ascii=False, indent=1)
        print(f"  trial {i}  {sc:.4f}  vs theta_0 {sc-b0:+.4f}", flush=True)
        return sc

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=a.seed, n_startup_trials=3))
    study.optimize(objective, n_trials=a.trials)
    print(f"최고 {study.best_value:.4f}  vs theta_0 "
          f"{study.best_value-b0:+.4f}\n저장 {run_dir}", flush=True)


if __name__ == "__main__":
    main()
