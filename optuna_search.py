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


ALIGN_DEPTH = [True]


def suggest(trial, field: str):
    if field in RL.ENUMS:
        return trial.suggest_categorical(field, list(RL.ENUMS[field]))
    # 깊이 네 필드는 루프와 같은 `measurement.LOOP_DEPTH` 로 좁힌다.
    # 12-05 까지 `RANGES` 의 (0, 2000) 에서 그대로 뽑았고, 그래서 루프가
    # 제안할 수조차 없는 설정이 선택됐다. `--wide-depth` 가 옛 동작이다.
    if ALIGN_DEPTH[0] and field in RL.DEPTH_FIELDS:
        return trial.suggest_int(field, *RL.LOOP_DEPTH)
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
    ap.add_argument("--wide-depth", action="store_true",
                    help="깊이 필드를 RL.RANGES 의 (0,2000) 에서 뽑는다. "
                         "기본은 루프와 같은 (0,200) 이다")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--label", default="tpe-5x")
    ap.add_argument("--out", default="evolution_final")
    a = ap.parse_args()
    ALIGN_DEPTH[0] = not a.wide_depth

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
                   "proposer": "optuna-tpe",
                   "seed": a.seed},
                  open(os.path.join(run_dir, f"round_{i}.json"), "w"),
                  ensure_ascii=False, indent=1)
        print(f"  trial {i}  {sc:.4f}  vs theta_0 {sc-b0:+.4f}", flush=True)
        return sc

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=a.seed, n_startup_trials=3))
    study.optimize(objective, n_trials=a.trials)
    open(done_marker, "w", encoding="utf-8").write(
        f"seed={a.seed} trials={a.trials}\n")
    print(f"최고 {study.best_value:.4f}  vs theta_0 "
          f"{study.best_value-b0:+.4f}\n저장 {run_dir}", flush=True)


if __name__ == "__main__":
    main()
