# `scripts/`

실행 드라이버. 측정 도구(`*.py`)는 저장소 루트에 있고, 여기 있는 것은
**그 도구를 어떤 순서·어떤 예산으로 돌렸는지의 기록**이다.

전부 자기 안에서 `cd /home/yoosun/legal/evolve_legal` 를 하므로 어디서
불러도 된다. 전부 `logs/.<이름>.lock` 디렉터리로 중복 실행을 막고,
`FAST_RESCORE=1`(semantic fold 배치 캐시, 5.1배)을 export 한다.

| 스크립트 | 무엇을 돌리나 |
|---|---|
| `run_final.sh` | **논문의 실행.** 게이트 5 그룹 × 4 데이터셋(하나라도 실패하면 중단, 판정을 `measurements/gate_runs.json` 에 쓴다) → 5 반복 × 4 데이터셋, 7 라운드, `--recipes bundles`. 데이터셋은 병렬, 반복은 순차 |
| `promptfix_run.sh` | 진단 준칙을 고친 뒤의 LeCaRDv2 5 반복 (`--label promptfix-5x`). 옛 프롬프트와 비교하는 팔 |
| `random_run.sh` | **무작위 탐색 대조군.** 같은 범위·선택지·예산·판정, LLM 없이. 인자로 데이터셋을 받고 데이터셋마다 락이 따로다 |
| `tpe_run.sh` | TPE(Optuna) 대조군, **step cap 없음** — 11 필드를 한 번에. 이 설계는 실패했고(35 시도 전부 음수) 그 실패가 결과다 |
| `tpecap_run.sh` | TPE 대조군, **step cap 있음** — 무작위와 선택지 집합이 같아 **샘플러만** 가린다 |
| `par_arm.sh` | 한 데이터셋의 다섯 시드를 **병렬**로. `./scripts/par_arm.sh <script> <label> <dataset>`. LEGAR 는 시드당 13 분이라 순차면 65 분, 병렬이면 ~15 분이다 |
| `recipes_run.sh` | `learn_recipes.py` 를 네 데이터셋에. 저장소는 데이터셋별로 갈린다(dedup 검사가 저장소 내용과 비교하므로 공유하면 뒤 데이터셋이 더 중복돼 보인다) |
| `fact_embed.sh` | `_Fact` 코퍼스의 bge-m3 벡터. **GPU 자리가 없으면 30 초마다 다시 보고 생기면 끼운다**(6 시간 상한). 모델은 허브가 아니라 `meta.json` 에 적힌 로컬 스냅샷 경로를 쓴다 |

## 지운 것

2026-12-04 에 일회용 드라이버 13 개(476 줄)를 지웠다 — 재랭킹 팔
(`qwen_arms`·`qwen4b_run`·`listwise_run`), 작성자 교체(`promote_haiku`·
`rewriters`·`haiku_*`·`lecard_haiku_fast`), 일회성(`fixup`·
`gpu_bench_after`·`journal_rerank`·`overnight`), 끝난 A/B(`recipes_ab`).

**드라이버는 지우고 계측기는 남겼다.** `ce_cache.py`·`train_reranker.py`·
`listwise_rerank.py` 는 재랭킹이 논문에서 빠졌어도 **그 음성 결과를 만든
도구**이고, 지우면 열두 칸의 결과가 재현 불가능해진다. 드라이버는
`RESULTS.md` 의 재현 명령으로 복원된다.
