# `scripts/`

실행 드라이버. 측정 도구(`*.py`)는 저장소 루트에 있고, 여기 있는 것은
**그 도구를 어떤 순서·어떤 예산으로 돌렸는지의 기록**이다.

전부 자기 안에서 `cd /home/yoosun/legal/evolve_legal` 를 하므로 어디서
불러도 된다. 전부 `logs/.<이름>.lock` 디렉터리로 중복 실행을 막고,
`FAST_RESCORE=1`(semantic fold 배치 캐시, 5.1배)을 export 한다.

| 스크립트 | 무엇을 돌리나 |
|---|---|
| `gate.sh` | **29 칸 게이트, 병렬.** 네 데이터셋 × 6 그룹 + 공통 5 그룹. 판정을 `measurements/gate_runs.json` 에 쓴다. 1 분 42 초, 유료 호출 0. 목록도 판정 기록도 **여기 한 곳에만** 있다 |
| `run_final.sh` | **논문의 실행.** 게이트(하나라도 실패하면 중단) → 5 반복 × 4 데이터셋, 7 라운드, `--recipes bundles`. 데이터셋은 병렬, 반복은 순차 |
| `arm.sh` | **대조군 러너.** `./scripts/arm.sh <script> <label> <ds...>`. 재개 가능하다 — 디렉터리 이름에 `_s<seed>` 가 들어가고 끝난 시드만 `SEED_DONE` 을 가지므로, 아무 때나 다시 실행해도 끝난 것은 건너뛰고 빈 칸만 채운다(멱등). 데이터셋마다 락이 따로라 병렬이다. 예산 플래그 이름(`--rounds` / `--trials`)을 스크립트에게 직접 물어본다 |
| `percat_fill.sh` | **클래스별(Axis A) 루프 런 29 개.** 네 데이터셋의 모든 클래스. 데이터셋 병렬, 클래스 직렬(GPU·인덱스 공유). `--out evolution_percat --label <클래스>` → `evolution_percat/{데이터셋}/{클래스}/{run_id}` |
| `percat_dedup.sh` | COLIEE 클래스별 7 런을 **중복 제거 코퍼스**에서 다시. 별도 트리 `evolution_percat_dedup/` — 트리 하나가 코퍼스 하나다 |
| `coliee_cells.sh` | 중복 제거 후 남은 COLIEE 칸 중 동점 처리에 직접 걸리는 셋 재측정 — chapter_filter(3 폴드) · 레버 2×2(3 쌍) · rrf_k. 직렬 |
| `percat_coarse.sh` | Axis A 를 두 해상도로 — 보고된 8 클래스 대 3 법역 그룹. `ADMIT=1` 이 클래스별 채택 바를 건다 |
| `chapter_soft.sh` | chapter filter 를 끄기/하드/soft 0.5/soft 0.8 로. `SPLIT`·`CONDS` 로 폴드와 조건을 고른다 |
| `coliee_rebase.sh` | **COLIEE 중복 제거 재기준화.** floor 재유도가 먼저이고 런이 그것을 기다린다 — 먼저 띄우면 라운드가 옛 코퍼스의 floor 로 판정된다. 그다음 루프 5 반복과 대조군 3 종 |
| `promptfix_run.sh` | 진단 준칙을 고친 뒤의 LeCaRDv2 5 반복 (`--label promptfix-5x`). 옛 프롬프트와 비교하는 팔 |
| `recipes_run.sh` | `learn_recipes.py` 를 네 데이터셋에. 저장소는 데이터셋별로 갈린다(dedup 검사가 저장소 내용과 비교하므로 공유하면 뒤 데이터셋이 더 중복돼 보인다) |
| `fact_embed.sh` | `_Fact` 코퍼스의 bge-m3 벡터. **GPU 자리가 없으면 30 초마다 다시 보고 생기면 끼운다**(6 시간 상한). 모델은 허브가 아니라 `meta.json` 에 적힌 로컬 스냅샷 경로를 쓴다 |
| `resume_all.sh` | 빈 칸을 찾아 채운다. 멱등하므로 세션이 끊겨도 다시 실행하면 이어진다 |

## 지운 것

**드라이버는 지우고 계측기는 남긴다.** 드라이버는 `PAPER.md` §12 와
`RESULTS.md` 의 재현 명령으로 복원되지만, 계측기를 지우면 그 결과가 재현
불가능해진다. `ce_cache.py`·`train_reranker.py`·`listwise_rerank.py` 를
재랭킹이 논문에서 빠진 뒤에도 남긴 것이 그 이유다.

**2026-12-15 — 일회용·대체된 드라이버 11 개(361 줄).**

| 지운 것 | 왜 |
|---|---|
| `random_run.sh` · `tpe_run.sh` · `tpecap_run.sh` | `arm.sh` 로 대체됐다. 저쪽은 재개 가능하고 시드별 디렉터리를 쓰는데 이쪽은 끝난 시드를 알 수 없어 세션이 죽으면 부분 작업을 버려야 했다. 둘을 같이 두면 **대조군 조건의 정의가 둘**이 된다. 재현: `./scripts/arm.sh random_search.py randalign-5x <ds>`, `optuna_capped.py tpecapalign-5x`, `optuna_search.py tpealign-5x` |
| `par_arm.sh` | 다섯 시드 병렬. `arm.sh` 가 하위 셸 병렬을 안에 넣으면서 할 일이 없어졌다 |
| `arm_boolfix.sh` | `is_bool_field` 수정 후 대조군을 다시 돌린 **일회용**. 돌았고 끝났다 |
| `rename_then_gate.sh` | **일회성** 캐시 개명 + 게이트. 개명은 한 번뿐이다 |
| `rescore_loop_cells.sh` | 재채점 경로가 미표기였던 두 칸을 다시 채점한 일회용. 결과는 §11.8 에 있고, 재현은 `report_final.py` 가 한다 |
| `rw5x.sh` · `rw4par.sh` | rewrite 카드 트리거 수정판의 COLIEE 반복. 과도기 드라이버(“시드 1 은 앞 순차 드라이버에서 이미 돌고 있다”)이고 그 결과는 어디에도 보고되지 않는다 |
| `finish_arms.sh` · `watchdog.sh` | 9 칸이 차기를 기다려 표를 쓰고 커밋·푸시하던 자동화. 그 9 칸은 끝났고, 표는 `arm_table.py` 가 쓴다 |

**2026-12-04 — 일회용 드라이버 13 개(476 줄).** 재랭킹 팔
(`qwen_arms`·`qwen4b_run`·`listwise_run`), 작성자 교체(`promote_haiku`·
`rewriters`·`haiku_*`·`lecard_haiku_fast`), 일회성(`fixup`·
`gpu_bench_after`·`journal_rerank`·`overnight`), 끝난 A/B(`recipes_ab`).
