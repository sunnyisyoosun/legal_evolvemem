# EvolveMem for Legal Case Retrieval — 진행 상황

마지막 업데이트: 2026-11-27

논문 [EVOLVEMEM](https://github.com/aiming-lab/SimpleMem)의 self-evolution 검색 구조를
법률 판례 검색(LeCaRD / LeCaRDv2 / COLIEE / LEGAR)에 적용하는 작업 기록.

---

## 이 문서는 무엇인가

**지금 무엇이 돌고 있고 다음에 무엇을 하는지**만 적는다. 시스템 구조는
[METHODOLOGY.md](METHODOLOGY.md), 날짜순 발견과 실수는 [JOURNAL.md](JOURNAL.md)에 있다.

### 지금 위치 (2026-11-22, 저녁)

**루프를 돌렸다 — 10-31 이후 처음이고, 새 구조에서는 처음이다.** 그리고 바로
**σ_run을 쟀다.** 결과가 보고 단위를 바꾼다.

| LeCaRDv2 train 576, 7라운드, `--recipes bundles`, 임계값 0.0023 | |
|---|---|
| θ₀ | 0.3885 |
| 5회 실행의 최종 Δ | +0.0000 / +0.0046 / +0.0107 / +0.0114 / +0.0184 |
| 평균 | **+0.0090** |
| **σ_run** | **0.0070** |

**같은 seed 0의 두 실행이 다른 궤적을 그렸다** — 하나는 R0에서 번들로 4필드를 움직여
수락했고, 하나는 7라운드 내내 수락 0회로 θ₀에서 끝났다. 그래서:

> 말할 수 있는 것: **반복 평균 +0.90pp, 실행 간 편차 ±0.70pp, 5회 중 4회 양수.**
> 말할 수 없는 것: *"루프가 +1.14pp를 찾았다."*

val 선택(`runs.py select`)도 같은 결론을 가리킨다 — 선택된 라운드의 Δval +0.0099에
CI95 [-0.0047, +0.0249]가 붙어 **0을 포함한다**(val n=64). 스크립트가 스스로
*"This is a ranking, not a measured gain"*을 찍는다.

**새로 발견된 것**: 수용 임계값이 **ACCEPT 라벨에만** 쓰이고 incumbent는 `f1 > best_f1`
이기만 하면 갱신된다(`ELITISM-SOFT-ACCEPT`). floor 아래 라운드가 새 기준선이 되므로
오늘 다시 유도한 noise floor가 우회된다. σ_run의 한 원인으로 보인다. 미해결.

**돌고 있는 것** — `measure.py floor`가 **LEGAR**를 재고 있고(13쌍 중 초반),
**LeCaRDv2·COLIEE는 `by_gold` 층화를 붙여 재측정 중**이다. 완료: LeCaRD 0.01033 /
LeCaRDv2 0.00230 / COLIEE 0.00286.

**다음** — 아래 "다음 순서".

### 지금 위치 (2026-11-27) — 처음으로 게이트를 통과한 설정이 생겼다

**`GATE OK`, 네 데이터셋 전부.** 그리고 그 게이트는 이전에 없던 판정 둘을 포함한다 —
재작성 캐시의 **커버리지**, 그리고 규칙의 **실측 판정**.

| | 커버리지 | rewrite | 액션스페이스 | 카드 | floor |
|---|---|---|---|---|---|
| COLIEE | 1673/1673 = 100% | live | 12 | 5 | 0.0029 |
| LEGAR_stricter | 5799/5803 = 99.9% | live | 12 | 5 | 0.0011 |
| LeCaRDv2 | 798/800 = 99.8% | **inert** | 11 | 4 | 0.0023 |
| LeCaRD | 107/107 = 100% | **inert** | 11 | 4 | 0.0103 |

| | 결과 |
|---|---|
| **재작성 캐시 넷 완결** | gpt-oss-120b(OpenRouter)로 8,383건. 그때까지 LeCaRDv2 하나뿐이어서 ③′ Rule을 한 곳에서만 측정할 수 있었다. 겪은 것 둘 — **추론 모델이 max_tokens를 먼저 쓴다**(`max_tokens=300`에서 LeCaRD 107건 중 63건이 빈 값, reasoning 809~937자 → `MAX_COMPLETION=2000`), 그리고 **절단된 값은 유효해 보인다**(그래서 부분 캐시 넷을 전부 버렸다). 빈 값 재시도 90→4, 4→2 |
| **규칙을 네 곳에서 쟀다** | `strip_normalize`(train): COLIEE +0.0054 CI[+0.0030,+0.0081] **수용 +0.54pp** / LEGAR +0.0040 CI[+0.0027,+0.0055] **수용 +0.40pp** / LeCaRDv2 +0.0040 CI[−0.0002,+0.0084] 거절 / LeCaRD −0.0055 CI[−0.0188,+0.0080] 거절. **카드의 "+1.3 pp"는 어디에서도 재현되지 않았다** — 통과한 두 곳도 그 1/3이다 |
| **해상도가 판정을 갈랐다 (두 번째 사례)** | LeCaRDv2와 LEGAR의 Δ가 소수 네 자리까지 같은 **+0.0040인데 판정이 갈린다**. n 576 대 4,228 → CI 폭 0.0086 대 0.0028, floor 0.0023 대 0.0011. 맞는 서술은 "듣지 않는다"가 아니라 **"아직 판정할 수 없다"**다. §54의 Bundle(LeCaRD +0.0133 보류)과 같은 모양이고, n이 79~4,228로 **53배** 벌어져 있어서 효과 크기와 판정 가능성이 체계적으로 분리된다 |
| **판정이 액션스페이스를 바꿨다** | 중국어 두 곳에서 유일한 규칙이 거절되어 `enable_query_rewrite`가 빠지고(12→11) 카드도 함께 떨어졌다(5→4장, 프롬프트 5,822자). **직전까지 네 곳 다 13필드였다.** "측정 안 됨 ≠ 거절됨"이 처음으로 실제 판정을 바꾼 지점 |
| **커버리지 게이트** | 판정자가 `load_rewrites()`의 truthiness여서 **1,650/5,803(28%) 부분 캐시가 통과했다.** 놓친 4,153건에서 `expand_query`가 원문을 돌려주므로 규칙 효과가 **규칙이 돌지 않은 라운드와 함께 평균**된다 — R3. 이제 `MIN_REWRITE_COVERAGE = 0.95`이고, 분모는 캐시 키가 아니라 **채점되는 쿼리 id**다(`evaluate.labeled_qids()`를 네 곳이 공유) |
| **판정자가 둘이면 게이트가 자기를 속인다** | `drop_dead_cards`만 낡은 프록시를 써서 39%에서 **필드는 떨어지고 카드는 남았다**. 잡아낸 것은 기존 교차검사 4a. 고친 방식은 조건 추가가 아니라 **액션스페이스에서 파생**(`not _DIAG._in_action_space(f)`) — 필드가 공간을 떠나는 모든 이유가 카드까지 따라간다 |
| **내가 낸 버그 하나** | 커버리지 분모를 `qa_pairs`에서 꺼냈는데 `verify.assemble()`은 id 없는 더미 pair를 넘긴다 → **100% 커버된 데이터셋까지 0건으로 읽혀** GATE FAILED (4). 분모가 호출자의 자료 구조 모양에 의존해선 안 된다 |

**다음 순서가 바뀐 지점**: 이제 막는 것이 없다. 게이트를 통과한 설정으로 돌린 런이
**아직 0개**이고, 그것이 다음 작업이다.

### 그 다음 날 (2026-11-23)

| | 결과 |
|---|---|
| **승인이 두 경로로 갈렸다** | `admit()` 하나가 두 타입을 재고 있었다. `admit_rule`(효과: CI>0 · floor 초과 · 종점>θ₀)과 `admit_bundle`(**상호작용**: `Δ_AB−(Δ_A+Δ_B)`의 CI가 0을 포함하지 않음, 양방향). Bundle에는 floor 관문을 걸지 않는다 — floor는 Δ 하나의 불확실성이고 상호작용은 Δ 셋의 차다 |
| **`rule_lifts.json`에 소비자가 생겼다** | 아무도 읽지 않는 산출물이었다. `admitted_rules()` / `rule_status()`가 읽고, **판정이 action space를 바꾼다** — 측정된 Rule이 전부 거부되면 `enable_query_rewrite`를 뺀다(실측: 12→11필드). **"측정되지 않음"은 "거부됨"이 아니다** |
| **`measure.py bundles`** | 2×2 러너. 값은 번들이 아니라 **측정 스크립트가 선언**한다(`BUNDLE_MOVES`) — 카드가 값을 쥐면 그게 §33의 순환이다. 그래서 판정은 **그 값에 조건부**이고 모든 행이 쓴 수를 기록한다 |
| **측정이 번들의 결함을 잡았다** | 2필드(`fusion_mode`+`semantic_top_k`)로 재니 A +0.0000 / B +0.0000 / **AB −0.1068**. θ₀의 아무도 고른 적 없는 `weight_semantic`=1.0에 내려앉는다. `rationale`이 *"같은 라운드에 설정하라"*고 **산문으로** 말하고 있었다 → 필드에 넣었다 |
| **Bundle이 실측으로 정당화됐다** | 3필드로 LeCaRDv2: A +0.0000 / B +0.0000 / **AB +0.0140**, interaction CI95 [+0.0095, +0.0184] → **EDGE 승인**. **부분이 둘 다 0인 간선**이라 step-cap 2칸으로는 도달 불가. LeCaRD는 같은 크기(+0.0133)인데 CI가 0을 포함 → 보류. 효과가 아니라 해상도 차이다 |
| **지표 항목을 닫았다** | qrels 실측: 정답 수 중앙값 LeCaRDv2 **30**(60.2%가 ≥30) / LeCaRD 29 / COLIEE 3 / LEGAR **1**. 정답 1개면 NDCG@30 = MRR, 30개면 재현율이 이미 1.0이라 남는 건 **등급 순서**. 결정 넷(지표 병기 · 상대값 비교 · `\|gold\|` 명시 · **층화**)이고, 층화는 **쿼리의 성질**이라 한 코퍼스 안에서 "데이터셋 적응인가 체제 반응인가"를 묻는다 |
| **층화 첫 결과** | LeCaRD에서 `sem_on`이 `6-29` +0.0070 vs `≥30` **+0.0166** — 체제에 따라 2.4배. 하나의 평균으로는 안 보이던 것 |

**부수 확인**: 번들 2×2의 `A = keyword_only → rrf`(보조 깊이 0)가 **655개 쿼리 전부에서
델타 정확히 0**이다. §2가 미결로 남긴 R6(`*_only`가 깊이0 마스크와 중복인가)의 답이고,
문서에 "설명되지 않은 −0.010"으로 남아 있던 숫자는 출처가 더 의심스러워졌다.

### 끝난 것 (2026-11-16 · 11-22) — 전부 사람 쪽 작업이다

이 두 날의 작업은 **②의 공간을 참으로 만드는 일**이었고, 그 공간을 ②가 실제로 탐색하게
한 적은 없다. 루프는 10-31 이후 0회다.

| | 결과 |
|---|---|
| **`fusion_mode` 분해** | 한 enum에 **세 종류의 연산**이 섞여 있었다 — `*_only`는 view 마스크(어느 view를 **실행**할지 게이팅), `first_found`는 캐스케이드, 진짜 fusion은 둘뿐. 축이 아니라 **선택자**다 |
| **`first_found` 차단** | 정렬 없이 view를 이어붙여 `semantic_top_k ≥ max_context`면 앞 view가 자리를 다 먹는다(실측 `first_found` 0.2797 **= `semantic_only`**, `keyword_only` 0.3948). 네 곳에서 동시에 막았다 — 초크포인트 예외 · 제안 검증기 · 카드 검증기 · 프롬프트(**이름은 남기고 거부 이유를 적는다**) |
| **레버 등록부** (`registry.py`) | 레버를 **(입력 × 채점)** 좌표로 등록하고 `verify.py`가 R2(좌표 유일성)를 건다. 제안 가능 12필드 중 **레버는 9개**, 셋은 결합 축·후보 필터·후처리다 |
| **등록 규칙 R1~R7** | 이번에 찾은 다섯 결함이 서로 다른 버그가 아니라 **등록 규칙의 부재**라는 한 원인이었다. **R3(기본값 위에서 판정 금지)** 하나가 과거 오판 넷을 전부 설명한다 |
| **R2가 즉시 잡은 것** | `enable_query_rewrite`와 `enable_entity_swap`이 **같은 레버**다 — 재작성 프롬프트 1번 줄이 party-strip과 같은 삭제를 지시한다. §5가 상관(+0.524)을 이미 쟀는데 결론을 내리지 않았다 |
| **등록부의 빈칸** | 질의를 바꾸는 레버 둘이 **모두 삭제**다. BM25는 문서에 있는 용어만 매칭하므로 삭제만으로는 재현율이 구조적으로 오르지 않는다 — rewrite의 +0.0009 CI∋0은 레버가 약한 게 아니라 **상한**이다 |
| **레시피 세 타입** | `Recipe` 하나가 세 일을 담고 있었다 → **Bundle**(필드 집합, 값 없음) · **Constraint**(금지 상태) · **Rule**(재작성 텍스트). 5장 → **1+1+1**. 단일 필드 Bundle은 **생성 자체가 안 된다**(`__post_init__`) |
| **Bundle cap seam** | Bundle은 값이 없어 벤더 `Recipe`로 변환이 **원리적으로 불가능**하다. shim(`proposal={}`)으로 이름만 받고, 우리 엔진이 `cap' = cap + |제안 ∩ 번들 필드|`로 넓힌다. 벤더 포크 없음 |
| **floor 출처 교체** | 수용 임계값이 `measure.py rules`가 **마침 측정해 둔 카드들**의 CI 중앙값이었다 — pool의 성질이지 데이터셋의 성질이 아니다. 그 숫자를 만든 카드 8장 중 **3장은 이미 존재하지 않았다**. 고정 **설정 쌍 13개**로 교체(`measure.py floor`), LeCaRD **0.0228 → 0.0103** |
| **`measure_recipes` 축소** | 207 → **151줄**, Rule 전용. "설정 둘 채점 → paired bootstrap"이 **세 군데** 복사돼 있던 것을 `recipe_learning.measure_pair()`로 합쳤다 |
| **Axis B 잔재 제거** | 8,545 쿼리 행에 `difficulty_class`가 **0개**인데 함수·분기·캐리 목록이 남아 있었다. `LABEL_KEYS`와 `REQUIRED`가 같은 튜플이 되어 하나로 |
| **파일 정리** | `levers.py`+`recipes.py` → **`registry.py`** (Rule의 좌표 불변식이 두 파일에 걸쳐 있었다). 6개 파일에 복사돼 있던 로딩 블록 → `evaluate.load_fold()` |
| **긴 작업이 결과를 잃던 결함** | `measure.py floor`·`measure.py rules`가 **전체 루프 끝에 한 번** 기록해서, 중단되면 끝난 데이터셋까지 날아갔다(실제로 한 번 겪었다) → 데이터셋마다 기록 |
| **문서 정리** | METHODOLOGY 결론 표 49행이 changelog가 돼 있었다 → 지형/측정/구조 셋으로 나누고 날짜 붙은 정정 13행은 JOURNAL §50으로. 같은 표 안의 **모순**(party-strip "죽었다" vs "판정 철회") 해소, 존재하지 않는 `JOURNAL §49` 참조 4건 수정 |

### 그 전 (2026-11-12~13)


| | 결과 |
|---|---|
| **view 조합 8가지 완주** (`--grid fusion`) | §8이 **8가지 중 7개만** 쟀고 네 view 전부 켜는 하나가 빠져 있었다. 추가해 네 데이터셋 train 완주 → **깊이 100에서 ⑧(네 view 전부)이 세 곳에서 1위**(+0.0159/+0.0061/+0.0073), LeCaRD만 ②. 깊이 10/30에서는 ②가 네 곳 전부 1위로 보였다 |
| **깊이 통일** (`--grid depth`) | view별 깊이가 100/100/10/30으로 근거 없이 흩어져 있었다. k∈{30,100,200} 측정 → **100이 knee**, 30은 semantic 이득 대부분을 잃는다(LeCaRDv2 +0.0140 → +0.0042). 다섯 파일에 반영 |
| **party-strip 판정 철회** (`--grid swap-depth`) | "죽었다/해롭다"는 **전부 깊이 30에서 잰 것**이었다. k=100에서 LeCaRD +0.0191·LeCaRDv2 +0.0161로 끄는 것보다 높다. 다만 floor 안이라 정직한 결론은 **"깊이 30 판정은 무효, 100은 중립"** |
| **test fold 오염 발견** | §8의 네 데이터셋 표가 **test에서 나왔고** 그 결론("⑤가 1위")이 레시피·프롬프트에 들어갔다. 원인은 `evaluate.py --split` **기본값이 `test`**. train에서는 ⑤가 전부 최하위권 — 부호가 뒤집힌다 |
| **test 가드** | `in_split()`이 `test`·`all`·`None`을 `ALLOW_TEST=1` 없이 거부한다. 문서의 문장이 막지 못했으므로 코드가 막는다. 기본값도 `train`으로 |
| **삭제 범위 확대** | `STRIP_INCIDENTALS`(불리언) → **`STRIP_SCOPE`**, 기본값 **인명+사명+지명**. 점수가 아니라 **과제 정의** 기준이고 두 숫자를 함께 보고한다. 중국어 정규식 결함 둘(전치사 `由`/`和`/`与` 누락, 접미사 조기 종료) 수정 |
| **semantic/dense 이름 통일** | 문서·코드가 한 통로를 두 이름으로 불렀다. `semantic`으로 고정(바꿀 수 없는 쪽이 `semantic_top_k`이고 **진단 LLM이 그 이름으로 제안**한다). `SEMANTIC_USES_ROW_TEXT`·`semantic_query` |
| **파생 벡터 기계 제거** | `verify.py --write` → `build_embeddings --derived` → qderiv 로더. 네 데이터셋 목록이 **전부 0개**이고 `.npy`는 생성된 적 없었다 — semantic이 원문에 고정되면 파생될 것이 없다. 불변식은 **실제 경로에서 단정**으로 대체 |
| **레시피 데이터셋 필터** | `as_recipes(dataset=)`. 없었던 것이 §34 오염의 원인이고 `dataset`은 **항상 기록돼 있었는데 아무도 읽지 않았다**. LEGAR 3장이 LeCaRD·COLIEE 루프로 가고 있었다 |
| **승인 기준 수정** | 레시피 승인이 아직 `0.003`(LoCoMo 상수)이었다 → `admit(threshold=)` 키워드 전용·기본값 없음, 호출자가 `noise_floor(dataset)`를 넘긴다 |
| **프롬프트 사실 오류** | 상수 하나가 두 일을 했다 — 루프의 라운드당 한도(**2**)와 카드가 담을 필드 수(**5**)가 같은 `MAX_FIELDS`. LLM에게 "라운드당 5개 바꿀 수 있다"고 알려주고 있었고, **레시피의 논거 자체가 그 숫자**다. `STEP_CAP=2` 분리 |
| **`weak_config` 함정** | `entity_swap_keyword_k`를 안 써서 엔진 기본값 **10**으로 떨어졌다. 깊이를 말하지 않은 제안이 **측정상 최악의 값에 조용히 착지**한다 → 100 |
| **플래그 통합** | `--no-recipes`+`--learned-recipes` → **`--recipes {hand,learned,both,none}`**. 전자는 상호 배타여서 "학습된 카드만"이 **도달 불가**였다 |
| **파일 정리** | 25 → **19개**. `random_arm.py`·`legal_recipes.py` 삭제, `verify_prompt`+`derived_queries`→`verify.py`, `strip_primary`→`strip_components`, `fusion_sweep`→`measure.py grid --grid` |

### 다음 순서

1. ~~**floor 셋 완료** → `verify.py` 통과~~ → **끝났다 (11-27). `GATE OK`, 네 데이터셋.**
   커버리지 게이트와 규칙 판정까지 포함한 상태다
2. **LLM 루프 1회** — LeCaRDv2, `--recipes bundles`. **Bundle을 LLM이 처음으로 쓰는 실행**
   이고, **게이트를 통과한 설정에서 도는 첫 런**이다. `evolution_official`의 네 런은 전부
   11-22 이전이어서 액션스페이스(45→12)·`first_found` 차단·floor 재측정(네 곳 모두
   하락)·커버리지 게이트·규칙 판정이 **하나도 반영돼 있지 않다** — 그 런들의 수용/거절은
   지금과 다른 문턱에서 내려진 것이다
3. **2×2** — `{bundles, none} × {step_cap 2, 완화}`. `①−③ ≈ ④−③`이면 Bundle의 독립
   기여는 0이고, 그것은 버그가 아니라 보고할 결과다(§3)
4. **R2 해소** — rewrite 4조건 분해(off / 현재 / 삭제만 / 확장만). 확장만이 현재를 못
   이기면 레버를 **없앤다**(action space 12 → 11)
5. **등록부 빈칸 채우기** — 확장 Rule. `admit()`의 두 경로 분기가 선행
6. ~~**σ_run**~~ → **쟀다 (11-22): 0.0070.** 남은 것은 **임계값의 구멍**
   (`ELITISM-SOFT-ACCEPT`)이다 — floor 아래 라운드가 incumbent를 갱신한다. σ_run의
   한 원인으로 보이고, 고치려면 `--update-rule` 자리에 우리 규칙이 필요하다
7. **카테고리별 진화** — §6의 요구사항
8. **test fold** — 마지막. **단 §8이 이미 한 번 채점했으므로 held-out이 아니다**

**취소된 과제**: 삭제-질의 벡터 선계산 — semantic은 의미 view이므로 원문을 읽고,
party-strip은 BM25의 어휘적 쌍둥이이므로 semantic 절반이 없다. 선계산할 것이 없다.

---

## 0. 현재 위치 요약

**완료**: 데이터 변환 · 검색 래퍼 · 평가 하네스 · 쿼리 분류(Axis A) · 다국어 semantic view ·
entity-swap · 추출 품질 개선 · 쿼리 재작성 · **법률 레시피 8장 투입** ·
**RRF 네 데이터셋 비교** · 레시피 결함 3건 수정

**핵심 수치** (LeCaRDv2, NDCG@30):

| | train (640) | test (160) |
|---|---|---|
| θ₀ (BM25 only) | 0.4040 | 0.3948 |
| 수동 sweep 최고 | 0.4155 | 0.4057 (+0.0110) |
| **진화 R2** | **0.4184** | **0.4101 (+0.0154)** |

**R1 정체는 해결됐다.** 원인은 레시피 pool이 비어 있어 의존하는 설정들을 한 번에 넘길 수단이
없었던 것이고(§6), 8장을 넣자 R0에서 발동 → R1·R2 연속 ACCEPT → **진화가 수동 튜닝을
처음 이겼다**.

**진행 중**: 레시피 3건 수정 후 LeCaRDv2 7라운드 재실행, 이어서 LEGAR train
(§2026-10-26 결과대로 엔진이 swap 대신 semantic 쪽을 고르는지 확인).

> **주의** — 아래 §6·§7은 **레시피 투입 전** 기록이다. 당시 진단으로 읽을 것.
> 현재 상태와 방법론은 [METHODOLOGY.md](METHODOLOGY.md) §7·§9·§10에 있다.

## 1. 데이터

`/home/yoosun/legal/output/` 의 4개 벤치마크. 스키마는 모두 동일
(문서 `doc_id/Fact/Reason/Result`, 쿼리 `Query_id/Q/Crime/split`).

| 데이터셋 | 언어 | 문서 | 쿼리(test) | 공식 과제 | rel |
|---|---|---|---|---|---|
| LeCaRD | zh | 9,088 | 107 (20) | 쿼리당 후보 100개 재랭킹 → **전체 코퍼스로 통일** | 1/2/3 |
| LeCaRDv2 | zh | 55,192 | 800 (160) | 전체 코퍼스 검색 | 1/2/3 |
| COLIEE | en | 5,452 | 1,678 (398) | 전체 코퍼스 검색 | binary |
| LEGAR | ko | 14,525 | 5,960 (1,161) | 전체 코퍼스 검색 | binary |

### 확인 과정에서 바로잡은 것

- **LeCaRD만 pool 재랭킹.** 두 LeCaRD 모두 `candidate_pool.json`이 있고 ceiling recall이 1.0이지만,
  LeCaRDv2의 것은 **annotation pool**(판정이 pool 안에서만 매겨짐)이라 평가용이 아니다.
  ceiling recall 1.0은 pooling 데이터셋이면 구성상 자동으로 나오는 값이므로 근거가 되지 못한다.
  v2는 `candidate/`에 55,192개 파일이 있고 그것이 공식 후보 집합이다.
  쿼리당 pool로 제한하면 **라벨 누출**이다.
- **두 pool 파일 모두 공식 데이터의 포맷 변환본**이다 (내용 일치율 1.0000).
  LeCaRD는 `candidates1`(50) + `similar_case/candidates2`(57) = 107.
- **`LANG_DEFAULTS`의 `doc_field`를 믿으면 안 된다.** 설정에는 전부 `"Fact"`로 적혀 있으나,
  발표 baseline이 측정된 캐시 인덱스는 COLIEE·LEGAR가 `Fact+Reason+Result`였다
  (캐시 avgdl COLIEE 1929.7 ≈ all-fields 1883.1, LEGAR 314.1 ≈ 308.1).
  **현재 프로젝트는 4개 데이터셋 모두 `Fact`로 통일**했다. 프레임워크 비교에서 입력 텍스트가
  데이터셋마다 다른 교란을 없애기 위함이며, 대신 발표 수치와 직접 비교는 불가능하다
  (비교하려면 기존 방법들도 Fact-only로 재측정 필요).
- **LEGAR는 공식 정답의 83%가 코퍼스 밖에 있다.** 네 데이터셋 공통으로 `Reason`과 `Result`가
  모두 있는 문서만 남겼는데(`filter_reason_result.py`), 한국 판결문은 `Result` 채움률이
  **14.2%**다(`Reason`은 99.3%). 102,606건 → 14,525건. 다른 셋은 `Result`가 92% 이상이라
  손실이 작다. 공통 전처리를 유지하기로 했으므로, **LEGAR 수치는 "네 데이터셋 동일 전처리 하의
  비교"로만 해석해야 하고 공식 LEGAR BENCH 결과와 나란히 놓을 수 없다.**
- **LEGAR의 관련성은 공식 `d1/d2/d3` 일치로 정의된다.** `Stricter_version/*.json`의
  `question_id`/`evidence_id`가 쿼리와 정답이고, 같은 factor option을 공유하는 사건이 유사군이다
  (HF 카드: "102 factors, 443 options"). 정답 문서가 쿼리의 공식 죄명(d2)을 포함할 확률
  **61.6%** vs 무작위 4.5%. → d3를 문서에서 추출하는 것은 정답 기준의 역공학이므로 접었다.

---

## 2. 평가 기준

- **주 지표: NDCG@30.** `multilingual_bm25_recall.compute_query_metrics`를 그대로 import해서 사용
  (재구현하지 않음). 기존 BM25 결과와 같은 열에 놓이도록.
- 모든 실행은 `runs/{dataset}_*.json`에 run 파일(`{query_id: [doc_id,...]}`)을 남긴다.
  나중에 어떤 방법이든 재검색 없이 동일 기준으로 재채점할 수 있다.

### pool 마스킹은 쓰지 않는다 (2026-10-29 결정)

LeCaRD는 쿼리당 후보 100개를 주고 그것을 재랭킹하는 것이 공식 과제지만, **나머지 셋은 전체
코퍼스 검색**이다. 한쪽만 pool을 쓰면 서로 다른 과제의 숫자를 같은 표에 올리게 된다.
**네 데이터셋 모두 전체 코퍼스로 통일**한다.

`evaluate.py` · `measure.py grid` · `legal_evolve.py` 모두 **`--use-pool` 기본 off**이고, 켜면
LeCaRD 공식 프로토콜을 재현한다(참고용).

### θ₀ (Fact-only, BM25-only, test split, **전체 코퍼스**)

| 데이터셋 | 코퍼스 | NDCG@10 | **NDCG@30** | R@30 |
|---|---|---|---|---|
| LeCaRD | 9,088 | 0.5912 | **0.6427** | 0.6876 |
| LeCaRDv2 | 55,192 | 0.4623 | **0.3948** | 0.3728 |
| COLIEE | 5,452 | 0.1678 | **0.2000** | 0.3066 |
| LEGAR | 14,525 | 0.0250 | **0.0371** | 0.0897 |

참고 — LeCaRD를 공식 subpool(100)로 재랭킹하면 NDCG@10 0.6514 / **NDCG@30 0.8254** /
R@30 0.9772다. 과제가 쉬워져 수치가 크게 오르므로 **다른 데이터셋과 나란히 놓을 수 없다.**

래퍼는 공식 조건(COLIEE/LEGAR는 all-fields)에서 기존 baseline을 **소수점까지 재현**했다:
LeCaRD 0.8254 / 0.6427, COLIEE 0.2531, LEGAR 0.0598.

### 기존 `legal/` 평가 코드에 대한 주의

`ranknet_metrics.py`와 `multilingual_bm25_recall.py`는 **같은 이름의 지표를 다르게 계산**한다.
신경망 방법(BERT-aux / RankNet / Joint)은 전자를, BM25는 후자를 쓴다.

- `ranknet_metrics.ndcg_official`은 gain이 `2**rel`이다(docstring은 "선형 gain"이라 적혀 있어 **코드와 불일치**).
  비관련 문서가 gain 1을 받으므로, **정답을 하나도 못 맞춘 랭킹도 COLIEE NDCG@30 = 0.7815**가 나온다.
  LeCaRD(rel 1/2/3)에서는 영향이 작지만 COLIEE·LEGAR(binary)에서는 해석이 달라진다.
- `recall_at_k`의 분모가 전체 정답 수가 아니라 예측 상위 30개 내 정답 수라, **Recall@30은 항상 1.0**이다.
- 신경망 방법은 **BM25 top-30 재랭킹**(`structured_candidates.json`)이라 후보 집합 자체가 다르다.

→ 한 표에 올리려면 체크포인트로 재추론해 run 파일을 만들고 동일 평가기로 재채점해야 한다. (미착수)

---

## 3. 구현

모두 `/home/yoosun/legal/evolve_legal/`. EvolveMem 레포는 수정하지 않고 import만 한다.

| 파일 | 역할 |
|---|---|
| `legal_meta.py` | 규칙 기반 메타데이터 추출(법조문·죄명·당사자·법원·날짜), 한자 숫자 정규화, `Crime` 필드 해석, `DOC_FIELD_OF` |
| `build.py cases` | 판례/쿼리 → 검색 단위 dict (`--dataset` / `--all`). *당시 이름 `build_memories.py`* |
| `legal_retriever.py` | `LegalIndex`(토크나이저 주입·pool 마스킹·doc_id 역매핑), `build_index`, `search` |
| `legal_taxonomy.py` | 2축 분류(형법 장 / BM25 난이도), 합성 카테고리 |
| `build.py classify` | 쿼리에 분류 라벨 부착, 난이도 경계는 train에서만 적합 |
| `build.py embed` | 다국어 임베딩 선계산 (`--model`, `--tag`) |
| `evaluate.py` | 단일 설정 평가 + run 파일 덤프 |
| `measure.py grid` | 설정 비교, 클래스별 최적 탐색, `--fit-apply` 일반화 검증 |
| `legal_evolve.py` | EvolveMem 진화 루프를 검색 과제로 — 어댑터·seam·진단 컨텍스트 |
| `query_rewrite.py` | LLM 쿼리 재작성(언어별 프롬프트) + 확장/RRF 비교 |
| ~~`llm_taxonomy.py`~~ | LLM 분류 실험. **중국어에서 규칙이 우월해 미채택이고, 2026-11-09에 파일을 삭제했다** — 결론은 여기 남기고 코드는 지웠다 |

### 설계 결정

1. **판례 1건 = 메모리 1개, LLM 추출 생략.** EvolveMem의 추출기는 대화를 사실로 증류하는 용도인데
   판결문은 이미 검색 단위이고, 55k 문서에 LLM을 돌리면 비용이 전체를 지배한다. 변환은 10~15초.
2. **`retrieve_multiview`를 포크하지 않는다.** 진화 엔진이 튜닝할 fusion·time-decay·per-category override
   로직이 그 안에 있다. 법률에서 깨지는 지점만 각자의 seam에서 교체:
   - BM25 토크나이저 (`content.lower().split()` → jieba/mecab/spaCy, 기존 baseline과 동일)
   - 쿼리 분석 (`analyze_query`는 대문자로 엔티티 탐지 — 영어 전용)
   - pool 마스킹 (`index.set_pool()` 하나로 세 view 전부)
   - 구조화 view (persons∩entities 교집합 + 상수 1.0 점수 → 일치 개수 점수, persons 기본 비활성)
3. **쿼리도 문서와 같은 추출기로 변환.** 이 벤치마크들은 쿼리도 사실관계 서술이라 양쪽이 어휘를 공유한다.
4. **임베딩은 디스크 선계산.** 진화 루프가 매 라운드 재인코딩하지 않도록.
   임베딩 텍스트에서 **당사자 이름 제외** — 판례에서 피고인 이름은 사건 식별 정보가 아니다.

### 해결한 버그/함정

- `rank_bm25`가 EvolveMem `requirements.txt`에 누락. 없으면 경고 한 줄 찍고 **조용히 BM25를 끈다**.
- 중국어 인명 정규식 `{2,4}` 탐욕 매칭이 동사까지 포획 (`莫新国酒后驾驶` → `莫新国酒`). entity-swap에 치명적.
- 중국어 죄명 비탐욕 매칭이 복합 죄명을 절단 (`掩饰、隐瞒犯罪` + `罪所得收益罪`).
  탐욕 매칭으로 바꾸니 변별력 lift가 1.0% → 33.9%로 상승.
- `build.py cases`(당시 `build_memories.py`)가 쿼리 파일을 덮어써서 **분류 라벨이 지워진다**. `_carry_labels()`로 이전
  빌드의 라벨을 승계하도록 고쳤다(세 번 겪은 뒤).
- 한국어 법조문 정규식 `[가-힣]{2,25}?법`이 법 앞에 2글자를 요구해 **`형법`이 원천적으로 매칭
  불가**였다. 한국 형사판결에서 가장 많이 인용되는 법이다. LEGAR 문서 법조문 45% → 100%.
- 영어 `s. 56 of the Trade-marks Act` 형태 미지원(축약형·하이픈 법명). COLIEE 79.8% → 87.3%.
- LeCaRDv2 문서의 81%는 조문을 아예 인용하지 않는다(정규식 문제가 아님). 죄명→조문 학습 매핑으로
  35,237건 보간해 36% → 99.8%. **검색 성능에는 영향 없었다.**
- `RetrievedMemory`에 식별자가 없어 content 역매핑이 필요했다(COLIEE는 중복 content 24%).
  레포에 `doc_id` 필드를 추가해(2줄, LoCoMo는 `None`) 역매핑 코드를 전부 제거했다.
- `Crime` 필드가 리스트가 아니라 **문자열**인 경우가 있어 `[0]`이 첫 글자를 집는다. 두 번 겪었다.
- `Crime` 필드 의미가 데이터셋마다 다름: LeCaRD=죄명, **LeCaRDv2=형법 조문 번호**,
  LEGAR=죄명+쟁점 속성, COLIEE=광역 분류. v2는 문서가 한자(`第二百六十三条`), 쿼리가 아라비아 숫자라
  정규화 전 매칭률 0% → 정규화 후 800/800.

---

## 4. 쿼리 분류 (Axis A 단독)

per-category 하이퍼파라미터를 적용하려면 클래스당 쿼리가 충분해야 한다. 죄명(LeCaRD 57종/107쿼리)이나
조문 조합(v2 160종/800쿼리)은 너무 잘아서, 각 벤치마크가 **스스로 정의한 분류 체계**로 접는다.

| 데이터셋 | 클래스 | 근거 | 미분류 |
|---|---|---|---|
| LeCaRDv2 | 9 | 중국 형법 분칙 장 (조문 번호에서 결정적 유도) | 2.1% |
| LeCaRD | 7 | 동일. 죄명→조문 매핑은 코퍼스에서 학습 (검증 9/9) | 0.9% |
| LEGAR | 8 | **벤치마크 공식 d1** (`Crime` 필드의 첫 항목) | 0% |
| COLIEE | 7 | **법 분야** (난민이민·지식재산·조세·노동연금·형사·행정) | 13.7% |

**LEGAR** — 벤치마크가 `d1 / d2 / d3`(상위 카테고리 / 죄명 / 쟁점 속성) 3단계 체계를 제공하고
쿼리 `Crime` 필드에 그대로 들어 있다. 직접 만든 9개 그룹은 가장 큰 카테고리인 성범죄(45%)를
미분류로 떨어뜨렸다. 공식 체계를 쓴다.

**COLIEE** — 벤치마크의 `Crime` 태그는 형사 죄명(`fraud`, `assault`)인데 실제 데이터는 캐나다
연방법원의 난민·이민(47%)·지식재산·조세 사건이라 79%가 `civil/other`였다. 본문에서 법 분야를
읽는 방식으로 교체. 정답 문서가 쿼리와 같은 분야일 확률 63.0% vs 무작위 32.5% (lift 1.94x).

### 폐기한 Axis B (BM25 점수 첨예도)

BM25 상위 점수의 낙차 `gap = (s[0]-s[9])/s[0]`로 난이도를 3분할했으나 폐기했다.

- `gap` ↔ NDCG@30 상관이 **+0.147**로 약하다. 질의 시점에 알 수 없는 **정답 개수**가 +0.353으로 더 강하다
- 난이도를 (약하게) 예측하지만 **"다른 설정이 필요하다"는 예측은 못 한다**. entity-swap처럼 전역적으로
  좋은 레버가 생기자 per-class 이득이 **+0.0072 → 0.0000**으로 소멸했다
- `gap`은 BM25 자신의 점수 분포인데 그것으로 "BM25에 무엇을 섞을지"를 정하는 구조였다. 평탄한 분포는
  "어휘로 안 갈린다"는 뜻이지 "의미 매칭이 도움 된다"는 뜻이 아니다
- 전체 코퍼스(55k)와 pool(100)에서 같은 지표가 다른 것을 의미해 데이터셋 간 비교가 성립하지 않았다

부수 효과로 분류가 즉시 끝난다(이전엔 쿼리마다 전체 BM25를 돌려 COLIEE 448초).

**한계**: LeCaRD는 test 20건에 클래스 7개라 per-category override를 쓸 수 없다. 전역 설정만 쓴다.

## 5. 실험 결과 (LeCaRDv2 train, NDCG@30)

| 레버 | 효과 | 판정 |
|---|---|---|
| **쿼리 재작성 — 확장 x1** | **+0.0127** | 성공 (200건 표본) |
| **entity-swap (swap30)** | **+0.0114** | 성공 |
| per-category override (test) | +0.0027 → 0 | 레버가 늘자 소멸 |
| semantic view (ws_sem0.3) | +0.0007 | 미미 |
| 죄명 쿼리 확장 (LEGAR) | +0.0008 | 미미 |
| 추출 품질 개선 (조문 36%→99.8%) | 0.0000 | 무효 |
| 조문·죄명 가산점 | 가중치↑ → 단조 감소 | 실패 |
| 장(章) 하드 필터 | −0.0832 | 실패 |
| 쿼리 재작성 — 대체 | −0.1779 | 실패 |
| d3 쟁점 속성 학습 | 학습 불가 | 실패 |

**누적 최고 0.4155** (`ws_sem0.3_swap30`) vs θ₀ **0.4040**.

### 관통하는 패턴 — 최소 개입만 작동한다

| 성질 | 레버 | 결과 |
|---|---|---|
| BM25에 **구조화 신호를 더함** | 조문·죄명 (가산점/필터/확장/추출개선/속성학습) | 전부 0 또는 음수 |
| BM25 입력을 **대체** | 쿼리 재작성 단독 | −0.178 |
| BM25 입력에 **최소 개입** | entity-swap(인명만 제거), 재작성 확장 x1 | **+0.011 ~ +0.013** |

그리고 **가중치를 올리면 항상 나빠진다**: semantic 0.3→1.0, 구조화 0.1→0.8, 재작성 x1→x4,
swap30→swap100. 판례 검색에서 BM25의 원문 매칭이 지배적이고 보조 신호는 얇게 얹힐 때만 기여한다.

논문의 multi-view 설계는 **대화 메모리**(구조화 신호가 본문에 없음)를 전제한다. **판례**는 모든
정보가 본문에 있어 메타데이터가 BM25와 중복된다 — 변별력(lift 11.4x, 정답 일치율 78%)은 있지만
BM25가 이미 상위에 올린 문서를 재확인할 뿐 새 문서를 데려오지 않는다.

### semantic view

bge-m3로 4개 데이터셋 84,257건 인코딩(약 8분, 182MB), 디스크 선계산.
**판례 검색에서 semantic은 보조 신호다** — 단독으로는 BM25에 한참 못 미치고
(COLIEE 0.1700 vs 0.2000, LeCaRDv2 0.2814 vs 0.4040) 가중치 0.3~1.0에서만 도움이 된다.
논문의 LoCoMo 결과(semantic이 두 번째로 큰 기여, −10.32 F1)와 대비된다.

**COLIEE의 토큰 길이**: 문서 평균 8,383자, 쿼리 중앙값 9,634자. 512 토큰 잘림이 semantic
성능의 63%를 깎고 있었다(sem_only 0.1042 → 2048에서 0.1700). `max_seq_length`는
문서 길이에 종속된 데이터셋별 차원이다.

### 임베딩 모델 비교 (LeCaRDv2 train, max_len 512 고정)

> **2026-11-10**: `max_len 512 고정`은 세 후보를 공정하게 비교하기 위한 조치였는데,
> 비교가 끝난 뒤에도 512로 계속 돌렸다. 셋 중 **bge-m3만 8192를 읽는다**(e5-large 512,
> embeddinggemma 2048) — 고른 이유였던 능력을 꺼 둔 채 모든 실행을 했다. 기본값을
> 8192로 바꿨고, 아래 표의 숫자는 **512에서 측정한 것**이다. 모델 순위 자체는 셋 다
> 512였으므로 유효하지만, bge-m3의 우위는 8192에서 더 커질 수 있다.

논문은 `BAAI/bge-base-en-v1.5`(영어 전용)를 쓴다. BGE 계열의 다국어 모델이 `bge-m3`다.

| 설정 | **bge-m3** | multilingual-e5-large | embeddinggemma-2 |
|---|---|---|---|
| ws_sem0.3 | **0.4047** | 0.3931 | 0.3848 |
| rrf_hybrid | **0.3926** | 0.3763 | 0.3573 |
| **ws_sem0.3_swap30** | **0.4154** | 0.4054 | 0.4042 |
| 파라미터 / 차원 | 568M / 1024 | 560M / 1024 | 270M / 768 |
| 55k 인코딩 | 292s | 285s | 129s |

**bge-m3 유지.** semantic이 들어가는 모든 설정에서 1위다. 체급 차이가 아니다 — e5-large는
560M/1024/285초로 사실상 동일한 체급인데도 진다. bge-m3는 BAAI가 만들어 중국어 비중이 높다.
**미검증**: 비교는 중국어에서만 했다. 영어·한국어에서 순위가 뒤집힐 수 있다.

### entity-swap

EvolveMem은 이 기능을 `category == 5`(LoCoMo 적대적 split)에 하드코딩해 둔다. 판례에서 당사자
이름은 사건 유사성과 무관하므로 모든 쿼리에 유효하다. `search()`에서 per-class override를 직접
해석하고 `category=5`를 항상 넘겨 게이팅을 풀었다(5줄, 로직 복제 없음).

**조건부 레버다**: `bm25_swap30` = 정확히 +0.0000. `keyword_only`는 `first_found` fusion이라
swap 결과가 뒤에 붙기만 한다 — **점수 fusion(`weighted_sum`)과 짝지어야 작동**한다.
`swap30`(0.4154) > `swap100`(0.4081): 이름을 뺀 질의는 정밀도가 낮아 얕게 가져와야 한다.

### 쿼리 재작성 (LLM, Qwen3-30B)

사실관계 서사를 법률 용어 질의로 재작성(388자 → 74자). 언어별 프롬프트(zh/ko/en).

> **2026-11-27 정정**: 아래 표는 **Qwen3-30B · LeCaRDv2 한 곳 · 임의 표본**에서 나온
> 것이고, **지금 쓰는 캐시는 gpt-oss-120b(OpenRouter)로 네 데이터셋 전부** 다시 만든
> 것이다. 같은 규칙을 네 곳에서 정식으로 재측정한 결과는 **수용 둘(COLIEE +0.54pp ·
> LEGAR +0.40pp) · 거절 둘(LeCaRD · LeCaRDv2)** 이고, 아래의 `+0.0127`은 어디에서도
> 재현되지 않았다(`rule_lifts.json`, JOURNAL §55). 아래 표는 **그때의 기록**으로 남긴다.

| 조건 | NDCG@30 | 대비 |
|---|---|---|
| **확장 x1** (원쿼리 + 재작성) | **0.4519** | **+0.0127** |
| 확장 x2 | 0.4394 | +0.0002 |
| 원쿼리 | 0.4392 | — |
| 확장 x4 | 0.4080 | −0.0312 |
| 재작성 단독 | 0.2613 | −0.1779 |

재작성 품질 자체는 좋다(인명·날짜·지명을 지우고 `预谋抢劫`·`犯罪未遂`·`如实供述`만 남김).
**대체하면 −0.178, 한 번 덧붙이면 +0.0127.** 법률 용어는 그 자체로는 특이성이 없지만
구체적 서술 위에 얇게 얹히면 보조 신호가 된다. EvolveMem의 `intent_planning`(멀티홉 분해)은
−0.088로 해로웠다 — 판례 사실관계에는 쪼갤 "홉"이 없다.

## 6. self-evolution 루프 — 4회 실행 결과 (레시피 투입 **전**)

> 이 절은 **해결 전 기록**이다. 아래의 "매 실행 R1에서 멈춘다"는 더 이상 현재 상태가 아니다 —
> 법률 레시피 8장을 넣어 해결됐다(§0, METHODOLOGY §7·§9).

엔진은 QA용이다(검색 → 답변 생성 → token-F1). 검색 과제로 바꾸되 루프 자체
(diagnose → propose → guard → revert)는 건드리지 않았다. `legal_evolve.py`의 세 seam:

1. `evolution.MultiViewIndex`를 미리 만든 `LegalIndex` 반환 팩토리로 치환
2. `_generate_answer`가 답변 대신 **doc_id를 반환** — 답변 생성을 루프에서 제거해
   LLM 호출이 **라운드당 1회**(진단)로 줄었다
3. 어댑터가 doc_id를 qrels로 채점 → **NDCG@30**

`_verify_answer`도 no-op으로 덮어야 했다. 검증기가 doc_id 목록을 산문으로 재작성해
랭킹을 파괴했고(0.4048 → 0.0002), 프롬프트가 판례 100건을 담아 **256,000 토큰**을 요청했다.

### 궤적 (LeCaRDv2 train, 매 실행 동일)

| 라운드 | NDCG@30 |
|---|---|
| R0 | 0.4040 |
| **R1** | **0.4048** (SOFT-ACCEPT) ← 매번 여기서 멈춤 |
| R2~R6 | 정체 또는 하락 후 revert |

4B/30B, 메타데이터 주입 전/후 모두 동일. **진화 0.4048 vs 수동 0.4155 — 7%만 따라왔다.**

### 정체의 원인 (구조적)

1. 거부되면 설정이 R1 상태로 되돌아간다
2. 진단 LLM은 **temperature=0**(레포가 재현성을 위해 하드코딩)
3. 입력이 거의 동일 → **출력도 동일** → 같은 제안 → 또 거부

4B는 `enable_answer_verification`을, 30B는 `enable_intent_planning`(−0.088)을 무한 반복했다.
`attempt_history`는 정상 전달되지만(`Round N: {...} — delta=-0.0874 REJECTED`) 무시된다.

**논문 Eq.4에는 탈출구가 있다** — 두 라운드 연속 정체 시 무작위 섭동(`θ ⊕ η_exp`).
레포의 기본 모드(`elitist=True`)는 이 분기 대신 "거부 → revert → attempt_history"로 대체했고,
코드 주석이 그것을 "the default going forward"라고 설명한다. **레포 구현이 Algorithm 1과 다르다.**

### rubric이 벤치마크 독립적이지 않다

논문 §3.3은 *"The rubric is written in terms of failure patterns rather than specific
benchmarks"*라고 하지만 실제로는:

- `RetrievalConfig`에 **LoCoMo 전용 필드 5개**(`locomo_cat1_single_fact` 등)가 있고
  진단 프롬프트의 TODO 체크리스트가 "매 라운드 하나씩 켜라"고 지시한다
- `diagnosis.py`가 카테고리 번호를 LoCoMo 명칭으로 하드코딩한다
  (`{1:"SingleHop", 5:"Adversarial"}`) — 중국어 판례 검색이 대화 QA로 라벨링돼 전달됐다

**대응 (레포 최소 수정, 기본값은 불변)**: `CATEGORY_NAMES`/`set_category_names()`로 클래스 이름
주입, `PROMPT_EXCLUDE`로 검색 과제에서 무효한 차원(답변 생성 레버, LoCoMo 플래그)을 프롬프트에서
제거, `set_sample_widths()`로 실패 샘플에 **검색된 판례의 죄명·법조문·법원·날짜**를 노출.

이후 진단이 법률 도메인으로 말하기 시작했다 — *"decompose complex legal reasoning into targeted
sub-queries (e.g., 'what crime was committed?', 'was there coercion?')"*. 다만 **레버 선택은
바뀌지 않았고 궤적도 동일**했다.

### 추가한 action space 차원

`enable_chapter_filter`(쿼리와 다른 장의 판례를 점수 계산 전에 제외). 논문 §3.3의
self-expanding 주장과 같은 성격. 기본값 `False`로 기존 동작 불변. 실측은 **−0.0832로 해로웠다**.

## 7. 남은 작업

### ~~진화 루프 정체 (미결정)~~ → 해결됨

당시 선택지는 (A) explore 분기 복원 / (B) temperature 상향 / (C) 정체를 결과로 보고 였다.
**셋 다 아니었다.** 실제 원인은 레시피 pool이 비어 있던 것이고, (A)의 전제("레포가 Eq.4를
빠뜨렸다")도 틀렸다 — explore는 벤치마크별 레시피로 구현되어 있고 법률 pool만 없었다.

### 쿼리 재작성 검증 (진행 중)

train 640 확대 → test 검증 → LEGAR(ko)·COLIEE(en) 전이. COLIEE는 entity-swap이 거의 발동하지
않던 데이터셋(쿼리 인명 추출률 19.6%)이라, 여기서 작동하면 대안 레버가 된다. 단 COLIEE 쿼리는
중앙값 9,634자인데 `max_chars=2500`으로 잘라 재작성하므로 절단 영향을 따로 봐야 한다.

### Axis A 통제 실험 (미착수)

동일 레버 집합으로 **전역 설정 vs 클래스별 설정**을 네 데이터셋 test에서 비교(`--fit-apply`).
지금까지 per-category 이득을 test에서 잰 것은 한 번(+0.0027)뿐이고 그마저 조건이 바뀌었다.

### 기타

- 기존 신경망 방법(BERT-aux/RankNet/Joint) 재평가 — 체크포인트 재추론 → run 파일 → 동일 평가기
- LEGAR 죄명 추출 26% 노이즈 (본문 정규식). 분류는 공식 d1으로 해결됐으나 메타데이터는 미정리
- 쿼리 재작성을 action space 차원으로 추가(`enable_query_rewrite` + 반복 횟수)

## 8. 실행 방법

```bash
V=/home/yoosun/legal/.venv-evolve/bin/python
cd /home/yoosun/legal/evolve_legal

# 1. 메모리 변환 (이전 빌드의 분류 라벨을 승계한다)
$V build.py cases --all

# 2. 쿼리 분류 (Axis A)
$V build.py classify --all

# 3. 임베딩 (HF_HOME 필수, GPU 지정)
HF_HOME=/home/yoosun/.cache/hf $V build.py embed --dataset LeCaRDv2 --queries --device cuda:2

# 4. 단일 설정 평가 + run 파일 (pool 기본 off = 전체 코퍼스)
$V evaluate.py --dataset LeCaRDv2 --out runs/LeCaRDv2_bm25_test.json
$V evaluate.py --dataset LeCaRD --use-pool    # LeCaRD 공식 프로토콜 재현(참고용)

# 5. 설정 비교 / 클래스별 최적 / 일반화 검증
$V measure.py grid --dataset LeCaRDv2 --split train --min-n 20
$V measure.py grid --dataset LeCaRDv2 --fit-apply

# 6. 진단 LLM 서버 (우리 것: GPU 1, 포트 8000. 포트 8002는 다른 사용자 것 — 쓰지 말 것)
cd /home/yoosun/legal
PATH=$PWD/.venv-vllm/bin:$PATH HF_HOME=/home/yoosun/.cache/hf CUDA_VISIBLE_DEVICES=1 \
  .venv-vllm/bin/vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --port 8000 --gpu-memory-utilization 0.85 --max-model-len 131072 \
  --served-model-name qwen --enforce-eager

# 7. self-evolution 루프 (train에서만, test 보존)
$V legal_evolve.py --dataset LeCaRDv2 --split train --rounds 7 --model qwen

# 8. 쿼리 재작성 (LLM 1회/쿼리, 디스크 캐싱)
$V query_rewrite.py --dataset LeCaRDv2 --split train --limit 640
```

**프로세스 정리 시 주의**: `pkill -f "vllm serve"`는 다른 사용자의 서버까지 잡을 수 있다.
`TaskStop`이나 PID 지정을 쓸 것. 그리고 **`$!`를 서버 PID로 믿지 말 것** — `nohup` 래퍼
PID라서 그것만 죽이면 vLLM 본체가 살아남아 새 서버가 `Address already in use`로 죽고,
계속 옛 서버와 통신하게 된다. `ss -ltnp | grep :<포트>`로 실제 점유 PID를 확인할 것.

**`--reasoning-parser qwen3`을 붙이지 말 것** (2026-10-29 실측). `Qwen3-30B-A3B-Instruct-2507`은
thinking 모델이 아니라서, 파서를 붙이면 답변 전체가 `reasoning` 쪽으로 분류되고
`message.content`가 `None`이 된다. `make_llm_call`이 `content or ""`를 반환하므로 **매 라운드
빈 제안**이 되어 7라운드가 전부 θ₀(0.4040)에 머문다. 증상이 "레시피가 한 번도 발동 안 함
(`invoked_recipe=None`)"이라 레시피 쪽 버그로 오인하기 쉽다.

**GPU/포트는 고정이 아니다.** 기록된 GPU 1 / 포트 8000은 2026-10-29 기준 다른 사용자가
점유 중이었다. 기동 전 `nvidia-smi`와 `ss -ltn`으로 빈 곳을 확인하고, 공유 GPU에서는
`--gpu-memory-utilization`을 남의 사용량을 침범하지 않는 선으로 낮출 것
(그날은 GPU 2 / 포트 8100 / util 0.72 / `--max-model-len 32768`).

디스크: `corpus/` 470MB, `embeddings/` 182MB, `cache/` 681MB(토큰화·재작성·분류 캐시),
`runs/` 1.7MB, `evolution_results/`

---
