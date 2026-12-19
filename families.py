"""측정 칸이 어느 **family** 에 속하는가 — 보정의 단위를 선언한다.

왜 이 파일이 있나. `measurement.py` 는 *"with k proposals the interval is
computed at 1 - ALPHA/k (Bonferroni). Without that, running more proposals is
itself a way to manufacture an admission"* 라고 적어 두었는데, `k_tested` 를
넘기는 곳은 `learn_recipes.py` 하나뿐이었다. 빠뜨린 것이 아니다 — 나머지 경로에는
**k 를 셀 단위가 없었다.** `learn_recipes` 는 쓰면서 세고(`n_tested += 1`) 그
프로세스가 곧 세션이지만, `measure.py` 의 테이블은 `_load_table` 의 "Merge, never
overwrite" 로 **실행을 가로질러 누적**된다. 오늘 LeCaRDv2 를 돌리고 내일 COLIEE 를
돌리면 같은 파일에 쌓이고, 그때 k 는 오늘의 1 인지 파일 전체인지 정의가 없었다.
`rerank_lifts.json` 의 216 칸이 그 극단으로, `--variant` 로 arm 마다 따로 실행돼
쌓인 것이다.

그래서 family 를 **실행이 아니라 선언** 으로 정의한다. 쪼개 돌려도 k 가 줄지
않는다: 줄이려면 아래 상수를 고쳐야 하고 그것은 diff 에 남는다. 선언과 실행을
나누는 습관은 이 저장소에 이미 있다 — `RANGES` 는 선언값이고 루프는 그것을
`LOOP_DEPTH` 로 좁혀 쓴다(`measurement.py`).

**선언된 격자의 역할은 보정 계산이 아니다.** 보정은 `adjudicate.py` 가
Westfall-Young joint bootstrap 으로 하고, 그것은 실제로 측정된 칸만 리샘플할 수
있다. 선언은 **완전성 검사** 에 쓰인다: 144 칸을 선언하고 108 칸만 쟀다면 그
보정은 탐색량을 과소평가하므로, 판정은 그 사실을 적거나 거부해야 한다.

kind
----
`search`      같은 fold 에 서로 다른 가설 k 개를 던졌다. 보정한다.
`replication` 같은 가설을 k 번 반복했다. 보정하지 않는다 -- 재현에 보정을 거는
              것은 "같은 실험을 여러 번 했으니 벌을 주겠다" 가 된다. sigma 와
              재현 횟수로 보고한다(`control_arms.json` 이 이미 그렇게 한다).
`planned`     미리 선언한 대조다. 탐색이 아니므로 보정하지 않지만 재현도
              아니다 -- 2x2 의 네 조건부 delta 처럼 **격자를 서술하는** 칸이
              여기 속한다. sigma 와 유의 개수로 보고한다.
`mixed`       한 파일에 둘이 섞여 있다. 하위 경로로 갈라야 하며, 가르기 전까지
              판정은 이 파일을 건드리지 않는다.

한 파일이 여러 family 를 담을 수 있다
------------------------------------
`lever_interactions.json` 이 그런 경우다. 2026-12-16 에 `mixed` 를 둘로 갈랐다:
행마다 조건부 delta 넷과 interaction 하나가 있고, **주장을 실은 것은
interaction 뿐**이다. JOURNAL 58 이 party-strip 을 건드릴 근거로 쓴 +0.0056 이
LeCaRDv2 의 interaction 이고, 그것은 15 개 interaction 중 **가장 큰 것을 골라
읽은 것**이다 -- 최댓값을 고르는 읽기가 바로 보정이 존재하는 이유다. 조건부
delta 넷은 그 2x2 의 칸을 서술할 뿐 무엇도 고르지 않았으므로 `planned` 이다.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Family:
    name: str
    path: str                      # measurements/ 아래 파일명
    kind: str                      # search | replication | mixed
    # 선언된 격자의 크기. None 은 "코드 상수로 선언되지 않았다" 는 뜻이고,
    # 판정은 그런 family 를 완전하다고 말할 수 없다.
    declared: int | None = None
    # `declared` 가 어디서 왔는지. 숫자를 손으로 적으면 상수가 바뀔 때 갈리므로,
    # 계산식을 글로 남긴다.
    declared_from: str = ""
    note: str = ""
    # 한 파일 안에서 이 family 에 속하는 칸을 고르는 경로 접두사. 비어 있으면
    # 파일 전체.
    prefix: tuple[str, ...] = field(default_factory=tuple)
    # 칸 경로의 **마지막 요소** 로 고른다. `leaf` 가 비어 있지 않으면 그 안에
    # 있는 칸만, `leaf_exclude` 에 있으면 제외. 접두사로 가를 수 없는 파일이
    # 있기 때문이다 -- `lever_interactions.json` 은 같은 행 안에 조건부 delta
    # 와 interaction 이 **나란히** 있어서, 둘을 가르는 것은 경로의 끝이다.
    leaf: tuple[str, ...] = field(default_factory=tuple)
    leaf_exclude: tuple[str, ...] = field(default_factory=tuple)


KINDS = ("search", "replication", "planned", "mixed")


def _rerank_declared() -> int:
    """arm 수 × 깊이 × alpha. arm 수는 기록된 stamp 수에서 읽는다.

    stamp 는 '어떤 모델을, 어떤 입력으로' 를 한 문자열로 묶은 것이고
    (`measure.py rerank --variant`), arm 을 코드 상수로 선언한 적이 없다.
    그러므로 이 격자는 **부분적으로만 선언** 이다: 깊이와 alpha 는 상수지만
    arm 수는 실행의 산물이다. 새 arm 을 돌리면 family 가 커지고 과거 판정이
    바뀐다 -- 더 많이 탐색했으면 더 엄격해야 하므로 그것이 올바른 동작이지만,
    판정이 동결되지 않는다는 뜻이다. §7 의 cell 수를 게이트가 신뢰하지 않고
    계산하는 것과 같은 취급이다.
    """
    import json
    import os
    import measurement as RL
    p = os.path.join(RL.MEASURE_DIR, "rerank_lifts.json")
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
    except OSError:
        return 0
    # 칸은 (데이터셋, arm, 깊이, alpha) 하나당 하나다. arm 집합을 데이터셋에
    # 걸쳐 합집합으로 세면 **데이터셋 축이 사라진다** -- 그렇게 세어 168 이
    # 나왔고 측정된 칸은 216 이었다. 완전성 검사가 자기 계산식의 오류를 먼저
    # 잡은 셈이고, 그것이 이 검사를 두는 이유다.
    import measure as M
    per = len(M.RERANK_DEPTHS) * len(M.RERANK_ALPHAS)
    return sum(len((v.get("by_stamp") or {}))
               for v in d.values() if isinstance(v, dict)) * per


FAMILIES: tuple[Family, ...] = (
    Family(
        name="rerank-search", path="rerank_lifts.json", kind="search",
        declared_from="len(arms) * len(measure.RERANK_DEPTHS) "
                      "* len(measure.RERANK_ALPHAS)",
        note="arm 12 × 깊이 3 × alpha 4. 이 저장소에서 가장 큰 탐색이고, "
             "`--variant` 로 arm 마다 따로 실행돼 쌓였으므로 실행 단위로 k 를 "
             "세면 12 가 붙어 보정이 거의 걸리지 않는다. CI>0 인 29 칸 중 "
             "20 칸은 `trained-on-this-fold` 라 보정 이전에 이미 쓸 수 없다.",
    ),
    Family(
        name="rrf-k-sweep", path="rrf_k.json", kind="search",
        declared_from="len(rrf_k_sweep.KS) * 데이터셋 수",
        note="k 스윕. 하나의 축을 훑은 것이므로 탐색이다.",
    ),
    Family(
        name="swap-removal", path="swap_removal.json", kind="search",
        declared_from="채택 설정 수(final_report) * len(REPORT_FOLDS)",
        note="채택 레시피 11 개를 훑었으므로 탐색이다. LeCaRD 는 채택 레시피가 "
             "없어 칸이 없고, 그것은 결측이 아니라 그 fold 의 성질이다.",
    ),
    Family(
        name="rule-lifts", path="rule_lifts.json", kind="search",
        declared_from="len(registry.RULES) * 데이터셋 수",
        note="규칙마다 한 칸. 지금은 규칙이 하나(SEED_REWRITE)라 보정이 사실상 "
             "걸리지 않지만, 규칙이 늘면 걸린다.",
    ),
    Family(
        name="loop-replicates", path="final_report.json", kind="replication",
        declared_from="LOOP_REPLICATES * len(REPORT_FOLDS) * 데이터셋 수",
        note="데이터셋당 하나의 가설을 5 replicate × 3 fold 로 반복 측정한 "
             "것이다. 보정하지 않는다. `control_arms.json` 이 이 family 를 "
             "mean / sigma / n_significant 로 요약하는 올바른 형태다.",
    ),
    Family(
        name="control-arms", path="control_arms.json", kind="replication",
        declared_from="arm 수 * 데이터셋 수 * len(REPORT_FOLDS) — 단위는 **요약**이지 delta 칸이 아니다",
        note="재현. 이미 sigma 로 보고한다.",
    ),
    Family(
        name="lever-interaction-effect", path="lever_interactions.json",
        kind="search", leaf=("interaction",),
        declared_from="쌍 유형별 행 수의 합 (행당 interaction 1 개)",
        note="2x2 의 interaction 항만. **주장을 실은 칸은 여기뿐이다.** "
             "JOURNAL 58 의 +0.0056 (LeCaRDv2, rewrite x swap) 이 이 family 의 "
             "15 칸 중 최댓값이고, 최댓값을 골라 읽었으므로 보정 대상이다. "
             "쌍 유형이 셋뿐이라 WY 가 걸려도 느슨하지만, 걸리는 것과 걸리지 "
             "않는 것은 다르다.",
    ),
    Family(
        name="lever-interaction-conditional", path="lever_interactions.json",
        kind="planned", leaf_exclude=("interaction",),
        declared_from="쌍 유형별 행 수의 합 * 조건부 delta 4",
        note="`a_without_b` / `a_with_b` / `b_without_a` / `b_with_a` 넷. "
             "2x2 의 네 모서리를 서술하는 칸이고 무엇도 고르지 않았으므로 "
             "보정하지 않는다 -- sigma 와 유의 개수로 보고한다. 이 넷과 "
             "interaction 은 같은 네 arm 점수 벡터에서 유도되므로, 넷을 따로 "
             "보정하면 같은 증거에 벌을 두 번 주게 된다.",
    ),
    Family(
        name="prior-ref-sweep", path="prior_g2.json", kind="search",
        declared_from="데이터셋별 (base 2 × shape 수 × len(measure."
                      "PRIOR_G2_LAMBDAS)) + base 2 × len(measure."
                      "PRIOR_G2_VIEW_W)",
        note="논문 Eq. 1 의 `legal_refs` 가산항 스윕 (JOURNAL 61). lambda 는 "
             "한 축이고 그 축에서 최댓값을 읽으므로 탐색이다. view 팔"
             "(`|view|w*`) 도 같은 family 에 둔다 -- 미리 선언한 대조라는 "
             "점에서 `lever-interaction-conditional` 처럼 planned 로 가를 "
             "여지가 있으나, 그 칸으로도 '어느 combine 이 낫다' 는 주장을 "
             "실을 참이므로 보정을 받는 쪽에 둔다. 느슨하게 가르는 것보다 "
             "세게 묶는 쪽이 안전하다.",
    ),
    Family(
        name="noise-floor", path="noise_floor.json", kind="search",
        declared_from="len(measure.PAIRS) * 데이터셋 수",
        note="floor 추정 자체. 여기의 칸은 주장을 싣지 않으므로 보정의 대상이 "
             "되는지부터가 열린 질문이다 -- 판정은 플래그만 남긴다.",
    ),
)


def families_for_path(path: str) -> tuple[Family, ...]:
    """한 파일에 속한 family 전부. 2026-12-16 부터 **하나가 아닐 수 있다.**"""
    import os
    base = os.path.basename(path)
    return tuple(f for f in FAMILIES if f.path == base)


def by_path(path: str) -> Family | None:
    """파일명으로 family 를 찾는다. 선언되지 않은 파일은 None.

    None 을 "보정 없음" 으로 읽으면 안 된다. 선언되지 않았다는 것은 **이 파일이
    탐색인지 재현인지 아무도 적지 않았다** 는 뜻이고, 판정은 그것을 미판정으로
    남긴다.

    한 파일에 family 가 여럿이면 **첫 번째만** 돌려준다. 전부가 필요하면
    `families_for_path` 를 쓸 것.
    """
    import os
    base = os.path.basename(path)
    for f in FAMILIES:
        if f.path == base:
            return f
    return None


# ======================================================================
# 선언된 격자 — family 마다 하나씩
# ======================================================================
# 왜 함수인가. 숫자를 `declared=` 에 손으로 적으면 상수가 바뀔 때 갈린다.
# 계산식을 코드로 두면 `len(RULES)` 가 1 에서 2 로 늘어난 날 선언도 같이
# 늘고, 그 변경은 diff 에 남는다.
#
# 2026-12-16 이전에는 이 중 `rerank-search` 하나만 구현돼 있었고 나머지
# 일곱은 `declared=None` 이었다. **완전성 검사가 여덟 중 하나에서만 돌고
# 있었다**는 뜻이다. `rule_lifts.json` 이 선언 4 / 측정 7 로 통과한 것이
# 그래서고, 초과 계수를 못 잡는 것보다 나쁘다 -- 비교 자체를 안 했다.

LOOP_REPLICATES = 5
"""한 데이터셋당 루프를 돌린 횟수. `final_report.json` 의 `replicates` 길이와
같아야 하고, 다르면 선언과 실행이 갈린 것이다."""

REPORT_FOLDS = ("train", "val", "test")
"""최종 보고가 채점하는 fold. `measure.SWAP_SPLITS` 가 아니라 이것을 쓴다 --
전자는 `--splits` 의 **기본값**(train, val)이고 test 는 벽 때문에 명시해야만
들어온다. 기본값으로 선언을 세면 test 칸이 선언 밖에 있게 되어, 실제로 잰
33 칸이 22 칸 선언을 초과하는 모양이 된다."""


def _datasets() -> tuple[str, ...]:
    """네 데이터셋. `verify.py` 가 `sorted(LANG_OF)` 를 쓰는 것과 같은 출처."""
    from build import LANG_OF
    return tuple(sorted(LANG_OF))


def _rrfk_declared() -> int:
    """len(KS) × 데이터셋 수. KS 는 `rrf_k_sweep.py` 의 스윕 목록이다."""
    import rrf_k_sweep as S
    return len(S.KS) * len(_datasets())


def _prior_declared() -> int:
    """데이터셋별 (base 2 × shape 수 × lambda 5 + base 2 × view 가중치 2).

    대조군(lambda=0) 은 세지 않는다 -- delta 를 싣지 않으므로 `_walk` 가
    칸으로 보지 않고, 선언과 측정을 같은 단위로 맞춰야 완전성 검사가 뜻을
    가진다. LeCaRD 는 스윕에 없다: 질의 쪽 ref 가 비어 있지 않은 질의가
    79 개 중 3 개뿐이라 이 레버가 건드릴 수 있는 fold 가 아니다 (JOURNAL 61).
    """
    import measure as M
    swept = ("LeCaRDv2", "COLIEE", "LEGAR_stricter")
    n = 0
    for ds in swept:
        shapes = M.PRIOR_G2_SHAPES.get(ds, ("bin",))
        n += 2 * (len(shapes) * len(M.PRIOR_G2_LAMBDAS)
                  + len(M.PRIOR_G2_VIEW_W))
    return n


def _swap_declared() -> int:
    """채택 설정 수 × 보고 fold 3.

    채택 설정 수는 `final_report.json` 에서 읽는다 -- 코드 상수가 아니라
    루프의 산물이므로, `rerank-search` 와 같은 의미에서 **부분적으로만
    선언**이다. LeCaRD 는 채택 레시피가 0 이라 0 칸을 선언하고, 그것은
    결측이 아니라 그 fold 의 성질이다(어느 라운드도 선택을 통과하지 못했다).
    """
    import measure as M
    return sum(len(M._accepted_swap_configs(ds)) for ds in _datasets()) \
        * len(REPORT_FOLDS)


# 보존하기로 한 **과거 조건** 행. 파일에서 읽지 않고 여기에 적는다 --
# 파일에서 세면 "측정된 것은 모두 선언된 것" 이 되어 검사가 공허해진다.
# 한 줄을 더하는 것이 곧 선언이고, 그 변경은 diff 에 남는다.
ARCHIVED_CONDITIONS: dict[str, dict[str, str]] = {
    "rule_lifts.json": {
        "COLIEE__haiku55":
            "중복 제거 **이전** 코퍼스(5,452)의 유일한 기록. theta_0 0.2413 "
            "으로 현 코퍼스(4,947)의 0.2494 와 다르고, delta 도 +0.00794 대 "
            "+0.00643 으로 다르다. 작성자가 아니라 코퍼스가 다른 행이므로 "
            "live 와 중복이 아니다.",
    },
}


def _rule_declared() -> int:
    """len(registry.RULES) × 데이터셋 수 + 보존된 과거 조건 행.

    `rule_lifts.json` 에는 `<ds>__<variant>` 키도 들어가므로 측정이 선언을
    넘을 수 있다. 2026-12-16 에 선언 4 / 측정 7 로 `over-declared` 가 걸렸고,
    초과 3 칸 중 둘(`LeCaRD__haiku55`, `LeCaRDv2__haiku55`) 은 live 와 **모든
    필드가 같은 중복**이어서 지웠다 -- 캐시 md5 가 같고, theta_0 도 12-03 과
    오늘이 같아 두 번 재서 같은 값이 나온 것이었다.

    남은 하나는 중복이 아니다. 변종 키가 쓰일 당시 live 는 gpt-oss 였고
    변종이 haiku 였다 -- 조건이 **사후에** 겹친 것이지 기록이 잘못 쓰인 것이
    아니다. 그래서 선언을 변종 수만큼 자동으로 키우지 않고, 보존하기로 한
    행만 `ARCHIVED_CONDITIONS` 에 이름으로 적어 센다. 변종 캐시를 새로
    돌렸다고 선언이 따라 커지면 검사가 아무것도 막지 못한다.
    """
    import registry as REG
    return len(REG.RULES) * len(_datasets()) \
        + len(ARCHIVED_CONDITIONS.get("rule_lifts.json", {}))


def _loop_declared() -> int:
    """replicate 5 × fold 3 × 데이터셋 4 = 60.

    측정은 45 다. LeCaRD 의 다섯 replicate 가 전부 `selected: None` 이라
    채점할 설정이 없기 때문이고(`report_final.py` 가 `config` 키 없이
    쓴다), 공식 val fold 가 8 개여서 선택 규칙을 통과할 수 없는 것이
    원인이다.

    그 15 칸을 선언에서 빼지 않는다. 빼면 "네 데이터셋을 돌렸다" 는 주장과
    "세 데이터셋에서 칸이 나왔다" 는 사실이 선언 단계에서 합쳐져 보이지
    않게 된다. 45/60 으로 띄우고 사유를 적는 편이 정직하다 -- 논문이 N=4 로
    제시하는데 실질은 3 이라는 것이 바로 이 간격이다.
    """
    return LOOP_REPLICATES * len(REPORT_FOLDS) * len(_datasets())


def _control_summaries() -> int:
    """arm 수 × 데이터셋 × fold. **delta 칸이 아니라 요약 개수다.**"""
    import json
    import os
    import measurement as RL
    p = os.path.join(RL.MEASURE_DIR, "control_arms.json")
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
    except OSError:
        return 0
    return sum(len([k for k in v if not k.startswith("_")])
               for v in d.values() if isinstance(v, dict)) * len(REPORT_FOLDS)


def _lever_rows() -> int:
    """쌍 유형별 행 수의 합.

    행 수를 파일에서 읽는다. 행은 데이터셋이지만 `COLIEE_orig_corpus` 처럼
    같은 데이터셋의 다른 **코퍼스 조건**도 한 행이므로, 데이터셋 수를 곱하면
    틀린다.
    """
    import json
    import os
    import measurement as RL
    p = os.path.join(RL.MEASURE_DIR, "lever_interactions.json")
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
    except OSError:
        return 0
    return sum(len(v.get("rows") or {})
               for v in (d.get("pairs") or {}).values() if isinstance(v, dict))


def _lever_effect_declared() -> int:
    """행당 interaction 1 개."""
    return _lever_rows()


def _lever_conditional_declared() -> int:
    """행당 조건부 delta 4 개."""
    return _lever_rows() * 4


def _floor_declared() -> int:
    """설정 쌍 × 데이터셋 수. 쌍 목록은 `measure.PAIRS` 다 (13 개)."""
    import measure as M
    return len(M.PAIRS) * len(_datasets())


# family 이름 -> (선언 계산식, 단위). 단위가 "summary" 인 family 는 delta 칸을
# 쌓지 않으므로 delta 칸 기준 완전성 검사가 적용되지 않는다 -- 그 사실을
# None 으로 뭉뚱그리지 않고 적는다.
_DECLARED: dict[str, tuple] = {
    "rerank-search":      (_rerank_declared, "cell"),
    "rrf-k-sweep":        (_rrfk_declared, "cell"),
    "swap-removal":       (_swap_declared, "cell"),
    "prior-ref-sweep":    (_prior_declared, "cell"),
    "rule-lifts":         (_rule_declared, "cell"),
    "loop-replicates":    (_loop_declared, "cell"),
    "control-arms":       (_control_summaries, "summary"),
    "lever-interaction-effect":      (_lever_effect_declared, "cell"),
    "lever-interaction-conditional": (_lever_conditional_declared, "cell"),
    "noise-floor":        (_floor_declared, "cell"),
}


def declared_detail(f: Family) -> dict:
    """선언 크기와 그 단위. 판정은 단위가 'cell' 일 때만 비교해야 한다."""
    fn, unit = _DECLARED.get(f.name, (None, "cell"))
    if fn is None:
        return {"size": f.declared, "unit": unit, "formula": f.declared_from,
                "computed": False}
    try:
        n = fn()
    except Exception as e:                      # 계산식이 깨진 것도 사실이다
        return {"size": None, "unit": unit, "formula": f.declared_from,
                "computed": False, "error": f"{type(e).__name__}: {e}"}
    return {"size": n or None, "unit": unit, "formula": f.declared_from,
            "computed": True}


def declared_size(f: Family) -> int | None:
    """delta 칸 기준 선언 크기. 단위가 칸이 아니면 None.

    `control-arms` 가 None 인 것은 "선언하지 않았다" 가 아니라 "이 family 는
    delta 칸을 쌓지 않는다" 이고, 그 구분은 `declared_detail` 이 들고 있다.
    """
    d = declared_detail(f)
    return d["size"] if d["unit"] == "cell" else None
