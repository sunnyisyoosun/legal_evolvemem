"""RRF 오프셋을 측정할 수 있게 하는 이음. 엔진 파일은 **건드리지 않는다**.

`multi_retriever._fuse` 의 rrf 분기가 `1.0 / (60.0 + rank)` 다. 60 은
표준값이고 아무도 고른 적이 없으며, **깊이가 의미를 가질 수 있는지를 바로
그 값이 정한다**: LeCaRDv2 에서 상위 200 이 정답의 64.3%, 상위 30 이 39%
를 담으므로 25 pp 가 rank 30~200 에 놓여 있는데, 1/(60+rank) 아래서는 네
view 모두 500 위인 문서(0.0071)가 한 view 1 위(0.0164)를 못 이긴다.

엔진은 우리 것이 아니므로 fork 하지 않는다. 그리고 **사본도 두지 않는다**
-- `_fuse` 를 베껴 상수만 바꿔 두면 벤더가 바뀔 때 사본이 조용히 어긋나고,
그 어긋남은 "융합이 우리가 생각한 것과 다르다" 로 나타난다. 대신 실행
시점에 **원본 소스를 읽어 그 한 식만 치환**한다. 치환이 정확히 1 회가
아니면 거부한다 -- 식이 바뀌었으면 우리가 무엇을 끼우는지 모르는 것이고,
그때 조용히 60 으로 융합하는 것이 가장 나쁜 결과다.
"""
from __future__ import annotations
import inspect
import textwrap

import evolvemem.multi_retriever as _MR

_ORIGINAL = None
_K = [60.0]
_EXPR = "1.0 / (60.0 + rank)"


def install(k: float = 60.0):
    """`_fuse` 를 k 를 읽는 판으로 바꾼다. 멱등이다."""
    global _ORIGINAL
    if _ORIGINAL is None:
        src = textwrap.dedent(inspect.getsource(_MR._fuse))
        n = src.count(_EXPR)
        if n != 1:
            raise RuntimeError(
                f"multi_retriever._fuse 에서 {_EXPR!r} 를 {n} 번 찾았다 "
                f"(1 이어야 한다). 엔진의 rrf 식이 바뀌었다 -- 무엇을 "
                f"끼우는지 모르는 상태로 융합하면 안 된다")
        ns = dict(_MR.__dict__)
        ns["_RRF_K"] = _K
        exec(compile(src.replace(_EXPR, "1.0 / (_RRF_K[0] + rank)"),
                     "<rrf_seam>", "exec"), ns)
        _ORIGINAL = _MR._fuse
        _MR._fuse = ns["_fuse"]
    _K[0] = float(k)
    return _K[0]


def set_k(k: float) -> float:
    if _ORIGINAL is None:
        return install(k)
    _K[0] = float(k)
    return _K[0]


def current_k() -> float:
    return _K[0]


def restore() -> None:
    """원본 `_fuse` 를 되돌린다."""
    global _ORIGINAL
    if _ORIGINAL is not None:
        _MR._fuse = _ORIGINAL
        _ORIGINAL = None
    _K[0] = 60.0


def installed() -> bool:
    return _ORIGINAL is not None
