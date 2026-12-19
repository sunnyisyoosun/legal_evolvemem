"""family 단위로 유의성을 **판정한다** — 측정과 판정을 분리한다.

    python3 adjudicate.py                      # 선언된 family 전부
    python3 adjudicate.py --family rerank-search
    python3 adjudicate.py --method bonferroni  # 대조용

왜 분리하나. 보정 수준은 **쓰는 시점에 알 수 없다.** `measure.py` 의 테이블은
실행을 가로질러 누적되므로(`_load_table` 의 "Merge, never overwrite"), 한 칸을
쓸 때 그 family 의 다른 칸은 아직 없을 수 있다. 그래서 칸은 **증거** 만 싣고
(per-query delta, base, after, 조건), 유의 판정은 family 가 모인 뒤 이 파일이
한다. 이러면 보정 방식을 바꿀 때 **재측정이 필요 없다.**

왜 Westfall-Young 인가. Bonferroni / Holm / BH 는 모두 검정이 독립이거나
그에 준한다고 보고 만든 보정이다. 그런데 한 family 의 칸들은 독립이 아니다 --
`rerank_lifts` 의 216 칸은 **같은 576 개 질의** 에서 잰 것이고, 설정도 서로
겹친다(깊이만 다른 arm, alpha 만 다른 arm). 상관이 높은 검정에 union bound 를
쓰면 과하게 보수적이어서, 진짜 효과를 잃는다.

Westfall-Young 은 그 상관을 **리샘플로 직접 반영** 한다: 질의를 한 번 리샘플하고
그 리샘플로 family 의 모든 칸을 동시에 다시 계산한 뒤, 그 분포에서 max |t| 를
모은다. FWER 은 Bonferroni 와 같은 수준으로 지키면서 검정력은 훨씬 높다.

이것은 per-query delta 가 저장돼 있어야만 가능하다. `delta` 와 `ci95` 만으로는
절대 못 한다 -- 그래서 증거 저장이 편의가 아니라 **정확한 보정의 전제** 다.

정렬. 칸의 delta 벡터는 질의 단위로 정렬돼 있어야 한다. 한 리샘플이 모든 칸에
같은 질의 집합을 적용해야 하기 때문이다. 그래서 증거는 (데이터셋, split) 마다
질의 id 순서를 한 번 싣고, 칸은 그 순서에 맞춘 리스트를 싣는다.

완전성. `families.declared_size` 가 선언한 격자보다 측정된 칸이 적으면 그
보정은 탐색량을 **과소평가** 한다. 그런 family 는 `incomplete` 로 표시하고
판정을 싣지 않는다 -- 적게 재서 보정을 피하는 길을 막는다.
"""
from __future__ import annotations
import argparse
import json
import os
import random
import statistics as st

import measurement as RL
import families as FAM

OUT = os.path.join(RL.MEASURE_DIR, "adjudicated.json")
B = 2000          # 리샘플 수. bootstrap_ci 의 BOOTSTRAP_B 와 같게 둔다.


def _walk(o, path=()):
    """(경로, 칸) 쌍. 칸은 `delta` 를 든 leaf -- §7 의 단위와 같은 정의."""
    if isinstance(o, dict):
        if "delta" in o and not isinstance(o.get("delta"), dict):
            yield (path, o)
            return
        for k, v in o.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _walk(v, path + (str(i),))


def _selects(fam, path: tuple[str, ...]) -> bool:
    """이 family 가 이 칸을 가져가는가.

    `prefix` 는 경로 앞에서, `leaf` / `leaf_exclude` 는 경로 **끝** 에서
    고른다. 끝으로 고르는 선택자가 필요한 이유는 접두사로 가를 수 없는
    파일이 있기 때문이다 -- 2x2 의 조건부 delta 와 interaction 은 같은 행
    안에 나란히 있어서 둘을 나누는 경계가 경로의 마지막 요소다.
    """
    pre = getattr(fam, "prefix", ()) or ()
    if pre and tuple(path[:len(pre)]) != tuple(pre):
        return False
    leaf = getattr(fam, "leaf", ()) or ()
    excl = getattr(fam, "leaf_exclude", ()) or ()
    last = path[-1] if path else ""
    if leaf and last not in leaf:
        return False
    if excl and last in excl:
        return False
    return True


def _evidence(cell: dict) -> list[float] | None:
    """칸의 per-query delta. 없으면 None -- 그 칸은 WY 에 참여할 수 없다."""
    d = cell.get("deltas")
    if isinstance(d, list) and d and all(isinstance(x, (int, float)) for x in d):
        return [float(x) for x in d]
    return None


def _is_contaminated(path: tuple[str, ...], cell: dict) -> bool:
    """R8 오염 칸인가. 판정에서 빼기 위한 것이지 기록에서 빼려는 것이 아니다.

    `contaminated` 는 행 기준 판정을 싣는 새 필드이고, `zero_reason` 과
    `trained_on` 은 그 필드가 생기기 전에 쓰인 행을 위한 것이다 -- 옛 행은
    데이터셋 이름이 경로의 첫 칸과 같은지로 판정한다.
    """
    if "contaminated" in cell:
        return bool(cell["contaminated"])
    if str(cell.get("zero_reason", "")) == "trained-on-this-fold":
        return True
    t = cell.get("trained_on")
    return bool(t) and bool(path) and str(t) == str(path[0])


def _t(deltas: list[float]) -> float:
    """평균 / 표준오차. 0 분산은 0 으로 둔다(차이가 없는 칸)."""
    n = len(deltas)
    if n < 2:
        return 0.0
    sd = st.stdev(deltas)
    if sd == 0.0:
        return 0.0
    return st.fmean(deltas) / (sd / (n ** 0.5))


def westfall_young(cells: dict[str, list[float]], b: int = B,
                   seed: int = 0) -> dict[str, dict]:
    """step-down max-t. 반환: 칸마다 t, 조정 p, 유의 여부.

    같은 리샘플을 모든 칸에 적용하려면 칸들의 길이가 같아야 한다 -- 같은
    (데이터셋, split) 의 칸들만 한 묶음이 될 수 있다. 호출자가 그렇게 묶어
    넘긴다.
    """
    keys = list(cells)
    n = len(next(iter(cells.values())))
    obs = {k: _t(v) for k, v in cells.items()}
    # 귀무 가설 하에서의 분포: 각 칸의 delta 를 중심화한 뒤 리샘플한다.
    centred = {k: [x - st.fmean(v) for x in v] for k, v in cells.items()}
    rng = random.Random(seed)
    # 내림차순으로 세워 step-down 한다.
    order = sorted(keys, key=lambda k: -abs(obs[k]))
    counts = {k: 0 for k in keys}
    for _ in range(b):
        idx = [rng.randrange(n) for _ in range(n)]
        boot = {k: _t([centred[k][i] for i in idx]) for k in keys}
        # step-down: j 번째 칸의 임계값은 자신보다 약한 칸들의 최대값이다.
        run = 0.0
        for k in reversed(order):
            run = max(run, abs(boot[k]))
            if run >= abs(obs[k]):
                counts[k] += 1
    out = {}
    # 단조성 강제: 조정 p 는 순서를 따라 비감소여야 한다.
    prev = 0.0
    for k in order:
        p = (counts[k] + 1) / (b + 1)
        prev = max(prev, p)
        out[k] = {"t": round(obs[k], 4), "p_adj": round(prev, 5),
                  "significant": prev < RL.ALPHA,
                  "direction": "up" if obs[k] > 0 else "down"}
    return out


def _bonferroni(cells: dict[str, list[float]]) -> dict[str, dict]:
    """대조용. 같은 증거에 union bound 를 걸면 얼마나 더 깎이는지 보려고 둔다."""
    from statistics import NormalDist
    nd = NormalDist()
    k = len(cells)
    out = {}
    for name, v in cells.items():
        n = len(v)
        sd = st.stdev(v) if n > 1 else 0.0
        if sd == 0.0:
            out[name] = {"p_adj": 1.0, "significant": False}
            continue
        t = abs(st.fmean(v) / (sd / (n ** 0.5)))
        p = 2 * (1 - nd.cdf(t))
        out[name] = {"p_adj": round(min(1.0, p * k), 5),
                     "significant": p * k < RL.ALPHA}
    return out


def adjudicate(fam: FAM.Family, method: str = "wy") -> dict:
    path = os.path.join(RL.MEASURE_DIR, fam.path)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except OSError:
        return {"family": fam.name, "status": "missing", "path": fam.path}
    # 한 파일이 여러 family 를 담을 수 있다. 이 family 에 속하는 칸만 고른다
    # -- 고르지 않으면 `lever_interactions.json` 의 70 칸이 두 family 에
    # 각각 70 칸으로 세어지고, 같은 증거가 두 번 보정된다.
    cells = [(pth, c) for pth, c in _walk(data) if _selects(fam, pth)]
    measured = len(cells)
    declared = FAM.declared_size(fam)

    # 선언은 **모든 분기**가 들고 나간다. 2026-12-16 이전에는 `adjudicated`
    # 와 `incomplete` 만 `declared` 를 실었고, 나머지 네 분기에서는 계산해
    # 놓고 버렸다 -- 그래서 여덟 family 중 넷의 기록에 선언이 `None` 으로
    # 남았고, 선언이 없는 것과 분기가 버린 것이 똑같아 보였다.
    det = FAM.declared_detail(fam)
    base = {"family": fam.name, "kind": fam.kind, "measured": measured,
            "declared": declared, "declared_unit": det["unit"],
            "declared_from": fam.declared_from}
    if det["unit"] != "cell":
        # delta 칸을 쌓지 않는 family. 선언은 있으나 단위가 달라 칸 수와
        # 비교할 수 없다 -- 비교하지 않는다는 사실을 적는다.
        base["declared_summaries"] = det["size"]

    if fam.kind == "replication":
        return {**base, "status": "not-corrected",
                "why": "재현이다. 같은 가설을 반복한 것이므로 보정하지 않는다. "
                       "sigma 와 재현 횟수로 보고한다.",
                "note": fam.note}
    if fam.kind == "planned":
        # 재현과 다르다. 반복한 것이 아니라 **미리 선언한 대조** 이고, 그
        # 칸들은 무엇도 고르지 않았다. 보정하지 않는 이유가 "같은 실험을
        # 여러 번 했다" 가 아니라 "최댓값을 읽지 않았다" 이므로 사유를 따로
        # 적는다.
        return {**base, "status": "not-corrected-planned",
                "why": "미리 선언한 대조다. 격자를 서술할 뿐 최댓값을 고르지 "
                       "않았으므로 보정하지 않는다. sigma 와 유의 개수로 "
                       "보고한다.",
                "note": fam.note}
    if fam.kind == "mixed":
        return {**base, "status": "unsplit",
                "why": "한 파일에 탐색과 재현이 섞여 있다. 하위 경로로 가르기 "
                       "전까지 판정하지 않는다.",
                "note": fam.note}
    if declared is not None and measured < declared:
        return {**base, "status": "incomplete",
                "why": f"선언된 격자 {declared} 칸 중 {measured} 칸만 "
                       "측정됐다. 적게 재면 보정이 탐색량을 과소평가하므로 "
                       "판정하지 않는다."}
    if declared is not None and measured > declared:
        # 초과도 의심스럽다. 적게 잰 것은 탐색량을 과소평가하지만, 많이 잰
        # 것은 **선언에 없는 칸이 섞였다** 는 뜻이다 -- 같은 조건이 두 키에
        # 들어앉은 중복(`rule_lifts.json` 의 `__haiku55`)이거나, 선언식이
        # 축을 빠뜨린 것(`rerank` 의 168 대 216)이다. 어느 쪽이든 판정하기
        # 전에 사람이 봐야 한다.
        return {**base, "status": "over-declared",
                "why": f"선언된 격자는 {declared} 칸인데 {measured} 칸이 "
                       f"측정돼 있다. 초과 {measured - declared} 칸이 "
                       "중복 기록인지 선언식의 누락인지 가려야 한다."}

    # 오염 칸은 family 에서 **뺀다** -- 주장을 0 으로 만드는 것만으로는
    # 부족하다. 그 칸은 후보 주장이 아니라 오염에 대한 진단이고, WY 의 max-t
    # 분포에 넣으면 암기로 t 가 큰 칸들이 임계값을 밀어올려 **깨끗한 칸을
    # 떨어뜨린다.** 분모(§7 의 cell 수)에서 빠지는 것이 아니라 판정에서만
    # 빠진다: 기록은 남고 진단으로 보고된다.
    dirty = [("/".join(p), c) for p, c in cells if _is_contaminated(p, c)]
    clean = [(p, c) for p, c in cells if not _is_contaminated(p, c)]

    # 증거가 있는 칸만 WY 에 참여할 수 있다.
    with_ev = {"/".join(p): ev for p, c in clean if (ev := _evidence(c))}
    if not with_ev:
        return {**base, "status": "no-evidence", "with_evidence": 0,
                "why": "칸이 per-query delta 를 싣고 있지 않다. WY 는 재측정 "
                       "없이는 불가능하다 -- `measure.py` 를 증거 저장이 켜진 "
                       "채로 다시 돌려야 한다."}

    # 같은 리샘플을 쓰려면 길이가 같아야 한다: 길이별로 묶는다.
    groups: dict[int, dict[str, list[float]]] = {}
    for name, ev in with_ev.items():
        groups.setdefault(len(ev), {})[name] = ev
    rows: dict[str, dict] = {}
    for n, grp in groups.items():
        res = westfall_young(grp) if method == "wy" else _bonferroni(grp)
        for k, v in res.items():
            rows[k] = {**v, "n": n, "k_in_group": len(grp)}
    return {**base, "status": "adjudicated",
            "method": method, "with_evidence": len(with_ev),
            # 판정에서 뺀 칸. 기록에는 남아 있다.
            "excluded_contaminated": len(dirty),
            "contamination_reasons": sorted({
                str(c.get("contamination") or c.get("zero_reason") or "(사유 미기록)")
                for _n, c in dirty}),
            "groups": {str(n): len(g) for n, g in groups.items()},
            "significant": sum(1 for v in rows.values() if v["significant"]),
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", default="")
    ap.add_argument("--method", default="wy", choices=("wy", "bonferroni"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    fams = [f for f in FAM.FAMILIES if not a.family or f.name == a.family]
    if not fams:
        print(f"no such family: {a.family}")
        return 2
    out = {"_generator": "adjudicate.py", "_method": a.method, "families": {}}
    for f in fams:
        r = adjudicate(f, a.method)
        out["families"][f.name] = r
        extra = ""
        if r["status"] == "adjudicated":
            extra = (f" {r['significant']}/{r['with_evidence']} 유의"
                     f" (측정 {r['measured']})")
        elif "measured" in r:
            extra = f" (측정 {r.get('measured')})"
        print(f"  {f.name:22s} {r['status']:14s}{extra}", flush=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"{a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
