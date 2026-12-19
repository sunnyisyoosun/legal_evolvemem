"""대조군 팔 전부를 한 표로 — 깊이 정렬 전/후, 그리고 `is_bool_field`
수정 전/후를 나란히.

왜 스크립트인가. §0b 를 손으로 옮겨 적으면 숫자 하나가 틀려도 아무도
모른다. 그리고 2026-12-05 에 실제로 틀렸다: `n_significant` 는
`sep`(CI95 하한 > 0) **AND** `over_floor` 인데 재계산할 때 `over_floor` 만
세어 COLIEE·LEGAR 칸이 어긋났다. 정의를 `report_final` 과 한 곳에 묶는다.

산출물:
  measurements/control_arms.json   기계가 읽는 것
  measurements/control_arms.md     §0b 에 그대로 붙일 표
"""
from __future__ import annotations
import json
import os
import statistics as st

DSS = ("LeCaRDv2", "COLIEE", "LEGAR_stricter", "LeCaRD")
# (라벨, 사람이 읽는 이름, 깊이 범위)
ARMS = (
    ("final-5x",        "루프",             "(0,200)"),
    ("random-5x",       "무작위",           "(0,2000)"),
    ("tpecap-5x",       "TPE (cap)",        "(0,2000)"),
    ("tpe-5x",          "TPE (cap 없음)",   "(0,2000)"),
    ("randalign-5x",    "무작위 ▸정렬",     "(0,200)"),
    ("tpecapalign-5x",  "TPE (cap) ▸정렬",  "(0,200)"),
    ("tpealign-5x",     "TPE (cap 없음) ▸정렬", "(0,200)"),
    # 2026-12-10: `measurement.is_bool_field` 수정 뒤 같은 여섯 팔을 다시
    # 돌린 것. 수정 전에는 `_FIELD_TYPE.get(field) is bool` 이 annotation 의
    # SOURCE TEXT('bool') 와 비교돼 한 번도 참이 되지 않았고, 불리언 14 개가
    # 대조군에게만 도달 불가였다(루프는 LLM 이 제안할 수 있었다). 위 여섯 줄은
    # 그 상태의 기록이므로 현재 코드에서 재현되지 않는다. 지우지 않고
    # **나란히** 싣는다 -- 어느 쪽도 틀린 측정이 아니라 서로 다른 조건이고,
    # 바뀐 것은 대조군의 탐색 공간이지 루프가 아니다.
    ("random-bf",       "무작위 ▸bool",     "(0,2000)"),
    ("tpecap-bf",       "TPE (cap) ▸bool",  "(0,2000)"),
    ("tpe-bf",          "TPE (cap 없음) ▸bool", "(0,2000)"),
    ("randalign-bf",    "무작위 ▸정렬▸bool", "(0,200)"),
    ("tpecapalign-bf",  "TPE (cap) ▸정렬▸bool", "(0,200)"),
    ("tpealign-bf",     "TPE (cap 없음) ▸정렬▸bool", "(0,200)"),
    # 2026-12-15: COLIEE 만. 코퍼스를 중복 제거본으로 교체한 뒤(5452 -> 4947,
    # PAPER 9.6) 같은 네 팔을 다시 돌린 것이다. 다른 세 데이터셋에는 이 라벨이
    # 없고, `cell()` 이 파일 없음을 None 으로 돌려주므로 빈 줄이 된다.
    #
    # 위 열두 줄과 **다른 코퍼스**라는 점이 중요하다. 그래서 라벨을 새로 팠다 --
    # `randalign-bf` 에 이어 붙였다면 `arm.sh` 가 원본 코퍼스 시드 다섯 개를
    # "완료" 로 보고 아무것도 돌리지 않았거나, 돌린 것을 원본 결과와 함께
    # 채점했을 것이다. 라벨 하나에 코퍼스 하나.
    #
    # 불리언 수정 전 조건(`*align-5x`) 의 중복 제거 대응은 **없다**. 그 결함은
    # 코드에서 고쳐졌으므로 재현하려면 버그를 되살려야 하고, 그것은 측정이
    # 아니라 연출이다.
    ("dedup-5x",        "루프 ▸중복제거",   "(0,200)"),
    ("randdedup-5x",    "무작위 ▸중복제거", "(0,200)"),
    ("tpecapdedup-5x",  "TPE (cap) ▸중복제거", "(0,200)"),
    ("tpededup-5x",     "TPE (cap 없음) ▸중복제거", "(0,200)"),
)
DEPTH = ("semantic_top_k", "keyword_top_k", "structured_top_k",
         "entity_swap_keyword_k")


def cell(ds: str, lab: str) -> dict | None:
    p = f"evolution_final/{ds}/{lab}/select_cv.json"
    if not os.path.exists(p):
        return None
    try:
        d = json.load(open(p, encoding="utf-8"))[ds]
    except (ValueError, KeyError):
        return None
    reps = d.get("replicates") or []
    if not reps:
        return None
    n = len(reps)
    out: dict = {"n": n, "floor": d.get("floor_scaled", {}),
                 "theta0": d.get("theta0", {}),
                 "accepted": sum(1 for r in reps if r.get("selected"))}
    for k in ("train", "val", "test"):
        v = [r[k]["delta"] if r.get("selected") else 0.0 for r in reps]
        # report_final.py:128 과 같은 정의. 둘 중 하나만 세면 틀린다.
        sig = sum(1 for r in reps if r.get("selected")
                  and r[k]["sep"] and r[k]["over_floor"])
        out[k] = {"mean": round(st.mean(v), 4),
                  "sigma": round(st.stdev(v) if n > 1 else 0.0, 4),
                  "n_significant": sig}
    # 루프의 우리 밖을 고른 반복 수 — 비대칭이 쓰였는지의 증거
    out["outside_loop_cage"] = sum(
        1 for r in reps
        if any(k in DEPTH and isinstance(v, (int, float)) and v > 200
               for k, v in (r.get("config") or {}).items()))
    return out


def main() -> None:
    data = {ds: {lab: cell(ds, lab) for lab, _, _ in ARMS} for ds in DSS}
    os.makedirs("measurements", exist_ok=True)
    with open("measurements/control_arms.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)

    L: list[str] = []
    add = L.append
    add("# 대조군 팔 — 자동 생성 (`python3 arm_table.py`)\n")
    add("유의 = CI95 하한 > 0 **그리고** 그 fold 의 n 으로 보정한 floor 초과")
    add("(`report_final.py:128` 과 같은 정의). 미채택 반복은 Δ=0 으로 센다.\n")
    add("`▸bool` 은 `measurement.is_bool_field` 수정(2026-12-10) **뒤** 다시 돌린")
    add("같은 팔이다. 수정 전에는 불리언 14 개가 대조군의 탐색 공간 밖에 있었다.")
    add("두 조건을 **나란히** 싣는다 -- 바뀐 것은 대조군의 공간이고 루프는 그대로다.\n")
    for ds in DSS:
        fl = next((c["floor"].get("test") for c in data[ds].values() if c), None)
        add(f"\n## {ds} (test floor {fl})\n")
        add("| 팔 | 깊이 범위 | 반복 | 채택 | train Δ | test Δ | σ(test) | 우리 밖 선택 |")
        add("|---|---|---|---|---|---|---|---|")
        for lab, nice, rng in ARMS:
            c = data[ds].get(lab)
            if not c:
                continue
            add(f"| {nice} | {rng} | {c['n']} | {c['accepted']} | "
                f"{c['train']['mean']:+.4f} ({c['train']['n_significant']}/{c['n']}) | "
                f"**{c['test']['mean']:+.4f}** ({c['test']['n_significant']}/{c['n']}) | "
                f"{c['test']['sigma']:.4f} | {c['outside_loop_cage']}/{c['n']} |")
        loop = data[ds].get("final-5x")
        if loop:
            for tag, labs in (("정렬 전", ("random-5x", "tpecap-5x", "tpe-5x")),
                              ("정렬 후", ("randalign-5x", "tpecapalign-5x",
                                           "tpealign-5x"))):
                got = [(data[ds][x]["test"]["mean"], x) for x in labs
                       if data[ds].get(x)]
                if not got:
                    continue
                best, who = max(got)
                gap = loop["test"]["mean"] - best
                f_ = (loop["floor"] or {}).get("test") or 0
                add(f"\n- **{tag} 최고 대조군**: `{who}` {best:+.4f} → "
                    f"루프와의 차이 **{gap:+.4f}**"
                    + (f" = floor 의 {gap / f_:.1f} 배" if f_ else ""))
    with open("measurements/control_arms.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
