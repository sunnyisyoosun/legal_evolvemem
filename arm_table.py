"""대조군 팔 전부를 한 표로 — 깊이 정렬 전/후를 나란히.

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
