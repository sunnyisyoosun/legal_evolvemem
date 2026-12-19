"""§8 레시피 수용 표를 기계가 만든다 — dev 크기 · dev floor · 수용 · 최고 제안.

왜 스크립트인가. 이 표도 §3 과 같은 상태였다(2026-12-07 감사): `dev
28/106/236/854`, floor `0.01735/0.00536/0.00631/0.00245`, 수용 `0/0/0/2`,
최고 제안 네 값이 **어느 생성기도 만들지 않고** RESULTS.md 산문과
`learn_recipes.py` 의 주석에만 있었다. 원고가 그것을 옮겨 적었다.

재측정이 아니라 **집계**다. 수용 판정은 LLM 호출이 든 실행이고 그 기록이
`measurements/learned_recipes_<ds>.json` 에 후보마다 `measured`(delta · n ·
ci95 · fold)로 남아 있다. 여기서 다시 제안을 받으면 **다른 제안을 받게
되므로** 표가 실행마다 바뀐다 -- 표가 가리켜야 하는 것은 논문이 보고한 그
실행이다. 그래서 이 생성기는 그 기록을 읽어 한 곳에 모으고, floor 만
`measurement.noise_floor` 로 다시 계산한다(그것은 결정적이다).

dev 크기도 기록에서 읽는다(`measured.n`). 분할을 여기서 다시 하면
`split_train` 이 질의 id 해시로 자르는 그 분할과 같아야 하는데, 같은지
확인하는 비용(네 데이터셋 색인 로드)이 그 값을 **그 실행에서** 읽는 것보다
크고, 표가 말하려는 것은 "그 수용이 어느 크기의 fold 에서 일어났나" 다.

산출물: measurements/recipe_admission.json  (게이트 4c21 이 읽는다)
"""
from __future__ import annotations
import json
import os

import measurement as M

DSS = ("LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter")


def main() -> int:
    out = {"_generator": "recipe_admission.py",
           "_source": "measurements/learned_recipes_<ds>.json", "rows": {}}
    print(f"{'ds':16s} {'dev':>5s} {'floor':>8s} {'수용':>5s} "
          f"{'최고 제안':>10s}  후보")
    for ds in DSS:
        p = f"measurements/learned_recipes_{ds}.json"
        if not os.path.isfile(p):
            print(f"{ds:16s} 기록 없음: {p}")
            continue
        d = json.load(open(p, encoding="utf-8"))
        adm, rej = d.get("admitted") or [], d.get("rejected") or []
        rows = adm + rej
        # `invalid_*` 후보는 측정 전에 거절된다(기존 레시피와 같은 필드).
        # 제안 수에는 들어가고 "최고 제안" 에는 들어갈 수 없다.
        meas = [r for r in rows
                if isinstance(r.get("measured"), dict)
                and "delta" in r["measured"]]
        if not meas:
            print(f"{ds:16s} 측정된 후보가 없다")
            continue
        ns = sorted({r["measured"].get("n") for r in meas})
        folds = sorted({str(r["measured"].get("fold")) for r in meas})
        if len(ns) != 1:
            # 경고만 찍고 행을 쓰던 자리다. 그러면 표에는 ns[0] 로 계산된
            # floor 가 들어가고 나머지 후보는 **다른 fold 에서 잰 Δ** 인
            # 채로 같은 칸에 섞인다 -- 2026-12-15 에 실제로 그렇게 됐다
            # (dev n=236 짜리 8 개와 cv n=1148 짜리 8 개가 한 스토어에
            # 쌓였고, 표는 236 의 floor 로 1148 의 Δ 를 판정했다).
            # 섞인 스토어는 행을 만들 수 없다: 쓰지 않고 넘어간다.
            print(f"  !! {ds}: 후보들이 서로 다른 n 에서 측정됐다 {ns} -- "
                  f"한 표에 넣을 수 없다. 이 데이터셋은 건너뛴다 "
                  f"(조건이 다른 런이 한 스토어에 쌓였다면 분리하라)")
            continue
        n_dev = ns[0]
        floor, floor_src = M.noise_floor(ds, n=n_dev)
        best = max(meas, key=lambda r: r["measured"]["delta"])
        out["rows"][ds] = {
            "dev_n": n_dev, "fold": folds[0] if len(folds) == 1 else folds,
            "dev_floor": round(floor, 5), "floor_src": floor_src,
            "n_proposals": len(rows), "n_measured": len(meas),
            "n_invalid": len(rows) - len(meas),
            "n_admitted": len(adm),
            "admitted": [{"name": r["name"],
                          "delta": round(r["measured"]["delta"], 5),
                          "ci95": r["measured"].get("ci95"),
                          "fields": sorted(r.get("proposal") or {})}
                         for r in adm],
            "best_proposal": {"name": best["name"],
                              "delta": round(best["measured"]["delta"], 5),
                              "ci95": best["measured"].get("ci95"),
                              "admitted": best in adm},
        }
        e = out["rows"][ds]
        print(f"{ds:16s} {n_dev:5d} {floor:8.5f} {len(adm):5d} "
              f"{e['best_proposal']['delta']:+10.4f}  "
              f"{e['n_measured']}/{e['n_proposals']} "
              f"({e['best_proposal']['name']})")

    # §8 의 주장: 수용된 둘보다 큰 제안이 거절된 데이터셋이 있다.
    adm_deltas = [a["delta"] for e in out["rows"].values()
                  for a in e["admitted"]]
    if adm_deltas:
        worst_admitted = min(adm_deltas)
        bigger = {ds: e["best_proposal"]["delta"]
                  for ds, e in out["rows"].items()
                  if not e["n_admitted"]
                  and e["best_proposal"]["delta"] > worst_admitted}
        out["rejected_bigger_than_admitted"] = bigger
        out["smallest_admitted_delta"] = worst_admitted
        print(f"\n수용된 것 중 최소 {worst_admitted:+.4f}, 그보다 큰데 "
              f"거절된 데이터셋: "
              f"{ {k: f'{v:+.4f}' for k, v in bigger.items()} }")

    os.makedirs("measurements", exist_ok=True)
    p = "measurements/recipe_admission.json"
    json.dump(out, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n저장 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
