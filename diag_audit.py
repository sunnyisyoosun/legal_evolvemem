"""진단 감사 — LLM 이 제안한 것이 실제로 효과가 있었는가.

라운드마다 엔진이 `diagnosis`(모델 출력)와 `improvements`(실제로 적용된
변경 + 엔진의 수락 판정)를 남긴다. 둘을 맞추면 "진단이 맞았는지" 를
셀 수 있다. 판정은 **엔진의 임계값이 아니라 그 데이터셋의 측정된 floor**
로 한다 -- 엔진은 +0.002 상수를 쓰고 그것은 세 데이터셋에서 floor 아래다.

세 가지를 센다:
  제안함       Parameter Suggestions 가 비어 있지 않은 라운드
  적용됨       그 제안이 실제로 config 를 바꾼 라운드(클램프·거절 후)
  floor 초과   그 라운드의 delta 가 floor 를 넘은 라운드
"""
from __future__ import annotations
import glob, json, os, re, statistics as st, sys, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measurement as RL

FLOOR = {}
for ds in ("LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter"):
    try:
        FLOOR[ds] = RL.noise_floor(ds)[0]
    except Exception:                                        # noqa: BLE001
        FLOOR[ds] = 0.0

rows = []
for f in sorted(glob.glob("evolution_final/*/final-5x/*/round_*.json")):
    ds = f.split(os.sep)[1]
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception:                                        # noqa: BLE001
        continue
    dg = str(d.get("diagnosis") or "")
    imp = [str(x) for x in (d.get("improvements") or [])]
    m = re.search(r"Parameter Suggestions:\s*(\{.*?\})", dg, re.S)
    sug = {}
    if m:
        try:
            sug = json.loads(m.group(1))
        except ValueError:
            sug = {"_unparsed": m.group(1)[:80]}
    # 엔진이 기록한 delta
    dm = next((re.search(r"delta=([+-][0-9.]+)", x) for x in imp
               if "delta=" in x), None)
    delta = float(dm.group(1)) if dm else None
    applied = [x for x in imp if "->" in x and "ELITISM" not in x]
    soft = any("ELITISM-SOFT-ACCEPT" in x for x in imp)
    rows.append({"ds": ds, "run": f.split(os.sep)[3],
                 "round": d.get("round"), "sug": sug, "n_sug": len(
                     [k for k in sug if not k.startswith("_")]),
                 "applied": applied, "delta": delta, "soft": soft,
                 "ndcg": d.get("NDCG@30"), "zero": d.get("zero_count")})

print(f"라운드 {len(rows)}개\n")
print(f"{'ds':16s} {'라운드':>5s} {'제안함':>6s} {'적용됨':>6s} "
      f"{'delta 기록':>9s} {'floor 초과':>9s} {'soft-accept':>11s}")
agg = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    a = agg[r["ds"]]
    a["n"] += 1
    a["sug"] += int(r["n_sug"] > 0)
    a["applied"] += int(bool(r["applied"]))
    a["delta"] += int(r["delta"] is not None)
    if r["delta"] is not None and r["delta"] > FLOOR[r["ds"]]:
        a["over"] += 1
    a["soft"] += int(r["soft"])
for ds in ("LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter"):
    a = agg[ds]
    if not a["n"]:
        continue
    print(f"{ds:16s} {a['n']:5d} {a['sug']:6d} {a['applied']:6d} "
          f"{a['delta']:9d} {a['over']:9d} {a['soft']:11d}   "
          f"floor {FLOOR[ds]:.5f}")
tot = collections.Counter()
for ds in agg:
    tot.update(agg[ds])
print(f"\n{'합':16s} {tot['n']:5d} {tot['sug']:6d} {tot['applied']:6d} "
      f"{tot['delta']:9d} {tot['over']:9d} {tot['soft']:11d}")

print("\n=== 가장 많이 제안된 필드")
c = collections.Counter(k for r in rows for k in r["sug"]
                        if not k.startswith("_"))
for k, v in c.most_common(12):
    print(f"  {v:4d}  {k}")

json.dump(rows, open("measurements/diag_audit.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n저장 measurements/diag_audit.json")
