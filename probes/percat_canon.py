"""The CANONICAL per-class assembly on train / val / test.

Canonical means `runs.py percat` built it: its `pick()` prefers
`best_config_val.json` over `best_config.json`, so each class's winner was
selected on VAL. An earlier pass here read `best_config.json` and therefore
scored a train-selected assembly -- a different, non-canonical object with
larger numbers. Only three classes have a val-selected config at all
(A2_공공안전, A4_인신권리, A8_탐오뇌물); the other three never produced one, so
`pick()` falls back to their train file, which equals theta_0 except for a
depth that cannot act under `keyword_only`.

Because selection is on VAL, val is the selection fold and carries the
winner's curse; TEST is the only transfer number here.
"""
import sys, os, json, statistics as st
os.environ.setdefault("ALLOW_TEST", "1")
sys.path.insert(0, "/home/yoosun/legal/evolve_legal")
import measurement as RL
from evaluate import load_fold, per_query, weak_config, as_config

ds = "LeCaRDv2"
asm = json.load(open(
    "/home/yoosun/legal/evolve_legal/evolution_percat/LeCaRDv2_assembled.json",
    encoding="utf-8"))
A = weak_config()
B = as_config(asm)
B.per_category_overrides = asm["per_category_overrides"]
print("정본 override:", json.dumps(asm["per_category_overrides"], ensure_ascii=False))

out = {"dataset": ds, "assembly": "runs.py percat (pick -> best_config_val)",
       "selected_on": "val", "overrides": asm["per_category_overrides"],
       "folds": {}}
for split in ("train", "val", "test"):
    index, rows, labels = load_fold(ds, split)
    floor, _ = RL.noise_floor(ds, n=len(rows))
    va = per_query(index, rows, labels, A)
    vb = per_query(index, rows, labels, B)
    d = [y - x for x, y in zip(va, vb)]
    lo, hi = RL.bootstrap_ci(d, alpha=RL.ALPHA)
    mean = st.fmean(d)
    sig = mean > floor and lo > 0
    out["folds"][split] = {"n": len(rows), "floor": round(floor, 5),
        "theta0": round(st.fmean(va), 4), "per_cat": round(st.fmean(vb), 4),
        "delta": round(mean, 5), "ci95": [round(lo, 5), round(hi, 5)],
        "significant": bool(sig)}
    print(f"[{split:5s}] n={len(rows):4d}  floor {floor:.5f}  "
          f"{st.fmean(va):.4f} -> {st.fmean(vb):.4f}  "
          f"delta {mean:+.5f} CI95 [{lo:+.5f},{hi:+.5f}]  "
          f"{'유의' if sig else '유의하지 않음'}", flush=True)
json.dump(out, open("/tmp/claude-1003/s/340046891390/scratchpad/percat_canon.json",
                    "w", encoding="utf-8"), ensure_ascii=False, indent=1)
