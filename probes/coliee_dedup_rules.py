"""Does COLIEE's ADMISSION survive deduplication?

The second half of PAPER §11.8's open item. probes/coliee_dedup.py re-bases
the absolute numbers; this re-runs the admission DECISION -- CI95 lower bound
> 0 AND delta > the fold's noise floor -- for every COLIEE item the paper
reports as admitted, on the deduplicated corpus, against the same base.

Items re-tested (all from measurements/, not retyped here by hand):
  strip_normalize   rule_lifts.json COLIEE, measured from FUSED
  party-strip       lever_interactions.json: enable_entity_swap at
                    weight_semantic 1.0 (theta_0's value, where the gain is)
                    and at 0.3 (where it vanishes) -- the 2x2 of PAPER 9.5

The floor is the thing this probe has to be honest about. `noise_floor()` is
not a fresh sampling procedure: it is built from the median CI95 half-width of
the deltas `measure.py rules` measured ON THE ORIGINAL CORPUS. So the verdicts
below are taken against that RECORDED floor, which is the right comparison for
"would this item still have been admitted", and the dedup side's own CI95
half-widths are reported next to them -- if they are the same size, the floor
does not move and the recorded floor is the right one to keep using; if they
are not, that is itself the finding and the floor needs rebuilding before any
verdict here is final.

  python3 probes/coliee_dedup_rules.py
"""
from __future__ import annotations
import json, os, statistics as st, sys

os.environ.setdefault("FAST_RESCORE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/yoosun/legal/SimpleMem/EvolveMem")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluate as E                                       # noqa: E402
import legal_retriever as L                                # noqa: E402
import measurement as M                                    # noqa: E402
from dataclasses import replace                            # noqa: E402
from coliee_dedup import load_dedup                        # noqa: E402

DS, SPLIT = "COLIEE", "train"
rl = json.load(open("measurements/rule_lifts.json", encoding="utf-8"))[DS]
FUSED = rl["rules"]["strip_normalize"]["measured_from"]
RECORDED = {"strip_normalize": rl["rules"]["strip_normalize"]}

index, ded, rows, labels, new_labels, stats = load_dedup(DS, SPLIT)
print(json.dumps(stats, ensure_ascii=False), flush=True)

rec_floor, floor_src = M.noise_floor(DS, n=len(rows))
print(f"recorded floor {rec_floor:.5f}  ({floor_src})", flush=True)

out = {"_produced_by": "probes/coliee_dedup_rules.py",
       "_question": "PAPER 11.8: does deduplicating COLIEE preserve the "
                    "admitted rules?",
       "_rescore_path": L.rescore_path(), "_split": SPLIT, **stats,
       "_base_fused": FUSED, "_recorded_floor": round(rec_floor, 6),
       "_recorded_floor_source": floor_src, "items": {}}

# -- the items, each (label, base fields, change) ---------------------------
ITEMS = [
    ("strip_normalize", FUSED, {"enable_query_rewrite": True}),
    ("entity_swap@w_sem_1.0", {"fusion_mode": "rrf", "semantic_top_k": 100,
                               "entity_swap_keyword_k": 100},
     {"enable_entity_swap": True}),
    ("entity_swap@w_sem_0.3", {"fusion_mode": "rrf", "semantic_top_k": 100,
                               "entity_swap_keyword_k": 100,
                               "weight_semantic": 0.3},
     {"enable_entity_swap": True}),
]

for label, fields, change in ITEMS:
    base_cfg = replace(E.weak_config(), **fields)
    res = {}
    for arm, idx, lab in (("original", index, labels),
                          ("deduplicated", ded, new_labels)):
        L.reset_semantic_misses()
        m = M.measure_pair(idx, rows, lab, base_cfg, change)
        res[arm] = {"base": round(st.fmean(m["base_scores"]), 6),
                    "delta": round(m["delta"], 6),
                    "ci95": [round(m["ci95"][0], 6), round(m["ci95"][1], 6)],
                    "ci_positive": m["ci95"][0] > 0,
                    "over_recorded_floor": m["delta"] > rec_floor,
                    "admitted_vs_recorded_floor": (m["ci95"][0] > 0
                                                   and m["delta"] > rec_floor),
                    "ci95_halfwidth": round((m["ci95"][1] - m["ci95"][0]) / 2,
                                            6)}
        print(f"  {label:24s} {arm:13s} base {res[arm]['base']:.6f}  "
              f"delta {m['delta']:+.6f}  CI[{m['ci95'][0]:+.6f},"
              f"{m['ci95'][1]:+.6f}]  admitted="
              f"{res[arm]['admitted_vs_recorded_floor']}", flush=True)
    res["delta_shift"] = round(res["deduplicated"]["delta"]
                               - res["original"]["delta"], 6)
    res["verdict_changed"] = (res["original"]["admitted_vs_recorded_floor"]
                              != res["deduplicated"]["admitted_vs_recorded_floor"])
    if label in RECORDED:
        res["recorded_in_measurements"] = {
            k: RECORDED[label][k] for k in ("delta", "ci95", "base")}
    out["items"][label] = res

hw = {arm: round(st.median([out["items"][k][arm]["ci95_halfwidth"]
                            for k in out["items"]]), 6)
      for arm in ("original", "deduplicated")}
out["_ci95_halfwidth_median"] = hw
out["_floor_note"] = (
    f"recorded floor {rec_floor:.5f} was built from original-corpus CI "
    f"half-widths; median half-width here is {hw['original']:.6f} original vs "
    f"{hw['deduplicated']:.6f} deduplicated. If those two agree, the floor "
    f"does not move and the verdicts above stand as written.")
print(json.dumps(hw), flush=True)
json.dump(out, open("results/coliee_dedup_rules.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("-> results/coliee_dedup_rules.json", flush=True)
