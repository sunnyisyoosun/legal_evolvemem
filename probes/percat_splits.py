"""The per-class assembly on train / val / test.

The winners were chosen on TRAIN, so train is an oracle by construction and
val/test are the transfer numbers -- the same three-fold reading
`report_final` applies to a loop run, for the same reason: mixing them
overstates the result.

The assembly is rebuilt from each class's best_config.json (see
percat_score.py for why not the stored LeCaRDv2_assembled.json).
"""
import argparse, sys, os, json, statistics as st
from dataclasses import replace
os.environ.setdefault("ALLOW_TEST", "1")      # scored once, at the end
sys.path.insert(0, "/home/yoosun/legal/evolve_legal")
import measurement as RL
from evaluate import load_fold, per_query, weak_config

# runs.py already owns this mapping (runs.py:450) and `runs.py percat` keys
# the override map with it. A second copy here was a second definition of the
# experimental condition; importing it means the probe and the assembler can
# never disagree about which category a class is.
from runs import class_to_category, percat_dirs                 # noqa: E402

FIELDS = ("semantic_top_k", "keyword_top_k", "structured_top_k",
          "fusion_mode", "weight_semantic", "weight_keyword",
          "weight_structured", "enable_entity_swap", "entity_swap_keyword_k",
          "enable_chapter_filter", "mmr_diversity_weight")
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="LeCaRDv2")
# COLIEE's corpus was replaced by the deduplicated one (PAPER 9.6), so its
# per-class runs were redone in a SEPARATE TREE rather than beside the
# originals: one tree is one corpus, and the output filename below carries
# the tree's name so two corpora's answers cannot be mistaken for each other.
ap.add_argument("--root", default="/home/yoosun/legal/evolve_legal/evolution_percat",
                help="the tree of per-class runs to read (one corpus per tree)")
ap.add_argument("--admit", action="store_true",
                help="keep a class's override only if it clears THIS "
                     "project's bar on that class's own train queries "
                     "(paired CI95>0 and delta > the class-n floor). "
                     "Without it every class whose best_config differs from "
                     "theta_0 is kept, which is an argmax over per-class "
                     "runs and carries the selection bias that goes with it.")
ap.add_argument("--out", default="")
a = ap.parse_args()
ds = a.dataset
t0 = weak_config()
NUM = {k: str(v) for k, v in class_to_category(ds).items()}
base_vals = {f: getattr(t0, f, None) for f in FIELDS}

# A tree can hold runs measured on a corpus the repo no longer has mounted.
# COLIEE's corpus was replaced by the de-duplicated one (PAPER 9.6), so
# re-auditing the ORIGINAL tree now scores configs chosen on 5452 documents
# against 4947 -- a number that is neither the old cell nor the new one, and
# nothing on disk said so. The marker file is the tree's own claim about
# which corpus it was run on; mismatch is announced, loudly, and never
# silently averaged into a result.
_marker = f"{a.root.rstrip('/')}/{ds}/CORPUS.txt"
if os.path.exists(_marker):
    _claim = open(_marker, encoding="utf-8").read().strip().splitlines()[0]
    _now = len(json.load(open(f"corpus/{ds}_cases.json", encoding="utf-8")))
    _want = "".join(c for c in _claim.split()[0] if c.isdigit())
    if _want and int(_want) != _now:
        print(f"!! CORPUS MISMATCH: {a.root}/{ds} was run on {_claim}, but "
              f"corpus/{ds}_cases.json now holds {_now} documents. Every "
              f"number below scores an OLD config against a NEW corpus -- it "
              f"reproduces neither cell. See {_marker}.", flush=True)
    else:
        print(f"corpus: {_claim} ({_now} on disk)", flush=True)

ov = {}
skipped = []
n_dirs = 0
# The tree is {root}/{dataset}/{class}/{run_id}. `percat_dirs` resolves the
# run folder under either depth and REFUSES the old class-first layout out
# loud -- reading only one depth skipped every new run WITHOUT SAYING SO,
# which is indistinguishable from "that class has no override", the exact
# failure that made LEGAR look like it had been measured at 0.
for cls, run_dir in percat_dirs(a.root, ds):
    n_dirs += 1
    bc = os.path.join(run_dir, "best_config.json")
    if not os.path.exists(bc):
        skipped.append(cls)                  # named below, never silent
        continue
    cfg = (json.load(open(bc, encoding="utf-8")).get("config")
           or json.load(open(bc, encoding="utf-8")))
    diff = {f: cfg[f] for f in FIELDS if f in cfg and cfg[f] != base_vals.get(f)}
    if diff:
        ov[NUM[cls]] = diff
if skipped:
    print(f"no best_config.json (run never finished): {sorted(skipped)}")
print(f"classes: {n_dirs} on disk, {n_dirs - len(skipped)} finished, "
      f"{len(ov)} with a non-theta_0 diff")
print("override (before any bar):", json.dumps(ov, ensure_ascii=False))

# -- the admission bar, inside each class, on TRAIN --------------------------
rejected = {}
if a.admit:
    idx_tr, rows_tr, lab_tr = load_fold(ds, "train")
    for cat, diff in list(ov.items()):
        sub = [r for r in rows_tr if str(r.get("category")) == cat]
        if not sub:
            rejected[cat] = "no train queries"
            del ov[cat]
            continue
        floor_c, _ = RL.noise_floor(ds, n=len(sub))
        va_c = per_query(idx_tr, sub, lab_tr, t0)
        vb_c = per_query(idx_tr, sub, lab_tr, replace(t0, **diff))
        dd = [y - x for x, y in zip(va_c, vb_c)]
        lo_c, hi_c = RL.bootstrap_ci(dd, alpha=RL.ALPHA)
        m_c = st.fmean(dd)
        ok = lo_c > 0 and m_c > floor_c
        print(f"  class {cat}: n={len(sub):4d} floor={floor_c:.5f} "
              f"delta={m_c:+.5f} CI95[{lo_c:+.5f},{hi_c:+.5f}] "
              f"-> {'KEPT' if ok else 'REJECTED'}", flush=True)
        if not ok:
            rejected[cat] = {"n": len(sub), "floor": round(floor_c, 5),
                             "delta": round(m_c, 5),
                             "ci95": [round(lo_c, 5), round(hi_c, 5)]}
            del ov[cat]
    del idx_tr, rows_tr, lab_tr
    print("override (after the bar):", json.dumps(ov, ensure_ascii=False))

out = {"dataset": ds, "overrides": ov, "admission_bar": bool(a.admit),
       "rejected_by_bar": rejected, "selected_on": "train",
       "note": ("winners chosen on train, so train is an oracle; val/test "
                "are the transfer numbers"),
       "assembly_source": "per-class best_config.json on disk, NOT "
                          "evolution_percat/LeCaRDv2_assembled.json",
       "folds": {}}
A = t0
B = replace(t0, per_category_overrides=ov)
for split in ("train", "val", "test"):
    index, rows, labels = load_fold(ds, split)
    floor, _ = RL.noise_floor(ds, n=len(rows))
    va = per_query(index, rows, labels, A)
    vb = per_query(index, rows, labels, B)
    d = [y - x for x, y in zip(va, vb)]
    lo, hi = RL.bootstrap_ci(d, alpha=RL.ALPHA)
    mean = st.fmean(d)
    sig = mean > floor and lo > 0
    cov = sum(1 for r in rows if str(r.get("category")) in ov)
    # (2) the ACTED-UPON slice. The all-query mean is effect x coverage: a
    # class with no override contributes a hard zero and drags the mean toward
    # the floor, which is what made this result read as "a small uniform gain"
    # rather than "a large gain on a small slice, or none".
    acted = [y - x for r, x, y in zip(rows, va, vb)
             if str(r.get("category")) in ov]
    out["folds"][split] = {
        "n": len(rows), "covered": cov, "floor": round(floor, 5),
        "theta0": round(st.fmean(va), 4), "per_cat": round(st.fmean(vb), 4),
        "delta": round(mean, 5), "ci95": [round(lo, 5), round(hi, 5)],
        "significant": bool(sig)}
    if acted:
        lo_a, hi_a = RL.bootstrap_ci(acted, alpha=RL.ALPHA)
        fl_a, _ = RL.noise_floor(ds, n=len(acted))
        m_a = st.fmean(acted)
        out["folds"][split]["acted_upon"] = {
            "n": len(acted), "delta": round(m_a, 5),
            "ci95": [round(lo_a, 5), round(hi_a, 5)],
            "floor": round(fl_a, 5),
            "significant": bool(m_a > fl_a and lo_a > 0)}
        print(f"        acted-upon {len(acted):4d}: {m_a:+.5f} "
              f"CI95[{lo_a:+.5f},{hi_a:+.5f}] floor {fl_a:.5f} "
              f"{'유의' if m_a > fl_a and lo_a > 0 else '유의하지 않음'}",
              flush=True)
    print(f"[{split:5s}] n={len(rows):4d} (override {cov})  floor {floor:.5f}  "
          f"theta_0 {st.fmean(va):.4f} -> {st.fmean(vb):.4f}  "
          f"delta {mean:+.5f} CI95 [{lo:+.5f},{hi:+.5f}]  "
          f"{'유의' if sig else '유의하지 않음'}", flush=True)
# Written into the project, not a session scratchpad: a scratchpad is cleared
# on reboot and nobody but the running agent can read it.
_tag = ("" if a.root.rstrip("/").endswith("evolution_percat")
        else "_" + os.path.basename(a.root.rstrip("/")).replace(
            "evolution_percat_", ""))
path = a.out or (f"results/percat_splits_{ds}{_tag}"
                 f"{'_admit' if a.admit else ''}.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("->", path, flush=True)
