"""Which selection rule should we use? Judged on train and val ONLY.

The rule cannot be chosen by test performance -- that would be selecting on
the held-out fold, the contamination this project spent two days building
gates against. So the comparison uses what selection is allowed to see:

  val sep       of the five replicates, how many picked a config whose val
                difference from theta_0 has a CI lower bound above zero.
                A rule that usually picks an unresolvable config is choosing
                noise.
  rounds        which round index each replicate landed on. A rule that
                drifts to late rounds is accumulating config changes that
                val could not distinguish.
  agreement     do the five replicates pick the same config? Five runs of
                the same loop on the same data should, if the signal is real.
  val sigma     spread of the chosen configs' val delta across replicates.

Test is not read here.
"""
from __future__ import annotations
import glob, json, os, statistics as st, sys
os.environ.setdefault("ALLOW_TEST", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace                                   # noqa: E402
import evaluate as E, measurement as M                            # noqa: E402
from evolvemem.multi_retriever import RetrievalConfig              # noqa: E402
from report_final import as_config, round_configs                  # noqa: E402

DS = sys.argv[1:] or ["LeCaRDv2", "COLIEE", "LEGAR_stricter"]
for ds in DS:
    runs = sorted(glob.glob(f"evolution_final/{ds}/final-5x/*/"))
    if not runs:
        print(f"[{ds}] 런 없음"); continue
    tr_f = E.load_fold(ds, "train"); va_f = E.load_fold(ds, "val")
    t0 = E.weak_config()
    b_tr = E.per_query(*tr_f, t0); b_va = E.per_query(*va_f, t0)
    m_tr, m_va = st.fmean(b_tr), st.fmean(b_va)
    floor_va = M.noise_floor(ds, n=len(va_f[1]))[0]
    print(f"\n[{ds}]  val n={len(va_f[1])}  floor {floor_va:.5f}", flush=True)

    per_run = []
    for rd in runs:
        ok = []
        for name, cfg in round_configs(rd):
            tr = st.fmean(E.per_query(*tr_f, cfg))
            vaq = E.per_query(*va_f, cfg)
            va = st.fmean(vaq)
            if tr > m_tr and va > m_va:
                lo, _ = M.bootstrap_ci([x - y for x, y in zip(vaq, b_va)])
                ok.append((name, tr, va, lo, cfg))
        per_run.append(ok)

    for rule in ("maxval", "earliest", "meantv"):
        picks = []
        for ok in per_run:
            if not ok:
                picks.append(None); continue
            if rule == "maxval":
                picks.append(max(ok, key=lambda r: r[2]))
            elif rule == "meantv":
                picks.append(max(ok, key=lambda r: (r[1] + r[2]) / 2))
            else:
                top = max(r[2] for r in ok)
                near = [r for r in ok if top - r[2] <= floor_va]
                picks.append(near[0])
        got = [p for p in picks if p]
        if not got:
            print(f"  {rule:9s} 선택 0/{len(per_run)}"); continue
        sep = sum(1 for p in got if p[3] > 0)
        rounds = [int(p[0].split("_")[1]) for p in got]
        cfgs = {json.dumps({k: v for k, v in p[4].__dict__.items()
                            if v != getattr(t0, k, None)}, sort_keys=True)
                for p in got}
        vd = [p[2] - m_va for p in got]
        print(f"  {rule:9s} val 분리 {sep}/{len(got)}  라운드 {sorted(rounds)}"
              f"  서로 다른 설정 {len(cfgs)}/{len(got)}"
              f"  val Δ {st.fmean(vd):+.4f} σ {(st.stdev(vd) if len(vd)>1 else 0):.4f}",
              flush=True)
