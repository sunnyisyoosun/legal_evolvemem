"""Final table: train / val / test for every replicate, per dataset.

Three folds because they answer three different questions and mixing them
overstates the result.

  train  what the loop achieved WHERE IT OPTIMISED. An upper bound, and the
         number comparable to a baseline that was tuned in-fold.
  val    the fold the winner was chosen on. Carries the winner's curse: a
         ranking, not a measured gain.
  test   held out. Scored ONCE per selected config, and selection never saw
         it, so this is the only transfer number.

Selection follows `runs.py select`: among rounds that beat theta_0 on BOTH
train and val, take the highest val; if none does, keep theta_0. Each
replicate is selected separately, so test gets a distribution rather than a
single number -- sigma across replicates was +-0.0027 on LeCaRDv2 and the
one-run difference we nearly reported as an effect was smaller than that.
"""
from __future__ import annotations
import argparse, glob, json, os, statistics as st, sys

os.environ.setdefault("ALLOW_TEST", "1")      # scoring, once, at the end

# The CANONICAL re-scoring path (2026-12-14): query-token memoisation plus
# the GPU semantic path. On 120 LeCaRDv2 train queries the mean is identical
# to eight decimals (0.45438933 both ways) and the pass is 2.93x faster
# (35.1s -> 12.0s). The old claim that it "changes nothing" is FALSE in
# general: on COLIEE the two paths differ on 73/1148 train queries, fast
# 0.237801 vs slow 0.235829 -- see measurements/path_equivalence.json. Fast
# is the canonical path, so this is not a correction to apply but a number
# to quote; any score produced with FAST_RESCORE=0 is off-path. The token cache is the larger half, because
# `keyword_search` runs twice per query (the keyword view and the
# entity-swap view) and re-tokenises the same strings every round.
#
# Set here rather than in the module default, so the evolution runs -- which
# re-read `legal_retriever` in every new replicate process -- keep the path
# that produced `measurements/`.
os.environ.setdefault("FAST_RESCORE", "1")
os.environ.setdefault("SEMANTIC_DEVICE", "cuda:1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataclasses import replace                                  # noqa: E402
import evaluate as E                                             # noqa: E402
import measurement as M                                          # noqa: E402
import legal_retriever as L                                     # noqa: E402
from evolvemem.multi_retriever import RetrievalConfig             # noqa: E402

FIELDS = E.FIELDS
# Re-exported, not redefined: `compare_rules` imports `as_config` from here.
as_config = E.as_config


def round_configs(run_dir: str) -> list[tuple[str, RetrievalConfig]]:
    """(round name, config) for every round file, newest-last by NAME.

    Not `runs.round_configs`, which shares this name only -- see
    `evaluate.as_config`. This one reads `config_scored` first: that is the
    config whose numbers the round reported, and it is what the final table
    must re-score.
    """
    out = []
    for f in sorted(glob.glob(f"{run_dir}/round_*.json")):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        cfg = d.get("config_scored") or d.get("config") or {}
        if cfg:
            out.append((os.path.basename(f).replace(".json", ""), as_config(cfg)))
    return out


def provenance(ds: str, run_dirs: list[str]) -> dict:
    """Which models produced these numbers.

    Two different roles, and the table was silent about both. The DIAGNOSIS
    model is the loop's head -- it proposes the config each round, so it is
    the subject of the experiment. The rewrite WRITER produced a cached
    input: the rule's effect is the effect of that instruction as executed
    by that writer, which is why swapping it moved COLIEE from refused to
    admitted. A result that does not name them cannot be repeated.
    """
    out = {"diagnosis_model": None, "base_url": None,
           "rewrite_stamp": None, "rewrite_writer": None,
           "rewrite_prompt_digest": None}
    for rd in run_dirs:
        f = os.path.join(rd, "config.yaml")
        if not os.path.exists(f):
            continue
        txt = open(f, encoding="utf-8").read()
        for line in txt.splitlines():
            t = line.strip()
            if t.startswith("model:") and not out["diagnosis_model"]:
                out["diagnosis_model"] = t.split(":", 1)[1].strip().strip('"\'')
            if t.startswith("base_url:") and not out["base_url"]:
                out["base_url"] = t.split(":", 1)[1].strip().strip('"\'')
        break
    try:
        import legal_retriever as _L
        with open(f"{_L.REWRITE_DIR}/{ds}.stamp", encoding="utf-8") as fh:
            st_ = fh.read().strip()
        parts = st_.split("|")
        out["rewrite_stamp"] = st_
        out["rewrite_prompt_digest"] = parts[2] if len(parts) > 2 else None
        out["rewrite_writer"] = parts[3] if len(parts) > 3 else None
    except OSError:
        pass
    return out


def replicate_distribution(rows: list[dict]) -> dict:
    """Per-fold mean, sigma, range and significance count over replicates.

    A replicate that admitted nothing has delta 0, not a missing
    observation: keeping theta_0 IS that replicate's outcome. The first
    version averaged over `[r for r in rows if r["selected"]]`, which
    answers "how much does the loop gain WHEN IT FINDS SOMETHING" --
    survivor bias -- and shrank the denominator of the significance count,
    so the ratio improved as more replicates failed. The cv rule makes this
    worse, not better: it is a stricter filter, so it returns None more
    often.

    Module scope so verify.py's gate 4c14 can exercise it rather than read
    it. `admitted` is reported alongside the mean because the two answer
    different questions and a paper needs both.
    """
    out = {"replicates": len(rows),
           "admitted": sum(1 for r in rows if r.get("selected"))}
    for s in ("train", "val", "test"):
        v = [(r[s]["delta"] if r.get("selected") else 0.0) for r in rows]
        if not v:
            continue
        out[s] = {
            "mean": st.fmean(v),
            "sigma": st.stdev(v) if len(v) > 1 else 0.0,
            "min": min(v), "max": max(v),
            "n_significant": sum(1 for r in rows if r.get("selected")
                                 and r[s]["sep"] and r[s]["over_floor"]),
        }
    return out


def _merge_write(path: str, rows: dict) -> None:
    """Re-read, then update, then write. Writing `rows` whole replaced
    the file: a run with `--datasets LeCaRDv2` deleted LeCaRD's entry,
    which had taken 40 minutes to produce. Module scope so verify.py's
    gate 4c11 can exercise it rather than read it."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    on_disk = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                on_disk = json.load(f)
        except (OSError, ValueError):
            on_disk = {}
    on_disk.update(rows)
    json.dump(on_disk, open(path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n저장 {path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="evolution_final")
    ap.add_argument("--label", default="final-5x")
    ap.add_argument("--datasets", nargs="+",
                    default=["LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter"])
    ap.add_argument("--out", default=None,
                    help="one combined file. Default: no combined "
                         "file -- each dataset's row is written "
                         "next to the run it describes, at "
                         "<dir>/<ds>/<label>/select_<rule>.json, so "
                         "the record cannot drift from the rounds "
                         "it read.")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--cv-min-positive", type=int, default=4,
                    help="how many CV folds must improve on theta_0")
    ap.add_argument("--select-rule", default="cv",
                    choices=("cv", "maxval", "earliest", "meantv"),
                    help="maxval: highest val among rounds beating theta_0 on "
                         "both folds (runs.py's rule). earliest: the FIRST "
                         "such round within one floor of the best val -- a "
                         "simplicity prior that stops val noise choosing. "
                         "meantv: highest mean of train and val. "
                         "cv (default): selection moves INSIDE train, "
                         "cross-validated; val is never consulted.")
    a = ap.parse_args()

    # The provenance has to say which scoring path produced the table.
    # It used to read the env var directly -- `os.environ.get("FAST_RESCORE")
    # == "1"` -- but legal_retriever DEFAULTS the flag to "1", so an unset
    # environment ran the fast path and got stamped "cpu". Ask the retriever
    # which path it is actually on, and use its own vocabulary
    # ("fast"/"slow"), so the stamp cannot contradict the number.
    fast = L.rescore_path() == "fast"
    print(f"재채점 경로: {'FAST (토큰 캐시 + GPU semantic)' if fast else 'CPU 기본'}"
          + (f", device {os.environ.get('SEMANTIC_DEVICE')}" if fast else ""),
          flush=True)
    report = {"_select_rule": a.select_rule,
              "_rescore_path": L.rescore_path(),
              "_canonical_rescore_path": L.CANONICAL_RESCORE_PATH,
              "_rescore_note": ("질의 토큰 메모이즈 + GPU semantic. LeCaRDv2 "
                                "train 120질의에서 평균이 소수 8자리까지 "
                                "동일하고(0.45438933) 2.93배 빠르다. 진화 "
                                "런은 이 경로를 쓰지 않는다" if fast
                                else "numpy semantic, 캐시 없음. "
                                "정규 경로가 아니다")}
    for ds in a.datasets:
        runs = sorted(glob.glob(f"{a.dir}/{ds}/{a.label}/*/"))
        if not runs:
            print(f"[{ds}] no runs under {a.dir}/{ds}/{a.label}", flush=True)
            continue
        folds = {}
        for split in ("train", "val", "test"):
            folds[split] = E.load_fold(ds, split)
        prov = provenance(ds, runs)
        print(f"\n  진단 모델   {prov['diagnosis_model']}  ({prov['base_url']})")
        print(f"  재작성 작성자 {prov['rewrite_writer']}  "
              f"프롬프트 {prov['rewrite_prompt_digest']}")
        t0 = E.weak_config()
        base = {s: E.per_query(*folds[s], t0) for s in folds}
        floor = {s: M.noise_floor(ds, n=len(folds[s][1]))[0] for s in folds}
        print(f"\n[{ds}]  theta_0  "
              + "  ".join(f"{s} {st.fmean(base[s]):.4f} (n={len(folds[s][1])})"
                          for s in ("train", "val", "test")), flush=True)
        print(f"  floor (n 보정)  "
              + "  ".join(f"{s} {floor[s]:.5f}" for s in folds), flush=True)

        rows = []
        for rd in runs:
            cands = round_configs(rd)
            if not cands:
                continue
            # Select on val, requiring both folds to improve -- runs.py's rule.
            # Every round that clears theta_0 on BOTH folds, in round order.
            # Which of them to take is the rule under test.
            #
            # `maxval` is what runs.py does, and on a small val it maximises
            # NOISE: COLIEE's val is 127 queries with a floor of 0.0086, and
            # its five replicates averaged +0.0147 on val with 0/5 separated
            # from theta_0 -- the quantity being maximised is not resolvable.
            # `earliest` takes the first round within one val floor of the
            # best: when several rounds are indistinguishable on val, prefer
            # the one that changed fewer things, because later rounds carry
            # more config drift for the same measured val.
            # `cv`: selection happens inside train and val is never read.
            #
            # The reason is arithmetic. Selection must resolve 0.005-0.02
            # between rounds, and this benchmark's val folds have floors of
            # 0.0069 (n=64), 0.0086 (n=127), 0.0035 (n=414) and 0.0325
            # (n=8) -- three of four cannot resolve what they are asked to
            # rank. The consequences are in the numbers: COLIEE's five
            # replicates averaged +0.0147 on val with 0/5 separated from
            # theta_0, and its test sigma (0.0081) came out the size of its
            # own effect (+0.0094) -- five runs chose five different things.
            # LEGAR kept 42% of its train gain.
            #
            # Splitting train resolves better than val does (115 per fold on
            # LeCaRDv2 against val's 64; 845 on LEGAR against 414) and costs
            # no extra scoring: the per-query train vector is already
            # computed for every round, so the folds are a partition of
            # numbers we already hold.
            #
            # val's job becomes what a three-way split is for -- the fold
            # one may read REPEATEDLY while the method is still changing.
            # test stays the fold read once.
            ok_rounds = []
            if a.select_rule == "cv":
                for name, cfg in cands:
                    trq = E.per_query(*folds["train"], cfg)
                    dq = [x - y for x, y in zip(trq, base["train"])]
                    lo, _hi = M.bootstrap_ci(dq)
                    # One implementation, shared with recipe admission
                    # (`measurement.cv_consistent`). The shuffle, the
                    # partition and the count were written twice, and two
                    # copies of a selection rule are two chances for the
                    # fold boundaries to differ between the thing that
                    # admits a card and the thing that picks a round.
                    cv_ok, _ = M.cv_consistent(dq, a.cv_folds,
                                               a.cv_min_positive)
                    if lo > 0 and cv_ok:
                        # val is scored for the TABLE, never for the choice.
                        va = st.fmean(E.per_query(*folds["val"], cfg))
                        ok_rounds.append((name, st.fmean(trq), va, cfg))
            else:
                for name, cfg in cands:
                    tr = st.fmean(E.per_query(*folds["train"], cfg))
                    va = st.fmean(E.per_query(*folds["val"], cfg))
                    if (tr > st.fmean(base["train"])
                            and va > st.fmean(base["val"])):
                        ok_rounds.append((name, tr, va, cfg))
            best = None
            if ok_rounds:
                if a.select_rule == "cv":
                    # Consistency across train subfolds is the FILTER;
                    # magnitude only breaks the tie among what survives it.
                    best = max(ok_rounds, key=lambda r: r[1])
                elif a.select_rule == "maxval":
                    best = max(ok_rounds, key=lambda r: r[2])
                elif a.select_rule == "meantv":
                    best = max(ok_rounds, key=lambda r: (r[1] + r[2]) / 2)
                else:                        # earliest within one val floor
                    top = max(r[2] for r in ok_rounds)
                    near = [r for r in ok_rounds
                            if top - r[2] <= floor["val"]]
                    best = near[0] if near else max(ok_rounds,
                                                    key=lambda r: r[2])
            tag = os.path.basename(rd.rstrip("/"))
            if best is None:
                why = ("train CV 에서 일관된 이득이 없었다"
                       if a.select_rule == "cv"
                       else "어떤 라운드도 두 fold 를 동시에 넘지 못했다")
                print(f"  {tag}  {why} -- theta_0 유지", flush=True)
                rows.append({"run": tag, "selected": None})
                continue
            name, tr, va, cfg = best
            cell = {"run": tag, "selected": name,
                    "config": {k: v for k, v in cfg.__dict__.items()
                               if v != getattr(t0, k, None)}}
            for s in ("train", "val", "test"):
                cur = E.per_query(*folds[s], cfg)
                d = [x - y for x, y in zip(cur, base[s])]
                lo, hi = M.bootstrap_ci(d)
                cell[s] = {"score": round(st.fmean(cur), 4),
                           "delta": round(st.fmean(d), 4),
                           "ci95": [round(lo, 4), round(hi, 4)],
                           "over_floor": bool(st.fmean(d) > floor[s]),
                           "sep": bool(lo > 0)}
            rows.append(cell)
            print(f"  {tag}  {name}  "
                  + "  ".join(f"{s} {cell[s]['delta']:+.4f}"
                              f"{'*' if cell[s]['sep'] and cell[s]['over_floor'] else ' '}"
                              for s in ("train", "val", "test")), flush=True)

        # A replicate that admitted nothing has delta 0, not a missing
        # observation: keeping theta_0 IS that replicate's outcome. The
        # first version averaged over `[r for r in rows if r["selected"]]`,
        # which answers "how much does the loop gain WHEN IT FINDS
        # SOMETHING" -- survivor bias -- and shrank the denominator of the
        # significance count so the ratio improved as more replicates
        # failed. The cv rule makes this worse, not better: it is a
        # stricter filter, so it returns None more often.
        #
        # Both numbers are reported, because they answer different
        # questions and the paper needs the first: `평균` is over all
        # replicates (the method's expected lift) and `채택` says how many
        # of them found anything at all.
        if rows:
            dist = replicate_distribution(rows)
            print(f"\n  반복 간 분포 (Δ) -- 채택 "
                  f"{dist['admitted']}/{dist['replicates']}, "
                  f"미채택은 Δ=0 으로 센다", flush=True)
            for s in ("train", "val", "test"):
                d = dist.get(s)
                if not d:
                    continue
                print(f"    {s:5s} 평균 {d['mean']:+.4f}  σ {d['sigma']:.4f}  "
                      f"범위 [{d['min']:+.4f}, {d['max']:+.4f}]  "
                      f"유의 {d['n_significant']}/{dist['replicates']}",
                      flush=True)
        report[ds] = {"provenance": prov,
                      "distribution": replicate_distribution(rows),
                      "theta0": {s: round(st.fmean(base[s]), 4) for s in folds},
                      "n": {s: len(folds[s][1]) for s in folds},
                      "floor_scaled": {s: round(floor[s], 5) for s in folds},
                      "replicates": rows}
    # MERGE, and re-read first. Writing `report` whole replaced the file:
    # a run with `--datasets LeCaRDv2` deleted LeCaRD's entry, which had
    # taken 40 minutes to produce. `measure.py._save` already carries this
    # lesson -- "two of these processes each load the table at startup and
    # write the whole thing back, so whichever finishes last silently
    # deletes the other's rows" -- and this script repeated it.
    if a.out:
        _merge_write(a.out, report)
    else:
        # Default: the record lives with the run it describes. The five
        # replicates and index.txt are already under <dir>/<ds>/<label>/,
        # so a selection report put anywhere else can outlive or contradict
        # the rounds it read -- and `measurements/final_report.json` mixed
        # four datasets into one file, which is how a --datasets LeCaRDv2
        # run came to delete LeCaRD's rows.
        for ds, rows in report.items():
            # `report` also carries run-level notes under `_`-prefixed keys
            # (`_select_rule`, `_rescore_path`, `_rescore_note`). The first
            # version treated them as datasets and created
            # `evolution_final/_select_rule/final-5x/select_cv.json`.
            if ds.startswith("_"):
                continue
            _merge_write(os.path.join(a.dir, ds, a.label,
                                      f"select_{a.select_rule}.json"),
                         {ds: rows, **{k: v for k, v in report.items()
                                       if k.startswith("_")}})
    print("* = CI95 하한 > 0 이고 해당 fold 의 n 으로 보정한 floor 초과", flush=True)


if __name__ == "__main__":
    main()
