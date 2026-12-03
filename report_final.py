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

# Re-scoring only, and measured to change nothing: query-token memoisation
# plus the GPU semantic path. On 120 LeCaRDv2 train queries the mean is
# identical to eight decimals (0.45438933 both ways) and the pass is 2.93x
# faster (35.1s -> 12.0s). The token cache is the larger half, because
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
from evolvemem.multi_retriever import RetrievalConfig             # noqa: E402

FIELDS = set(RetrievalConfig.__dataclass_fields__)


def as_config(d: dict) -> RetrievalConfig:
    """Dict to config, unknown keys dropped -- the same four lines runs.py uses."""
    return RetrievalConfig(**{k: v for k, v in (d or {}).items() if k in FIELDS})


def round_configs(run_dir: str) -> list[tuple[str, RetrievalConfig]]:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="evolution_final")
    ap.add_argument("--label", default="final-5x")
    ap.add_argument("--datasets", nargs="+",
                    default=["LeCaRD", "LeCaRDv2", "COLIEE", "LEGAR_stricter"])
    ap.add_argument("--out", default="measurements/final_report.json")
    a = ap.parse_args()

    # The provenance has to say which scoring path produced the table.
    fast = os.environ.get("FAST_RESCORE") == "1"
    print(f"재채점 경로: {'FAST (토큰 캐시 + GPU semantic)' if fast else 'CPU 기본'}"
          + (f", device {os.environ.get('SEMANTIC_DEVICE')}" if fast else ""),
          flush=True)
    report = {"_rescore_path": ("fast" if fast else "cpu"),
              "_rescore_note": ("질의 토큰 메모이즈 + GPU semantic. LeCaRDv2 "
                                "train 120질의에서 평균이 소수 8자리까지 "
                                "동일하고(0.45438933) 2.93배 빠르다. 진화 "
                                "런은 이 경로를 쓰지 않는다" if fast
                                else "numpy semantic, 캐시 없음")}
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
            best = None
            for name, cfg in cands:
                tr = st.fmean(E.per_query(*folds["train"], cfg))
                va = st.fmean(E.per_query(*folds["val"], cfg))
                if tr > st.fmean(base["train"]) and va > st.fmean(base["val"]):
                    if best is None or va > best[2]:
                        best = (name, tr, va, cfg)
            tag = os.path.basename(rd.rstrip("/"))
            if best is None:
                print(f"  {tag}  어떤 라운드도 두 fold 를 동시에 넘지 못했다 "
                      f"-- theta_0 유지", flush=True)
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

        got = [r for r in rows if r.get("selected")]
        if got:
            print("\n  반복 간 분포 (Δ)", flush=True)
            for s in ("train", "val", "test"):
                v = [r[s]["delta"] for r in got]
                sd = st.stdev(v) if len(v) > 1 else 0.0
                print(f"    {s:5s} 평균 {st.fmean(v):+.4f}  σ {sd:.4f}  "
                      f"범위 [{min(v):+.4f}, {max(v):+.4f}]  "
                      f"유의 {sum(1 for r in got if r[s]['sep'] and r[s]['over_floor'])}/{len(got)}",
                      flush=True)
        report[ds] = {"provenance": prov,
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
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    on_disk = {}
    if os.path.exists(a.out):
        try:
            with open(a.out, encoding="utf-8") as f:
                on_disk = json.load(f)
        except (OSError, ValueError):
            on_disk = {}
    on_disk.update(report)
    json.dump(on_disk, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n저장 {a.out}", flush=True)
    print("* = CI95 하한 > 0 이고 해당 fold 의 n 으로 보정한 floor 초과", flush=True)


if __name__ == "__main__":
    main()
