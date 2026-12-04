"""Does the GPU path give the same ranking as the CPU path, and how fast?

The question is not "is it faster" -- it is "may we substitute it". NDCG@30
is a function of RANK, so the test is whether the top-k ORDER is identical,
not whether the scores are close. A tie broken the other way moves the
metric even when every score agrees to 1e-6.

Reports, per query:
  동일순위    the top-`depth` index sequence is identical
  집합동일    same set, different order (a tie broken differently)
  최대 점수차 largest absolute score difference
and the speed of each path. Run it before wiring anything.
"""
from __future__ import annotations
import argparse, time
import numpy as np
import semantic_gpu as SG


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LeCaRDv2")
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--depth", type=int, default=2000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--top", type=int, default=30,
                    help="rank agreement is also reported at this cutoff, "
                         "because that is what NDCG@30 actually reads")
    a = ap.parse_args()

    docs = np.load(f"embeddings/{a.dataset}_cases_m3.npy", mmap_mode="r")
    qs = np.load(f"embeddings/{a.dataset}_queries_m3.npy")
    docs = np.ascontiguousarray(docs)
    n = min(a.queries, qs.shape[0])
    print(f"[{a.dataset}] docs {docs.shape} {docs.dtype}  queries {n}  "
          f"depth {a.depth}", flush=True)

    t = time.time()
    cpu = [SG.topk_numpy(docs, qs[i], a.depth) for i in range(n)]
    t_cpu = time.time() - t

    t = time.time()
    gpu = [SG.topk_torch(docs, qs[i], a.depth, device=a.device)
           for i in range(n)]
    t_gpu = time.time() - t

    t = time.time()
    bat = SG.topk_torch_batch(docs, qs[:n], a.depth, device=a.device)
    t_bat = time.time() - t

    for name, got in (("gpu", gpu), ("gpu-batch", bat)):
        same_full = same_set = same_top = 0
        maxdiff = 0.0
        for (ci, cs), (gi, gs) in zip(cpu, got):
            m = min(len(ci), len(gi))
            if len(ci) == len(gi) and np.array_equal(ci, gi):
                same_full += 1
            if set(ci.tolist()) == set(gi.tolist()):
                same_set += 1
            if np.array_equal(ci[:a.top], gi[:a.top]):
                same_top += 1
            if m:
                maxdiff = max(maxdiff, float(np.abs(cs[:m] - gs[:m]).max()))
        print(f"\n  {name}")
        print(f"    동일순위(전체 {a.depth})  {same_full}/{n}")
        print(f"    동일순위(상위 {a.top})     {same_top}/{n}   <- NDCG@30 이 읽는 구간")
        print(f"    집합 동일               {same_set}/{n}")
        print(f"    최대 점수차             {maxdiff:.3e}")
    print(f"\n  속도  cpu {t_cpu:6.2f}s   gpu {t_gpu:6.2f}s "
          f"({t_cpu/max(t_gpu,1e-9):.1f}x)   gpu-batch {t_bat:6.2f}s "
          f"({t_cpu/max(t_bat,1e-9):.1f}x)", flush=True)
    print("\n  판정 기준: 상위 30 순위가 전부 동일해야 대체 가능하다. "
          "하나라도 다르면 그 경로는 재채점 전용으로 제한한다.", flush=True)


if __name__ == "__main__":
    main()
