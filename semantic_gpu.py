"""GPU path for the semantic view's score-and-rank step. Not wired in yet.

`legal_retriever.py:441` does `self.embeddings @ qe` on a (55192, 1024)
float16 matrix in numpy, then `np.argsort` over 55192 scores, once per
query. Re-scoring one dataset's replicates is ~60,000 of those, which is
why `report_final.py` takes 25 minutes while four GPUs sit idle.

Nothing imports this module on purpose. The CPU path produced every number
in `measurements/`, and a matmul's accumulation order differs between numpy
and cuBLAS -- NDCG@30 is a function of RANK, so a 1e-7 score difference can
reorder a near-tie and move the metric. Switching the measurement path
mid-project without measuring the switch is the error this project keeps
finding in other forms, so: `bench_semantic.py` compares the two paths on
real data first, and only then does one line in `legal_retriever` change.

Two speedups, separable:
  device   the matmul and the top-k on GPU instead of numpy
  batch    many query vectors in one matmul instead of one at a time
The second is the larger win and needs a caller change, so it is offered
separately rather than hidden inside the first.
"""
from __future__ import annotations

import numpy as np

_CACHE: dict[int, object] = {}


def topk_numpy(embeddings: np.ndarray, qe: np.ndarray, depth: int,
               floor: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """What `legal_retriever` does today, isolated so it can be compared."""
    scores = embeddings @ qe
    order = np.argsort(-scores)[:depth]
    keep = scores[order] > floor
    return order[keep], scores[order][keep]


def topk_torch(embeddings: np.ndarray, qe: np.ndarray, depth: int,
               floor: float = 0.05, device: str = "cuda:0",
               dtype: str = "float32") -> tuple[np.ndarray, np.ndarray]:
    """Same result, on the GPU. The matrix is uploaded once and cached.

    float32 by default, not float16: the stored vectors are float16 and
    numpy promotes them to float32 for the matmul, so accumulating in
    float16 on the GPU would be a SECOND change on top of the device
    change. One variable at a time.
    """
    import torch
    key = (id(embeddings), device, dtype)
    mat = _CACHE.get(key)
    if mat is None:
        mat = torch.from_numpy(np.ascontiguousarray(embeddings)).to(
            device=device, dtype=getattr(torch, dtype))
        _CACHE[key] = mat
    q = torch.from_numpy(np.ascontiguousarray(qe)).to(
        device=device, dtype=getattr(torch, dtype))
    scores = mat @ q
    k = min(depth, scores.numel())
    vals, idx = torch.topk(scores, k)
    keep = vals > floor
    return (idx[keep].cpu().numpy().astype(np.int64),
            vals[keep].cpu().numpy().astype(np.float64))


def topk_torch_batch(embeddings: np.ndarray, qmat: np.ndarray, depth: int,
                     floor: float = 0.05, device: str = "cuda:0",
                     dtype: str = "float32"):
    """One matmul for many queries. `qmat` is (n_queries, dim).

    This is where the time actually is: 60,000 separate (55192, 1024) x
    (1024,) products are 60,000 kernel launches and 60,000 full-array
    sorts. Batched, it is a handful of launches.
    """
    import torch
    key = (id(embeddings), device, dtype)
    mat = _CACHE.get(key)
    if mat is None:
        mat = torch.from_numpy(np.ascontiguousarray(embeddings)).to(
            device=device, dtype=getattr(torch, dtype))
        _CACHE[key] = mat
    q = torch.from_numpy(np.ascontiguousarray(qmat)).to(
        device=device, dtype=getattr(torch, dtype))
    scores = q @ mat.T                      # (n_queries, n_docs)
    k = min(depth, scores.shape[1])
    vals, idx = torch.topk(scores, k, dim=1)
    out = []
    v_cpu, i_cpu = vals.cpu().numpy(), idx.cpu().numpy()
    for row in range(i_cpu.shape[0]):
        keep = v_cpu[row] > floor
        out.append((i_cpu[row][keep].astype(np.int64),
                    v_cpu[row][keep].astype(np.float64)))
    return out

def topk_torch_batch_raw(embeddings: np.ndarray, qmat: np.ndarray, depth: int,
                         device: str = "cuda:0", dtype: str = "float32"):
    """Batched top-k with NO floor filter, for the prefetch cache.

    The filter has to be applied AFTER slicing to the depth a caller asks
    for, or the cache is not equivalent to the direct call. Serving a
    request for depth d from a cache filtered at depth D: the first d of
    the filtered list may contain documents ranked d+1..D, because entries
    inside the top d that failed the floor were dropped before slicing. The
    direct call takes top-d first and filters second. Keeping the cache
    unfiltered makes the two identical by construction.
    """
    import torch
    key = (id(embeddings), device, dtype)
    mat = _CACHE.get(key)
    if mat is None:
        mat = torch.from_numpy(np.ascontiguousarray(embeddings)).to(
            device=device, dtype=getattr(torch, dtype))
        _CACHE[key] = mat
    q = torch.from_numpy(np.ascontiguousarray(qmat)).to(
        device=device, dtype=getattr(torch, dtype))
    scores = q @ mat.T
    k = min(depth, scores.shape[1])
    vals, idx = torch.topk(scores, k, dim=1)
    return idx.cpu().numpy().astype(np.int64), vals.cpu().numpy().astype(np.float64)
