"""Latency of the routing hot path at platform scale (synthetic agents).

    python scripts/benchmark.py [n_agents]

Measures Stage 2 (MaxSim vector search over all agent facets) and Stage 3 (heuristic judge on
the top-50) for 1536-d vectors, the size of text-embedding-3-small. Exact search here is the
worst case; pgvector HNSW makes Stage 2 sub-linear.
"""
from __future__ import annotations

import statistics
import sys
import time

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__) + "/..")
from app.judge import Candidate, HeuristicJudge  # noqa: E402
from app.vector_index import VectorIndex  # noqa: E402


def main(n_agents: int = 10_000, facets: int = 6, dim: int = 1536, queries: int = 50):
    rng = np.random.default_rng(0)
    m = rng.standard_normal((n_agents * facets, dim)).astype(np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    idx = VectorIndex()
    idx._owners = [f"a{i // facets}" for i in range(n_agents * facets)]
    idx._mat = m
    judge = HeuristicJudge()
    s2, s3 = [], []
    for _ in range(queries):
        q = rng.standard_normal(dim).astype(np.float32)
        q /= np.linalg.norm(q)
        t = time.perf_counter()
        hits = idx.search(q, 50)
        s2.append((time.perf_counter() - t) * 1000)
        cands = [Candidate(a, a, "", {"payments", "promotions"}, s) for a, s in hits]
        t = time.perf_counter()
        judge.score("", ["payments", "festive_season"], 0.8, cands, "OFFER")
        s3.append((time.perf_counter() - t) * 1000)
    p = lambda xs, q: sorted(xs)[int(q * (len(xs) - 1))]
    print(f"{n_agents:,} agents x {facets} facets x {dim}d  ({n_agents * facets:,} vectors, "
          f"{m.nbytes / 1e6:.0f} MB)")
    print(f"  Stage 2 exact MaxSim search: p50={statistics.median(s2):.1f} ms  p95={p(s2, .95):.1f} ms")
    print(f"  Stage 3 heuristic judge(50): p50={statistics.median(s3):.2f} ms  p95={p(s3, .95):.2f} ms")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
