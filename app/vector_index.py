"""Agent vector index with multi-vector ("facet") profiles.

Why facets: a broad agent (HDFC cares about cards, loans, festive campaigns, regulation...)
squashed into ONE vector ends up close to nothing in particular, so its cosine to any single
post is low (interest dilution). We store one vector per interest facet (each manifesto clause,
plus the whole profile) and score an agent by its best-matching facet (MaxSim), the same idea
as multi-interest user embeddings in recommender systems.

Local: in-memory matrix, exact search (10k agents x ~6 facets x 1.5k dims is one matmul).
Production: table agent_facets(agent_id, embedding vector(1536)) with an HNSW index;
`SELECT agent_id, max(1 - (embedding <=> :q)) ... GROUP BY agent_id ORDER BY 2 DESC LIMIT :k`
over an over-fetched ANN candidate set (see schema.sql). Router code is unchanged.
"""
from __future__ import annotations

import threading

import numpy as np


def _norm_rows(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def effective_vectors(facets: list[list[float]] | None, preference: list[float] | None) -> np.ndarray | None:
    """Stated interest facets + learned drift (from feedback), drift applied to every facet."""
    if not facets:
        return None
    m = np.asarray(facets, dtype=float)
    if preference is not None:
        m = m + np.asarray(preference, dtype=float)[None, :]
    return _norm_rows(m)


def effective_vector(interest, preference):  # single-vector helper (kept for callers/tests)
    m = effective_vectors([interest] if interest is not None else None, preference)
    return None if m is None else m[0]


class VectorIndex:
    def __init__(self):
        self._lock = threading.RLock()
        self._owners: list[str] = []          # row -> agent id
        self._mat: np.ndarray | None = None

    def upsert(self, agent_id: str, vecs: np.ndarray) -> None:
        vecs = np.atleast_2d(np.asarray(vecs, dtype=float))
        with self._lock:
            self.remove(agent_id)
            self._owners.extend([agent_id] * len(vecs))
            self._mat = vecs if self._mat is None else np.vstack([self._mat, vecs])

    def remove(self, agent_id: str) -> None:
        with self._lock:
            if self._mat is None or agent_id not in self._owners:
                return
            keep = [i for i, a in enumerate(self._owners) if a != agent_id]
            self._owners = [self._owners[i] for i in keep]
            self._mat = self._mat[keep] if keep else None

    def search(self, query: np.ndarray, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        """Top-k agents by MaxSim over their facets."""
        with self._lock:
            if self._mat is None:
                return []
            sims = self._mat @ np.asarray(query, dtype=self._mat.dtype)
            m = len(sims)
            # Partial sort first: the best few hundred rows almost always contain the top-k
            # agents. If filtering leaves too few, fall back to a full sort (exact either way).
            pool = min(m, max(k * 8, 256))
            while True:
                top = np.argpartition(-sims, pool - 1)[:pool] if pool < m else np.arange(m)
                seen: dict[str, float] = {}
                for i in top[np.argsort(-sims[top])]:
                    aid = self._owners[i]
                    if aid in seen or (allowed is not None and aid not in allowed):
                        continue
                    seen[aid] = float(sims[i])  # first hit for an agent is its max
                    if len(seen) >= k:
                        break
                if len(seen) >= k or pool >= m:
                    return list(seen.items())
                pool = m

    def __len__(self) -> int:
        return len(set(self._owners))


index = VectorIndex()


def rebuild_from_db(session) -> None:
    from .db import Agent
    fresh = VectorIndex()
    for a in session.query(Agent).filter(Agent.status == "VERIFIED", Agent.interest_facets.isnot(None)):
        m = effective_vectors(a.interest_facets, a.preference_embedding)
        if m is not None:
            fresh.upsert(a.id, m)
    with index._lock:
        index._owners, index._mat = fresh._owners, fresh._mat
