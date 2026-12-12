"""Embedding providers behind one interface.

* LocalEmbedder (default, offline, deterministic): hashed lexical features + taxonomy concept
  features. Good enough to demonstrate semantic-ish matching ("Diwali delivery offer" ~
  "festive discounts, payments") without network access.
* OpenAIEmbedder: text-embedding-3-small (1536-d), used automatically when OPENAI_API_KEY is set.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np

from . import taxonomy
from .config import settings

TOPIC_IDS = sorted(taxonomy.TOPICS)


class Embedder:
    dim: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:  # (n, dim), L2-normalised rows
        raise NotImplementedError


class LocalEmbedder(Embedder):
    name = "local-hash+concept"

    def __init__(self, lexical_dim: int = 512, lexical_weight: float = 0.45, concept_weight: float = 1.0):
        self.lexical_dim = lexical_dim
        self.lw, self.cw = lexical_weight, concept_weight
        self.dim = lexical_dim + len(TOPIC_IDS)

    def _hash(self, feat: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
        return h % self.lexical_dim, (1.0 if (h >> 63) & 1 else -1.0)

    def _one(self, text: str) -> np.ndarray:
        lex = np.zeros(self.lexical_dim)
        toks = taxonomy.tokens(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for f in feats:
            i, sgn = self._hash(f)
            lex[i] += sgn
        if np.linalg.norm(lex):
            lex /= np.linalg.norm(lex)
        tw = taxonomy.topic_weights(text)
        con = np.array([tw.get(t, 0.0) for t in TOPIC_IDS])
        if np.linalg.norm(con):
            con /= np.linalg.norm(con)
        v = np.concatenate([self.lw * lex, self.cw * con])
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._one(t) for t in texts])


class RemoteEmbedder(Embedder):
    """Gemini (gemini-embedding-001, free tier) or OpenAI (text-embedding-3-small)."""

    def __init__(self, prov: str):
        from . import llm
        self.prov, self._llm = prov, llm
        self.name = f"{prov}:{llm.GEMINI_EMBED_MODEL if prov == 'gemini' else 'text-embedding-3-small'}"
        self.dim = len(llm.embed(["probe"], prov)[0])  # fails fast if the key/model is wrong

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.array(self._llm.embed(texts, self.prov), dtype=float)
        return m / np.linalg.norm(m, axis=1, keepdims=True)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Chosen once per process, so every vector in the index comes from the same model."""
    if settings.embedding_provider in ("gemini", "openai"):
        try:
            return RemoteEmbedder(settings.embedding_provider)
        except Exception as e:  # missing/invalid key or no network: degrade to offline
            print(f"[agentnet] {settings.embedding_provider} embeddings unavailable ({type(e).__name__}: {e}); using local embedder")
    return LocalEmbedder()


def embed_one(text: str) -> list[float]:
    return get_embedder().embed([text])[0].tolist()


def agent_profile_text(company: str, industry: str, description: str, manifesto: str, topics: list[str]) -> str:
    """What we embed for an agent: its stated interests, not its own business.
    (PhonePe should match posts it *cares about*, not posts that look like PhonePe.)"""
    topic_txt = ", ".join(t.replace("_", " ") for t in topics)
    return f"{manifesto}\nInterested topics: {topic_txt}"


def interest_facets(manifesto: str) -> list[str]:
    """Split a manifesto into interest clauses: 'cards offers, EV loans; RBI regulation.'
    -> ['cards offers', 'EV loans', 'RBI regulation']. Each becomes its own vector."""
    import re
    parts = re.split(r"[.;\n]|,\s*(?:and\s+)?", manifesto)
    return [p.strip() for p in parts if len(p.split()) >= 2]


def embed_profile(manifesto: str, topics: list[str]) -> tuple[list[float], list[list[float]]]:
    whole = agent_profile_text("", "", "", manifesto, topics)
    texts = [whole] + interest_facets(manifesto)
    m = get_embedder().embed(texts)
    return m[0].tolist(), m.tolist()
