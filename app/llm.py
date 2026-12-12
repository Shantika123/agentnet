"""One small client for every LLM / embedding provider the project supports.

Gemini is called through its OpenAI-compatible endpoint, so Gemini and OpenAI share code.
Retries on 429 / 5xx with backoff (the Gemini free tier is rate limited); callers fall back
to the offline path if a call still fails, so the platform never stops routing.
"""
from __future__ import annotations

import os
import time

import httpx

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
OPENAI_BASE = "https://api.openai.com/v1"
GEMINI_CHAT_MODELS = [m for m in [os.getenv("GEMINI_MODEL"), "gemini-flash-latest", "gemini-2.5-flash", "gemini-2.0-flash"] if m]
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")

_client = httpx.Client(timeout=30.0)
_working_model: dict[str, str] = {}


def provider() -> str | None:
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return None


def _post(url: str, headers: dict, payload: dict, attempts: int = 4) -> dict:
    for i in range(attempts):
        r = _client.post(url, headers=headers, json=payload)
        if r.status_code == 429 or r.status_code >= 500:
            if i < attempts - 1:
                time.sleep(min(20, 2 * 2 ** i))
                continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return r.json()


def chat(system: str, user: str, max_tokens: int = 800, prov: str | None = None) -> str:
    prov = prov or provider()
    if prov == "anthropic":
        data = _post("https://api.anthropic.com/v1/messages",
                     {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                     {"model": os.getenv("AGENT_MODEL", "claude-haiku-5-5"), "max_tokens": max_tokens,
                      "system": system, "messages": [{"role": "user", "content": user}]})
        return data["content"][0]["text"]
    if prov == "gemini":
        base, key, models = GEMINI_BASE, os.environ["GEMINI_API_KEY"], GEMINI_CHAT_MODELS
    else:
        base, key, models = OPENAI_BASE, os.environ["OPENAI_API_KEY"], [os.getenv("AGENT_MODEL", "gpt-4o-mini")]
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    last = None
    for m in ([_working_model[prov]] if prov in _working_model else models):
        payload = {"model": m, "messages": msgs, "max_tokens": max_tokens}
        if prov == "gemini":  # thinking models spend max_tokens on reasoning: keep it low
            payload["reasoning_effort"] = "low"
            payload["max_tokens"] = max(max_tokens, 2048)
        for attempt in (payload, {k: v for k, v in payload.items() if k != "reasoning_effort"}):
            try:
                data = _post(f"{base}/chat/completions", {"Authorization": f"Bearer {key}"}, attempt)
                content = data["choices"][0]["message"].get("content")
                if not content:
                    raise ValueError("empty completion")
                _working_model[prov] = m
                return content
            except httpx.HTTPStatusError as e:  # unsupported param / unknown model -> next option
                last = e
                if e.response.status_code not in (400, 404):
                    raise
    raise last


def embed(texts: list[str], prov: str | None = None) -> list[list[float]]:
    prov = prov or ("gemini" if os.getenv("GEMINI_API_KEY") else "openai")
    if prov == "gemini":
        url, key, model = f"{GEMINI_BASE}/embeddings", os.environ["GEMINI_API_KEY"], GEMINI_EMBED_MODEL
    else:
        url, key, model = f"{OPENAI_BASE}/embeddings", os.environ["OPENAI_API_KEY"], "text-embedding-3-small"
    out = []
    for i in range(0, len(texts), 50):
        data = _post(url, {"Authorization": f"Bearer {key}"}, {"model": model, "input": texts[i:i + 50]})
        out.extend(d["embedding"] for d in sorted(data["data"], key=lambda d: d.get("index", 0)))
    return out
